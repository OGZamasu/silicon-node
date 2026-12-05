"""llama.cpp engine — GGUF models from Hugging Face, served locally.

The Mac's default engine, ported: llama-server.exe (official win-cuda
build, fetched once) serving any downloaded GGUF on 127.0.0.1:8082 with
an OpenAI-compatible API. Managed like ninfer: spawned via interop,
port-truth health, single instance, GPU-exclusive with ninfer and the 3D
pipelines.
"""

from __future__ import annotations

import hashlib
import json
import logging
import os
import re
import struct
import subprocess
import threading
import time
import urllib.error
import urllib.request
from pathlib import Path

log = logging.getLogger("silicon-node.llamacpp")

from . import hostos  # noqa: E402 (after the logger it configures)

PORT = int(os.environ.get("SILICON_NODE_GGUF_PORT", "8082"))
ENGINE_DIR = Path(os.environ.get(
    "SILICON_NODE_LLAMACPP_DIR",
    str(hostos.WIN_RUNTIME / "llamacpp")
    if hostos.IS_WSL else "/opt/silicon/llamacpp"))
# PrismML's llama.cpp fork, for Ternary Bonsai 2's PTQ1_0/PQ2_0 packings —
# stock builds refuse those files outright. Same layout as the stock
# engine, one folder over, fetched from the fork's own releases.
PRISM_ENGINE_DIR = Path(os.environ.get(
    "SILICON_NODE_LLAMACPP_PRISM_DIR", str(ENGINE_DIR.parent / "llamacpp-prism")))
PRISM_REPO = "PrismML-Eng/llama.cpp"
GGUF_DIR = Path(os.environ.get(
    "SILICON_NODE_GGUF_DIR",
    str(hostos.WIN_MODELS / "gguf")
    if hostos.IS_WSL else "/opt/silicon/models/gguf"))
_EXE = "llama-server.exe" if hostos.IS_WSL else "llama-server"
# Written beside the engine at install time: the release tag it came from.
_BUILD_FILE = "BUILD"


def _path_arg(p: Path) -> str:
    r"""A path as the ENGINE must see it (X:\... through interop on WSL,
    the POSIX path itself on Linux)."""
    return hostos.win_path(p) if hostos.IS_WSL else str(p)


# The library as the dashboard names it. main.py imported this before it
# existed, which turned every GET /v1/models into a 500.
GGUF_DIR_WIN = _path_arg(GGUF_DIR)

_PRISM_QUANTS = re.compile(r"-(PTQ1_0|PQ2_0)\.gguf$", re.IGNORECASE)


def needs_prism(model_file: str) -> bool:
    """PrismML's ternary packings (Ternary Bonsai 2) load only on their fork."""
    return bool(_PRISM_QUANTS.search(Path(model_file).name))


# A GGUF too big for one file is published as shards,
# `<name>-00001-of-00003.gguf` and so on. The engine is handed the first
# shard and finds the rest beside it; everywhere else the set is ONE model
# whose id is that first shard's name.
_SPLIT = re.compile(r"-(\d{5})-of-(\d{5})\.gguf$", re.IGNORECASE)


def split_parts(model_file: str) -> list[str]:
    """Every shard of a split GGUF, first to last; the name itself for a
    single-file model."""
    name = Path(model_file).name
    m = _SPLIT.search(name)
    if not m:
        return [name]
    total = int(m.group(2))
    if not 1 <= total <= 999:
        return [name]
    stem = name[:m.start()]
    return [f"{stem}-{i:05d}-of-{total:05d}.gguf"
            for i in range(1, total + 1)]


def is_first_part(model_file: str) -> bool:
    m = _SPLIT.search(Path(model_file).name)
    return m is None or int(m.group(1)) == 1


def display_name(model_file: str) -> str:
    """The model as a person names it: no shard counter, no extension."""
    name = Path(model_file).name
    if _SPLIT.search(name):
        return _SPLIT.sub("", name)
    return name.removesuffix(".gguf")


def model_id(model_file: str) -> str:
    """The id a GGUF model is listed, switched and served under: its name
    in lower case, without shard counter or extension
    (qwen4-35b-a3b-q4_k_m). The engine is launched with it as --alias, so
    its own /v1/models agrees with what this node advertises."""
    return display_name(model_file).lower()


def _norm(name: str) -> str:
    """Letters and digits only, lower case: the Mac's own loose model-name
    comparison, so every spelling it can produce lands on the same key."""
    name = Path(str(name)).name
    return re.sub(r"[^a-z0-9]", "", display_name(name).lower())


def _family(model_file: str) -> str:
    """The name a model's companion files are published under: the file
    name without its shard counter and quantization tag."""
    name = _SPLIT.sub(".gguf", Path(model_file).name)
    return re.sub(r"-[A-Za-z0-9_]+\.gguf$", "", name)


def _companion(model_file: str, kind: str, prefer: str) -> Path | None:
    """A downloaded companion of `kind` (mmproj, mtp) for this model.
    Two naming schemes are in use: `<family>-mmproj-<quant>.gguf`
    (PrismML) and `<kind>-<family>-<quant>.gguf` (ggml-org)."""
    family = _family(model_file)
    candidates = sorted({*GGUF_DIR.glob(f"{family}-{kind}-*.gguf"),
                         *GGUF_DIR.glob(f"{kind}-{family}-*.gguf")})
    if not candidates:
        return None
    return next((c for c in candidates if prefer in c.name), candidates[0])


def mmproj_for(model_file: str) -> Path | None:
    """The vision projector that belongs to a GGUF, if it was downloaded;
    Q8_0 preferred. None = text only."""
    found = _companion(model_file, "mmproj", "Q8_0")
    if found is not None:
        return found
    # A pick may name a projector published under another model's name:
    # a fine-tune that left the vision tower untouched uses its base
    # model's projector as is.
    name = Path(model_file).name
    for pick in GGUF_PICKS:
        if pick["file"] == name and pick.get("mmproj"):
            projector = GGUF_DIR / pick["mmproj"]
            if projector.exists():
                return projector
    return None


def companion_repo(model_file: str, companion: str, repo: str) -> str:
    """Where a pick's companion file is published, when that is not the
    repository the weights come from."""
    for pick in GGUF_PICKS:
        mine = pick["file"] == Path(model_file).name
        if mine and pick.get("mmproj") == companion:
            return pick.get("mmproj_repo") or repo
    return repo


def mtp_for(model_file: str) -> Path | None:
    """The multi-token-prediction draft head published beside a GGUF
    (Qwen4), if it was downloaded: the engine drafts a few tokens with it
    and the model verifies them in one pass. None = plain decoding."""
    return _companion(model_file, "mtp", "Q4_0")


def is_companion(name: str) -> bool:
    """Projectors, draft heads and adapters ride along with the weights
    they belong to; none of them is a model to load."""
    return ("-mmproj-" in name or name.startswith(("mmproj-", "mtp-"))
            or "-mtp-" in name or name in ADAPTERS)


def gguf_arch(path: Path) -> str | None:
    """`general.architecture` from a GGUF header, or None when the file is
    not a readable GGUF. It is the first key llama.cpp's converter writes,
    so this reads a few hundred bytes, never the weights."""
    try:
        st = path.stat()
        key = (str(path), st.st_size, st.st_mtime_ns)
        if key in _ARCH_SEEN:
            return _ARCH_SEEN[key]
        with open(path, "rb") as f:
            head = f.read(1 << 16)
    except OSError:
        return None
    arch = _ARCH_SEEN[key] = _arch_in(head)
    return arch


# Header reads, remembered per (path, size, mtime): status routes ask on
# every poll and the files live on a slow mount.
_ARCH_SEEN: dict[tuple, str | None] = {}


def _arch_in(head: bytes) -> str | None:
    if head[:4] != b"GGUF" or len(head) < 24:
        return None
    key = b"general.architecture"
    at = head.find(struct.pack("<Q", len(key)) + key)
    if at < 0:
        return None
    at += 8 + len(key)
    try:
        (vtype,) = struct.unpack_from("<I", head, at)
        (vlen,) = struct.unpack_from("<Q", head, at + 4)
    except struct.error:
        return None
    if vtype != 8 or vlen > 64:   # 8 = string
        return None
    return head[at + 12:at + 12 + vlen].decode("utf-8", "replace") or None


# Architectures that need a llama.cpp build newer than "whatever was
# fetched once": the first upstream build that can load them. Qwen4
# (Gated DeltaNet + sparse attention + the per-layer n-gram table) landed
# upstream as `qwen4exp` in b12969.
ARCH_MIN_BUILD = {"qwen4exp": 12969}


QWEN4_ARCHS = frozenset(ARCH_MIN_BUILD)
# Context served by default; callers can ask for more or less at load
# time. KV is cheap for this model but not free: every MiB of it is taken
# from the experts the engine can keep on the GPU. Measured on a 3090 Ti
# (Q4_K_M, vision loaded): 32K 77-85 tok/s, 64K 72-76, 128K 64-67.
QWEN4_CONTEXT = int(os.environ.get("SILICON_NODE_QWEN4_CONTEXT", "65536"))
# VRAM the engine leaves free when it places the experts, in MiB. The
# engine's own default (1024) is not enough on a card that also drives a
# desktop: measured on a 3090 Ti, a load that brought the card past about
# 23.1 GB spilled into shared memory and decode fell from ~85 to ~24
# tok/s, with nothing in the log to say why. 2048 keeps the same load at
# 22.3 GB for a few tok/s.
QWEN4_FIT_MARGIN = int(os.environ.get("SILICON_NODE_QWEN4_FIT_MARGIN",
                                      "2048"))


def qwen4_args(model_file: str, context: int) -> list[str]:
    """Launch arguments particular to Qwen4-35B-A3B.

    Its routed experts (18-20 GB at Q4_K_M) do not all fit a 24 GB card
    beside the rest of the model and the KV cache. The engine places them
    itself (--fit, on by default): it fills the card to the margin above
    and keeps the remaining layers' experts on the CPU. That only works
    when the layer count is left unset, so the caller must not pass -ngl.
    The per-layer n-gram table (11.5-14 GB) is read from disk on demand
    and never becomes resident.

    Multi-token prediction with a separate draft head is opt-in
    (SILICON_NODE_QWEN4_MTP=1, with the mtp-*.gguf file beside the
    model). Measured, it is a loss here: about 37% of drafts are
    accepted and decode drops from 77-85 to 66-71 tok/s."""
    args = ["--fit-target", str(QWEN4_FIT_MARGIN)]
    mtp = mtp_for(model_file)
    if mtp is not None and os.environ.get("SILICON_NODE_QWEN4_MTP",
                                          "0") == "1":
        args += ["--spec-type", "draft-mtp",
                 "--spec-draft-model", _path_arg(mtp)]
    return args


def min_build_for(model_file: str) -> int | None:
    """The oldest stock build that can load this file, when we know one."""
    return ARCH_MIN_BUILD.get(gguf_arch(GGUF_DIR / Path(model_file).name)
                              or "")


def model_size(model_file: str) -> int | None:
    """Bytes on disk of a model, all shards together. None while any
    shard is missing or still arriving, so a set is never offered half
    here."""
    total = 0
    for part in split_parts(model_file):
        try:
            total += (GGUF_DIR / part).stat().st_size
        except OSError:
            return None
        if len(split_parts(model_file)) > 1 and GGUF_DL.arriving(part):
            return None
    return total


def removable_files(model_file: str) -> list[Path]:
    """What uninstalling a model takes off the disk: every shard, plus its
    projector and draft head unless another installed quantization of the
    same model still uses them."""
    name = Path(model_file).name
    files = [GGUF_DIR / part for part in split_parts(name)]
    others = [p.name for p in GGUF_DIR.glob("*.gguf")
              if p.name not in split_parts(name)
              and not is_companion(p.name) and is_first_part(p.name)]
    in_use = {c for o in others for c in (mmproj_for(o), mtp_for(o)) if c}
    files += [c for c in (mmproj_for(name), mtp_for(name))
              if c and c not in in_use]
    return files


def installed_files() -> list[str]:
    """Loadable models in the library, by file name (first shard for a
    split set); companions and incomplete sets left out."""
    if not GGUF_DIR.is_dir():
        return []
    return [p.name for p in sorted(GGUF_DIR.glob("*.gguf"))
            if not is_companion(p.name) and is_first_part(p.name)
            and model_size(p.name) is not None]


def resolve_model(wanted: str | None) -> str | None:
    """The installed file a caller means, or None when the name is not a
    GGUF model here. Accepts the advertised id, the file name (any shard),
    or the bare model name when exactly one quantization of it is
    installed (qwen4-35b-a3b)."""
    if not wanted:
        return None
    files = installed_files()
    key = _norm(wanted)
    if not key:
        return None
    for f in files:
        if key == _norm(f):
            return f
    by_family = [f for f in files if key == _norm(_family(f) + ".gguf")]
    return by_family[0] if len(by_family) == 1 else None


def _build_number(tag: str | None) -> int | None:
    m = re.fullmatch(r"b(\d+)", (tag or "").strip())
    return int(m.group(1)) if m else None


# Runtime adapters: small LoRA files applied at load time with --lora,
# keyed to the exact base pack they were derived from. Strictly opt-in —
# the base model's plain Load never applies one. They live in GGUF_DIR
# beside the pack but are companions, not models (like projectors).
ORCA_LORA_FILE = "bonsai-abliterate-lora.gguf"
ADAPTERS: dict[str, dict] = {
    ORCA_LORA_FILE: {
        "for": "Ternary-Bonsai-2-27B-PTQ1_0.gguf",
        "label": "OrcaBonsai uncensored",
        # 9.7 MB on GitHub, not HF — fetched by direct URL. Pinned to a
        # commit, not a branch: this file is built into the model's graph,
        # so what lands must be exactly what was reviewed. The digest is
        # checked once the download completes; an operator override of
        # the URL skips the check (they are vouching for their own file).
        "url": os.environ.get(
            "SILICON_NODE_ORCA_LORA_URL",
            "https://raw.githubusercontent.com/Continuum-AI-Corp/"
            "OrcaBonsai-27B-Uncensored/"
            "947a80cd1d3b4f9a97417025e6c2c62223571287/gguf/"
            "bonsai-abliterate-lora.gguf"),
        "sha256": (None if os.environ.get("SILICON_NODE_ORCA_LORA_URL")
                   else "f1669534803d340a496015f5c45125f3437b4d13"
                        "ec764f40e34488ce83967f42"),
        "size": 9_682_464,
    },
}


def sha256_of(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 22), b""):
            h.update(chunk)
    return h.hexdigest()


def adapters_for(model_file: str) -> list[dict]:
    """Downloaded adapters that target this base pack, for the UI."""
    name = Path(model_file).name
    return [{"file": a, "label": meta["label"]}
            for a, meta in ADAPTERS.items()
            if meta["for"] == name and (GGUF_DIR / a).exists()]


# One-click picks beside the Hugging Face search: models worth naming because
# the search can't tell you what they need (a companion file, a fork).
GGUF_PICKS = [
    {"id": "qwen4-35b-a3b", "name": "Qwen4 35B-A3B (Q4_K_M)",
     "repo": "ggml-org/Qwen4-35B-A3B-GGUF",
     "file": "Qwen4-35B-A3B-Q4_K_M-00001-of-00003.gguf",
     "mmproj": "mmproj-Qwen4-35B-A3B-Q8_0.gguf",
     "size_gb": 33.5,
     "note": "Qwen's 35B mixture-of-experts model (3B active per token), "
             "with vision and tool calling. Three shards plus a "
             "projector; the engine fits the experts to the card and "
             "reads the 11.5 GB n-gram table from disk. Needs llama.cpp "
             "b12969 or newer — an older engine here is updated on "
             "first load."},
    {"id": "qwen4-35b-a3b-abliterated",
     "name": "Qwen4 35B-A3B Abliterated (Q4_K_M)",
     "repo": "satellitedown/Qwen4-35B-A3B-Abliterated-GGUF",
     "file": "Qwen4-35B-A3B-Abliterated-Q4_K_M.gguf",
     # The vision tower is untouched by the ablation, so this shares the
     # official projector with the stock pick instead of fetching a
     # second, larger copy.
     "mmproj": "mmproj-Qwen4-35B-A3B-Q8_0.gguf",
     "mmproj_repo": "ggml-org/Qwen4-35B-A3B-GGUF",
     "size_gb": 36.7,
     "note": "Not-for-all-audiences. Qwen4 35B-A3B with its refusal "
             "direction ablated (Heretic-style, by the author of "
             "qwengine), quantized with the official importance matrix. "
             "One 36 GB file; loads and serves like the stock pick and "
             "shares its vision projector."},
    {"id": "bonsai-2-27b", "name": "Bonsai 2 27B (PrismML, ternary)",
     "repo": "prism-ml/Ternary-Bonsai-2-27B-gguf",
     "file": "Ternary-Bonsai-2-27B-PTQ1_0.gguf",
     "mmproj": "Ternary-Bonsai-2-27B-mmproj-Q8_0.gguf",
     "size_gb": 6.6,
     "note": "Qwen3.8 27B in 1.76-bit ternary weights: 98% of its benchmarks "
             "in 5.9 GB, vision and tool calling included. Needs PrismML's "
             "llama.cpp fork, fetched automatically with the file."},
    {"id": "orcabonsai-27b-uncensored",
     "name": "OrcaBonsai 27B Uncensored (runtime ablation)",
     "repo": "prism-ml/Ternary-Bonsai-2-27B-gguf",
     "file": "Ternary-Bonsai-2-27B-PTQ1_0.gguf",
     "mmproj": "Ternary-Bonsai-2-27B-mmproj-Q8_0.gguf",
     "lora": ORCA_LORA_FILE,
     "size_gb": 6.6,
     "note": "Not-for-all-audiences. The same Bonsai 2 pack with "
             "OrcaRouter's refusal-direction LoRA applied at runtime "
             "(rank 1, Apache-2.0): the ternary weights stay "
             "bit-identical, so this shares its 6.6 GB with the stock "
             "pick and only adds a 10 MB adapter."},
]

# The Mac's "sharp" Qwen chat template (silicon-optimizer #9): a jinja
# replacement template handed to llama-server, so answers lead with the
# answer instead of preamble. Same source repo and validation as their
# SharpTemplate.swift; one copy serves every Qwen GGUF.
SHARP_REPO = "peculiar-ragdoll/Qwen-Sharp-Chat-Templates"
SHARP_FILE = "chat_template.jinja"
TEMPLATE_DIR = Path(os.environ.get(
    "SILICON_NODE_TEMPLATE_DIR",
    str(hostos.WIN_MODELS / "chat-templates")
    if hostos.IS_WSL else "/opt/silicon/chat-templates"))
SHARP_TEMPLATE = TEMPLATE_DIR / "qwen-sharp.jinja"


def sharp_suits(model_name: str) -> bool:
    """Port of the Mac's SharpTemplate.suits: the template was written
    for Qwen 3.5/3.6/3.8 — on anything else it is a quiet quality
    regression, so check the model rather than trusting a switch."""
    name = model_name.lower()
    if "qwen" not in name:
        return False
    versions = ["3.5", "3-5", "3_5", "35", "3.6", "3-6", "3_6", "36",
                "3.8", "3-8", "3_8", "38"]
    return any(f"qwen{v}" in name or f"qwen {v}" in name
               or f"qwen-{v}" in name for v in versions)


def download_sharp_template() -> None:
    url = f"https://huggingface.co/{SHARP_REPO}/resolve/main/{SHARP_FILE}"
    req = urllib.request.Request(url, headers={"User-Agent": "silicon-node"})
    with urllib.request.urlopen(req, timeout=60) as r:
        text = r.read().decode("utf-8")
    # Same guard as the Mac: a non-template here would break every load
    # that used it, and the failure would look like a model problem.
    if "{%" not in text or len(text) < 200:
        raise RuntimeError("What came back was not a chat template.")
    TEMPLATE_DIR.mkdir(parents=True, exist_ok=True)
    tmp = SHARP_TEMPLATE.with_suffix(".tmp")
    tmp.write_text(text, encoding="utf-8")
    tmp.replace(SHARP_TEMPLATE)
    log.info("sharp chat template downloaded (%d bytes)", len(text))


def ensure_sharp_template_async() -> None:
    """Fetch the template once at boot; chat still works on the stock
    template if the fetch fails, so this is best-effort."""
    if SHARP_TEMPLATE.exists():
        return

    def work() -> None:
        try:
            download_sharp_template()
        except Exception:  # noqa: BLE001
            log.exception("sharp template download failed")
    threading.Thread(target=work, daemon=True).start()


def _fetch_json(url: str, timeout: float = 20.0):
    req = urllib.request.Request(url, headers={
        "User-Agent": "silicon-node"})
    with urllib.request.urlopen(req, timeout=timeout) as r:
        return json.loads(r.read().decode())


class LlamaCppManager:
    def __init__(self) -> None:
        self._proc: subprocess.Popen | None = None
        self._lock = threading.Lock()
        self._started_at: float | None = None
        self._probe: tuple[float, bool] | None = None
        self._logfile = ENGINE_DIR / "llama-server.log"
        self.model_file: str | None = None
        self.engine_install: dict | None = None  # progress while fetching
        self.prism_engine_install: dict | None = None
        self.engine_flavor: str | None = None  # which engine is serving
        self.lora_active: str | None = None  # adapter applied at load

    # -- engine install ---------------------------------------------------

    @staticmethod
    def engine_dir(flavor: str = "stock") -> Path:
        return PRISM_ENGINE_DIR if flavor == "prism" else ENGINE_DIR

    @property
    def engine_installed(self) -> bool:
        return (ENGINE_DIR / _EXE).exists()

    @property
    def prism_engine_installed(self) -> bool:
        return (PRISM_ENGINE_DIR / _EXE).exists()

    def engine_ready(self, flavor: str = "stock") -> bool:
        return (self.prism_engine_installed if flavor == "prism"
                else self.engine_installed)

    def _progress(self, flavor: str, state: dict | None) -> None:
        if flavor == "prism":
            self.prism_engine_install = state
        else:
            self.engine_install = state

    def _installing(self, flavor: str) -> bool:
        state = (self.prism_engine_install if flavor == "prism"
                 else self.engine_install)
        return bool(state) and not state.get("error")

    def install_engine_async(self, flavor: str = "stock") -> None:
        if self.engine_ready(flavor) or self._installing(flavor):
            return
        self._progress(flavor, {"stage": "resolving", "error": None})
        threading.Thread(target=self._install_engine, args=(flavor,),
                         daemon=True).start()

    def update_engine_async(self, flavor: str = "stock") -> None:
        """Replace an installed engine with the newest build. Refused while
        that engine is serving: its files are in use."""
        if self._installing(flavor):
            return
        if self.running and self.engine_flavor == flavor:
            raise RuntimeError(
                "The engine is serving a model right now — unload it, then "
                "update.")
        self._progress(flavor, {"stage": "resolving", "error": None})
        threading.Thread(target=self._install_engine, args=(flavor,),
                         daemon=True).start()

    def engine_build(self, flavor: str = "stock") -> str | None:
        """The release tag the installed engine came from (b13002), or
        None for an engine fetched before builds were recorded."""
        try:
            tag = (self.engine_dir(flavor) / _BUILD_FILE).read_text().strip()
        except OSError:
            return None
        return tag or None

    @staticmethod
    def _matching_assets(assets: list[dict]) -> tuple[dict | None, dict | None]:
        """The engine build for this host and, on WSL, the CUDA runtime zip
        that goes with it. CUDA 12.4 first: it is the toolkit the WSL side
        was provisioned with, and every driver here runs it."""
        def _rank(a):
            return "cuda-12.4" not in a["name"].lower()
        if hostos.IS_WSL:
            cands = [a for a in assets
                     if "win" in a["name"].lower()
                     and "cuda" in a["name"].lower()
                     and "x64" in a["name"].lower()
                     and a["name"].endswith(".zip")
                     and "cudart" not in a["name"].lower()]
            asset = min(cands, key=_rank) if cands else None
            cudart = None
            if asset:
                token = next((t for t in ("cuda-12.4", "cuda-12.8", "cuda-13.3",
                                          "cuda-13.4")
                              if t in asset["name"].lower()), "cuda")
                cudart = next((a for a in assets
                               if "cudart" in a["name"].lower()
                               and token in a["name"].lower()
                               and a["name"].endswith(".zip")), None)
            return asset, cudart

        def _lin(a):
            n = a["name"].lower()
            return (("ubuntu" in n or "linux" in n) and "x64" in n
                    and (n.endswith(".zip") or n.endswith(".tar.gz")))

        def _plain(a):
            # The generic build: no accelerator or distro-version tag
            # between "ubuntu" and the architecture.
            return bool(re.search(r"-bin-(ubuntu|linux)-x64\.",
                                  a["name"].lower()))
        # Prefer a CUDA build when the release carries one; the plain
        # ubuntu build still serves (CPU-only) rather than failing outright.
        # Releases also publish the CUDA runtime as its own `cudart-`
        # bundle: that is a companion to fetch, never the engine itself.
        cuda = [a for a in assets if _lin(a) and "cuda" in a["name"].lower()
                and "cudart" not in a["name"].lower()]
        if cuda:
            asset = min(cuda, key=_rank)
            token = re.search(r"cuda-[0-9.]+", asset["name"].lower())
            cudart = next((a for a in assets
                           if _lin(a) and "cudart" in a["name"].lower()
                           and token and token.group(0) in a["name"].lower()),
                          None)
            return asset, cudart
        return next((a for a in assets if _plain(a)), None), None

    def _release_for(self, flavor: str) -> dict:
        """The newest release that actually has this host's build attached.

        Stock: upstream's numbered builds (b12345). They are published as
        pre-releases now, and `releases/latest` answers with a version tag
        that carries no binaries at all, so the list is walked instead.
        Prism: the fork's own releases — a fresh tag can sit for an hour
        with only some platforms uploaded."""
        if flavor != "prism":
            # Upstream's "latest" can be a stub with no binaries (v0.6.0
            # carries only nightly-tag.txt) while the real builds ship as
            # bNNNN prereleases, so walk recent releases for a usable one.
            releases = _fetch_json("https://api.github.com/repos/ggml-org/"
                                   "llama.cpp/releases?per_page=30")
            for rel in releases:
                if rel.get("draft"):
                    continue
                if _build_number(rel.get("tag_name")) is None:
                    continue   # the version-tag stub, not a build
                asset, _ = self._matching_assets(rel.get("assets", []))
                if asset:
                    return rel
            raise RuntimeError(
                "No llama.cpp release carries a build for this host yet.")
        releases = _fetch_json(
            f"https://api.github.com/repos/{PRISM_REPO}/releases?per_page=10")
        for rel in releases:
            if rel.get("draft") or rel.get("prerelease"):
                continue
            asset, _ = self._matching_assets(rel.get("assets", []))
            if asset and asset["name"].startswith("llama-prism-"):
                return rel
        raise RuntimeError(
            "No PrismML llama.cpp release carries a build for this host yet.")

    @staticmethod
    def _extract(archive: Path, target: Path) -> None:
        if archive.name.endswith(".tar.gz"):
            import tarfile  # noqa: PLC0415
            with tarfile.open(archive) as t:
                try:
                    t.extractall(target, filter="data")
                except TypeError:  # Python < 3.12 without the backport
                    t.extractall(target)
        else:
            import zipfile  # noqa: PLC0415
            with zipfile.ZipFile(archive) as z:
                z.extractall(target)

    def _install_engine(self, flavor: str = "stock") -> None:
        """Fetch the newest build into a fresh folder and swap it in, so a
        failed or interrupted download never leaves half an engine where a
        working one was. Serves both the first install and an update."""
        import shutil  # noqa: PLC0415
        target = self.engine_dir(flavor)
        fresh = target.with_name(target.name + ".new")
        old = target.with_name(target.name + ".old")
        try:
            rel = self._release_for(flavor)
            asset, cudart = self._matching_assets(rel.get("assets", []))
            if not asset:
                raise RuntimeError(
                    "No usable build for this OS in the latest llama.cpp "
                    "release.")
            shutil.rmtree(fresh, ignore_errors=True)
            fresh.mkdir(parents=True)
            for a in [asset] + ([cudart] if cudart else []):
                self._progress(flavor, {
                    "stage": f"downloading {a['name']}", "error": None})
                dest = fresh / a["name"]
                urllib.request.urlretrieve(a["browser_download_url"], dest)
                self._progress(flavor, {"stage": f"extracting {a['name']}",
                                        "error": None})
                self._extract(dest, fresh)
                dest.unlink()
            # Releases nest the binaries a folder down (build/bin, or the
            # tag-named folder the fork's tarballs unpack to) — flatten.
            # The CUDA runtime bundle unpacks to its own folder too.
            for nested in [p.parent for p in fresh.rglob(_EXE)] + \
                    [p.parent for p in fresh.rglob("libcudart.so*")]:
                if nested == fresh:
                    continue
                for f in nested.iterdir():
                    if not (fresh / f.name).exists():
                        f.rename(fresh / f.name)
            if not (fresh / _EXE).exists():
                raise RuntimeError(f"{_EXE} not found after extraction.")
            if not hostos.IS_WSL:
                # zipfile drops the exec bit.
                for f in fresh.iterdir():
                    if f.is_file() and (f.name.startswith("llama")
                                        or ".so" in f.name):
                        f.chmod(f.stat().st_mode | 0o755)
            (fresh / _BUILD_FILE).write_text(str(rel.get("tag_name") or ""))
            self._progress(flavor, {"stage": "installing", "error": None})
            with self._lock:
                if self._proc is not None and self.engine_flavor == flavor \
                        and self.healthy():
                    raise RuntimeError(
                        "A model was loaded while the new build downloaded; "
                        "unload it and update again.")
                shutil.rmtree(old, ignore_errors=True)
                if target.exists():
                    target.rename(old)
                try:
                    fresh.rename(target)
                except OSError:
                    if old.exists() and not target.exists():
                        old.rename(target)   # put the working engine back
                    raise
            shutil.rmtree(old, ignore_errors=True)
            self._progress(flavor, None)
            log.info("llama.cpp engine installed (%s, %s)", flavor,
                     rel.get("tag_name"))
        except Exception as exc:  # noqa: BLE001
            log.exception("engine install failed (%s)", flavor)
            shutil.rmtree(fresh, ignore_errors=True)
            self._progress(flavor, {"stage": "failed", "error": str(exc)[:200]})

    # -- state ------------------------------------------------------------

    def healthy(self, timeout: float = 4.0, max_age: float = 0.0) -> bool:
        now = time.time()
        if max_age and self._probe and now - self._probe[0] < max_age:
            return self._probe[1]
        ok = hostos.http_status(
            f"http://127.0.0.1:{PORT}/health", timeout).startswith("2")
        self._probe = (now, ok)
        return ok

    @property
    def running(self) -> bool:
        return self.healthy(3, max_age=5)

    def installed_models(self) -> list[dict]:
        if not GGUF_DIR.is_dir():
            return []
        # Projectors, draft heads and adapters are companions, not models:
        # they ride along with the weights they belong to instead of
        # appearing as something to load. A split GGUF is one row, under
        # its first shard's name, once every shard is here.
        out = []
        for p in sorted(GGUF_DIR.glob("*.gguf")):
            if is_companion(p.name) or not is_first_part(p.name):
                continue
            size = model_size(p.name)
            if size is None:
                continue   # shards still missing or mid-download
            entry = {"file": p.name,
                     "id": model_id(p.name),
                     "name": display_name(p.name),
                     "size_gb": round(size / 1e9, 1),
                     "engine": "prism" if needs_prism(p.name) else "stock",
                     "mmproj": mmproj_for(p.name) is not None,
                     "mtp": mtp_for(p.name) is not None,
                     "adapters": adapters_for(p.name)}
            parts = split_parts(p.name)
            if len(parts) > 1:
                entry["parts"] = len(parts)
            out.append(entry)
        return out

    def status(self) -> dict:
        alive = self.healthy(3, max_age=5)
        return {
            "engine_installed": self.engine_installed,
            "engine_build": self.engine_build(),
            "engine_install": self.engine_install,
            "prism_engine_installed": self.prism_engine_installed,
            "prism_engine_install": self.prism_engine_install,
            "engine_flavor": self.engine_flavor if alive else None,
            "running": alive,
            "model": self.model_file if alive else None,
            "model_id": model_id(self.model_file)
            if alive and self.model_file else None,
            "lora": self.lora_active if alive else None,
            "mtp": bool(getattr(self, "mtp_active", False)) and alive,
            "slots": getattr(self, "slots", None) if alive else None,
            "port": PORT,
            "models": self.installed_models(),
            "picks": GGUF_PICKS,
            "adapters": [a for a in ADAPTERS if (GGUF_DIR / a).exists()],
            "sharp_template": {
                "downloaded": SHARP_TEMPLATE.exists(),
                "active": bool(getattr(self, "sharp_active", False)
                               and alive),
            },
            "context_length": getattr(self, "context", None)
            if alive else None,
            "uptime_s": round(time.time() - self._started_at)
            if alive and self._started_at else None,
        }

    # -- control ----------------------------------------------------------

    @staticmethod
    def default_context(name: str) -> int:
        """Long context by default where it plainly fits: 128K of KV
        beside a small GGUF is cheap on a 24 GB card, while a big GGUF
        needs the VRAM for weights. Callers can always override."""
        if gguf_arch(GGUF_DIR / name) in QWEN4_ARCHS:
            return QWEN4_CONTEXT
        size = model_size(name)
        if size is None:
            return 32768
        if size < 6_000_000_000:
            return 131072
        if size < 12_000_000_000:
            return 65536
        return 32768

    def preflight(self, model_file: str) -> tuple[str, str]:
        """Everything a load needs, checked before the serving model is
        touched: the file is whole, its engine is here, and that engine is
        new enough to know the architecture. Returns (file name, engine
        flavor); raises RuntimeError with what to do otherwise."""
        name = Path(model_file).name
        flavor = "prism" if needs_prism(name) else "stock"
        if not self.engine_ready(flavor):
            self.install_engine_async(flavor)
            raise RuntimeError(
                "PrismML's llama.cpp fork is downloading — this ternary "
                "model needs it; watch the Models page and try again "
                "when it lands." if flavor == "prism" else
                "The llama.cpp engine is downloading — watch the "
                "Models page and try again when it lands.")
        if model_size(name) is None:
            raise RuntimeError(f"No {name} in the model library.")
        need = min_build_for(name) if flavor == "stock" else None
        have = _build_number(self.engine_build())
        if need and (have is None or have < need):
            # The engine fetched once, long ago, cannot read this file.
            # A stock model it is serving has to go first: its files are
            # the ones being replaced.
            if self.running and self.engine_flavor == "stock":
                self.stop()
            self.update_engine_async("stock")
            raise RuntimeError(
                f"{display_name(name)} needs llama.cpp build b{need} or "
                f"newer; this node has "
                f"{self.engine_build() or 'an older build'}. A newer build "
                "is downloading — watch the Models page and try again "
                "when it lands.")
        if self._installing(flavor):
            raise RuntimeError(
                "The llama.cpp engine is being updated — try again when it "
                "lands.")
        return name, flavor

    def start(self, model_file: str, context: int | None = None,
              wait_healthy_s: float = 240.0,
              lora: str | None = None) -> None:
        # Before the lock: preflight may have to stop() a serving model,
        # and stop() takes this same lock.
        name, flavor = self.preflight(model_file)
        with self._lock:
            engine_dir = self.engine_dir(flavor)
            if context is None:
                context = self.default_context(name)
            self.context = int(context)
            self._kill_instances()
            self._probe = None
            qwen4 = gguf_arch(GGUF_DIR / name) in QWEN4_ARCHS
            args = [str(engine_dir / _EXE),
                    "-m", _path_arg(GGUF_DIR / name),
                    "--host", "127.0.0.1", "--port", str(PORT),
                    "-c", str(context), "--no-webui",
                    # Mirror the Mac's LlamaArguments: --jinja is what
                    # makes tool calls work without per-model cases.
                    "--jinja",
                    # Serve under the advertised id, not the file path the
                    # engine would otherwise report (a shard name, for a
                    # split model).
                    "--alias", model_id(name)]
            self.mtp_active = False
            if qwen4:
                args += qwen4_args(name, int(context))
                self.mtp_active = "--spec-draft-model" in args
            else:
                args += ["-ngl", "999"]
            mmproj = mmproj_for(name)
            if mmproj is not None:
                # Image input; loaded lazily by llama-server, so text-only
                # chat pays nothing for it.
                args += ["--mmproj", _path_arg(mmproj)]
            self.lora_active = None
            if lora:
                lname = Path(lora).name
                if lname not in ADAPTERS:
                    raise RuntimeError(f"Unknown adapter {lname!r}.")
                if ADAPTERS[lname]["for"] != name:
                    raise RuntimeError(
                        f"{lname} was derived from "
                        f"{ADAPTERS[lname]['for']}, not {name}.")
                if not (GGUF_DIR / lname).exists():
                    raise RuntimeError(
                        f"{lname} is not downloaded yet — its pick on the "
                        "Models page fetches it.")
                # Rank-1 refusal-direction ablation built into the graph
                # at inference; the base pack itself stays untouched.
                args += ["--lora", _path_arg(GGUF_DIR / lname)]
                self.lora_active = lname
            self.sharp_active = False
            if (sharp_suits(name) and SHARP_TEMPLATE.exists()
                    and os.environ.get("SILICON_NODE_SHARP_TEMPLATE",
                                       "1") != "0"):
                # As the engine sees it: F:\... through interop on
                # WSL (the exe cannot open /mnt/<drive>), POSIX on Linux.
                args += ["--chat-template-file",
                         _path_arg(SHARP_TEMPLATE)]
                self.sharp_active = True
            env = dict(os.environ)
            if not hostos.IS_WSL:
                # The official Linux builds ship their .so files beside
                # the binary; make sure the loader finds them.
                env["LD_LIBRARY_PATH"] = (str(engine_dir) + ":"
                                          + env.get("LD_LIBRARY_PATH", ""))
            self._logfile = engine_dir / "llama-server.log"
            logfh = open(self._logfile, "ab")  # noqa: SIM115
            self._proc = subprocess.Popen(
                args, stdout=logfh, stderr=subprocess.STDOUT,
                cwd=str(engine_dir), env=env)
            logfh.close()
            self.model_file = name
            self.engine_flavor = flavor
            self._started_at = time.time()
        deadline = time.time() + wait_healthy_s
        while time.time() < deadline:
            if self.healthy():
                log.info("llama-server healthy with %s", name)
                self.slots = self._read_slots()
                return
            time.sleep(3)
        tail = ""
        try:
            tail = self._logfile.read_text(errors="replace")[-300:]
        except OSError:
            pass
        self.stop()
        raise RuntimeError(
            f"llama-server did not come up in {wait_healthy_s:.0f}s. "
            f"Log tail: {tail}")

    def _read_slots(self) -> int | None:
        """How many conversations the engine serves at once (they share
        one context pool), as it reports itself."""
        try:
            props = json.loads(hostos.http_get(
                f"http://127.0.0.1:{PORT}/props", 5))
            return int(props["total_slots"])
        except Exception:  # noqa: BLE001
            return None

    def stop(self) -> None:
        with self._lock:
            self.lora_active = None
            self.mtp_active = False
            if self._proc is not None:
                try:
                    self._proc.terminate()
                    self._proc.wait(timeout=10)
                except Exception:  # noqa: BLE001
                    pass
                self._proc = None
            self._kill_instances()
            self._probe = None
            self._started_at = None
        time.sleep(2)

    @staticmethod
    def _kill_instances() -> None:
        hostos.kill_by_name("llama-server")


class GGUFDownloads:
    """HF GGUF downloads into the shared model library (GGUF_DIR),
    resumable, progress by file size — same pattern as the ninfer manager."""

    def __init__(self) -> None:
        self.active: dict[str, dict] = {}

    def start(self, repo: str, filename: str) -> None:
        """One file, or every shard of a split GGUF when given any of
        them: a set is useless until it is complete."""
        folder = filename.rsplit("/", 1)[0] + "/" if "/" in filename else ""
        for part in split_parts(filename):
            url = f"https://huggingface.co/{repo}/resolve/main/{folder}{part}"
            self.start_url(url, part, label=repo)

    def arriving(self, name: str) -> bool:
        """True while a download of this file is in flight (or failed
        part-way and left a short file behind)."""
        st = self.active.get(name)
        if st is None:
            return False
        if st.get("error"):
            return True
        return not st.get("done")

    def start_url(self, url: str, filename: str,
                  label: str | None = None,
                  sha256: str | None = None) -> None:
        """Direct-URL fetch for artifacts that don't live on HF (the
        OrcaBonsai adapter is served from GitHub). With a digest, the
        file is verified once it lands and discarded on a mismatch; a
        file already present and matching is left alone."""
        GGUF_DIR.mkdir(parents=True, exist_ok=True)
        name = Path(filename).name
        dest = GGUF_DIR / name
        if sha256 and dest.exists() and sha256_of(dest) == sha256:
            return
        if name in self.active and not self.active[name].get("error"):
            return
        self.active[name] = {"got": 0, "total": 0, "error": None,
                             "repo": label or url.split("/")[2]}
        threading.Thread(target=self._worker, args=(url, name, sha256),
                         daemon=True).start()

    def _worker(self, url: str, name: str,
                sha256: str | None = None) -> None:
        dest = GGUF_DIR / name
        try:
            have = dest.stat().st_size if dest.exists() else 0
            req = urllib.request.Request(url, headers={
                "User-Agent": "silicon-node"})
            if have:
                req.add_header("Range", f"bytes={have}-")
            try:
                r = urllib.request.urlopen(req, timeout=60)
            except urllib.error.HTTPError as exc:
                if have and exc.code == 416:
                    # Nothing past what we hold: the file is already whole
                    # (a shard that landed before its siblings, say).
                    self.active[name].update(got=have, total=have, done=True)
                    return
                raise
            with r:
                total = have + int(r.headers.get("Content-Length", 0))
                self.active[name]["total"] = total
                with open(dest, "ab" if have else "wb") as f:
                    while True:
                        chunk = r.read(1 << 22)
                        if not chunk:
                            break
                        f.write(chunk)
                        self.active[name]["got"] = dest.stat().st_size
            self.active[name]["got"] = dest.stat().st_size
            if sha256 and sha256_of(dest) != sha256:
                dest.unlink(missing_ok=True)
                raise RuntimeError(
                    f"{name} did not match its published digest; "
                    "the file was discarded.")
            total = self.active[name]["total"]
            if total and self.active[name]["got"] < total:
                raise RuntimeError(
                    f"{name} stopped short of its full size; start the "
                    "download again to resume it.")
            self.active[name]["done"] = True
        except Exception as exc:  # noqa: BLE001
            log.exception("gguf download failed")
            self.active[name]["error"] = str(exc)[:200]

    def progress(self) -> dict:
        out = {}
        for name, st in self.active.items():
            p = GGUF_DIR / name
            out[name] = {"got": p.stat().st_size if p.exists() else 0,
                         "total": st["total"], "error": st["error"]}
        return out


LLAMACPP = LlamaCppManager()
GGUF_DL = GGUFDownloads()
