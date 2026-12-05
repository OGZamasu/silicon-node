"""The GGUF lane's model handling: split files, companions, engine builds,
and Qwen4 behind the same /v1/llm routes as ninfer.

No engine is launched and nothing is downloaded. What is exercised is the
bookkeeping around both: a split GGUF is one model, its projector and
draft head ride along, an engine too old for an architecture is replaced
before the load is tried, and the Mac's chat routes (/v1/llm,
/v1/llm/models, /v1/llm/start) reach a GGUF model by its id.
"""

from __future__ import annotations

import io
import struct
import urllib.error

import pytest
from fastapi.testclient import TestClient

from server import llamacpp
from server.llamacpp import LLAMACPP
from server.llm import LLM
from server.main import app

LOCAL = ("127.0.0.1", 51234)   # the owner's console: an operator

Q4 = "Qwen4-35B-A3B-Q4_K_M-00001-of-00003.gguf"
Q4_PARTS = [f"Qwen4-35B-A3B-Q4_K_M-0000{i}-of-00003.gguf" for i in (1, 2, 3)]
MMPROJ = "mmproj-Qwen4-35B-A3B-Q8_0.gguf"
MTP = "mtp-Qwen4-35B-A3B-Q4_0.gguf"
SMALL = "Qwen3.5-4B-Q4_K_M.gguf"


def gguf_header(arch: str) -> bytes:
    """The start of a GGUF file as llama.cpp's converter writes it."""
    key = b"general.architecture"
    val = arch.encode()
    return (b"GGUF" + struct.pack("<IQQ", 3, 0, 1)
            + struct.pack("<Q", len(key)) + key
            + struct.pack("<IQ", 8, len(val)) + val)


@pytest.fixture
def library(tmp_path, monkeypatch):
    """A model library holding Qwen4 (three shards, projector, draft
    head) and one small single-file model."""
    monkeypatch.setattr(llamacpp, "GGUF_DIR", tmp_path)
    monkeypatch.setattr(llamacpp.GGUF_DL, "active", {})
    for part in Q4_PARTS:
        (tmp_path / part).write_bytes(gguf_header("qwen4exp") + b"\0" * 100)
    (tmp_path / MMPROJ).write_bytes(gguf_header("clip"))
    (tmp_path / MTP).write_bytes(gguf_header("qwen4exp"))
    (tmp_path / SMALL).write_bytes(gguf_header("qwen35"))
    return tmp_path


# -- names ----------------------------------------------------------------

def test_a_split_gguf_names_all_of_its_shards():
    assert llamacpp.split_parts(Q4) == Q4_PARTS
    assert llamacpp.split_parts(Q4_PARTS[1]) == Q4_PARTS
    assert llamacpp.split_parts(SMALL) == [SMALL]


def test_names_and_ids_drop_the_shard_counter():
    assert llamacpp.display_name(Q4) == "Qwen4-35B-A3B-Q4_K_M"
    assert llamacpp.model_id(Q4) == "qwen4-35b-a3b-q4_k_m"
    assert llamacpp.model_id(SMALL) == "qwen3.5-4b-q4_k_m"


def test_the_sharp_template_is_not_for_qwen4():
    # "Qwen4-35B" must not read as Qwen 3.5.
    assert not llamacpp.sharp_suits(Q4)
    assert llamacpp.sharp_suits("Qwen3.8-27B-UD-Q6_K.gguf")


# -- the library ----------------------------------------------------------

def test_a_split_model_is_one_row_with_its_companions(library):
    rows = {m["file"]: m for m in LLAMACPP.installed_models()}
    assert set(rows) == {Q4, SMALL}
    q4 = rows[Q4]
    assert q4["id"] == "qwen4-35b-a3b-q4_k_m"
    assert q4["parts"] == 3 and q4["mmproj"] and q4["mtp"]
    assert "parts" not in rows[SMALL]
    assert not rows[SMALL]["mmproj"] and not rows[SMALL]["mtp"]


def test_a_set_with_a_shard_missing_is_not_offered(library):
    (library / Q4_PARTS[2]).unlink()
    assert [m["file"] for m in LLAMACPP.installed_models()] == [SMALL]
    assert llamacpp.resolve_model("qwen4-35b-a3b-q4_k_m") is None


def test_a_set_still_downloading_is_not_offered(library, monkeypatch):
    monkeypatch.setattr(llamacpp.GGUF_DL, "active", {
        Q4_PARTS[1]: {"got": 10, "total": 100, "error": None}})
    assert [m["file"] for m in LLAMACPP.installed_models()] == [SMALL]


def test_every_spelling_of_a_model_resolves(library):
    for spelling in ("qwen4-35b-a3b-q4_k_m", "Qwen4-35B-A3B-Q4_K_M", Q4,
                     Q4_PARTS[2], "qwen4-35b-a3b", "QWEN4_35B_A3B_Q4_K_M"):
        assert llamacpp.resolve_model(spelling) == Q4, spelling
    assert llamacpp.resolve_model("qwen4-70b") is None
    assert llamacpp.resolve_model("") is None


def test_the_bare_name_is_ambiguous_with_two_quantizations(library):
    (library / "Qwen4-35B-A3B-Q8_0.gguf").write_bytes(gguf_header("qwen4exp"))
    assert llamacpp.resolve_model("qwen4-35b-a3b") is None
    assert llamacpp.resolve_model("qwen4-35b-a3b-q8_0") == \
        "Qwen4-35B-A3B-Q8_0.gguf"


def test_uninstalling_takes_every_shard_and_orphaned_companions(library):
    files = {p.name for p in llamacpp.removable_files(Q4)}
    assert files == {*Q4_PARTS, MMPROJ, MTP}
    # A second quantization still needs the projector and draft head.
    (library / "Qwen4-35B-A3B-Q8_0.gguf").write_bytes(gguf_header("qwen4exp"))
    assert {p.name for p in llamacpp.removable_files(Q4)} == set(Q4_PARTS)


def test_delete_route_removes_the_whole_set(library, monkeypatch):
    monkeypatch.setattr(LLAMACPP, "healthy", lambda *a, **k: False)
    client = TestClient(app, client=LOCAL)
    r = client.delete(f"/v1/models/{Q4}")
    assert r.status_code == 200, r.text
    assert sorted(p.name for p in library.iterdir()) == [SMALL]


# -- architecture and engine builds ---------------------------------------

def test_architecture_is_read_from_the_header(library, tmp_path):
    assert llamacpp.gguf_arch(library / Q4) == "qwen4exp"
    assert llamacpp.gguf_arch(library / SMALL) == "qwen35"
    junk = tmp_path / "junk.gguf"
    junk.write_bytes(b"not a gguf at all")
    assert llamacpp.gguf_arch(junk) is None
    assert llamacpp.gguf_arch(tmp_path / "missing.gguf") is None


def test_qwen4_needs_a_build_that_knows_it(library):
    assert llamacpp.min_build_for(Q4) == 12969
    assert llamacpp.min_build_for(SMALL) is None


@pytest.fixture
def engine(library, monkeypatch):
    """An installed stock engine that records launches instead of making
    them."""
    calls = {"popen": [], "update": 0, "stop": 0}

    class FakeProc:
        def terminate(self):
            pass

        def wait(self, timeout=None):
            return 0

    def popen(args, **kw):
        calls["popen"].append(list(args))
        return FakeProc()

    state = {"build": "b13002", "up": False}

    def healthy(*a, **k):
        return state["up"] or bool(calls["popen"])

    monkeypatch.setattr(LLAMACPP, "engine_ready", lambda flavor="stock": True)
    monkeypatch.setattr(LLAMACPP, "engine_build",
                        lambda flavor="stock": state["build"])
    monkeypatch.setattr(LLAMACPP, "_kill_instances", staticmethod(lambda: None))
    monkeypatch.setattr(LLAMACPP, "healthy", healthy)
    monkeypatch.setattr(LLAMACPP, "_read_slots", lambda: 4)
    monkeypatch.setattr(LLAMACPP, "engine_install", None)
    monkeypatch.setattr(LLAMACPP, "_proc", None)
    monkeypatch.setattr(
        LLAMACPP, "update_engine_async",
        lambda flavor="stock": calls.__setitem__("update",
                                                 calls["update"] + 1))
    monkeypatch.setattr(llamacpp.subprocess, "Popen", popen)
    monkeypatch.setattr(llamacpp, "ENGINE_DIR", library / "engine")
    # The engine would be handed Windows paths on a WSL host; scratch
    # directories have none.
    monkeypatch.setattr(llamacpp, "_path_arg", str)
    (library / "engine").mkdir()
    calls["state"] = state
    return calls


def test_an_old_engine_is_updated_instead_of_failing_to_load(engine):
    engine["state"]["build"] = "b10516"
    with pytest.raises(RuntimeError, match="b12969"):
        LLAMACPP.start(Q4)
    assert engine["update"] == 1 and not engine["popen"]


def test_an_engine_of_unknown_age_counts_as_old(engine):
    engine["state"]["build"] = None
    with pytest.raises(RuntimeError, match="newer build is downloading"):
        LLAMACPP.start(Q4)
    assert engine["update"] == 1
    # A model with no minimum still loads on it.
    LLAMACPP.start(SMALL)
    assert len(engine["popen"]) == 1


def test_qwen4_launch_arguments(engine):
    LLAMACPP.start(Q4)
    args = engine["popen"][0]
    assert args[args.index("--alias") + 1] == "qwen4-35b-a3b-q4_k_m"
    assert args[args.index("-m") + 1].endswith(Q4)
    assert args[args.index("-c") + 1] == str(llamacpp.QWEN4_CONTEXT)
    # The engine fits the experts to the card itself: no forced offload,
    # and a margin wide enough to stay out of shared memory.
    assert "-ngl" not in args
    assert args[args.index("--fit-target") + 1] == "2048"
    assert args[args.index("--mmproj") + 1].endswith(MMPROJ)
    assert "--chat-template-file" not in args
    # The draft head is opt-in: measured slower and unstable on this card.
    assert "--spec-type" not in args


def test_the_draft_head_is_opt_in(engine, monkeypatch):
    monkeypatch.setenv("SILICON_NODE_QWEN4_MTP", "1")
    LLAMACPP.start(Q4)
    args = engine["popen"][0]
    assert args[args.index("--spec-type") + 1] == "draft-mtp"
    assert args[args.index("--spec-draft-model") + 1].endswith(MTP)


def test_other_models_keep_full_offload(engine):
    LLAMACPP.start(SMALL)
    args = engine["popen"][0]
    assert args[args.index("-ngl") + 1] == "999"
    assert args[args.index("--alias") + 1] == "qwen3.5-4b-q4_k_m"
    assert "--spec-type" not in args and "--fit-target" not in args


# -- releases -------------------------------------------------------------

B13002 = [
    "cudart-llama-b13002-bin-ubuntu-cuda-12.8-x64.tar.gz",
    "cudart-llama-b13002-bin-ubuntu-cuda-13.5-arm64.tar.gz",
    "cudart-llama-b13002-bin-ubuntu-cuda-13.5-x64.tar.gz",
    "cudart-llama-bin-win-cuda-12.4-x64.zip",
    "cudart-llama-bin-win-cuda-13.5-arm64.zip",
    "cudart-llama-bin-win-cuda-13.5-x64.zip",
    "llama-b13002-bin-macos-arm64.tar.gz",
    "llama-b13002-bin-ubuntu-arm64.tar.gz",
    "llama-b13002-bin-ubuntu-cuda-12.8-x64.tar.gz",
    "llama-b13002-bin-ubuntu-cuda-13.5-arm64.tar.gz",
    "llama-b13002-bin-ubuntu-cuda-13.5-x64.tar.gz",
    "llama-b13002-bin-ubuntu-vulkan-x64.tar.gz",
    "llama-b13002-bin-ubuntu-x64.tar.gz",
    "llama-b13002-bin-win-cpu-x64.zip",
    "llama-b13002-bin-win-cuda-12.4-x64.zip",
    "llama-b13002-bin-win-cuda-13.5-arm64.zip",
    "llama-b13002-bin-win-cuda-13.5-x64.zip",
    "llama-b13002-bin-win-vulkan-x64.zip",
    "llama-b13002-ui.tar.gz",
]


def _assets(names):
    return [{"name": n, "browser_download_url": f"https://example/{n}"}
            for n in names]


def test_windows_host_takes_the_cuda_124_build_and_its_runtime(monkeypatch):
    monkeypatch.setattr(llamacpp.hostos, "IS_WSL", True)
    asset, cudart = LLAMACPP._matching_assets(_assets(B13002))
    assert asset["name"] == "llama-b13002-bin-win-cuda-12.4-x64.zip"
    assert cudart["name"] == "cudart-llama-bin-win-cuda-12.4-x64.zip"


def test_linux_host_never_mistakes_the_runtime_bundle_for_the_engine(
        monkeypatch):
    monkeypatch.setattr(llamacpp.hostos, "IS_WSL", False)
    asset, cudart = LLAMACPP._matching_assets(_assets(B13002))
    assert asset["name"] == "llama-b13002-bin-ubuntu-cuda-12.8-x64.tar.gz"
    assert cudart["name"] == \
        "cudart-llama-b13002-bin-ubuntu-cuda-12.8-x64.tar.gz"
    # No CUDA build in the release: the plain one, not Vulkan.
    plain = [n for n in B13002 if "cuda" not in n]
    asset, cudart = LLAMACPP._matching_assets(_assets(plain))
    assert asset["name"] == "llama-b13002-bin-ubuntu-x64.tar.gz"
    assert cudart is None


def test_the_release_without_binaries_is_skipped(monkeypatch):
    """Upstream's `latest` is a version tag carrying no builds; the
    numbered pre-releases are where the binaries are."""
    monkeypatch.setattr(llamacpp.hostos, "IS_WSL", True)
    releases = [
        {"tag_name": "v1.1.1", "prerelease": False,
         "assets": _assets(["nightly-tag.txt"])},
        {"tag_name": "b13003", "prerelease": True,
         "assets": _assets(["llama-b13003-bin-macos-arm64.tar.gz"])},
        {"tag_name": "b13002", "prerelease": True,
         "assets": _assets(B13002)},
    ]
    monkeypatch.setattr(llamacpp, "_fetch_json", lambda url, **k: releases)
    assert LLAMACPP._release_for("stock")["tag_name"] == "b13002"


# -- downloads ------------------------------------------------------------

def test_downloading_one_shard_fetches_the_set(monkeypatch, tmp_path):
    monkeypatch.setattr(llamacpp, "GGUF_DIR", tmp_path)
    dl = llamacpp.GGUFDownloads()
    urls = []
    monkeypatch.setattr(dl, "start_url",
                        lambda url, name, **k: urls.append((url, name)))
    dl.start("ggml-org/Qwen4-35B-A3B-GGUF", Q4)
    assert [n for _, n in urls] == Q4_PARTS
    assert urls[1][0] == ("https://huggingface.co/ggml-org/"
                          "Qwen4-35B-A3B-GGUF/resolve/main/" + Q4_PARTS[1])


def test_a_shard_already_whole_is_not_an_error(monkeypatch, tmp_path):
    """Resuming a set where one shard had finished: the server answers
    416 to "bytes from the end", and that is success."""
    monkeypatch.setattr(llamacpp, "GGUF_DIR", tmp_path)
    (tmp_path / Q4).write_bytes(b"x" * 64)
    dl = llamacpp.GGUFDownloads()
    dl.active[Q4] = {"got": 0, "total": 0, "error": None, "repo": "r"}

    def refuse(req, timeout=None):
        raise urllib.error.HTTPError(req.full_url, 416, "Range Not "
                                     "Satisfiable", {}, io.BytesIO())
    monkeypatch.setattr(llamacpp.urllib.request, "urlopen", refuse)
    dl._worker("https://example/" + Q4, Q4)
    assert dl.active[Q4]["error"] is None
    assert not dl.arriving(Q4)


def test_the_qwen4_pick_names_real_companions():
    pick = next(p for p in llamacpp.GGUF_PICKS if p["id"] == "qwen4-35b-a3b")
    assert llamacpp.split_parts(pick["file"])[0] == pick["file"]
    assert llamacpp.is_companion(pick["mmproj"])
    assert llamacpp._family(pick["file"]) in pick["mmproj"]
    assert "mtp" not in pick   # opt-in, so not fetched by default


# -- the chat routes the Mac uses -----------------------------------------

@pytest.fixture
def chat(engine, monkeypatch):
    """ninfer installed and serving, Qwen4 in the GGUF library."""
    import server.main as main
    from server import llm

    state = {"ninfer": True}

    class NinferProc:
        def poll(self):
            return None

    def stop():
        state["ninfer"] = False
        LLM._proc = None

    monkeypatch.setattr(llm, "installed_model_files",
                        lambda: ["qwen3_8_27b.ninfer"])
    monkeypatch.setattr(main, "_stop_hyperqwen_if_running", lambda: None)
    monkeypatch.setattr(main.pipeline.ENGINE, "unload", lambda: None)
    monkeypatch.setattr(LLM, "_proc", NinferProc())
    monkeypatch.setattr(LLM, "healthy", lambda *a, **k: state["ninfer"])
    monkeypatch.setattr(LLM, "stop", stop)
    monkeypatch.setattr(LLM, "fall_back", lambda: "the old model is back")
    monkeypatch.setattr(LLM, "last_error", None)
    engine["ninfer"] = state
    return engine


def test_models_route_lists_both_lanes(chat):
    client = TestClient(app, client=LOCAL)
    body = client.get("/v1/llm/models").json()
    assert body["models"] == ["qwen3_8_27b.ninfer", "qwen3.5-4b-q4_k_m",
                              "qwen4-35b-a3b-q4_k_m"]
    q4 = next(d for d in body["details"]
              if d["id"] == "qwen4-35b-a3b-q4_k_m")
    assert q4["engine"] == "llama.cpp" and q4["vision"]
    assert q4["default_context"] == llamacpp.QWEN4_CONTEXT


def test_llm_start_switches_to_a_gguf_model_by_id(chat):
    client = TestClient(app, client=LOCAL)
    r = client.post("/v1/llm/start", json={
        "model": "qwen4-35b-a3b-q4_k_m",
        "model_file": "qwen4-35b-a3b-q4_k_m"})
    assert r.status_code == 200, r.text
    assert chat["ninfer"]["ninfer"] is False       # ninfer yielded the card
    args = chat["popen"][0]
    assert args[args.index("--alias") + 1] == "qwen4-35b-a3b-q4_k_m"
    st = r.json()
    assert st["running"] and st["healthy"]
    assert st["engine"] == "llama.cpp"
    assert st["model"] == "qwen4-35b-a3b-q4_k_m"
    assert st["context_length"] == llamacpp.QWEN4_CONTEXT
    assert st["api"]["openai"].endswith(f":{llamacpp.PORT}/v1")
    assert st["vision"] is True


def test_llm_start_honours_a_context_for_a_gguf_model(chat):
    client = TestClient(app, client=LOCAL)
    r = client.post("/v1/llm/start", json={
        "model": "qwen4-35b-a3b-q4_k_m", "context_length": 16384})
    assert r.status_code == 200, r.text
    args = chat["popen"][0]
    assert args[args.index("-c") + 1] == "16384"
    # A context change alone keeps the GGUF model that is serving.
    r = client.post("/v1/llm/start", json={"context_length": 8192})
    assert r.status_code == 200, r.text
    args = chat["popen"][1]
    assert args[args.index("-c") + 1] == "8192"
    assert args[args.index("-m") + 1].endswith(Q4)


def test_an_outdated_engine_leaves_the_serving_model_alone(chat):
    chat["state"]["build"] = "b10516"
    client = TestClient(app, client=LOCAL)
    r = client.post("/v1/llm/start", json={"model": "qwen4-35b-a3b-q4_k_m"})
    assert r.status_code == 500
    assert "b12969" in r.text
    assert chat["ninfer"]["ninfer"] is True        # still serving
    assert chat["update"] == 1


def test_an_unknown_model_lists_both_lanes(chat):
    client = TestClient(app, client=LOCAL)
    r = client.post("/v1/llm/start", json={"model": "qwen9-1t"})
    assert r.status_code == 404
    assert "qwen4-35b-a3b-q4_k_m" in r.json()["models"]
    assert chat["ninfer"]["ninfer"] is True


def test_thinking_switch_is_translated_for_llama_cpp():
    from server.main import _llamacpp_dialect

    assert _llamacpp_dialect({"messages": []}) is None
    out = _llamacpp_dialect({"messages": [], "enable_thinking": False})
    assert out == {"messages": [],
                   "chat_template_kwargs": {"enable_thinking": False}}
    # What the caller put in chat_template_kwargs itself wins.
    out = _llamacpp_dialect({"enable_thinking": False,
                             "chat_template_kwargs": {
                                 "enable_thinking": True, "x": 1}})
    assert out == {"chat_template_kwargs": {"enable_thinking": True,
                                            "x": 1}}


# -- a fine-tune that shares its base model's projector -------------------

ABL = "Qwen4-35B-A3B-Abliterated-Q4_K_M.gguf"


def test_the_abliterated_pick_uses_the_official_projector(library):
    (library / ABL).write_bytes(gguf_header("qwen4exp"))
    assert llamacpp.mmproj_for(ABL).name == MMPROJ
    rows = {m["file"]: m for m in LLAMACPP.installed_models()}
    assert rows[ABL]["id"] == "qwen4-35b-a3b-abliterated-q4_k_m"
    assert rows[ABL]["mmproj"] is True
    # The two models stay distinct names: the bare one is the stock model.
    assert llamacpp.resolve_model("qwen4-35b-a3b") == Q4
    assert llamacpp.resolve_model("qwen4-35b-a3b-abliterated") == ABL
    assert llamacpp.min_build_for(ABL) == 12969


def test_its_projector_comes_from_the_official_repository():
    repo = llamacpp.companion_repo(
        ABL, MMPROJ, "satellitedown/Qwen4-35B-A3B-Abliterated-GGUF")
    assert repo == "ggml-org/Qwen4-35B-A3B-GGUF"
    # Anything a pick does not vouch for stays in the caller's repo.
    assert llamacpp.companion_repo(ABL, "other.gguf", "a/b") == "a/b"
    assert llamacpp.companion_repo(SMALL, MMPROJ, "a/b") == "a/b"


def test_uninstalling_one_leaves_the_projector_the_other_uses(library):
    (library / ABL).write_bytes(gguf_header("qwen4exp"))
    assert [p.name for p in llamacpp.removable_files(ABL)] == [ABL]
    assert MMPROJ not in {p.name for p in llamacpp.removable_files(Q4)}
    for part in Q4_PARTS:
        (library / part).unlink()
    assert {p.name for p in llamacpp.removable_files(ABL)} == {ABL, MMPROJ}
