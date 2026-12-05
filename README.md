# Silicon Node

**Turn your gaming PC into an AI powerhouse for every computer you own.**

Got a Mac running [Silicon Optimizer](https://github.com/OGZamasu/silicon-optimizer)
and a Windows PC with a serious NVIDIA card? Connect them. Your Mac sends
the heavy AI work over, your PC renders it, the result comes right back.

Everything stays on your own network. No cloud. No subscription. No data
leaving your house.

## What your PC can do

- **Make images from text.** Qwen-Image, Sana, SDXL and FLUX.2 [dev] —
  the big ones NF4-quantized at load so they fit a 24 GB card.
- **Make videos from text.** Two engines — one fast for trying ideas, one
  slower for the good version — plus an optional adult-content LTX-2.3
  merge from the Store, with sound.
- **Turn a picture into a 3D model.** Clean, game-ready geometry, not a
  blobby scan.
- **Make a photo talk.** Portrait in, audio in, lip-synced clip out.
- **Animate a portrait.** Act out a performance on camera and a photo
  copies it.
- **Run chat AI.** A 27B model with a huge memory, or any GGUF model you
  download — with a one-click model library. Bonsai 2 27B, PrismML's
  1.76-bit ternary 27B, is a one-click pick; the llama.cpp fork it needs
  fetches itself. So is Qwen4 35B-A3B, stock or abliterated: on a 24 GB
  card it answers at 70–85 tokens a second with a 64K context, sees
  images and calls tools. The engine places as many of its experts on the GPU as fit and reads
  its 11.5 GB n-gram table from disk; an llama.cpp too old to know the
  model is updated on first load. Every GGUF model is switched to and
  chatted with through the same `/v1/llm` routes as the built-in one, so
  a paired Mac lists them without knowing which engine serves which.

Your Mac sees all of it automatically: live progress bars, a queue you
can reorder or cancel, and a card showing exactly what your GPU is doing
and who asked for it.

## What you need

- **An NVIDIA GPU.** 24 GB of VRAM (3090 / 4090 class) runs everything.
  Smaller card? Just install fewer abilities — each one is optional.
- **RAM:** 64 GB is ideal. 32 GB works if you skip the biggest video model.
- **Windows 10 or 11** with WSL2 — or any **Linux** with the NVIDIA
  driver (the same service runs natively; see "On Linux" below).
- **Disk:** about 250 GB if you want every model.

## Get it

```powershell
scoop bucket add silicon https://github.com/OGZamasu/silicon-node
scoop install silicon-node
```

No scoop? Grab the [latest release](https://github.com/OGZamasu/silicon-node/releases),
unzip it, run `install.ps1`.

That's the app. The AI models are a separate, bigger download — the
[setup guide](docs/PROVISIONING.md) walks you through them **one ability
at a time**. You can stop after any section and have a working node.

## On Linux

The node is the same codebase on Linux — no WSL layer, engines talk over
plain sockets. On a CUDA box:

```bash
git clone https://github.com/OGZamasu/silicon-node
cd silicon-node
sudo bash scripts/setup-linux.sh --media --ninfer --ninfer-model
```

Flags are opt-in so you download only what you want: `--media` adds the
image/video pipelines, `--ninfer` the chat engine, `--ninfer-model` its
Qwen3.8-27B weights (~17 GB). The service lands under `/opt/silicon`,
runs via systemd, and serves the same dashboard at
`http://<host>:8790/ui`. Image, video, and 3D model weights install
afterwards from the dashboard's **Store** page — same store, same
recommended set as the Windows node. The GGUF lane (llama.cpp) works
too: the engine fetches itself on first use.

## Join your swarm

1. On the Mac: **Silicon Optimizer → Swarm tab**, pair with the six-digit
   code.
2. On this PC: run `save-swarm-token.ps1 -PeerUrl <your Mac's swarm
   address>` and paste the token it gives you.
3. Restart the service. Your PC now has its own card in the Mac app —
   GPU meter, job queue, and controls.

## The one rule

**Never open the server to your network without the swarm token set.**
Your GPU should not take orders from strangers. That's the whole rule —
the details live in [SECURITY.md](SECURITY.md).

## For tinkerers

Everything the Mac does goes through a plain HTTP API you can use too:
submit jobs, watch progress, manage models, control the queue. There's
also an MCP server (`mcp_server.py`) so Claude or ChatGPT can drive your
node directly, and a dashboard in any browser at
`http://127.0.0.1:8790/ui`. The tray opens it with the swarm token
attached; opened by hand (on the WSL node that address goes through the
Windows port proxy, so it counts as remote) the page asks for the token
once and remembers it — or paste it as `/ui#token=…`.
The Chat page can install the optional DeepSeek Harness on demand; it
downloads a checksum-verified portable Node.js 22 runtime and the pinned
`dsh` package into the node's runtime folder. Built-in plain chat is also
available without that harness. Harness agent chat is wired to the active
local model only; its bundled hosted DeepSeek model adapter is disabled by
Silicon Node.
If the Windows app cannot reach the node, its window offers to start the
`silicon-node.service` in the `SiliconNode` WSL distro. If that distro is
not present and only one WSL distro is installed, the app uses that distro.
With multiple distros, set `SILICON_NODE_WSL_DISTRO` to the one that runs
the service.

On Windows, `register-path-watchdog.ps1` (run once, from an elevated
PowerShell) installs a check that runs every five minutes: it asks the
service, the Windows port proxy and the tailnet each for `/health`, and
repairs only the one that doesn't answer. It runs as your account from a
copy in `%ProgramData%\SiliconNode` that only administrators can change,
so run the script again after editing `watch-node-path.ps1`.
[SECURITY.md](SECURITY.md) explains why it works that way.

Changing something? `./scripts/check.sh` runs ruff and the whole test
suite, and needs neither the GPU nor any weights — the tests repoint every
data path at a scratch directory. Run it before you push; this project has
no hosted CI on purpose.

MIT licensed. Built to pair with Silicon Optimizer — same versions, same
release rhythm.
