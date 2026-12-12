# vidi-mine — GPU miner for VIDI

Mine VIDI on consumer GPUs: the mining work is a real int8 Transformer
forward pass on the GPU, and every block is verified by peers recomputing it
bit-exactly. This is the miner application of the VIDI fair-launch project;
the judge-loop kernel base lives in [`vidi-kernels/`](../vidi-kernels/) and
the chain rules in [`vidi-node/`](../vidi-node/).

Testnet tokens have no value.

## What mining actually is

One mining **unit** is one honest inference:

```
prev hash + miner id + nonce + height
        → PCG64 prompt (deterministic, no ML framework, no floats)
        → int8 forward pass (5 steps, 4 committed tokens)
        → token draws + digests
        → difficulty check (leading zero bits ≥ target)
```

Most units miss. On a hit, the miner assembles the block from the node's
template, signs it (ML-DSA-87), and submits it (submit-confirm: the node
recomputes the forward — asking this GPU, when it is free, to help verify
its own block). Verification is the same computation, not a spot check:
a verifier that cannot redo the math bit-for-bit cannot accept the block.

The same binary also serves a **verify RPC**: while waiting between units,
this machine re-verifies remote blocks for the network. One GPU context,
serial jobs — mining first, verification in the idle windows.

## The program of programs (never hand-edit the miner)

`crates/vidi-mine/src/bin/mine_8b_net.rs` is a **generated artifact** —
never touch it by hand. It is assembled mechanically by
[`tools/gen_mine_8b_net.py`](tools/gen_mine_8b_net.py) from two inputs:

| input | what it is |
|---|---|
| `vidi-kernels/.../mine_8b.rs` | the frozen judge-loop base (WGSL kernels, sampler family, pow_seed, chacha20) — copied verbatim, unmodified |
| [`tools/mine_8b_net_tail.rs`](tools/mine_8b_net_tail.rs) | the network-loop fragment that completes `main()`: node RPC, pool client, hit submit, verify server, seal memory, forwarding |

The generator locates every segment by **content anchors**, asserts each
anchor occurs exactly once inside its search window, runs clone-integrity
probes and hygiene scans, and only then writes the product (verify-then-
write: a tripped assert never leaves a broken miner source in the tree).
Judge-loop drift breaks the generator loudly instead of silently changing
what the miner computes.

A regression test pins this mechanically:
[`tests/gen_freshness.rs`](crates/vidi-mine/tests/gen_freshness.rs) runs the
generator into a scratch directory and byte-compares the output against the
committed artifact — a stale artifact turns the test suite red instead of
riding in git unnoticed.

Regenerate and build:

```sh
python tools/gen_mine_8b_net.py && cargo build --release
# CUDA performance backend (optional; needs nvcc + a matching host toolchain):
cargo build --release --features cuda
```

## Layout

| path | contents |
|---|---|
| `crates/vidi-mine/src/bin/mine_8b_net.rs` | the miner binary source (generated artifact) |
| `tools/gen_mine_8b_net.py` | the generator — the single source of the miner |
| `tools/mine_8b_net_tail.rs` | the network-loop segment the generator consumes |
| `crates/vidi-mine/tests/p148_spawn_pins.rs` | pins: argument faces are judged before pack/GPU init |
| `crates/vidi-mine/tests/gen_freshness.rs` | pins: the artifact is byte-fresh vs the generator |
| `tools/miner-ctl` | fleet ops: start / stop / status (graceful-exit only, no kill path) |
| `tools/gate_harness.py` | graceful-stop gate: stop detect <5s, clean exit, no panics |
| `tools/summarize_r3.py` | streaming-state A/B summarizer (bit-exactness gate + verdict) |
| `tools/drive_r3.sh` | drives the A/B states and feeds the summarizer |

Cross-workspace path dependencies (valid inside this monorepo): `tnet-core`
(`vidi-node`), `pow2-pcg64` + `vidi-kernels-ref` + `kernels-cuda` optional
(`vidi-kernels`), `vidi-sdk` (the ONE payment builder face — fee pricing).
The frozen base is read from `vidi-kernels` at generation time.

## Backends

| backend | what |
|---|---|
| `wgsl` | the reference core, any vendor, no toolkit needed — **this is the default when nothing is set** |
| `cuda` | the NVIDIA performance core; explicit requirement (a startup KAT gate fails closed — no silent fallback to wgsl) |
| `auto` | try cuda, fall back to wgsl with a loud WARN (the only spelling allowed to fall back) |

Set with `--backend wgsl|cuda|auto` or `TN_BACKEND` (same face). An explicit
`cuda` destroys the whole WGSL buffer stack at startup (~9 GB of buffers the
CUDA path never touches) so the two never share the card; `auto` keeps the
WGSL stack alive as its fallback, so on a tight card it runs both and the
probe surfaces an OOM as the typed wgsl fallback.

VRAM runtime knobs (read by the linked `kernels-cuda`, all off by default,
`=0`/`=false` disables): `VRAM_LAYER_STREAM=1` streams weights layer-by-layer
through pinned host staging — the 8 GB-card recipe (measured working set
≈2.9 GiB; with `VRAM_LAYER_HOST=pread` a 4 GB card mines at ≈2.5 GiB per
miner). `VRAM_LOGITS_I32=1` halves the logits workspace. CUDA needs an
NVIDIA Turing-class GPU or newer. The WGSL face has no streaming — it is the
12 GB+ reference path.

## Quick start

1. Fetch and verify the weight pack and fixtures with
   [`vidi-models`](../vidi-models/) (`fetch`, then `verify`; both check
   SHA256SUMS). The pack ships as a release artifact — never in git.
2. Generate, then build (see above).
3. Start a node and note its `--rpc` address. The node's default is
   `127.0.0.1:9211` while this miner defaults to `127.0.0.1:9111` — set
   `TN_NODE_RPC` explicitly unless you enjoy talking to nobody.
4. Export `TN_PACK_DIR` and `TN_U4DIR`, then run
   `./target/release/mine_8b_net`.
5. The first run reads the whole pack and is I/O-bound before it is
   GPU-bound — keep the pack on an SSD, or prewarm the page cache.

Stop gracefully by touching the `TN_STOP_FILE` sentinel — the miner checks
it at the loop top and at every queued-job boundary (verify and spotcheck
drains re-probe, so a busy queue cannot hide a stop request) — and let the
current unit finish. Never hard-kill a GPU process.

## Mining into a pool

Set `TN_POOL_ADDR` (a `host:port`) and the miner handles shares, hit relay,
spot-check answers and settlement forwarding; unset = solo (the loop is
byte-identical with the pre-pool behavior). With `TN_POOL_WALLET` the hello
carries a signed forwarding commitment; if the pool refuses it, the miner
retries without it and stays on solo accounting, loudly.

In plain words: each unit that clears the pool's share target is reported as
a share (pro-rata credit for the round's 70% miner coinbase). A block hit is
relayed through the pool, which opens a settlement **obligation** — the
miner then forwards that round's coinbase to the pool wallet with one
funding payment at a time, and reports it. The obligation survives a
connection blip: on reconnect the miner re-reports in-flight payments with
their original tx ids, and the pool's answers are idempotent (already
funded / already paid / unknown round are all benign). Five consecutive real
forwarding failures flip the forwarder into a manual-intervention state —
it stops rather than strikes its way into a ban.

## Verifying others (the verify RPC)

The miner listens on `TN_MINER_RPC` (default `127.0.0.1:9121`) and answers
`{"verify":{seed,nonce,height,miner}}` requests with a **signed** recompute
verdict (the ML-DSA-87 key signs the answer across three independent
domains: the verdict itself, a running-pack claim, and a re-execution
receipt that carries the whole input so a third party can re-run and
compare). Malformed requests get a typed refusal — they never kill the
miner. The job queue is bounded (16; beyond it: a busy reply), connections
are capped, and lines are capped at 1 MiB.

## Running

| env | meaning |
|---|---|
| `TN_PACK_DIR` | int8 weight pack directory (release artifact, not in git) |
| `TN_U4DIR` | mining fixtures directory (release artifact, not in git) |
| `TN_NODE_RPC` | node RPC endpoint (default `127.0.0.1:9111`; the node's own default `--rpc` is `9211`, so set this explicitly) |
| `TN_MINER_RPC` | local verify-RPC listen address (default `127.0.0.1:9121`) |
| `TN_MINER_ID` | miner label (defaults to hostname) |
| `TN_KEY` | miner key file (4896-byte ML-DSA-87 secret; auto-generated; never commit — `*.key` is git-ignored) |
| `TN_STOP_FILE` | graceful-stop sentinel file (loop top + every queued-job boundary) |
| `TN_POOL_ADDR` | pool endpoint `host:port` — unset = solo |
| `TN_POOL_WALLET` | pool wallet your settled coinbases auto-forward to (signed commitment rides the hello) |
| `TN_NODE_TLS` | `1`/`true` dials the node through the node's own TLS transport; unset = plaintext; any other value exits 2 |
| `TN_NODE_PIN` | comma-separated cert fingerprints (SHA256, hex) required by that TLS face; empty = the transport's network-identity policy |
| `TN_VERIFY_HEARTBEAT` | stream `{"vrb"}` progress frames during verify recompute (off by default; the node re-arms its quiet window on each frame) |
| `M8NET_ALIVE_SECS` | liveness-heartbeat interval (default `300`): `M8NET alive tip=<h> hits=<n>` prints at the loop top **and inside the verify/spotcheck drains**, so the log mtime reflects liveness even while the node is down or a hit is in flight |
| `TN_BACKEND` | `wgsl` (default) / `cuda` / `auto` — see Backends above |
| `TN_SEAL_TRIGGER` | build a seal every N won blocks (default `16`, floor `1`) |
| `TN_SEAL_REBUILD` | `0` disables the startup chain-authoritative fixture rebuild |
| `TN_HIT_SUBMIT_ATTEMPTS` | hit-submit retry budget per hit, 1..=5 (default `3`; backoff 2/4/8s) |
| `TN_HIT_REPLY_QUIET_S` | seconds a hit reply may stay quiet before the attempt counts as dead (default `12`, clamped 1..=600) |

Flags: `--print-pk` prints the miner public key + address and exits;
`--backend wgsl|cuda|auto` (same face as `TN_BACKEND`). Internal debug doors
`TN_B2C_TRACE` / `TN_B2C_DUMP_L1` and the kernels-side `VRAM_*` / `P1_*` /
`P2_*` trace knobs exist in the binary but are troubleshooting faces, not
operator knobs.

Exit codes: `0` clean; `1` typed local refusal; `2` bad argument or TLS
config (judged in milliseconds, before any GPU init); `3` CUDA KAT/load
failure (explicit cuda never falls back); `4` key/ACL problem; `5`–`7`
encode / wire-face / seal-build failures — all loud, all before or between
rounds.

## What the miner refuses (fail-closed faces)

- Impossible template difficulty (bits outside `[1, BITS_MAX]`) — refuse the
  round rather than mine an unmineable chain.
- A seal the node refuses: bisect the front candidate (one stale entry costs
  a few rounds, not the batch's escrow) — and only a **node-origin** refusal
  triggers that; local parse failures skip the round instead of touching
  seal memory.
- Malformed hex on any network face (tip hash, template prev, verify/spotcheck
  fields): typed refusal to that peer or a loud round skip — never a process
  exit, never a panic on remote data.
- Damaged mined-log lines: skipped loudly at load (an honest under-count
  costs escrow; an over-count costs everything — the memory fails toward
  the safe side).
- A template whose seals/vouches do not re-encode byte-for-byte: typed round
  skip (encoder skew is a version problem, not a crash).

## Release packages

`tools/make_release_packages.ps1` (Windows) and `tools/make_release_packages.sh`
(Linux) each produce one installer from a CUDA-enabled release build:

- `vidi-mine-<version>-x64.msi` — Windows Installer database (x64), installs
  to `Program Files\vidi-mine` via a standard wizard.
- `vidi-mine_<version>-1_amd64.deb` — Debian package (amd64), installs
  `/usr/bin/mine_8b_net` plus docs under `/usr/share/doc/vidi-mine/`.

Every installer ships a `BUILD-INFO.txt` (git commit, toolchain versions,
backend matrix) so each download can be traced to the exact tree that built
it. The model weights are **not** part of any installer — they are versioned
and hash-anchored separately through [`vidi-models`](../vidi-models/)
(`fetch`, then `verify`) before the miner starts. The CUDA kernels cover
sm_86 / sm_89 / sm_120 (RTX 30 / 40 / 50 series); anything else fails closed
at startup rather than guessing, and the WGSL reference backend remains the
portable fallback.

## License

Apache-2.0 — see [`LICENSE`](LICENSE) and the third-party [`NOTICE`](NOTICE).

**If you use this code**, Apache-2.0 lets you use, modify and redistribute it
— including in closed-source and commercial products — without publishing
your own changes. In return, keep the attribution visible: ship the
[`LICENSE`](LICENSE) and [`NOTICE`](NOTICE) alongside the code, keep the
copyright/SPDX notices in the hand-written source files (the two
generator-frozen inputs are covered by the bundled
[`LICENSE`](LICENSE)), and mark files you changed. You do not have to credit
VIDI in your product UI or marketing; the obligation attaches to the
distributed code. You may not use the VIDI name or logo as if your product
were official.
