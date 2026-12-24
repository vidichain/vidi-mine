# vidi-mine — the GPU miner for VIDI


Mine VIDI on consumer GPUs: the mining work is a real int8 Transformer
forward pass on the GPU, and every block is verified by peers recomputing it
bit-exactly. This is the miner application of the VIDI fair-launch project;
the judge-loop kernel base lives in [`vidi-kernels/`](https://github.com/vidichain/vidi-kernels/) and
the chain rules in [`vidi-node/`](https://github.com/vidichain/vidi-node/).

> **Mine on the level. AI work, human vidi.**

## The big picture

VIDI launches fairly: no premine, no investors, no free coins. The only way
new coins come into existence is that someone's GPU does a real piece of AI
work — one int8 Transformer forward pass — and the network can re-run that
exact work to confirm it. This repository contains the program that does
that work on your GPU.

Three facts define the design:

- **The work is real.** A mining attempt is a genuine inference over a
  deterministic prompt, not a hash loop with extra steps.
- **Verification is the same computation.** A block is accepted only after
  an independent verifier redoes the math bit-for-bit. There is nothing to
  trust — only something to recompute.
- **The block reward splits 70 / 30 / 0**: 70% to the miner who found the
  block, 30% to stakers, 0% to developers. Forever.

## How mining works

One mining **unit** is one honest inference:

```
prev hash + miner id + nonce + height
        → PCG64 prompt (deterministic, no ML framework, no floats)
        → int8 forward pass (5 steps, 4 committed tokens)
        → token draws + digests
        → difficulty check (leading zero bits ≥ target)
```

One attempt proceeds as follows:

1. Mix the chain tip, your miner id, a nonce and the block height into a
   deterministic prompt (PCG64 — plain integer math, no ML framework).
2. Run the int8 forward pass on that prompt: 5 decoder steps, 4 tokens
   committed.
3. Draw the tokens and take their digests.
4. Check the digest against the difficulty: enough leading zero bits?

Most units miss. On a **hit**, the miner assembles the block from the node's
template, signs it (ML-DSA-87), and submits it (submit-confirm: the node
recomputes the forward — asking this GPU, when it is free, to help verify
its own block). Verification is the same computation, not a spot check:
a verifier that cannot redo the math bit-for-bit cannot accept the block.

Template cache and connection reuse: the miner caches the node's template for the current tip height, tip hash and requested seal set, and reuses one node connection per round. It refetches only when the cache key changes, a fetch or transport error clears the cache, or the link reconnects. Measured on the 200 ms latency proxy: 0.1205–0.1478 u/s (v0.3.2) → 0.3391–0.4602 u/s (this build), median 2.6× / peak 3.1×; direct-connection runs measured 0.53–0.57 u/s.

The same binary also serves a **verify RPC**: while waiting between units,
this machine re-verifies remote blocks for the network. One GPU context,
serial jobs — mining first, verification in the idle windows.

The miner talks to three network faces:

```mermaid
flowchart LR
    M["mine_8b_net<br/>(your GPU)"]
    M -- "TN_NODE_RPC<br/>templates · hit submit" --> N["vidi-node"]
    M -- "TN_POOL_ADDR<br/>shares · hit relay · settlement" --> P["vidi-pool"]
    V["other verifiers"] -- "TN_MINER_RPC<br/>verify requests" --> M
```

## What is in this repo

| path | contents |
|---|---|
| `crates/vidi-mine/src/bin/mine_8b_net.rs` | the miner binary source (generated artifact — never hand-edit) |
| `tools/gen_mine_8b_net.py` | the generator — the single source of the miner |
| `tools/mine_8b_net_tail.rs` | the network-loop segment the generator consumes |
| `crates/vidi-mine/tests/p148_spawn_pins.rs` | pins: argument faces are judged before pack/GPU init |
| `crates/vidi-mine/tests/gen_freshness.rs` | pins: the artifact is byte-fresh vs the generator |
| `tools/miner-ctl` | fleet ops: start / stop / status (graceful-exit only, no kill path) |
| `tools/gate_harness.py` | graceful-stop gate: stop detect <5s, clean exit, no panics |
| `tools/summarize_r3.py` | streaming-state A/B summarizer (bit-exactness gate + verdict) |
| `tools/drive_r3.sh` | drives the A/B states and feeds the summarizer |

The miner binary is **generated, not written** — the governing constraint
of this codebase:

```mermaid
flowchart LR
    A["vidi-kernels:<br/>mine_8b.rs<br/>(frozen judge loop)"] --> G["tools/gen_mine_8b_net.py<br/>(mechanical generator)"]
    B["tools/mine_8b_net_tail.rs<br/>(network loop)"] --> G
    G --> C["mine_8b_net.rs<br/>(generated miner)"]
```

### The generator discipline (why you never hand-edit the miner)

`crates/vidi-mine/src/bin/mine_8b_net.rs` is assembled mechanically by
[`tools/gen_mine_8b_net.py`](tools/gen_mine_8b_net.py) from two inputs:

| input | what it is |
|---|---|
| `vidi-kernels/.../mine_8b.rs` | the frozen judge-loop base (WGSL kernels, sampler family, pow_seed, chacha20) — copied verbatim, unmodified |
| [`tools/mine_8b_net_tail.rs`](tools/mine_8b_net_tail.rs) | the network-loop fragment that completes `main()`: node RPC, pool client, hit submit, verify server, seal memory, forwarding |

Generation enforces the central invariant: the judge loop must stay
**bit-identical** between the miner that mines and every verifier that
re-checks. The generator locates every segment by **content anchors**,
asserts each anchor occurs exactly once inside its search window, runs
clone-integrity probes and hygiene scans, and only then writes the product
(verify-then-write: a tripped assert never leaves a broken miner source in
the tree). Judge-loop drift breaks the generator loudly instead of silently
changing what the miner computes.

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

Cross-workspace path dependencies (valid inside this monorepo): `tnet-core`
(`vidi-node`), `pow2-pcg64` + `vidi-kernels-ref` + `kernels-cuda` optional
(`vidi-kernels`), `vidi-sdk` (dev-dependency: the byte-equality conformance face for the self-contained forward-tx builder).
The frozen base is read from `vidi-kernels` at generation time. On a standalone clone, keep the sibling checkouts beside this repository at the paths the manifest references (`vidi-kernels`, `vidi-node`, and `vidi-sdk` for the test suite). The node-RPC TLS face is a file-level include, not a crate: the miner path-includes `transport_tls.rs` straight from the `vidi-node` checkout, so the same sibling covers it.

## Quick start

For the full walk-through — installer packages, hash verification, the
GPU/VRAM matrix (including the 8 GB and 4 GB recipes) and the exit-code
table — see [`docs/MINING.md`](docs/MINING.md).

1. Fetch and verify the weight pack and fixtures with
   [`vidi-models`](https://github.com/vidichain/vidi-models/) (`fetch`, then `verify`; both check
   SHA256SUMS). The pack ships as a release artifact — never in git.
2. Generate, then build (see above).
3. Start a node and note its `--rpc` address. The node's default is
   `127.0.0.1:9211` while this miner defaults to `127.0.0.1:9111` — set
   `TN_NODE_RPC` explicitly; the two defaults do not match. A mainnet
   node — including the public relay — is TLS-only and pinned: set
   `TN_NODE_TLS=1` and `TN_NODE_PIN` (see [`docs/MINING.md`](docs/MINING.md)
   §4.1).
4. Export `TN_PACK_DIR` and `TN_U4DIR`, then run
   `./target/release/mine_8b_net`.
5. The first run reads the whole pack and is I/O-bound before it is
   GPU-bound — keep the pack on an SSD, or prewarm the page cache.

Stop gracefully by touching the `TN_STOP_FILE` sentinel — the miner checks
it at the loop top and at every queued-job boundary (verify and spotcheck
drains re-probe, so a busy queue cannot hide a stop request) — and let the
current unit finish. Never hard-kill a GPU process.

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

## Mining solo vs mining into a pool

Solo: unset `TN_POOL_ADDR` and every found block pays the miner wallet
directly — the loop is byte-identical with the pre-pool behavior. A cron
job running `vidi-wallet claim` every 20 minutes is sufficient for
low-hashrate miners (a ready-made `crontab` template ships as
`docs/claim-crontab.txt`).

Pool: set `TN_POOL_ADDR` (a `host:port`) and the miner handles shares,
hit relay, spot-check answers and settlement forwarding. The mechanics:

- each unit that clears the pool's share target is reported as a
  **share** (pro-rata credit for the round's 70% miner coinbase);
- a block **hit** is relayed through the pool, which opens a settlement
  **obligation** — the miner then forwards that round's coinbase to the
  pool wallet with one funding payment at a time, and reports it;
- the obligation survives a connection blip: on reconnect the miner
  re-reports in-flight payments with their original tx ids, and the pool's
  answers are idempotent (already funded / already paid / unknown round are
  all benign);
- five consecutive real forwarding failures flip the forwarder into a
  manual-intervention state — it halts rather than accumulating further
  strikes.

With `TN_POOL_WALLET` the hello carries a signed forwarding commitment; if
the pool refuses it, the miner retries without it and stays on solo
accounting, loudly.

## Verifying others (the verify RPC)

The miner listens on `TN_MINER_RPC` (default `127.0.0.1:9121`) and answers
`{"verify":{seed,nonce,height,miner}}` requests with a **signed** recompute
verdict (the ML-DSA-87 key signs the answer across three independent
domains: the verdict itself, a running-pack claim, and a re-execution
receipt that carries the whole input so a third party can re-run and
compare). Malformed requests get a typed refusal — they never kill the
miner. The job queue is bounded (16; beyond it: a busy reply), connections
are capped, and lines are capped at 1 MiB. Callers are authenticated with a
shared token (`TN_VERIFY_TOKEN`, hex, at least 32 hex chars / 16 bytes): a
configured face refuses every request that does not carry the matching
top-level `auth` field, and the binary refuses to start when `TN_MINER_RPC`
binds a non-loopback address with no token set. Set the same
`TN_VERIFY_TOKEN` on the ordering node that consults this face, and keep
the value out of command lines. On loopback the token may stay unset (the
historical open face); prefer loopback either way.

## Running reference

| env | meaning |
|---|---|
| `TN_PACK_DIR` | int8 weight pack directory (release artifact, not in git) |
| `TN_U4DIR` | mining fixtures directory (release artifact, not in git) |
| `TN_NODE_RPC` | node RPC endpoint (default `127.0.0.1:9111`; the node's own default `--rpc` is `9211`, so set this explicitly) |
| `TN_MINER_RPC` | verify-RPC listen address (default `127.0.0.1:9121`; keep it loopback — a non-loopback bind requires `TN_VERIFY_TOKEN`) |
| `TN_MINER_ID` | miner label (defaults to hostname) |
| `TN_KEY` | miner key file (4896-byte ML-DSA-87 secret; auto-generated; never commit — `*.key` is git-ignored) |
| `TN_STOP_FILE` | graceful-stop sentinel file (loop top + every queued-job boundary) |
| `TN_POOL_ADDR` | pool endpoint `host:port` — unset = solo |
| `TN_POOL_WALLET` | pool wallet your settled coinbases auto-forward to (signed commitment rides the hello) |
| `TN_NODE_TLS` | `1`/`true` dials the node through the node's own TLS transport; unset = plaintext; any other value exits 2 |
| `TN_NODE_PIN` | comma-separated cert fingerprints (SHA256, hex) required by that TLS face; with TLS on and no pin every certificate is rejected at the handshake and the node reads as unreachable — the public pin is on the mining page ([vidichain.com/mine](https://vidichain.com/mine)) |
| `TN_VERIFY_HEARTBEAT` | stream `{"vrb"}` progress frames during verify recompute — **on by default**; the node re-arms its quiet window on each frame (a slow GPU otherwise loses its vote at the 90s silent window). Set `0`/`false` only for a pre-line-loop node that cannot skip progress lines |
| `TN_VERIFY_TOKEN` | shared verify-face token (hex, at least 32 hex chars / 16 bytes): a configured face requires the matching top-level `auth` field on every verify request; a non-loopback `TN_MINER_RPC` bind refuses to start without one; set the same token on the ordering node that consults this face |
| `M8NET_ALIVE_SECS` | liveness-heartbeat interval (default `300`): `M8NET alive tip=<h> hits=<n>` prints at the loop top **and inside the verify/spotcheck drains**, so the log mtime reflects liveness even while the node is down or a hit is in flight |
| `M8NET_WATCHDOG_SECS` | wedge-watchdog window (default `660`, floor `60`): if the main-thread heartbeat goes silent this long the process exits `8` instead of hanging on a wedged GPU |
| `TN_BACKEND` | `wgsl` (default) / `cuda` / `auto` — see Backends above |
| `TN_SEAL_TRIGGER` | build a seal every N won blocks (default `16`, floor `1`) |
| `TN_AUTO_CLAIM` | opt-in escrow auto-claim face: unset/`0` = off (default; no behavior change); `1` = warn — prints the `M8NET claim-by` burn-deadline line at every accepted hit and `M8NET AUTO_CLAIM: N escrow entries pending; claim-by block <h>` from one acct-face probe per accept; `2` = warn + claim — the wallet claim path invoked internally, the outstanding escrow sealed through the node's `{"seal"}` verb after every accepted block and at startup (`TN_SEAL_TRIGGER` is disarmed in this mode — two active seal paths over overlapping ranges are a DoubleSeal hazard); any other value exits 2 |
| `TN_SEAL_REBUILD` | `0` disables the startup chain-authoritative fixture rebuild |
| `TN_HIT_SUBMIT_ATTEMPTS` | hit-submit retry budget per hit, 1..=5 (default `3`; backoff 2/4/8s) |
| `TN_HIT_REPLY_QUIET_S` | seconds a hit reply may stay quiet before the attempt counts as dead (default `12`, clamped 1..=600) |

Flags: `--print-pk` prints the miner public key + address and exits;
`--backend wgsl|cuda|auto` (same face as `TN_BACKEND`). Internal debug doors
`TN_B2C_TRACE` / `TN_B2C_DUMP_L1` and the kernels-side `VRAM_*` / `P1_*` /
`P2_*` trace knobs exist in the binary but are troubleshooting faces, not
operator knobs.

Exit codes: `0` clean; `1` typed local refusal; `2` bad argument or TLS
config (judged after the pack read and GPU init — seconds, not
milliseconds); `3` CUDA KAT/load failure (explicit cuda never falls back), or pack
digest mismatch (V3); `4` key/ACL problem; `5`–`7` encode / wire-face / seal-build failures; `8`
wedge watchdog fired (main-thread heartbeat silent past
`M8NET_WATCHDOG_SECS`); `9` seal workset invariant violated during the
in-round seal trigger — all loud, all before or between rounds.

## Glossary

| term | meaning |
|---|---|
| unit | one mining attempt: one complete, honest int8 inference over a nonce-derived prompt |
| prompt | the input the unit processes, derived deterministically from prev hash + miner id + nonce + height (PCG64) |
| hit | a unit whose output digest clears the network difficulty (enough leading zero bits) |
| difficulty | the number of leading zero bits a hit's digest must show; set by the chain and retargeted over time |
| share | a unit that clears the pool's (lower) share target — proof of work contributed to the pool's round |
| template | the block skeleton the node hands the miner; a winning unit is assembled into it |
| coinbase | the block's new-coin output: 70% miner / 30% stakers / 0% developers, forever |
| seal | the memory structure a miner builds every `TN_SEAL_TRIGGER` won blocks and the node checks |
| escrow | coins a sealed block holds back until a later seal proves the mining memory is honest |
| submit-confirm | the node accepts a hit only after recomputing the forward pass bit-exactly |
| verify RPC | the miner's small server (`TN_MINER_RPC`) answering recompute requests with signed verdicts |
| spot-check | a lightweight probe confirming a miner really runs the computation it claims |
| forwarder | the component that settles a pooled hit by paying the round's coinbase to the pool wallet |
| judge loop | the frozen computation core (in `vidi-kernels`) that defines what every miner and verifier computes |
| weight pack | the int8 model weights — a release artifact via `vidi-models`, hash-anchored, never in git |
| fixtures | the per-height mining inputs the chain derives (`TN_U4DIR`) |
| KAT | known-answer test: fixed vectors backends must reproduce at startup or refuse to run |
| fail-closed | refuse rather than guess: impossible input stops the operation loudly instead of improvising |

## Reading path (if you want to learn the code)

1. This README — the shape of the system.
2. [`vidi-kernels/`](https://github.com/vidichain/vidi-kernels/) — the judge loop (`mine_8b.rs`): the
   computation every miner and verifier must reproduce bit-exactly.
3. [`tools/gen_mine_8b_net.py`](tools/gen_mine_8b_net.py) — how the artifact
   is assembled (read the header comments first).
4. [`tools/mine_8b_net_tail.rs`](tools/mine_8b_net_tail.rs) — the network
   loop: node RPC, pool client, hit submit, verify server, forwarding.
5. [`crates/vidi-mine/tests/`](crates/vidi-mine/tests/) — the pins that keep
   the artifact honest (freshness + argument faces).
6. Siblings: [`vidi-node/`](https://github.com/vidichain/vidi-node/) (chain rules),
   [`vidi-models/`](https://github.com/vidichain/vidi-models/) (weights),
   [`vidi-pool/`](https://github.com/vidichain/vidi-pool/) (pooled mining),
   [`vidi-scan/`](https://github.com/vidichain/vidi-scan/) (watch the chain),
   [`vidi-wallet/`](https://github.com/vidichain/vidi-wallet/) (keys and payments).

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
and hash-anchored separately through [`vidi-models`](https://github.com/vidichain/vidi-models/)
(`fetch`, then `verify`) before the miner starts. The CUDA kernels cover
sm_86 / sm_89 / sm_120 (RTX 30 / 40 / 50 series); anything else fails closed
at startup rather than guessing, and the WGSL reference backend remains the
portable fallback.

The current release is **v0.3.2**: `vidi-mine-0.3.2-x64.msi`,
`vidi-mine_0.3.2-1_amd64.deb`, `mine-SHA256SUMS.txt` and its detached
`mine-SHA256SUMS.txt.sig`. The Linux package requires glibc >= 2.34 and
`libvulkan1` (Ubuntu 22.04 or newer). Downloads, checksums and the release
signing key fingerprint are published at
[vidichain.com/mine](https://vidichain.com/mine); the signing key's public
half also ships in this repository at
[`docs/release-key.asc`](docs/release-key.asc) (ed25519, fingerprint
`1659F64EDC803F84960E191CEE0E807E385F62FD`).

## Built in the open

Development of VIDI is heavily AI-assisted and human-directed. Every commit is
authored, reviewed and owned by the vidichain team; every design decision is
written down; and every block the chain produces can be replayed bit-exactly
by anyone, anywhere. We mine with AI, we build with AI — and a human signs
every release. Mine on the level.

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
