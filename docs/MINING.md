# Mining VIDI — a field guide

From a cold machine to a running miner: install, verify, configure, run,
stop, and fix. Everything here is checked against the code in this
repository; the parts where defaults do not line up are called out instead
of hidden.

> **Mine on the level. AI work, human vidi.**

## 0. Status before you start

- **Mainnet is live — genesis 2026-12-17 12:00 UTC.** The network you can
  join today is mainnet.
- **The weight pack is not in git and is not in the installer.** It is a
  release artifact of tens of gigabytes: the 60 volume files (55 weight
  volumes plus 5 expected-tape shards) live on the
  GitHub release
  [pack-qwen3-8b-n388-v1](https://github.com/vidichain/vidi-models/releases/tag/pack-qwen3-8b-n388-v1)
  of [`vidi-models`](https://github.com/vidichain/vidi-models), and the
  per-volume `SHA256SUMS`, the full `SHA256SUMS` and the pack
  `manifest.json` are mirrored at
  [vidilab.vidichain.com/packs/](https://vidilab.vidichain.com/packs/) —
  run `sha256sum -c SHA256SUMS.volumes.txt` and every volume must report
  OK. The on-chain anchor for the `SHA256SUMS` digest ships with the
  launch announcement. Do not trust a pack from anywhere else.
- **Releases of this miner are published on the GitHub releases page** with
  a Windows MSI (`vidi-mine-<version>-x64.msi`), a Debian package
  (`vidi-mine_<version>-1_amd64.deb`), `SHA256SUMS.txt` and a detached GPG
  signature (`SHA256SUMS.txt.asc`). The live mining page at
  [vidichain.com/mine](https://vidichain.com/mine) carries the current
  downloads, checksums and release signing key fingerprint.

## 1. What you need

| item | requirement |
|---|---|
| GPU | An NVIDIA GPU (Turing or newer) for the CUDA backend; any Vulkan-capable adapter for the WGSL reference backend — no NVIDIA driver needed for that path |
| VRAM | 12 GB-class for the reference path; 8 GB and 4 GB cards work with the streaming knobs in §2.4 |
| Disk | Tens of gigabytes for the pack; an SSD, because the first run reads the whole pack |
| OS | Windows 10/11 x64; Linux amd64 with glibc >= 2.34 (the deb declares this floor — Ubuntu 22.04 or newer ships it; check yours with `ldd --version`) and `libvulkan1`; an NVIDIA driver is required only when you select the CUDA backend — the driver API is resolved at runtime, so driverless machines run the WGSL path and every non-CUDA face |
| Network | Outbound access to a node RPC; a pool is optional |
| Toolchain | Only for the source build: Rust, Python 3, and `nvcc` for the CUDA feature |

### GPU / VRAM matrix

| card class | backend | knob | measured working set |
|---|---|---|---|
| 12 GB+ (RTX 3060 12 GB, RTX 4090) | `cuda` or `wgsl` | none | reference path |
| 8 GB (RTX 3070, 4060 Ti) | `cuda` | `VRAM_LAYER_STREAM=1` | ~2.9 GiB |
| 4 GB | `cuda` | `VRAM_LAYER_STREAM=1` + `VRAM_LAYER_HOST=pread` | ~2.5 GiB |
| any Vulkan adapter | `wgsl` | none | reference path, no streaming |

CUDA kernels cover `sm_86` / `sm_89` / `sm_120` (RTX 30 / 40 / 50 series).
Any other capability fails closed at startup rather than guessing. The WGSL
backend is the reference implementation and has no streaming — it is the
12 GB+ path.

## 2. Install the miner

### 2.1 Option A — the release package (recommended)

Download the package, `SHA256SUMS.txt` and `SHA256SUMS.txt.asc` from the
latest release, then verify before installing. The `latest/download`
permalink always points at the current release, so no version number can go
stale in a link:

```sh
BASE=https://github.com/vidichain/vidi-mine/releases/latest/download
curl -LO "$BASE/SHA256SUMS.txt"
curl -LO "$BASE/SHA256SUMS.txt.asc"

sha256sum -c SHA256SUMS.txt             # every file must report OK
gpg --verify SHA256SUMS.txt.asc SHA256SUMS.txt
```

- **Windows:** download the MSI from the same permalink
  (`vidi-mine-<version>-x64.msi`). It installs
  per-machine (administrator approval prompt) to
  `C:\Program Files\vidi-mine\mine_8b_net.exe`.
- **Linux:** `curl -LO "$BASE/vidi-mine_<version>-1_amd64.deb"`, then
  `sudo dpkg -i vidi-mine_<version>-1_amd64.deb`, then
  `mine_8b_net` is on `PATH`. The package declares its floor
  (`libc6 >= 2.34`, `libvulkan1`) and the package manager refuses older
  distributions instead of letting them crash later. The CUDA driver API is
  resolved at runtime (dlopen), so the binary starts on machines without an
  NVIDIA driver; only `--backend cuda` needs one, and its absence fails as
  the typed open_device error instead of a loader failure.

Both packages embed `BUILD-INFO.txt` with the git commit, toolchains and
backend matrix the binary was built from — compare it with the release
notes if provenance matters to you.

### 2.2 Option B — build from source

The miner binary is generated, not hand-written. Clone this repository and
its siblings beside it (`vidi-kernels`, `vidi-node`, and `vidi-sdk` for the
test suite) so the manifest's path dependencies resolve, then:

```sh
python tools/gen_mine_8b_net.py
cargo build --release
# CUDA performance backend (needs nvcc and a matching host toolchain):
cargo build --release --features cuda
```

Never edit `crates/vidi-mine/src/bin/mine_8b_net.rs` by hand: the generator
assembles it from the frozen judge loop and the network tail, and a
freshness test turns red when the artifact drifts from the generator.

### 2.3 Verify you got what was signed

A release you cannot check is a release you should not run. The verification
above is the whole point of the `SHA256SUMS.txt.asc` asset: `sha256sum -c`
proves transport integrity, `gpg --verify` proves the list is the one that
was released. The release signing key's public half ships in this
repository at [`docs/release-key.asc`](release-key.asc) (ed25519,
fingerprint `1659F64EDC803F84960E191CEE0E807E385F62FD`) and at
[vidichain.com/release-key.asc](https://www.vidichain.com/release-key.asc);
import it, confirm the fingerprint against a second channel, and trust the
signature only on a match.

### 2.4 VRAM knobs

All off by default; `=0` / `=false` disables:

| env | effect |
|---|---|
| `VRAM_LAYER_STREAM=1` | streams weights layer-by-layer through pinned host staging — the 8 GB recipe |
| `VRAM_LAYER_HOST=pread` | 4 GB-card variant of the streaming path |
| `VRAM_LOGITS_I32=1` | halves the logits workspace |

An explicit `--backend cuda` destroys the WGSL buffer stack at startup
(~9 GB of buffers the CUDA path never touches); `--backend auto` keeps it
alive as the fallback. On a tight card, `auto` can hold both stacks — use
explicit `cuda` once you know the card is CUDA-capable.

## 2.5 Configure and check: `init` and `--doctor`

One command does the configuration and one command proves it:

```sh
mine_8b_net init --download        # fetch the pack checksum faces + manifest
                                   # from the mirror, verify what is on disk,
                                   # write ./miner.env with the resolved values
mine_8b_net --doctor               # check-only report: no writes, no downloads
```

Both print the same per-face report (pack dir, pack verify, u4 fixtures,
node rpc, pin pairing, pool, key, release currency) and reuse the shipped
exit-code table: `0` every face green, `1` any FAIL row (a corrupt pack,
an unreachable node, a refused TLS face), `2` bad usage — no new codes.

- `init --download` fetches `SHA256SUMS` and `manifest.json` from the pack
  mirror ([vidilab.vidichain.com/packs/](https://vidilab.vidichain.com/packs/,
  override with `TN_PACK_MIRROR` for a private mirror) and verifies every
  file already on disk against them. Print the `SHA256SUMS` digest it
  reports and compare it with the on-chain anchor in the launch
  announcement before trusting a pack — the doctor quotes the digest, the
  anchor is the trust.
- `init --download --download-volumes` additionally downloads every file
  the `SHA256SUMS` lists that is missing on disk (resumable; tens of
  gigabytes — explicit intent). Every downloaded file is digest-checked
  and a mismatch deletes the partial and fails closed.
- `miner.env` is written into the working directory with the resolved six
  values; source it once (`export $(grep -v '^#' miner.env | xargs)` in
  bash, or set them per line in PowerShell) and the miner is configured.
- The release row (and a one-line startup note) consults the GitHub
  releases API read-only; offline or rate-limited it degrades to an
  informational line and never blocks or fails anything. Override with
  `TN_RELEASE_API` (tests and mirrors).
- A fresh machine with an empty pack directory reports the missing
  volumes as PENDING (a warning, not a failure) — the configuration is
  complete, the volume pull is an explicit data operation.

## 3. Fetch and verify the weight pack

Weights are never committed to git. They ship as a `vidi-models` dist:

```sh
vidi-models fetch dir:/path/to/dist-8b-int8 ./pack-8b-int8 --anchor <64-hex>
vidi-models verify ./pack-8b-int8 --anchor <64-hex>
```

`fetch` downloads in resumable chunks and then runs the full verify. Fetch
into a fresh, empty directory: any leftover file that is not listed in the
incoming `SHA256SUMS` fails the closing verify as `UNLISTED file`.

The **anchor** is the SHA-256 of the `SHA256SUMS` file itself, and it must
come from a channel other than the download — a release note, the chain's
`status` answer, another operator's terminal. Without one, `verify` still
checks every local hash but prints:

```
UNANCHORED — self-consistent only; <reason>
```

Read that line. Self-consistent means "the files match the list that
arrived with them"; only a matching anchor means "this is the release".

Then point the miner at both directories:

| env | points at | the directory must contain |
|---|---|---|
| `TN_PACK_DIR` | int8 weight pack | `manifest.json`, `expected/` |
| `TN_U4DIR` | mining fixtures | `fixtures.json` |


The fixtures directory ships as its own small artifact — `fixtures.json`
and `prompts.bin` with their own `SHA256SUMS` — published alongside the
packs at [vidilab.vidichain.com/packs/u4-mining/](https://vidilab.vidichain.com/packs/u4-mining/):
download the directory, run `sha256sum -c SHA256SUMS` inside it, and set
`TN_U4DIR` to it. The miner re-derives the per-height inputs from the
chain at startup; the file must exist for the boot read regardless.

Both have build-time development defaults baked into the binary. Always set
them explicitly — a release binary run without them looks for a path from
the machine it was compiled on and exits 1 on the missing manifest.

## 4. Point it at the network

### 4.1 The node RPC

The node's own `--rpc` default is `9211`; this miner's `TN_NODE_RPC` default
is `9111`. Neither number is wrong, but a cold start that follows both
defaults will not connect. Set one address on both sides:

```sh
export TN_NODE_RPC=127.0.0.1:9211      # your own node
# or the public RPC relay:
export TN_NODE_RPC=relay.vidichain.com:9211
```

The mainnet RPC is TLS-only and pinned. Set `TN_NODE_TLS=1` and
`TN_NODE_PIN` (comma-separated SHA-256 hex fingerprints) together: with
TLS on and no pin, every certificate is rejected at the handshake and the
miner just reports the node as unreachable — the pin is what makes the
dial succeed, on any network. Any other `TN_NODE_TLS` value exits 2 after
the pack read and GPU init. The public pin value is published in the
site's mining guide ([vidichain.com/mine](https://vidichain.com/mine),
section "Mainnet identity"), together with the current entry endpoints; a
node you run yourself prints its own fingerprint on its startup line.

Template cache and connection reuse: the miner caches the node's template for the current tip height, tip hash and requested seal set, and reuses one node connection per round. It refetches only when the cache key changes, a fetch or transport error clears the cache, or the link reconnects. Measured on the 200 ms latency proxy: 0.1205–0.1478 u/s (v0.3.2) → 0.3391–0.4602 u/s (this build), median 2.6× / peak 3.1×; direct-connection runs measured 0.53–0.57 u/s.

### 4.2 Pool or solo

- **Solo:** leave `TN_POOL_ADDR` unset. Every accepted hit credits the
  coinbase to your miner key in the node's escrow; it must be sealed or
  claimed within `ESCROW_WINDOW` (64 blocks) — see
  [Claiming your reward](#43-claiming-your-reward). The loop is otherwise
  byte-identical to the pre-pool behavior.
- **Pool:** set `TN_POOL_ADDR=<host:port>` to a pool endpoint that speaks
  the miner's pool protocol (the current pool list and each pool's
  endpoint are on the mining page at
  [vidichain.com/mine](https://vidichain.com/mine) §05; pools on another
  protocol, such as stratum, need a different miner — check the pool's own
  page). Units that clear the pool's share target are reported as shares,
  and a hit opens a settlement obligation the miner forwards to the pool
  wallet, one funding payment at a time. Send `TN_POOL_WALLET` — the
  pool's own settlement wallet, not your miner address — to carry a signed
  forwarding commitment in the hello; if the pool refuses it, the miner
  retries without it and stays on solo accounting, loudly. Without
  `TN_POOL_WALLET` set at all, the hello carries no forwarding commitment
  and the forwarder stays idle for the session — no funding payment is
  ever attempted, so nothing strikes; a pool that requires the commitment
  will reject the hello without it.

Pool accounting lives on [pool-net.vidichain.com](https://pool-net.vidichain.com/).

### 4.3 Claiming your reward

A block's coinbase is paid to the miner key's node escrow, not directly to
a wallet balance. The escrow entry must be sealed or claimed inside
`ESCROW_WINDOW` (64 blocks) of the block height; an entry left unclaimed
past the window is swept to `escrow_burned` and cannot be recovered.

- **Automatic:** the miner auto-seals every `TN_SEAL_TRIGGER` won blocks
  (default `16`, environment-overridable, floor `1`; one seal covers at
  most `32` entries and spans at most `64` blocks). A miner that wins 16
  blocks within the window seals its own escrow automatically.
- **Warned:** set `TN_AUTO_CLAIM=1` (the default is off — unset changes
  nothing) and the miner prints the burn deadline at every accepted hit
  (`M8NET claim-by: this block's escrow entry expires at block height
  <h+64> ...`) plus the node's outstanding count with its own deadline
  (`M8NET AUTO_CLAIM: N escrow entries pending; claim-by block <h+64>
  ...`, one acct-face probe per accepted block). The claim-by line stays
  silent when `TN_SEAL_TRIGGER` auto-sealing already covers the entry;
  on a node without the per-entry escrow face the deadline prints as
  unknown instead of being guessed.
- **Claimed:** set `TN_AUTO_CLAIM=2` and the miner runs the wallet claim
  path itself: after every accepted block (and once at startup) the
  outstanding escrow is read from the node's acct face, partitioned
  against the tip, checked against the chain's sealed-range wall, and
  submitted through the node's `{"seal"}` verb — the same free,
  nonce-less transport `vidi-wallet claim` uses. This supersedes
  `TN_SEAL_TRIGGER` (the template-ride path is disarmed in this mode:
  two active seal paths over overlapping ranges are a DoubleSeal
  hazard). Any probe or submit miss degrades to the next block; mining
  is never disturbed. An entry the sealed wall already covers is refused
  loudly, never re-sealed.
- **Manual:** a miner that runs none of the above and does not reach
  `TN_SEAL_TRIGGER` within the window must claim manually:

  ```
  vidi-wallet claim <key-file> <node>
  ```

  `claim` is free (seals carry no fee and spend no nonce) and needs a
  node with the claim transport (node v0.4.0+). Set
  `TN_WALLET_CLAIM_DRY=1` for a dry run that prints every seal face and
  submits nothing. A cron job running `vidi-wallet claim` every 20
  minutes is sufficient for low-hashrate miners — a ready-made
  `crontab` template (mainnet TLS pin and relay variants included)
  ships as `docs/claim-crontab.txt`.
- **Solo / pool:** on the chain the coinbase is paid to the miner key and
  the escrow belongs to that key. Third-party pools follow their own
  escrow and claim rules (untested here).

## 5. Run it

The full operator table is in the README (`Running reference`). The
minimum set:

```sh
# Linux / macOS shell
export TN_PACK_DIR=/data/vidi/pack-8b-int8
export TN_U4DIR=/data/vidi/u4-mining
export TN_NODE_RPC=relay.vidichain.com:9211
export TN_NODE_TLS=1
export TN_NODE_PIN=7160bc1e0de91079
# pool mode: also export TN_POOL_ADDR and TN_POOL_WALLET from your pool's page
./mine_8b_net --backend cuda
```

```powershell
# Windows PowerShell
$env:TN_PACK_DIR = "D:\vidi\pack-8b-int8"
$env:TN_U4DIR    = "D:\vidi\u4-mining"
$env:TN_NODE_RPC = "relay.vidichain.com:9211"
$env:TN_NODE_TLS = "1"
$env:TN_NODE_PIN = "7160bc1e0de91079"
# pool mode: also set $env:TN_POOL_ADDR and $env:TN_POOL_WALLET from your pool's page
& "C:\Program Files\vidi-mine\mine_8b_net.exe" --backend cuda
```

What a healthy start prints:

```
M8NET running
pack digest: <sha256>
M8NET miner=<hex>(v1:<hex>) node=<host:port> host=<name>
M8NET backend=Cuda
```

- The **first run is I/O-bound**, not GPU-bound: the pack is read tensor by
  tensor. Keep it on an SSD; later runs benefit from the page cache.
- Between hits the miner answers the node's verify RPC
  (`TN_MINER_RPC`, default `127.0.0.1:9121`) with signed recompute verdicts,
  so one GPU context serves both mining and verification. The face
  authenticates callers with a shared token (`TN_VERIFY_TOKEN`, hex, at
  least 32 hex chars): a configured face refuses every request that does
  not carry the matching top-level `auth` field. The binary refuses to
  start when `TN_MINER_RPC` binds a non-loopback address without a token —
  an unauthenticated exposed listener lets anyone queue recompute jobs and
  obtain signed verdicts. Set the same `TN_VERIFY_TOKEN` on the ordering
  node that consults this face; keep the value out of command lines.
- `M8NET alive tip=<h> hits=<n>` prints every `M8NET_ALIVE_SECS` (default
  300) at the loop top and inside verification drains, so log mtime can be
  trusted as liveness.
- A hit looks like `M8NET HIT h=<height> nonce=<n> unit_ms=<ms> hash=...`.
  The node then recomputes the forward pass bit-for-bit before accepting
  the block — submit-confirm, not a spot check.

Unit timing depends on the card, backend and streaming state. Early 4090
testnet numbers were a few seconds per unit; do not plan rewards around
anyone's benchmark, including this one.

## 6. Your key is your wallet

`TN_KEY` names the miner key file (`miner.key` by default, in the working
directory). It is a 4896-byte ML-DSA-87 secret, generated on first run with
OS entropy and ACL-hardened at birth. It is the key the coinbase pays.

- Back it up before the first coin exists. A lost key means lost coinbase —
  there is no recovery path.
- `mine_8b_net --print-pk` prints the public key and the address and exits.
  It reads an existing key file — a fresh machine has none until the first
  full boot generates one (that needs the pack and a GPU),
  so before that it exits 4 naming the missing file.
- Never commit it, never paste it anywhere, never send it to anyone. The
  project will never ask for it. `*.key` is git-ignored, but git is not a
  backup.

## 6.5 Forward verification and chain stalls

The pool counts a forward as paid only when the chain index shows the
transfer inside a block. While the chain is stalled no such block exists,
so forward reports stay `unverified` and the miner parks them: it does not
strike the account, does not re-send a second forward for the same round,
and each parked transfer resolves on the first block after the chain moves.
A transfer that has landed but is not yet indexed prints the same line with
`benign in-flight` and re-checks on the next sweep. Five consecutive
refusals stop the forwarder for the session; a fresh pool session re-arms it.

## 7. Stop it properly

Touch the stop sentinel and let the current unit finish:

```sh
touch "$TN_STOP_FILE"
```

The miner checks the sentinel at the loop top and at every queued-job
boundary (verify and spotcheck drains re-probe, so a busy queue cannot hide
a stop request), then exits 0. Never hard-kill a GPU process: wait for the
exit and confirm GPU memory has been released before starting anything
else on the card.

## 8. When it does not work

Exit codes are the fastest diagnosis:

| code | meaning |
|---|---|
| `0` | clean exit (stop sentinel honored) |
| `1` | typed local refusal |
| `2` | bad argument or TLS config — judged after the pack read and GPU init (seconds, not milliseconds) |
| `3` | CUDA KAT / load failure (explicit `cuda` never falls back), or pack digest mismatch (V3) |
| `4` | key / ACL problem |
| `5`–`7` | encode / wire-face / seal-build failure |
| `8` | wedge watchdog fired: main-thread heartbeat silent past `M8NET_WATCHDOG_SECS` (default 660) |
| `9` | seal workset invariant violation during the in-round seal trigger (stale or corrupt seal memory) |

| symptom | likely cause | fix |
|---|---|---|
| `mine_8b: input read: ... manifest.json` | `TN_PACK_DIR` unset or wrong | set it to the pack root |
| `mine_8b: u4 fixtures: ... fixtures.json` | `TN_U4DIR` unset or wrong | set it to the fixtures directory |
| `CUDA startup KAT failed` | driver/toolkit mismatch, or a capability outside sm_86/89/120 | `--backend wgsl`, or fix the driver |
| CUDA out of memory | card below the tier | `VRAM_LAYER_STREAM=1`, then `VRAM_LAYER_HOST=pread` |
| connect refused / timeout at startup | node RPC default mismatch | set `TN_NODE_RPC` explicitly |
| `node unreachable, retrying in 3s` forever | node down, or a TLS-only node dialed with `TN_NODE_TLS` unset, or TLS on with the pin missing or wrong | set `TN_NODE_TLS=1` and `TN_NODE_PIN` together (public values on vidichain.com/mine); the miner retries by design — fix the env, then stop and restart |
| process exits 4 on first run | key file ACL / permissions, or `--print-pk` on a machine with no key yet | run with a writable working directory; never copy a key across users; the key is born at the first full boot |
| installer refused by dpkg (dependency error) | glibc < 2.34 (Linux) | upgrade the distribution or build from source |
| cuda backend exits 3 naming the driver | no NVIDIA driver installed | install a driver, or run the WGSL backend (`--backend auto` falls back on its own) |
| pack verify fails `UNLISTED file` | stale files in the target directory | fetch into a fresh, empty directory |
| `UNANCHORED` from verify | no external anchor supplied | get the anchor from the release note or chain status |

## 9. What you are mining for

- Block time: 60 s nominal, difficulty retargeted by the chain.
- Reward: 50 VIDI per block, flat for the first 90 days, then 50 → 5 over
  about 13 years, then a permanent 5 VIDI tail.
- Split: **70% miner / 30% staker / 0% developer, permanently**; fees are
  burned.
- Zero premine, no sale, no airdrop. The first block's coinbase pays a
  miner.

## 10. Safety

- There is no sale and no airdrop. Anyone offering VIDI for money before an
  exchange listing is not us.
- Nobody from the project will ever ask for your seed, your key file or a
  payment.
- Verify before you run: `sha256sum -c` and `gpg --verify` on the release,
  `vidi-models verify --anchor` on the pack, and compare against
  [vidichain.com/mine](https://vidichain.com/mine).

## 11. Where to look

| what | where |
|---|---|
| miner source and operator reference | [github.com/vidichain/vidi-mine](https://github.com/vidichain/vidi-mine) |
| kernels and conformance vectors | [github.com/vidichain/vidi-kernels](https://github.com/vidichain/vidi-kernels) |
| node and chain rules | [github.com/vidichain/vidi-node](https://github.com/vidichain/vidi-node) |
| pack distribution and hashing tool | [github.com/vidichain/vidi-models](https://github.com/vidichain/vidi-models) |
| quick start, downloads and checksums | [vidichain.com/mine](https://vidichain.com/mine) |
| explorer | [network.vidichain.com](https://network.vidichain.com/) |
| pool accounting | [pool-net.vidichain.com](https://pool-net.vidichain.com/) |
