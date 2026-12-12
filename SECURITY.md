# Security policy

## Reporting a vulnerability

Report suspected vulnerabilities to **dev@vidichain.com** (or open a GitHub
security advisory on this repository). Include the affected crate, a
minimal reproduction, and the commit you tested against. Please do not
open a public issue for an unpatched vulnerability.

## Scope

- The miner's key faces: key files are owner-private from birth and must
  never be world-readable, committable, or generated with predictable
  material (the seed is the OS CSPRNG; deterministic seeds are test-only).
- The forwarding/settlement path: the pool's floor check, the fee pricing
  (a miner that under-prices dies on the floor; one that over-prices pays
  the pool more than owed — both directions are defects), and the
  single-in-flight serialization gate.
- The verify server: a signed verdict is a consensus face — a miner that
  answers unsigned, or signs without recomputing, poisons the chain's
  acceptance gate.
- Out of scope: the node (`vidi-node`), the pool server (`vidi-pool`), the
  sdk (`vidi-sdk`), and denial-of-service of public endpoints.

## What this crate will never do

The miner talks only to the faces its operator configures (node RPC, pool
endpoint, verify listen). It never phones home; a build that does is a
vulnerability by definition. Key material never leaves the machine except
as signed transactions the operator's configuration directs.
