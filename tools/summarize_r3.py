# Copyright 2026 The VIDI Project Authors
# SPDX-License-Identifier: Apache-2.0
"""summarize_r3.py -- three-state summary + bit-exact cross-state diff.

Reads the gate harness logs (one per state) and the captured verify replies:
  - per-state forward wall times from the miner's own "verify seed=... (X.Xs)"
    lines (one forward_unit per line), median + IQR + n
  - cross-state toks/logits_digest equality per job (bit-exactness gate)
  - verdict per the R3 criteria (>=10% / >=5% + bit-exact)
"""
import json, os, re, sys, statistics

OUT = sys.argv[1] if len(sys.argv) > 1 else "r3out"
STATES = ["legacy", "stream", "stm_i32"]
LINE = re.compile(r"M8NET verify seed=\S+ h=\d+ → (PASS|FAIL) \((\d+\.\d)s\)")


def times_of(state):
    p = os.path.join(OUT, f"_gate_r3-{state}.log")
    if not os.path.exists(p):
        return []
    out = []
    for line in open(p, encoding="utf-8", errors="replace"):
        m = LINE.search(line)
        if m:
            out.append((m.group(1), float(m.group(2))))
    return out


def replies_of(state):
    p = os.path.join(OUT, f"replies-{state}.jsonl")
    if not os.path.exists(p):
        return {}
    out = {}
    for line in open(p, encoding="utf-8"):
        r = json.loads(line)
        out[r["job"]] = r["reply"]
    return out


def face(reply):
    try:
        v = json.loads(reply)["vr"]
        return (tuple(v.get("toks") or []), v.get("logits_digest"),
                v.get("pow_digest"), v.get("prompt_sha"))
    except Exception:
        return None


print("== three-state single-forward isolation ==")
try:
    print(open(os.path.join(OUT, "env.txt"), encoding="utf-8").read().strip())
except OSError:
    pass

allt = {}
for s in STATES:
    t = times_of(s)
    allt[s] = t
    if not t:
        print(f"{s}: NO SAMPLES")
        continue
    ds = sorted(d for _, d in t)
    med = statistics.median(ds)
    iqr = (ds[len(ds) // 4], ds[(3 * len(ds)) // 4]) if len(ds) > 3 else (ds[0], ds[-1])
    npass = sum(1 for ok, _ in t if ok == "PASS")
    print(f"{s}: n={len(ds)} PASS={npass} median={med:.1f}s IQR={iqr[0]:.1f}-{iqr[1]:.1f}s "
          f"min={ds[0]:.1f} max={ds[-1]:.1f}")

# bit-exactness across states, per job
rep = {s: replies_of(s) for s in STATES}
jobs = sorted(set.intersection(*[set(r) for r in rep.values()]) if rep and all(rep.values()) else set())
if jobs:
    bad = []
    for j in jobs:
        faces = {s: face(rep[s][j]) for s in STATES}
        if len(set(faces.values())) != 1:
            bad.append(j)
    print(f"bit-exact cross-state: {len(jobs) - len(bad)}/{len(jobs)} jobs identical"
          + (f" MISMATCH jobs={bad}" if bad else ""))
else:
    print("bit-exact cross-state: no replies captured (candidates missing)")

# criteria verdict; gate_ok drives the exit code so a driver cannot end
# green on a red run (the old test — "MISMATCH" not in repr(bad) — was
# vacuous: repr of a list of ints never contains that word)
gate_ok = False
try:
    m_leg = statistics.median([d for _, d in allt["legacy"]])
    m_str = statistics.median([d for _, d in allt["stream"]])
    m_i32 = statistics.median([d for _, d in allt["stm_i32"]])
    exact = (len(bad) == 0) if jobs else False
    g_str = (m_leg - m_str) / m_leg * 100 if m_leg else 0
    g_i32 = (m_str - m_i32) / m_str * 100 if m_str else 0
    print(f"deltas: stream {g_str:+.1f}% vs legacy; stm_i32 {g_i32:+.1f}% vs stream")
    print("verdict: "
          + ("stream ADOPT-WORTHY" if exact and g_str >= 10 else "stream report-only")
          + "; "
          + ("i32 ADOPT-WORTHY" if exact and g_i32 >= 5 else "i32 report-only")
          + f" (bit-exact={'OK' if exact else 'FAIL'})")
except Exception as e:
    print(f"verdict: insufficient data ({e})")
    gate_ok = False
# a red gate is a red exit — the driver and any pipeline consumer read this
if not gate_ok:
    raise SystemExit(1)
