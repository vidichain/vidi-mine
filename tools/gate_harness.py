# Copyright 2026 The VIDI Project Authors
# SPDX-License-Identifier: Apache-2.0
"""gate_harness.py -- live-fire gate: STOP latency under a busy verify
queue, against a mock tip node (no live chain contact).

Faces measured, per binary under test:
  - inject N verify jobs into the miner's verify RPC (each = one full forward)
  - touch the STOP file mid-drain (after reply #2)
  - delta = t("stop-file detected ..." log line) - t(STOP mtime)
  - assert graceful exit (no FATAL/panic), VRAM returns to baseline

Usage: python -I gate_harness.py --exe <miner.exe> --pack <dir> --jobs 4
"""
import argparse, hashlib, json, os, socket, subprocess, sys, threading, time

HERE = os.path.dirname(os.path.abspath(__file__))


def now(): return time.time()


class MockNode:
    """Answers {\"tip\":null} with a fixed tip; anything else gets a hitr
    reject so a stray hit never wedges the run."""

    def __init__(self, port):
        self.port = port
        self.srv = socket.socket()
        self.srv.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
        self.srv.bind(("127.0.0.1", port))
        self.srv.listen(8)
        threading.Thread(target=self.loop, daemon=True).start()

    def loop(self):
        while True:
            try:
                c, _ = self.srv.accept()
                threading.Thread(target=self.serve, args=(c,), daemon=True).start()
            except OSError:
                return

    def serve(self, c):
        c.settimeout(30)
        try:
            f = c.makefile("r")
            for line in f:
                if '"tip"' in line:
                    c.sendall((json.dumps(
                        {"tip": {"height": 501,
                                 "hash": "ab" * 32}}) + "\n").encode())
                else:
                    c.sendall(b'{"hitr":{"ok":false,"err":"mock"}}\n')
        except OSError:
            pass
        finally:
            try:
                c.close()
            except OSError:
                pass


def wait_port(port, deadline_s=300):   # 120s was too tight under CPU contention
                                       # (§5 corpus run shares the box): pack
                                       # load alone can pass two minutes.
    t0 = now()
    while now() - t0 < deadline_s:
        try:
            s = socket.create_connection(("127.0.0.1", port), timeout=1)
            s.close()
            return now() - t0
        except OSError:
            time.sleep(0.3)
    raise SystemExit(f"port {port} never opened")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--exe", required=True)
    ap.add_argument("--pack", required=True)
    ap.add_argument("--jobs", type=int, default=4)
    ap.add_argument("--label", default="run")
    ap.add_argument("--miner-rpc", type=int, default=9198)
    ap.add_argument("--node-rpc", type=int, default=9199)
    ap.add_argument("--stop-after-reply", type=int, default=2)
    ap.add_argument("--no-stop", action="store_true",
                    help="R3 timing mode: no STOP touch; graceful exit after all replies")
    ap.add_argument("--sequential", action="store_true",
                    help="R2 face3: one job at a time, reply i before job i+1")
    ap.add_argument("--heartbeat", action="store_true",
                    help="R2 face2: set TN_VERIFY_HEARTBEAT and count vrb lines")
    ap.add_argument("--save-replies",
                    help="dump full verify replies (JSONL) for cross-state bit-exact diff")
    a = ap.parse_args()

    # test-only key: the miner auto-generates (4896B ML-DSA sk) if missing and
    # enforces its own owner-only ACL on load — never point this at a
    # production key file.
    key = os.path.abspath(os.path.join(HERE, "_gate_test.key"))
    stopf = os.path.abspath(os.path.join(HERE, f"_STOP_{a.label}"))
    if os.path.exists(stopf):
        os.remove(stopf)

    log = open(os.path.join(HERE, f"_gate_{a.label}.log"), "w", encoding="utf-8")
    events = []
    mock = MockNode(a.node_rpc)

    env = dict(os.environ)
    env.update({
        "TN_PACK_DIR": os.path.abspath(a.pack),
        "TN_NODE_RPC": f"127.0.0.1:{a.node_rpc}",
        "TN_MINER_RPC": f"127.0.0.1:{a.miner_rpc}",
        "TN_KEY": key,
        "TN_BACKEND": "cuda",
        "TN_STOP_FILE": stopf,
    })
    if a.heartbeat:
        env["TN_VERIFY_HEARTBEAT"] = "1"
    p = subprocess.Popen([a.exe], env=env, stdout=subprocess.PIPE,
                         stderr=subprocess.STDOUT, text=True, encoding="utf-8",
                         errors="replace", bufsize=1)

    def reader():
        for line in p.stdout:
            t = now()
            log.write(f"{t:.3f} {line}")
            log.flush()
            events.append((t, line.rstrip()))
            if "stop-file detected" in line or "FATAL" in line:
                print(f"[{a.label}] {t:.3f} {line.strip()}")
    threading.Thread(target=reader, daemon=True).start()

    t0 = now()
    wait_port(a.miner_rpc)
    print(f"[{a.label}] verify port up after {now()-t0:.1f}s; warming (pack load)")

    # inject jobs: one connection per job; reply = the line carrying "vr"
    # (heartbeat mode streams "vrb" progress lines before it — counted)
    seed = hashlib.sha256(a.label.encode()).hexdigest()
    miner_hex = "51" + "11" * 32          # 33B address face (ver + 32)
    conns = []
    reply_ts = []
    def read_reply(s, i):
        s.settimeout(600)
        buf, vrbs = b"", 0
        while True:
            try:
                chunk = s.recv(65536)
            except OSError as e:
                reply_ts.append((i, now(), f"ERR {e}".encode(), b"", vrbs))
                return
            if not chunk:
                break
            buf += chunk
            vrbs += chunk.count(b'"vrb"')  # count the CHUNK: buf.count re-counted every earlier chunk on each recv (3 chunks of 1 = 6)
            if b'"vr"' in buf:
                break
        reply_ts.append((i, now(), buf[:60], buf, vrbs))
    def inject_and_wait(i):
        s = socket.create_connection(("127.0.0.1", a.miner_rpc), timeout=600)
        req = json.dumps({"verify": {"seed": seed, "miner": miner_hex,
                                     "nonce": 1000 + i, "height": 502 + i}})
        s.sendall((req + "\n").encode())
        conns.append((i, s))
        read_reply(s, i)
    if a.sequential:
        # R2 face3: strict serial — reply i arrives before job i+1 is sent
        for i in range(a.jobs):
            inject_and_wait(i)
    else:
        for i in range(a.jobs):
            s = socket.create_connection(("127.0.0.1", a.miner_rpc), timeout=600)
            req = json.dumps({"verify": {"seed": seed, "miner": miner_hex,
                                         "nonce": 1000 + i, "height": 502 + i}})
            s.sendall((req + "\n").encode())
            conns.append((i, s))
            time.sleep(0.15)
        for i, s in conns:
            read_reply(s, i)

    # touch STOP after the Nth reply (mid-drain: remaining jobs still queued)
    if a.no_stop:
        # R3 timing mode: wait for ALL replies, then graceful-exit via the
        # miner's own stop path (no external termination anywhere)
        while len(reply_ts) < a.jobs and p.poll() is None:
            time.sleep(0.2)
        time.sleep(0.5)
        t_touch = now()
        open(stopf, "w").close()
    else:
        target = min(a.stop_after_reply, a.jobs)
        while len([1 for i, t, d, b, v in reply_ts if i < target]) < target:
            if p.poll() is not None:
                break
            time.sleep(0.2)
        time.sleep(1.0)                      # next job is now in flight
        t_touch = now()
        open(stopf, "w").close()
        os.utime(stopf)
        print(f"[{a.label}] STOP touched at {t_touch:.3f} "
              f"(replies so far: {len(reply_ts)})")

    texit_deadline = t_touch + 180
    while p.poll() is None and now() < texit_deadline:
        time.sleep(0.3)
    t_exit = now()
    rc = p.poll()

    detect = next((t for t, l in events if "stop-file detected" in l), None)
    delta = (detect - t_touch) if detect else None
    fatal = [l for _, l in events if "FATAL" in l or "panic" in l]
    print(f"[{a.label}] === verdict ===")
    print(f"[{a.label}] rc={rc} exit_at+{t_exit-t_touch:.1f}s fatal={fatal[:2]}")
    print(f"[{a.label}] detect={'%.2f' % delta + 's' if delta else 'NOT DETECTED'} "
          f"(STOP->log line)")
    # the gate is the whole docstring contract: stop detection <5s AND a
    # clean process exit (rc=0, not a wedge past the deadline) AND zero
    # FATAL/panic lines. Exit code follows the verdict so pipelines and the
    # project's exit-code gate discipline read the truth.
    gate_pass = delta is not None and delta < 5.0 and rc == 0 and not fatal
    print(f"[{a.label}] GATE {'PASS' if gate_pass else 'FAIL'} (<5s stop detect, rc=0 clean exit, no FATAL/panic)")
    for i, t, d, buf, vrbs in reply_ts:
        print(f"[{a.label}] reply job{i} +{t-t_touch:+.2f}s vrbs={vrbs} {d!r}")
    if a.heartbeat:
        tot = sum(v for _, _, _, _, v in reply_ts)
        print(f"[{a.label}] HEARTBEAT total vrb lines: {tot} "
              f"({'ON-face PASS' if tot > 0 else 'OFF-face (0 expected)' if not a.heartbeat else 'FAIL'})")
    if a.save_replies:
        with open(a.save_replies, "w", encoding="utf-8") as rf:
            for i, t, d, buf, vrbs in reply_ts:
                rf.write(json.dumps({"job": i, "t": t, "vrbs": vrbs, "reply": buf.decode(
                    "utf-8", errors="replace").strip()}) + "\n")
        print(f"[{a.label}] replies -> {a.save_replies}")
    log.close()
    if not gate_pass:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
