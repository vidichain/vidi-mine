// Copyright 2026 The VIDI Project Authors
// SPDX-License-Identifier: Apache-2.0
// Licensed under the Apache License, Version 2.0 — see the LICENSE file
// shipped alongside this crate. You may not use this file except in
// compliance with the License.

//! E2E — the doctor/init readiness faces (miner-experience batch C+D+I)
//! against REAL processes:
//!
//! - a hermetic `vidid-genesis` ordering node (mainnet identity: the RPC
//!   plane is TLS-only; the cert fingerprint is learned off the node's
//!   own startup line and pinned through `TN_NODE_PIN`) — the live dial
//!   and the pin pairing are verified against it;
//! - the real `mine_8b_net` binary driven with a FRESH environment (the
//!   six env faces cleared, an empty working directory) — the "new
//!   machine" simulation the criteria call for, timed against the
//!   10-minute budget;
//! - a local HTTP fixture standing in for the pack mirror and the
//!   release API (deterministic; the REAL mirror is probed separately
//!   in `doctor_green_fresh_machine_under_ten_minutes` via the release
//!   face when it is reachable, degrading silently when it is not).
//!
//! Faces pinned:
//!   1. `--doctor` green on a fresh machine: every face OK (pack
//!      digest-exact, u4 fixtures parsed, node RPC answered over pinned
//!      TLS 1.3 with the tip height, pin pairing verified live), exit 0,
//!      wall clock far inside the 10-minute budget.
//!   2. corrupt pack -> exit 1 with the digest FAIL named (fail-closed;
//!      never a green report over a corrupt byte).
//!   3. `init --download`: the checksum faces + the listed small files
//!      are fetched from the mirror into an empty pack dir and verified,
//!      `miner.env` is written with the resolved six values, exit 0 —
//!      a fresh machine reaches a complete configuration with zero
//!      manual steps.
//!   4. release currency (batch I): a newer tag on the API -> the WARN
//!      row + the same hint text the mining startup prints; the current
//!      tag -> OK; an unreachable API -> the typed "unavailable,
//!      continuing" degradation with exit code untouched by it.
//!
//! Requirements (missing => loud failure, never a silent skip):
//!   - env `VIDID_GENESIS_EXE` = absolute path to vidid-genesis
//!     (build: cd vidi-node && CARGO_TARGET_DIR=<target> cargo build
//!     --bin vidid-genesis).

use std::io::{BufRead, BufReader, Write};
use std::net::TcpListener;
use std::path::{Path, PathBuf};
use std::process::{Child, Command, Stdio};
use std::time::{Duration, Instant};

use sha2::{Digest, Sha256};

// ---------------- the real node (TLS-only RPC plane) ----------------

fn wait_line(stdout_path: &Path, marker: &str, stderr_path: &Path, cap_secs: u64) -> String {
    let deadline = Instant::now() + Duration::from_secs(cap_secs);
    let tail = |p: &Path| -> String {
        std::fs::read_to_string(p).unwrap_or_default().lines().rev().take(20).collect::<Vec<_>>().join("\n")
    };
    loop {
        if let Ok(text) = std::fs::read_to_string(stdout_path) {
            for line in text.lines() {
                if let Some(rest) = line.strip_prefix(marker) {
                    let addr = rest.split_whitespace().next().unwrap_or("").trim();
                    if !addr.is_empty() {
                        return addr.to_string();
                    }
                }
            }
        }
        assert!(
            Instant::now() < deadline,
            "'{marker}' never appeared within {cap_secs}s — stdout:\n{}\nstderr:\n{}",
            tail(stdout_path),
            tail(stderr_path)
        );
        std::thread::sleep(Duration::from_millis(100));
    }
}

struct Kid {
    procs: Vec<Child>,
}

impl Kid {
    fn new() -> Kid {
        Kid { procs: Vec::new() }
    }
    fn spawn_node(&mut self, dir: &Path) -> (String, String) {
        let exe = std::env::var("VIDID_GENESIS_EXE").unwrap_or_else(|_| {
            panic!(
                "VIDID_GENESIS_EXE is not set — this e2e needs a real vidid-genesis. \
                 Build: cd vidi-node && CARGO_TARGET_DIR=<t> cargo build --bin vidid-genesis"
            )
        });
        std::fs::create_dir_all(dir).expect("node data dir");
        let out = dir.join("node-stdout.log");
        let err = dir.join("node-stderr.log");
        let mut cmd = Command::new(&exe);
        cmd.arg("--mode").arg("ordering").arg("--data").arg(dir);
        cmd.arg("--gossip").arg("127.0.0.1:0").arg("--rpc").arg("127.0.0.1:0");
        cmd.env("TN_TEST_SKIP_GPU", "1");
        cmd.stdout(Stdio::from(std::fs::File::create(&out).expect("stdout log")));
        cmd.stderr(Stdio::from(std::fs::File::create(&err).expect("stderr log")));
        self.procs.push(
            cmd.spawn()
                .unwrap_or_else(|e| panic!("spawn vidid-genesis ({}): {e}", exe)),
        );
        let rpc = wait_line(&out, "node rpc listening on ", &err, 60);
        // The mainnet node boots TLS: the fingerprint line IS the pin.
        let fp = loop {
            if let Ok(text) = std::fs::read_to_string(&out) {
                if let Some(l) = text.lines().find(|l| l.contains("tls: gossip plane TLS 1.3 fingerprint=")) {
                    break l.split("fingerprint=").nth(1).unwrap().split(' ').next().unwrap().to_string();
                }
            }
            std::thread::sleep(Duration::from_millis(100));
        };
        (rpc, fp)
    }
}

impl Drop for Kid {
    fn drop(&mut self) {
        for mut p in self.procs.drain(..) {
            #[cfg(windows)]
            {
                use std::os::windows::process::CommandExt;
                let _ = Command::new("taskkill")
                    .args(["/F", "/T", "/PID", &p.id().to_string()])
                    .creation_flags(0x0800_0000)
                    .output();
            }
            #[cfg(not(windows))]
            {
                let _ = p.kill();
            }
            let _ = p.wait();
        }
    }
}

// ---------------- the miner run face ----------------

struct MineOut {
    code: i32,
    stdout: String,
    stderr: String,
}

/// Run the real miner with a FRESH environment: everything inherited is
/// stripped first (the six faces + the overrides), then exactly the
/// wanted values are set — the "new machine" simulation.
fn run_mine(cwd: &Path, set: &[(&str, String)], args: &[&str]) -> MineOut {
    let exe = PathBuf::from(env!("CARGO_BIN_EXE_mine_8b_net"));
    let mut cmd = Command::new(&exe);
    std::fs::create_dir_all(cwd).expect("fresh working directory");
    cmd.current_dir(cwd);
    for k in [
        "TN_PACK_DIR",
        "TN_U4DIR",
        "TN_NODE_RPC",
        "TN_NODE_TLS",
        "TN_NODE_PIN",
        "TN_POOL_ADDR",
        "TN_PACK_MIRROR",
        "TN_RELEASE_API",
        "TN_BACKEND",
        "TN_KEY",
    ] {
        cmd.env_remove(k);
    }
    for (k, v) in set {
        cmd.env(k, v);
    }
    let out = cmd.args(args).output().expect("spawn mine_8b_net");
    MineOut {
        code: out.status.code().unwrap_or(-1),
        stdout: String::from_utf8_lossy(&out.stdout).into_owned(),
        stderr: String::from_utf8_lossy(&out.stderr).into_owned(),
    }
}

// ---------------- the local HTTP fixture (mirror / release API) ----------------

fn serve(paths: &[(&str, Vec<u8>)]) -> (String, std::sync::Arc<std::sync::Mutex<Option<TcpListener>>>) {
    let l = TcpListener::bind("127.0.0.1:0").expect("bind fixture");
    let addr = l.local_addr().expect("local addr").to_string();
    let keep = std::sync::Arc::new(std::sync::Mutex::new(Some(l)));
    let keep2 = std::sync::Arc::clone(&keep);
    let table: std::sync::Arc<std::sync::Mutex<Vec<(String, Vec<u8>)>>> =
        std::sync::Arc::new(std::sync::Mutex::new(
            paths.iter().map(|(p, b)| (p.to_string(), b.clone())).collect(),
        ));
    let host = std::thread::spawn(move || {
        let l = keep2.lock().unwrap().take().expect("listener once");
        for st in l.incoming() {
            let Ok(mut s) = st else { break };
            let mut req = String::new();
            if BufReader::new(&s).read_line(&mut req).is_err() {
                continue;
            }
            let path = req.split_whitespace().nth(1).unwrap_or("/").to_string();
            let table = table.lock().unwrap();
            let hit = table.iter().find(|(p, _)| *p == path).map(|(_, b)| b.clone());
            let (code, body) = match hit {
                Some(b) => ("200 OK", b),
                None => ("404 Not Found", b"not found".to_vec()),
            };
            let _ = write!(
                s,
                "HTTP/1.0 {code}\r\nContent-Length: {}\r\nConnection: close\r\n\r\n",
                body.len()
            );
            let _ = s.write_all(&body);
        }
    });
    let _host = host; // detached: the fixture lives for the whole test process
    (addr, keep)
}

// ---------------- fixtures ----------------

fn fresh_dir(tag: &str) -> PathBuf {
    let d = std::env::temp_dir().join(format!(
        "m8net_doctor_e2e_{}_{}_{}",
        std::process::id(),
        tag,
        std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .unwrap()
            .as_nanos()
    ));
    let _ = std::fs::remove_dir_all(&d);
    std::fs::create_dir_all(&d).expect("fresh dir");
    d
}

fn hex(b: &[u8]) -> String {
    b.iter().map(|x| format!("{x:02x}")).collect()
}

/// A tiny deterministic pack: manifest.json + two payload files, and a
/// SHA256SUMS over exactly those three (the mirror spelling).
fn write_pack(root: &Path, corrupt: Option<&str>) {
    let payloads: Vec<(&str, &[u8])> = vec![
        ("expected/a.bin", b"alpha payload bytes"),
        ("expected/b.bin", b"beta payload bytes"),
    ];
    std::fs::create_dir_all(root.join("expected")).expect("pack expected dir");
    let manifest = br#"{"vector_set":"doctor-e2e","date":"2026-12-25"}"#;
    std::fs::write(root.join("manifest.json"), manifest).expect("manifest");
    let mut sums = format!("{} *manifest.json\n", hex(&Sha256::digest(manifest)));
    for (name, bytes) in payloads {
        // The list records the PRISTINE digest; the file on disk gets the
        // flipped byte — that is what makes the verify face fail closed.
        sums.push_str(&format!("{} *{name}\n", hex(&Sha256::digest(bytes))));
        let mut b = bytes.to_vec();
        if corrupt == Some(name) {
            b[0] ^= 0xff; // one flipped byte: the fail-closed pin's target
        }
        std::fs::write(root.join(name), &b).expect("payload");
    }
    std::fs::write(root.join("SHA256SUMS"), sums).expect("SHA256SUMS");
}

fn u4_dir() -> PathBuf {
    // the real u4-mining fixtures ship in the kernels sibling (the same
    // compiled-in fallback the miner itself uses)
    PathBuf::from(env!("CARGO_MANIFEST_DIR"))
        .join("../../../vidi-kernels/vectors/u4-mining")
}

// ---------------- the pins ----------------

#[test]
fn doctor_green_fresh_machine_under_ten_minutes() {
    let started = Instant::now();
    let base = fresh_dir("green");
    let mut kid = Kid::new();
    let (rpc, fp) = kid.spawn_node(&base.join("ordering"));
    let pack = base.join("pack");
    write_pack(&pack, None);
    let out = run_mine(
        &base.join("cwd"),
        &[
            ("TN_PACK_DIR", pack.to_string_lossy().into_owned()),
            ("TN_U4DIR", u4_dir().to_string_lossy().into_owned()),
            ("TN_NODE_RPC", rpc.clone()),
            ("TN_NODE_TLS", "1".into()),
            ("TN_NODE_PIN", fp.clone()),
        ],
        &["--doctor"],
    );
    assert_eq!(out.code, 0, "green report exits 0\nstdout:\n{}\nstderr:\n{}", out.stdout, out.stderr);
    assert!(out.stdout.contains("READY=YES"), "report:\n{}", out.stdout);
    assert!(out.stdout.contains("pack verify  ok"), "digest-exact pack face:\n{}", out.stdout);
    assert!(out.stdout.contains("pin pairing  ok") && out.stdout.contains("live dial verified"), "pin pairing:\n{}", out.stdout);
    assert!(out.stdout.contains("node rpc     ok") && out.stdout.contains("tip"), "live rpc face:\n{}", out.stdout);
    assert!(out.stdout.contains("u4 fixtures  ok"), "u4 face:\n{}", out.stdout);
    // The 10-minute criterion — the real budget is seconds; the pin is
    // the ceiling, not the expectation.
    let elapsed = started.elapsed();
    assert!(
        elapsed < Duration::from_secs(600),
        "the fresh-machine green report took {elapsed:?} — the budget is 10 minutes"
    );
}

#[test]
fn doctor_corrupt_pack_fails_closed_exit_1() {
    let base = fresh_dir("corrupt");
    let mut kid = Kid::new();
    let (rpc, fp) = kid.spawn_node(&base.join("ordering"));
    let pack = base.join("pack");
    write_pack(&pack, Some("expected/a.bin"));
    let out = run_mine(
        &base.join("cwd"),
        &[
            ("TN_PACK_DIR", pack.to_string_lossy().into_owned()),
            ("TN_U4DIR", u4_dir().to_string_lossy().into_owned()),
            ("TN_NODE_RPC", rpc),
            ("TN_NODE_TLS", "1".into()),
            ("TN_NODE_PIN", fp),
        ],
        &["--doctor"],
    );
    assert_eq!(out.code, 1, "a corrupt pack must exit 1\nstdout:\n{}", out.stdout);
    assert!(out.stdout.contains("READY=NO"), "report:\n{}", out.stdout);
    assert!(
        out.stdout.contains("FAIL the digest check") && out.stdout.contains("expected/a.bin"),
        "the corrupt file must be named:\n{}",
        out.stdout
    );
}

#[test]
fn init_downloads_from_the_mirror_and_writes_miner_env() {
    let base = fresh_dir("init");
    let mut kid = Kid::new();
    let (rpc, fp) = kid.spawn_node(&base.join("ordering"));
    // The empty pack dir: a fresh machine's target. The fixture mirror
    // serves exactly what a fresh machine needs to fetch.
    let pack = base.join("pack");
    std::fs::create_dir_all(&pack).expect("empty pack dir");
    let manifest = br#"{"vector_set":"doctor-e2e","date":"2026-12-25"}"#;
    let a = b"alpha payload bytes";
    let b = b"beta payload bytes";
    let sums = format!(
        "{} *manifest.json\n{} *expected/a.bin\n{} *expected/b.bin\n",
        hex(&Sha256::digest(manifest)),
        hex(&Sha256::digest(a)),
        hex(&Sha256::digest(b))
    );
    let (mirror_addr, _keep) = serve(&[
        ("/SHA256SUMS", sums.into_bytes()),
        ("/manifest.json", manifest.to_vec()),
        ("/expected/a.bin", a.to_vec()),
        ("/expected/b.bin", b.to_vec()),
    ]);
    let (api_addr, _keep2) = serve(&[("/releases/latest", br#"{"tag_name":"0.3.4"}"#.to_vec())]);
    let out = run_mine(
        &base.join("cwd"),
        &[
            ("TN_PACK_DIR", pack.to_string_lossy().into_owned()),
            ("TN_U4DIR", u4_dir().to_string_lossy().into_owned()),
            ("TN_NODE_RPC", rpc),
            ("TN_NODE_TLS", "1".into()),
            ("TN_NODE_PIN", fp.clone()),
            ("TN_PACK_MIRROR", format!("http://{mirror_addr}")),
            ("TN_RELEASE_API", format!("http://{api_addr}/releases/latest")),
        ],
        &["init", "--download", "--download-volumes"],
    );
    assert_eq!(out.code, 0, "init over the mirror exits 0\nstdout:\n{}\nstderr:\n{}", out.stdout, out.stderr);
    // the fetched faces landed on disk, digest-exact
    for f in ["SHA256SUMS", "manifest.json", "expected/a.bin", "expected/b.bin"] {
        assert!(pack.join(f).is_file(), "{f} must have been fetched");
    }
    assert!(out.stdout.contains("2 file(s) fetched and digest-verified"), "volume pull:\n{}", out.stdout);
    assert!(out.stdout.contains("pack verify  ok") && out.stdout.contains("all 3 listed files verified OK"), "verify:\n{}", out.stdout);
    // miner.env written with the resolved six
    let env_file = base.join("cwd").join("miner.env");
    assert!(env_file.is_file(), "miner.env must be written\nstdout:\n{}", out.stdout);
    let env_text = std::fs::read_to_string(&env_file).expect("read miner.env");
    assert!(env_text.contains(&format!("TN_PACK_DIR={}", pack.display())), "env:\n{env_text}");
    assert!(env_text.contains("TN_NODE_TLS=1") && env_text.contains(&format!("TN_NODE_PIN={fp}")), "env:\n{env_text}");
    assert!(env_text.contains("TN_NODE_RPC="), "env:\n{env_text}");
    // release face: the fixture tag == the crate version -> current
    assert!(out.stdout.contains("is current"), "release face:\n{}", out.stdout);
}

#[test]
fn release_hint_warns_on_newer_and_degrades_silently_when_unreachable() {
    let base = fresh_dir("release");
    let mut kid = Kid::new();
    let (rpc, fp) = kid.spawn_node(&base.join("ordering"));
    let pack = base.join("pack");
    write_pack(&pack, None);

    // newer tag -> the WARN row with the hint text the startup prints
    let (newer_addr, _k1) = serve(&[("/releases/latest", br#"{"tag_name":"9.9.9"}"#.to_vec())]);
    let out = run_mine(
        &base.join("cwd"),
        &[
            ("TN_PACK_DIR", pack.to_string_lossy().into_owned()),
            ("TN_U4DIR", u4_dir().to_string_lossy().into_owned()),
            ("TN_NODE_RPC", rpc.clone()),
            ("TN_NODE_TLS", "1".into()),
            ("TN_NODE_PIN", fp.clone()),
            ("TN_RELEASE_API", format!("http://{newer_addr}/releases/latest")),
        ],
        &["--doctor"],
    );
    assert_eq!(out.code, 0);
    assert!(
        out.stdout.contains("a newer miner release is available: 9.9.9"),
        "the behind-version row:\n{}",
        out.stdout
    );

    // unreachable API -> typed degradation, exit untouched (still green)
    // (a closed port: nothing listens — the 20s curl budget pays for the
    // connection-refused instant, not a hang)
    let out = run_mine(
        &base.join("cwd"),
        &[
            ("TN_PACK_DIR", pack.to_string_lossy().into_owned()),
            ("TN_U4DIR", u4_dir().to_string_lossy().into_owned()),
            ("TN_NODE_RPC", rpc),
            ("TN_NODE_TLS", "1".into()),
            ("TN_NODE_PIN", fp),
            ("TN_RELEASE_API", "http://127.0.0.1:1/releases/latest".into()),
        ],
        &["--doctor"],
    );
    assert_eq!(out.code, 0, "an unreachable release API must NOT fail the report\nstdout:\n{}", out.stdout);
    assert!(
        out.stdout.contains("release check unavailable"),
        "the degradation row:\n{}",
        out.stdout
    );
    assert!(out.stdout.contains("READY=YES"), "still ready:\n{}", out.stdout);
}
