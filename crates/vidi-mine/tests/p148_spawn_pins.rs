// Copyright 2026 The VIDI Project Authors
// SPDX-License-Identifier: Apache-2.0
// Licensed under the Apache License, Version 2.0 — see the LICENSE file
// shipped alongside this crate. You may not use this file except in
// compliance with the License.
//! 34zP148 — spawn pins for the hoisted argument parse. CPU-safe faces only:
//! none of these routes ever initializes the GPU stack, and TN_PACK_DIR
//! points at a path that does not exist — so a LATE parse (the pre-148
//! order, where the argument loop ran after pack/model/GPU init) would die
//! on the missing pack with the "input read" face BEFORE ever reaching the
//! argument loop. Asserting the argument faces AND the absence of the
//! pack face is the early-proof.
//!
//!   1. `--print-pk` (TN_KEY fixture): exit 0, the pk/addr/addr_v1 lines —
//!      the 34z-40 ops face, unchanged, judged before any pack init.
//!   2. unknown argument: exit 2, the verbatim M8NET FATAL face, judged
//!      before the pack read.
//!   3. `--backend banana` and TN_BACKEND=banana: exit 2, the verbatim
//!      value/env faces, same early judgment.
//!
//! The only process spawned is this crate's OWN binary; every route exits by
//! itself — no reaping, no GPU, no node. The key fixture is a deterministic
//! TEST key (fixed seed, no real key material) hardened exactly the way the
//! miner's own birth lane hardens (bytes_save 0600 on unix; icacls
//! /inheritance:r /grant:r <user>:F on Windows).

use std::path::{Path, PathBuf};
use std::process::Command;

/// Self-cleaning scratch dir (unique per test; dropped even on panic).
struct TempDir(PathBuf);

impl TempDir {
    fn new(tag: &str) -> Self {
        let p = std::env::temp_dir().join(format!(
            "p148_spawn_pins_{}_{}_{}",
            std::process::id(),
            std::time::SystemTime::now()
                .duration_since(std::time::UNIX_EPOCH)
                .expect("clock")
                .as_nanos(),
            tag
        ));
        std::fs::create_dir_all(&p).expect("create temp dir");
        TempDir(p)
    }

    fn path(&self) -> &Path {
        &self.0
    }
}

impl Drop for TempDir {
    fn drop(&mut self) {
        let _ = std::fs::remove_dir_all(&self.0);
    }
}

/// A deterministic TEST key hardened the way the miner's birth lane does —
/// the load gate (sk_permissions_ok) refuses a loose-ACL key, so the fixture
/// must be born tight on every platform.
fn key_fixture(dir: &Path, tag: &str) -> String {
    let seed: [u8; 32] = std::array::from_fn(|i| (i as u8).wrapping_add(0x48));
    let (sk, _pk) = tnet_core::keys::keypair_from_seed(&seed);
    let p = dir.join(format!("miner_{tag}.key"));
    tnet_core::keys::bytes_save(&p, &sk).expect("write key fixture");
    #[cfg(windows)]
    {
        let user = std::env::var("USERNAME").expect("USERNAME env for icacls");
        let st = Command::new("icacls")
            .arg(&p)
            .arg("/inheritance:r")
            .arg("/grant:r")
            .arg(format!("{user}:F"))
            .status()
            .expect("spawn icacls for key hardening");
        assert!(st.success(), "icacls hardening failed");
    }
    p.to_string_lossy().into_owned()
}

fn run(args: &[&str], envs: &[(&str, &str)]) -> (i32, String, String) {
    let out = Command::new(env!("CARGO_BIN_EXE_mine_8b_net"))
        .args(args)
        .env("TN_PACK_DIR", "p148-no-such-pack-dir")
        .envs(envs.iter().copied())
        .output()
        .expect("spawn mine_8b_net");
    (
        out.status.code().unwrap_or(-1),
        String::from_utf8_lossy(&out.stdout).into_owned(),
        String::from_utf8_lossy(&out.stderr).into_owned(),
    )
}

/// The 34z-40 ops face, unchanged by the hoist: `--print-pk` prints the
/// public half of the TN_KEY fixture and exits 0 — before any pack/model/GPU
/// init (TN_PACK_DIR points nowhere and must never be touched).
#[test]
fn p148_print_pk_face_unchanged_and_early() {
    let t = TempDir::new("print_pk");
    let key = key_fixture(t.path(), "pk");
    let (code, out, err) = run(&["--print-pk"], &[("TN_KEY", &key)]);
    assert_eq!(code, 0, "print-pk must exit 0 (stderr: {err})");
    assert!(err.is_empty(), "print-pk keeps stderr empty: {err}");
    let mut lines = out.lines();
    let pk_line = lines.next().expect("pk line");
    let addr_line = lines.next().expect("addr line");
    let v1_line = lines.next().expect("addr_v1 line");
    assert!(
        pk_line.starts_with("pk=") && pk_line.len() == 3 + 5184,
        "pk= carries the 2592-byte ML-DSA-87 public key hex: {pk_line}"
    );
    assert!(
        addr_line.starts_with("addr=") && addr_line.len() == 5 + 66,
        "addr= carries the 33-byte address hex: {addr_line}"
    );
    assert!(
        v1_line.starts_with("addr_v1=vidi1"),
        "addr_v1= carries the v1 display address: {v1_line}"
    );
    assert!(lines.next().is_none(), "exactly three lines: {out:?}");
    println!("==== P148 REPORT [print-pk] exit 0, three lines, pack never touched ====");
}

/// The hoisted gate: an unknown argument dies the verbatim face BEFORE the
/// pack is read. Pre-148 (the late loop), the missing pack's "input read"
/// face fired first — this pin flips with any re-ordering.
#[test]
fn p148_unknown_argument_judged_before_the_pack_read() {
    let (code, out, err) = run(&["--bogus"], &[]);
    assert_eq!(code, 2, "unknown argument is exit 2 (stderr: {err})");
    assert!(out.is_empty());
    assert_eq!(
        err,
        "M8NET FATAL: unknown argument --bogus (supported: --backend wgsl|cuda|auto)\n",
        "the refusal names the argument and the supported set verbatim"
    );
    assert!(
        !err.contains("input read"),
        "the pack must never be read before the arg gate: {err}"
    );
    println!("==== P148 REPORT [unknown-arg] verbatim face exit 2, judged before pack init ====");
}

/// The --backend value face and the TN_BACKEND env fallback face keep their
/// verbatim text and their early judgment.
#[test]
fn p148_backend_value_and_env_fallback_judged_early() {
    let (code, _, err) = run(&["--backend", "banana"], &[]);
    assert_eq!(code, 2);
    assert!(
        err.starts_with("M8NET FATAL: --backend expects wgsl|cuda|auto, got \"banana\""),
        "the value face names the bad value: {err}"
    );
    assert!(!err.contains("input read"), "early: {err}");

    let (code, _, err) = run(&[], &[("TN_BACKEND", "banana")]);
    assert_eq!(code, 2);
    assert!(
        err.starts_with("M8NET FATAL: TN_BACKEND expects wgsl|cuda|auto, got \"banana\""),
        "the env-fallback face names the bad value: {err}"
    );
    assert!(!err.contains("input read"), "early: {err}");
    println!("==== P148 REPORT [backend-faces] value + env fallback faces verbatim, early ====");
}
