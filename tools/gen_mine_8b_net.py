# Copyright 2026 The VIDI Project Authors
# SPDX-License-Identifier: Apache-2.0
# Licensed under the Apache License, Version 2.0 — see the LICENSE file
# shipped alongside this crate. You may not use this file except in
# compliance with the License.
# -*- coding: utf-8 -*-
"""
gen_mine_8b_net.py — mine_8b_net.rs generator (mechanical enforcement of the
program-of-programs discipline: this repo ships the generator AND its product;
the miner source is never hand-edited).

Clone source = ../../vidi-kernels/crates/kernels-wgsl/src/bin/mine_8b.rs
               (frozen judge-loop base, zero modifications).
Tail input   = mine_8b_net_tail.rs (this directory; a fragment by design —
               it completes main() and adds the network loop; it is NOT
               compiled standalone and has no imports of its own).
Output       = ../crates/vidi-mine/src/bin/mine_8b_net.rs (testnet miner bin).

Assembly rules:
  [header] + mine_8b.rs from the doc tail through the judge loop verbatim
  (WGSL / kernels / pipeline primitives / pow_seed / chacha20 / draws_bytes /
  SMP1 sampler family) + main() opening clone segment (manifest / gains /
  embed constants / fx constants gate / device / pipelines / buffers / stage
  wrappers, fixture-only segments excluded) + tail (network loop + forward
  closure + domain-string substitution notes).

Excluded segments (fixture-only, not needed by the network loop; located by
their content anchors, never by line numbers):
  fixture_ids / exp_tape / exp_logits_full  (U4 anchors, skip the 471MB
                                            logits.bin read)
  prompts.bin read                          (net prompts all come from pow2)
  M8_OUT / units load / units print

Rewritten lines (only 2, path configuration):
  pack dir      -> TN_PACK_DIR env (fallback points into vidi-kernels
                   vectors via a monorepo-relative path)
  fixtures dir  -> TN_U4DIR env (same scheme)

Boundary asserts guard against judge-loop drift before cloning: every anchor
is asserted to occur EXACTLY ONCE and the anchor chain must be strictly
ordered, so drift breaks the generator loudly instead of mis-slicing.
"""
from pathlib import Path
import re

HERE = Path(__file__).resolve().parent          # vidi-mine/tools
ROOT = HERE.parents[1]                          # monorepo root
SRC = ROOT / "vidi-kernels" / "crates" / "kernels-wgsl" / "src" / "bin" / "mine_8b.rs"
TAIL = HERE / "mine_8b_net_tail.rs"
OUT = ROOT / "vidi-mine" / "crates" / "vidi-mine" / "src" / "bin" / "mine_8b_net.rs"

HEADER = """\
// Copyright 2026 The VIDI Project Authors
// SPDX-License-Identifier: Apache-2.0
// Licensed under the Apache License, Version 2.0 — see the LICENSE file
// shipped alongside this crate. You may not use this file except in
// compliance with the License.
//!
//! [mine_8b_net — testnet v0 miner (programmatic clone of mine_8b.rs + network loop);
//! clone discipline: this file is assembled mechanically by tools/gen_mine_8b_net.py from
//! the frozen judge-loop base mine_8b.rs (vidi-kernels repo) — anchor-delimited verbatim
//! segments + selected clones from the opening of main(), domain-string substitutions
//! annotated case by case in the tail segment, the frozen base itself unmodified.
//! Environment variables:
//! TN_PACK_DIR / TN_U4DIR / TN_NODE_RPC / TN_MINER_RPC / TN_MINER_ID / TN_KEY /
//! TN_STOP_FILE. The node-RPC dial face is TLS-capable: TN_NODE_TLS=1 +
//! TN_NODE_PIN (comma-separated cert fingerprints) dial the node through the
//! node's own transport module (path-included before main); unset = plaintext.]
// The frozen judge-loop base predates the manual_is_multiple_of lint and is
// copied verbatim from kernels (mine_8b.rs); its two `% N == 0` spellings
// live in kernels-owned code this repo must not hand-edit, so the lint is
// allowed at crate level with the reason stated here.
#![allow(clippy::manual_is_multiple_of)]
"""

# E6 RPC TLS (C4/C5): the network loop dials the node RPC plane through
# the node's own transport module — the same pinned client the faucet and the
# light client run (one implementation, no lookalike). The mod is declared at
# top level just before main() (the judge-loop segment carries //! docs and
# use items, so an earlier position would break inner-doc ordering); the
# dial sites and the TN_NODE_TLS/TN_NODE_PIN face live in the tail segment.
TLS_MOD_BLOCK = """// E6 RPC TLS: the node-RPC dial face reuses the node's own transport module
// (path-included; the miner uses the client faces only, hence the allow).
#[allow(dead_code)]
#[path = "../../../../../vidi-node/crates/tnet-node/src/transport_tls.rs"]
mod tls;

"""

def main() -> None:
    lines = SRC.read_text(encoding="utf-8").splitlines(keepends=True)
    tail = TAIL.read_text(encoding="utf-8")

    def seg(a: int, b: int) -> str:
        return "".join(lines[a - 1 : b])  # 1-indexed inclusive

    # anchors are located by CONTENT, not by hardcoded line numbers —
    # the judge-loop base legitimately drifts (typed-death lanes add lines),
    # and a content anchor re-asserts structure where a line number could
    # only silently mis-slice. Each anchor asserts EXACTLY ONE occurrence
    # WITHIN ITS SEARCH WINDOW (the same window find-first uses): a bare
    # first-hit search could silently anchor on a wrong occurrence (a doc
    # comment naming pow_seed, a future `log2e_bias` identifier shadowing
    # the `log2e_b` needle) and truncate the cloned segment. Windowing is
    # load-bearing: substring needles legitimately appear in doc comments
    # earlier in the file, so uniqueness is claimed per window, not globally.
    def anchor(pred, what: str, start: int = 0) -> int:
        n = sum(1 for l in lines[start:] if pred(l))
        assert n == 1, (
            f"anchor {what}: {n} occurrences at/after line {start + 1}, want exactly 1"
        )
        for i in range(start, len(lines)):
            if pred(lines[i]):
                return i  # 0-based index of the window's unique hit
        raise AssertionError(f"anchor {what}: no hit at/after line {start + 1}")

    i_main = anchor(lambda l: l.startswith("fn main()"), "fn main()")
    i_pow_seed = anchor(lambda l: l.startswith("fn pow_seed"), "fn pow_seed")
    i_sampler = anchor(lambda l: l.startswith("fn sampler"), "fn sampler")
    i_dir = anchor(lambda l: "let dir = PathBuf" in l, "let dir = PathBuf", i_main)
    i_fixture = anchor(lambda l: "let fixture_ids" in l, "fixture_ids", i_dir)
    i_u4dir = anchor(lambda l: "let u4dir = PathBuf" in l, "let u4dir = PathBuf", i_fixture)
    i_prompts = anchor(lambda l: "prompts_bin = read" in l, "prompts_bin = read", i_u4dir)
    i_out_path = anchor(lambda l: "let out_path" in l, "out_path", i_prompts)
    i_const = anchor(lambda l: l.strip().startswith("// ---- constants"), "// ---- constants", i_out_path)
    i_x0 = anchor(lambda l: "let mut x0_bytes" in l, "let mut x0_bytes", i_const)
    i_log2e = anchor(lambda l: "let log2e_b" in l, "let log2e_b", i_x0)
    # structural sanity: the anchor CHAIN must be strictly ordered (each
    # segment slice is derived from its neighbours, so order is the invariant),
    # and main() must sit deep enough for the two-lines-back look below
    assert i_main >= 2, "fn main() too close to the file head for the sampler-closing check"
    chain = [i_pow_seed, i_sampler, i_main, i_dir, i_fixture, i_u4dir,
             i_prompts, i_out_path, i_const, i_x0, i_log2e]
    assert all(a < b for a, b in zip(chain, chain[1:])), f"anchor chain out of order: {chain}"
    assert lines[i_main - 1].strip() == "" and lines[i_main - 2].rstrip() == "}",         "fn main() must be preceded by a blank line closing the sampler family"

    # rewrite the pack-dir and fixtures-dir lines as env-configurable, with
    # monorepo-relative fallbacks resolvable from this crate's manifest
    line_dir = lines[i_dir].replace(
        'let dir = PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../../vectors/p0-8b");',
        'let dir = PathBuf::from(std::env::var("TN_PACK_DIR")\n'
        '        .unwrap_or_else(|_| format!("{}/../../../vidi-kernels/vectors/p0-8b", env!("CARGO_MANIFEST_DIR"))));',
    )
    assert line_dir != lines[i_dir], "pack-dir rewrite missed"
    line_u4dir = lines[i_u4dir].replace(
        'let u4dir = PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../../vectors/u4-mining");',
        'let u4dir = PathBuf::from(std::env::var("TN_U4DIR")\n'
        '        .unwrap_or_else(|_| format!("{}/../../../vidi-kernels/vectors/u4-mining", env!("CARGO_MANIFEST_DIR"))));',
    )
    assert line_u4dir != lines[i_u4dir], "u4dir rewrite missed"

    parts = [
        HEADER,
        seg(2, i_main - 1),                # doc tail + WGSL/judge loop verbatim (skip the blank line before fn main)
        "fn main() {\n",
        line_dir,
        seg(i_dir + 2, i_fixture - 1),     # manifest/config/gains/w8/s (through s_bytes; ids_bytes is fixture-internal)
        seg(i_u4dir, i_u4dir),             # u4dir comment context line
        line_u4dir,
        seg(i_u4dir + 2, i_prompts),       # mfix parse (through its closing ");")
        seg(i_prompts + 2, i_out_path),    # constants -> max_n
        seg(i_const + 1, i_log2e + 1),     # constants/device/pipelines/buffers/stage wrappers (through log2e_b)
        tail,
    ]
    out = "".join(parts)
    # E6 RPC TLS mod declaration (top-level, immediately before main(); the
    # anchor must occur exactly once — the same sentinel discipline as the
    # print-pk injection below).
    assert out.count("fn main() {\n") == 1, "tls mod injection anchor must be unique"
    out = out.replace("fn main() {\n", TLS_MOD_BLOCK + "fn main() {\n", 1)
    # Source-of-truth back-port (2026-11-28):
    # the --print-pk ops face was hand-added to the PRODUCT source
    # directly and the generator was never updated, so re-running the
    # generator silently dropped it. It lives in the cloned main() opening
    # region (between the judge loop and the main body), which the tail cannot
    # express - so it is injected here, the same post-assembly mechanism as the
    # no-ReBAR rewrite below. The anchor must occur exactly once: a kernels change
    # that moves "fn main() {" trips this assert (it is the sentinel).
    PRINT_PK_BLOCK = """    // --print-pk ops face — load TN_KEY, print the ML-DSA-87 public
    // key hex + address, exit 0. Runs BEFORE any pack/model initialization
    // (key derivation needs none of it). The verify-map upgrade
    // (addr=pk=host:port) needs the pk hex; the key file itself never
    // travels — only its public half prints.
    if std::env::args().nth(1).as_deref() == Some("--print-pk") {
        let key_path = std::path::PathBuf::from(
            std::env::var("TN_KEY").unwrap_or_else(|_| "miner.key".into()),
        );
        if let Err(e) = tnet_core::keys::sk_permissions_ok(&key_path) {
            eprintln!("M8NET FATAL: {e}");
            std::process::exit(4);
        }
        let sk = tnet_core::keys::sk_load(&key_path).expect("failed to load miner key");
        let (_addr_v1, pk) = tnet_core::keys::addr_of_sk(&sk).expect("failed to parse private key");
        let addr33 = tnet_core::v03::addr_bytes_of_pk(&pk);
        println!(
            "pk={}",
            pk.iter().map(|b| format!("{b:02x}")).collect::<String>()
        );
        println!(
            "addr={}",
            addr33.iter().map(|b| format!("{b:02x}")).collect::<String>()
        );
        println!("addr_v1={_addr_v1}");
        std::process::exit(0);
    }
"""
    assert out.count("fn main() {\n") == 1, "print-pk injection anchor must be unique"
    # argument parsing is hoisted to the head of main(), right after
    # the --print-pk face and BEFORE pack/model/GPU-stack init — an unknown
    # argument is judged in milliseconds instead of after the manifest, the
    # gains and the whole wgpu pipeline have been brought up. Same faces, same
    # exit code (2), same --backend/TN_BACKEND semantics; only the timing
    # moved. The tail's former late parse block was retired with this
    # injection (same post-assembly mechanism as the print-pk block above).
    BACKEND_ARGS_BLOCK = """    // argument parsing is hoisted BEFORE pack/model/GPU-stack
    // initialization — an unknown argument is judged in milliseconds, not
    // after the manifest, the gains and the whole wgpu pipeline have been
    // brought up. Same faces, same exit code (2), same --backend/TN_BACKEND
    // semantics; only the timing moved.
    #[derive(Clone, Copy, PartialEq, Eq, Debug)]
    enum Backend { Wgsl, Cuda, Auto }
    let flag_backend: Option<Backend> = {
        let mut it = std::env::args().skip(1);
        let mut picked: Option<Backend> = None;
        while let Some(a) = it.next() {
            match a.as_str() {
                "--backend" => {
                    let v = it.next().unwrap_or_default();
                    picked = Some(match v.as_str() {
                        "wgsl" => Backend::Wgsl,
                        "cuda" => Backend::Cuda,
                        "auto" => Backend::Auto,
                        other => {
                            eprintln!("M8NET FATAL: --backend expects wgsl|cuda|auto, got {other:?}");
                            std::process::exit(2);
                        }
                    });
                }
                x => {
                    eprintln!("M8NET FATAL: unknown argument {x} (supported: --backend wgsl|cuda|auto)");
                    std::process::exit(2);
                }
            }
        }
        if picked.is_none() {
            if let Ok(v) = std::env::var("TN_BACKEND") {
                picked = Some(match v.as_str() {
                    "wgsl" => Backend::Wgsl,
                    "cuda" => Backend::Cuda,
                    "auto" => Backend::Auto,
                    other => {
                        eprintln!("M8NET FATAL: TN_BACKEND expects wgsl|cuda|auto, got {other:?}");
                        std::process::exit(2);
                    }
                });
            }
        }
        picked
    };
"""
    out = out.replace(
        "fn main() {\n", "fn main() {\n" + PRINT_PK_BLOCK + BACKEND_ARGS_BLOCK, 1
    )
    # no-ReBAR compatibility rewrite (net clone only; frozen base untouched):
    # mapped_at_creation on huge buffers needs resizable-BAR headroom (a
    # 256MB-BAR card is the constrained case), so staging is driven with explicit MAP_WRITE staging + queue writes;
    # the bytes entering VRAM stay bit-identical, forward semantics unchanged.
    STORAGE_BUF_OLD = """    fn storage_buf(device: &wgpu::Device, bytes: &[u8], extra: wgpu::BufferUsages) -> wgpu::Buffer {
        let b = device.create_buffer(&wgpu::BufferDescriptor {
            label: None,
            size: (bytes.len() as u64).max(4),
            usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_DST | extra,
            mapped_at_creation: true,
        });
        if !bytes.is_empty() {
            b.slice(0..bytes.len() as u64).get_mapped_range_mut().expect("buffer map").copy_from_slice(bytes); // wgpu 29+ write views are WriteOnly - map the sub-range instead
        }
        b.unmap();
        b
    }"""
    STORAGE_BUF_NEW = """    // [no-ReBAR compatibility rewrite v5 (net clone only)] write_buffer's internal staging
    // lands in BAR1 by gpu-alloc preference (256MB total / ~29MB free; under dwm churn even 4MB
    // can be momentarily short -> unrecoverable hard panic). Switch to explicit MAP staging: a
    // 4MB MAP_WRITE buffer with map_async + memcpy + unmap + copy_buffer_to_buffer + a Wait
    // submit; map failure is recoverable inside the callback (5 retries). The bytes entering
    // VRAM stay bit-identical; forward semantics unchanged.
    let bar1_write = |device: &wgpu::Device, queue: &wgpu::Queue, target: &wgpu::Buffer, offset: u64, chunk: &[u8]| {
        // this staging path requires 4-byte alignment (wgpu
        // COPY_BUFFER_ALIGNMENT) — a precondition the mapped_at_creation
        // path it replaced did not have. All current call sites pass
        // to_le_bytes-shaped buffers (8/4-byte elements), so the assert
        // documents the invariant instead of discovering it as a runtime
        // validation error on a future unaligned tensor.
        assert!(
            chunk.len() % 4 == 0 && offset % 4 == 0,
            "BAR1 staging requires 4-byte alignment (COPY_BUFFER_ALIGNMENT)"
        );
        let st = device.create_buffer(&wgpu::BufferDescriptor {
            label: None,
            size: chunk.len() as u64,
            usage: wgpu::BufferUsages::MAP_WRITE | wgpu::BufferUsages::COPY_SRC,
            mapped_at_creation: false,
        });
        let mut mapped = false;
        for _ in 0..5 {
            let (tx, rx) = std::sync::mpsc::channel();
            let s = st.slice(..chunk.len() as u64);
            s.map_async(wgpu::MapMode::Write, move |r| {
                tx.send(r).unwrap();
            });
            let _ = device.poll(wgpu::PollType::wait_indefinitely());
            if rx.recv().unwrap().is_ok() {
                s.get_mapped_range_mut().expect("buffer map").copy_from_slice(chunk); // view covers exactly the mapped sub-range
                drop(s.get_mapped_range_mut().expect("buffer map"));
                st.unmap();
                mapped = true;
                break;
            }
            std::thread::sleep(std::time::Duration::from_millis(200));
        }
        assert!(mapped, "BAR1 map retries exhausted");
        let mut enc = device.create_command_encoder(&wgpu::CommandEncoderDescriptor { label: None });
        enc.copy_buffer_to_buffer(&st, 0, target, offset, chunk.len() as u64);
        queue.submit(Some(enc.finish()));
        let _ = device.poll(wgpu::PollType::wait_indefinitely());
        drop(st);
    };
    let storage_buf = |device: &wgpu::Device, bytes: &[u8], extra: wgpu::BufferUsages| -> wgpu::Buffer {
        let b = device.create_buffer(&wgpu::BufferDescriptor {
            label: None,
            size: (bytes.len() as u64).max(4),
            usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_DST | extra,
            mapped_at_creation: false,
        });
        const CHUNK: usize = 4 * 1024 * 1024;
        for (i, chunk) in bytes.chunks(CHUNK).enumerate() {
            bar1_write(device, &queue, &b, (i * CHUNK) as u64, chunk);
        }
        b
    };"""
    assert STORAGE_BUF_OLD in out, "storage_buf pattern missed (clone drift)"
    out = out.replace(STORAGE_BUF_OLD, STORAGE_BUF_NEW)

    READBACK_OLD = """    fn readback(device: &wgpu::Device, queue: &wgpu::Queue, b: &wgpu::Buffer, size: u64) -> Vec<u8> {
        let rb = device.create_buffer(&wgpu::BufferDescriptor {
            label: None,
            size,
            usage: wgpu::BufferUsages::MAP_READ | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        let mut enc = device.create_command_encoder(&wgpu::CommandEncoderDescriptor { label: None });
        enc.copy_buffer_to_buffer(b, 0, &rb, 0, size);
        queue.submit(Some(enc.finish()));
        let s = rb.slice(..);
        let (t, r) = std::sync::mpsc::channel();
        s.map_async(wgpu::MapMode::Read, move |res| {
            t.send(res).unwrap();
        });
        let _ = device.poll(wgpu::PollType::wait_indefinitely());
        r.recv().unwrap().unwrap_or_else(|e| { eprintln!("mine_8b: map: {e}"); std::process::exit(1); });
        let out = s.get_mapped_range().expect("buffer map").to_vec();
        drop(s.get_mapped_range().expect("buffer map"));
        rb.unmap();
        out
    }"""
    READBACK_NEW = """    // [no-ReBAR compatibility rewrite v7 (net clone only)] adaptive chunked readback:
    // starts at 32MB (fewer chunks, lower overhead on fast machines); on MAP rejection (BAR1
    // constrained) drop cand and rebuild halved (no map state carried across attempts), floor
    // 4MB. One Wait per round (map request -> copy -> submit -> poll complete in a single pass).
    // Bytes bit-identical.
    fn readback_at(device: &wgpu::Device, queue: &wgpu::Queue, b: &wgpu::Buffer, src: u64, size: u64) -> Vec<u8> {
        let mut chunk_size: u64 = 32 * 1024 * 1024;
        let mut out = Vec::with_capacity(size as usize);
        let mut off: u64 = 0;
        while off < size {
            let mut len = chunk_size.min(size - off);
            let rb;
            loop {
                let cand = device.create_buffer(&wgpu::BufferDescriptor {
                    label: None,
                    size: chunk_size,
                    usage: wgpu::BufferUsages::MAP_READ | wgpu::BufferUsages::COPY_DST,
                    mapped_at_creation: false,
                });
                let mut enc = device.create_command_encoder(&wgpu::CommandEncoderDescriptor { label: None });
                enc.copy_buffer_to_buffer(b, src + off, &cand, 0, len);
                queue.submit(Some(enc.finish()));
                let s = cand.slice(..len);
                let (t, r) = std::sync::mpsc::channel();
                s.map_async(wgpu::MapMode::Read, move |res| {
                    t.send(res).unwrap();
                });
                let _ = device.poll(wgpu::PollType::wait_indefinitely());
                if r.recv().unwrap().is_ok() {
                    rb = cand;
                    break;
                }
                // MAP rejected (BAR1 headroom insufficient) -> cand dropped whole with its stale map state, rebuilt halved
                drop(cand);
                if chunk_size > 4 * 1024 * 1024 {
                    chunk_size /= 2;
                    len = chunk_size.min(size - off);
                    continue;
                }
                panic!("BAR1 read map retries exhausted");
            }
            let s = rb.slice(..len);
            out.extend_from_slice(&s.get_mapped_range().expect("buffer map")[..len as usize]);
            drop(s.get_mapped_range().expect("buffer map"));
            rb.unmap();
            drop(rb);
            off += len;
        }
        out
    }
    fn readback(device: &wgpu::Device, queue: &wgpu::Queue, b: &wgpu::Buffer, size: u64) -> Vec<u8> {
        readback_at(device, queue, b, 0, size)
    }
"""
    assert READBACK_OLD in out, "readback pattern missed (clone drift)"
    out = out.replace(READBACK_OLD, READBACK_NEW)

    READBACK_R_OLD = """    fn readback_range(device: &wgpu::Device, queue: &wgpu::Queue, b: &wgpu::Buffer, offset: u64, size: u64) -> Vec<u8> {
        let rb = device.create_buffer(&wgpu::BufferDescriptor {
            label: None,
            size,
            usage: wgpu::BufferUsages::MAP_READ | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        let mut enc = device.create_command_encoder(&wgpu::CommandEncoderDescriptor { label: None });
        enc.copy_buffer_to_buffer(b, offset, &rb, 0, size);
        queue.submit(Some(enc.finish()));
        let s = rb.slice(..);
        let (t, r) = std::sync::mpsc::channel();
        s.map_async(wgpu::MapMode::Read, move |res| {
            t.send(res).unwrap();
        });
        let _ = device.poll(wgpu::PollType::wait_indefinitely());
        r.recv().unwrap().unwrap_or_else(|e| { eprintln!("mine_8b: map: {e}"); std::process::exit(1); });
        let out = s.get_mapped_range().expect("buffer map").to_vec();
        drop(s.get_mapped_range().expect("buffer map"));
        rb.unmap();
        out
    }"""
    READBACK_R_NEW = """    // [no-ReBAR compatibility rewrite (net clone only)] fixed-offset readback = alias of readback_at
    fn readback_range(device: &wgpu::Device, queue: &wgpu::Queue, b: &wgpu::Buffer, offset: u64, size: u64) -> Vec<u8> {
        readback_at(device, queue, b, offset, size)
    }"""
    assert READBACK_R_OLD in out, "readback_range pattern missed (clone drift)"
    out = out.replace(READBACK_R_OLD, READBACK_R_NEW)

    # judge-loop fixture helpers with no caller on the net face
    # (sha16/pow_seed serve the base's fixture anchoring and expected-value
    # checks, which the network loop replaces). The frozen base text stays
    # verbatim (judge-loop byte discipline), so the net-only suppression is
    # injected here at assembly, anchored on the unique fn heads — a kernels
    # rename trips the assert loudly instead of silently dropping the allow.
    for fn_head in ["fn sha16(bytes: &[u8]) -> String {",
                    "fn pow_seed(prev: &[u8], miner: &[u8], nonce: u64"]:
        assert out.count(fn_head) == 1, f"allow(dead_code) anchor not unique: {fn_head}"
        out = out.replace(
            fn_head,
            "#[allow(dead_code)] // net variant: fixture-face judge-loop helper, no caller on this face\n"
            + fn_head,
        )

    # clone integrity spot checks: WGSL constants and key judge-loop fns in place.
    # Verify-then-write: every probe below runs BEFORE the product lands on
    # disk — a tripped assert must never leave a broken (or leaking) miner
    # source in the tree for the next cargo build to consume.
    for probe in ["fn rne_f64", "fn pow_seed(", "fn chacha20_block(", "fn draws_bytes(",
                  "fn smp1_rne_shift", "fn sampler(", "fn consume(", "embed_x0 = |",
                  "vidi/mainnet/v0/pow/seed/v1", "vidi/mainnet/v0/draws/v1", "vidi/mainnet/v0/fx/v1|"]:
        assert probe in out, f"clone integrity: {probe} missing"
    # frozen norma domain strings must not appear in the new network-loop segment
    tail_pos = out.find("Network loop (mine_8b_net new segment")
    # the sentinel itself is part of the contract: without this assert a
    # reworded tail banner makes find() return -1 and the leak scan becomes
    # vacuously green (searching from the last character finds nothing,
    # always)
    assert tail_pos != -1, "tail segment sentinel missing — the norma-leak scan would be vacuous"
    assert out.find('update(b"norma', tail_pos) == -1, "norma domain update leaked into new segment"
    # hygiene: no private archive paths anywhere in the generated product.
    # Structural form: the product is English/ASCII-only Rust source, so ANY
    # CJK-family code point is a leak by construction — stronger than
    # banning specific directory names, and this generator file (public tree
    # itself) carries no literal or escaped internal names to do it. The
    # scan covers the whole CJK family plus Cyrillic (kana U+3040-30FF,
    # hangul U+AC00-D7AF, ext-A U+3400-4DBF, compat ideographs U+F900-FAFF);
    # Greek stays allowed (Σ and friends are legitimate in the source).
    for ch in out:
        o = ord(ch)
        if (0x3000 <= o <= 0x303F or 0x3040 <= o <= 0x30FF
                or 0x3400 <= o <= 0x4DBF or 0x4E00 <= o <= 0x9FFF
                or 0xAC00 <= o <= 0xD7AF or 0xF900 <= o <= 0xFAFF
                or 0x0400 <= o <= 0x04FF or 0xFF00 <= o <= 0xFFEF):
            raise AssertionError(
                "non-ASCII/CJK (internal path or note) leaked into generated product")
    for banned in ["." + "local/", "E:\\git" "hub_project", "git" "hub_project"]:
        assert banned not in out, f"internal path leaked: {banned}"
    # hygiene: no absolute machine paths (Windows drive letters, POSIX homes).
    # URL schemes are masked first — "https://" contains "s://" which the
    # bare drive-letter pattern misreads as a machine path and the first
    # documented URL would brick the generator with a wrong diagnosis.
    out_paths = out.replace("://", "/SLASH/")
    assert not re.search(r"[A-Za-z]:[\\/]{1,2}[A-Za-z0-9_]", out_paths), \
        "absolute machine path leaked into generated product"
    assert "/home/" not in out and "/Users/" not in out, \
        "absolute machine path leaked into generated product"

    # all gates green — only now does the product land on disk. Bytes, not
    # text: write_text translated line endings per platform (CRLF on Windows,
    # LF elsewhere), so the same inputs produced different product bytes per
    # OS and a cross-machine regeneration diff was meaningless. LF is pinned.
    out = out.replace("\r\n", "\n")
    OUT.write_bytes(out.encode("utf-8"))
    print(f"mine_8b_net.rs generated: {len(out.splitlines())} lines")
    print("clone integrity: all probes in place; domain substitution + hygiene checks passed")


if __name__ == "__main__":
    main()
