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
  [header] + mine_8b.rs lines 2..=1417 (judge loop verbatim: WGSL / kernels /
  pipeline primitives / pow_seed / chacha20 / draws_bytes / SMP1 sampler
  family) + main() opening clone segment (manifest / gains / embed constants /
  fx constants gate / device / pipelines / buffers / stage wrappers,
  fixture-only lines excluded) + tail (network loop + forward closure +
  domain-string substitution notes).

Excluded lines (fixture-only, not needed by the network loop):
  1446-1458  fixture_ids / exp_tape / exp_logits_full (U4 anchors, skips the
             471MB logits.bin read)
  1465       prompts.bin read (net prompts all come from pow2)
  1484-1494  M8_OUT / units load / units print

Rewritten lines (only 2, path configuration):
  1419  pack dir      -> TN_PACK_DIR env (fallback points into vidi-kernels
                         vectors via a monorepo-relative path)
  1461  fixtures dir  -> TN_U4DIR env (same scheme)

Boundary asserts guard against judge-loop line drift before cloning.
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
//! the frozen judge-loop base mine_8b.rs (vidi-kernels repo) — lines 2..=1417 verbatim +
//! selected clones from the opening of main(), domain-string substitutions annotated case
//! by case in the tail segment, the frozen base itself unmodified. Environment variables:
//! TN_PACK_DIR / TN_U4DIR / TN_NODE_RPC / TN_MINER_RPC / TN_MINER_ID / TN_KEY /
//! TN_STOP_FILE.]
"""

def main() -> None:
    lines = SRC.read_text(encoding="utf-8").splitlines(keepends=True)
    tail = TAIL.read_text(encoding="utf-8")

    def seg(a: int, b: int) -> str:
        return "".join(lines[a - 1 : b])  # 1-indexed inclusive

    # boundary asserts (protect against judge-loop line drift before cloning)
    assert lines[1417].startswith("fn main()"), f"line 1418 = {lines[1417]!r}"
    assert lines[1229].startswith("fn pow_seed"), f"line 1230 = {lines[1229]!r}"
    assert lines[1374].startswith("fn sampler"), f"line 1375 = {lines[1374]!r}"
    assert lines[1415].rstrip() == "}", f"line 1416 = {lines[1415]!r}"
    assert "let dir = PathBuf" in lines[1418], f"line 1419 = {lines[1418]!r}"
    assert "u4dir" in lines[1460], f"line 1461 = {lines[1460]!r}"
    assert "prompts_bin = read" in lines[1464], f"line 1465 = {lines[1464]!r}"
    assert "out_path" in lines[1483], f"line 1484 = {lines[1483]!r}"
    assert lines[1494].strip().startswith("// ---- constants"), f"line 1495 = {lines[1494]!r}"
    assert "let mut x0_bytes" in lines[1879], f"line 1880 = {lines[1879]!r}"  # 34zP16: +9 (wgpu-30 host-API lines upstream)
    assert "log2e_b" in lines[1985], f"line 1986 = {lines[1985]!r}"  # 34zP16: +9

    # rewrite 1419 (pack dir) and 1461 (fixtures dir) as env-configurable,
    # with monorepo-relative fallbacks resolvable from this crate's manifest
    line_1419 = lines[1418].replace(
        'let dir = PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../../vectors/p0-8b");',
        'let dir = PathBuf::from(std::env::var("TN_PACK_DIR")\n'
        '        .unwrap_or_else(|_| format!("{}/../../../vidi-kernels/vectors/p0-8b", env!("CARGO_MANIFEST_DIR"))));',
    )
    assert line_1419 != lines[1418], "1419 rewrite missed"
    line_1461 = lines[1460].replace(
        'let u4dir = PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../../vectors/u4-mining");',
        'let u4dir = PathBuf::from(std::env::var("TN_U4DIR")\n'
        '        .unwrap_or_else(|_| format!("{}/../../../vidi-kernels/vectors/u4-mining", env!("CARGO_MANIFEST_DIR"))));',
    )
    assert line_1461 != lines[1460], "1461 rewrite missed"

    parts = [
        HEADER,
        seg(2, 1417),                      # doc tail line + WGSL/judge loop verbatim (skips original line 1)
        "fn main() {\n",
        line_1419,
        seg(1420, 1445),                   # manifest/config/gains/w8/s
        seg(1459, 1460),                   # u4dir comment context
        line_1461,
        seg(1462, 1464),                   # mfix parse
        seg(1466, 1483),                   # constants -> max_n
        seg(1495, 1986),                   # constants/device/pipelines/buffers/stage wrappers (through log2e_b)  # 34zP16: end +9
        tail,
    ]
    out = "".join(parts)
    # Source-of-truth back-port (dispatcher ruling 2026-11-28, batch 34z-37):
    # the --print-pk ops face was hand-added to the PRODUCT in batch 34z-40
    # (commit 0300390) and the generator was never updated, so re-running the
    # generator silently dropped it. It lives in the cloned main() opening
    # region (between the judge loop and the main body), which the tail cannot
    # express - so it is injected here, the same post-assembly mechanism as the
    # 221 rewrite below. The anchor must occur exactly once: a kernels change
    # that moves "fn main() {" trips this assert (it is the sentinel).
    PRINT_PK_BLOCK = """    // 34z-40: --print-pk ops face — load TN_KEY, print the ML-DSA-87 public
    // key hex + address, exit 0. Runs BEFORE any pack/model initialization
    // (key derivation needs none of it). The 34z-40 verify-map upgrade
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
    out = out.replace("fn main() {\n", "fn main() {\n" + PRINT_PK_BLOCK, 1)
    # 221 no-ReBAR compatibility rewrite (net clone only; frozen base untouched):
    # mapped_at_creation on huge buffers needs resizable-BAR headroom (221 = BAR
    # 256MB), so staging is driven with explicit MAP_WRITE staging + queue writes;
    # the bytes entering VRAM stay bit-identical, forward semantics unchanged.
    STORAGE_BUF_OLD = """    fn storage_buf(device: &wgpu::Device, bytes: &[u8], extra: wgpu::BufferUsages) -> wgpu::Buffer {
        let b = device.create_buffer(&wgpu::BufferDescriptor {
            label: None,
            size: (bytes.len() as u64).max(4),
            usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_DST | extra,
            mapped_at_creation: true,
        });
        if !bytes.is_empty() {
            b.slice(0..bytes.len() as u64).get_mapped_range_mut().expect("buffer map").copy_from_slice(bytes); // 34zP16: wgpu 29+ write views are WriteOnly - map the sub-range instead
        }
        b.unmap();
        b
    }"""
    STORAGE_BUF_NEW = """    // [221 no-ReBAR compatibility rewrite v5 (net clone only)] write_buffer's internal staging
    // lands in BAR1 by gpu-alloc preference (256MB total / ~29MB free; under dwm churn even 4MB
    // can be momentarily short -> unrecoverable hard panic). Switch to explicit MAP staging: a
    // 4MB MAP_WRITE buffer with map_async + memcpy + unmap + copy_buffer_to_buffer + a Wait
    // submit; map failure is recoverable inside the callback (5 retries). The bytes entering
    // VRAM stay bit-identical; forward semantics unchanged.
    let bar1_write = |device: &wgpu::Device, queue: &wgpu::Queue, target: &wgpu::Buffer, offset: u64, chunk: &[u8]| {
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
                s.get_mapped_range_mut().expect("buffer map").copy_from_slice(chunk); // 34zP16: view covers exactly the mapped sub-range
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
        r.recv().unwrap().expect("map");
        let out = s.get_mapped_range().expect("buffer map").to_vec();
        drop(s.get_mapped_range().expect("buffer map"));
        rb.unmap();
        out
    }"""
    READBACK_NEW = """    // [221 no-ReBAR compatibility rewrite v7 (net clone only)] adaptive chunked readback:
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
            let mut mapped = false;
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
                    mapped = true;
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
            let _ = mapped;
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
        r.recv().unwrap().expect("map");
        let out = s.get_mapped_range().expect("buffer map").to_vec();
        drop(s.get_mapped_range().expect("buffer map"));
        rb.unmap();
        out
    }"""
    READBACK_R_NEW = """    // [221 no-ReBAR compatibility rewrite (net clone only)] fixed-offset readback = alias of readback_at
    fn readback_range(device: &wgpu::Device, queue: &wgpu::Queue, b: &wgpu::Buffer, offset: u64, size: u64) -> Vec<u8> {
        readback_at(device, queue, b, offset, size)
    }"""
    assert READBACK_R_OLD in out, "readback_range pattern missed (clone drift)"
    out = out.replace(READBACK_R_OLD, READBACK_R_NEW)

    OUT.write_text(out, encoding="utf-8")
    print(f"mine_8b_net.rs generated: {len(out.splitlines())} lines")
    # clone integrity spot checks: WGSL constants and key judge-loop fns in place
    for probe in ["fn rne_f64", "fn pow_seed(", "fn chacha20_block(", "fn draws_bytes(",
                  "fn smp1_rne_shift", "fn sampler(", "fn consume(", "let mut embed_x0",
                  "vidi/test/v0/pow/seed/v1", "vidi/test/v0/draws/v1", "vidi/test/v0/fx/v1|"]:
        assert probe in out, f"clone integrity: {probe} missing"
    # frozen norma domain strings must not appear in the new network-loop segment
    tail_pos = out.find("Network loop (mine_8b_net new segment")
    assert out.find('update(b"norma', tail_pos) == -1, "norma domain update leaked into new segment"
    # hygiene: no internal archive paths anywhere in the generated product.
    # Structural form: the product is English/ASCII-only Rust source, so ANY
    # CJK / fullwidth code point is a leak by construction — stronger than
    # banning specific directory names, and this generator file (public tree
    # itself) carries no literal or escaped internal names to do it.
    for ch in out:
        o = ord(ch)
        if 0x3000 <= o <= 0x303F or 0x4E00 <= o <= 0x9FFF or 0xFF00 <= o <= 0xFFEF:
            raise AssertionError(
                "non-ASCII/CJK (internal path or note) leaked into generated product")
    for banned in ["." + "local/", "E:\\git" "hub_project", "git" "hub_project"]:
        assert banned not in out, f"internal path leaked: {banned}"
    # hygiene: no absolute machine paths (Windows drive letters, POSIX homes)
    assert not re.search(r"[A-Za-z]:[\\/]{1,2}[A-Za-z0-9_]", out), \
        "absolute machine path leaked into generated product"
    assert "/home/" not in out and "/Users/" not in out, \
        "absolute machine path leaked into generated product"
    print("clone integrity: all probes in place; domain substitution + hygiene checks passed")


if __name__ == "__main__":
    main()
