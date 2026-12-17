//! verify_envelope — CPU oracle for delegation envelopes (sm_89/sm_86 divergence adjudicator).
//! =========================================================================
//! Rebuilds the vidi-kernels-ref Engine from a dist pack (expected/pack/*.w8.bin
//! + *.s.bin faces, the same files kernels-cuda Forward::load consumes) and
//! recomputes a delegation envelope exactly as the miner verify face does
//! (mine_8b_net.rs :3538-3572): prompt_from_seed -> draws_bytes -> 4-step
//! sampled forward -> toks + logits_digest. The ref engine is the P0/oracle
//! semantic anchor, so the printed toks are the SPEC answer:
//!   ref toks == on-chain (221-leg) toks  => the 4090 CUDA path deviates
//!   ref toks != on-chain toks            => deeper (221 deviates too)
//!
//! Usage:
//!   verify_envelope --pack <dist-pack-dir> --u4dir <u4-mining-dir> \
//!                   --seed <64-hex> [--expect 14,31305,100,48749]
//!
//! CPU-only: zero CUDA/wgpu involvement, safe beside a running miner.

use sha2::{Digest, Sha256};
use std::collections::BTreeMap;
use std::path::{Path, PathBuf};

// ---- copied verbatim from mine_8b_net.rs (provenance: the SMP1/DRAW1 probes;
//      rne_* keep the probe names) ------------------------------------------

fn smp1_rne_shift(x: i64, shift: i32) -> i64 {
    if shift == 0 { return x; }
    if shift < 0 { return x << (-shift); }
    let q = x >> shift;
    let r = x - (q << shift);
    let half = 1i64 << (shift - 1);
    let up = (r > half) | ((r == half) & ((q & 1) == 1));
    q + up as i64
}

fn smp1_rne_div(a: i64, b: i64) -> i64 {
    let q = a.div_euclid(b);
    let r = a - q * b;
    let twice = r * 2;
    let up = (twice > b) | ((twice == b) & ((q & 1) == 1));
    q + up as i64
}

fn fx_exp2_neg(x_q: &[i64], q_in: i32, q_out: i32, chain: &[i64]) -> Vec<i64> {
    x_q.iter().map(|&xq| {
        let n = (xq >> q_in).clamp(0, 62);
        let frac = xq - (n << q_in);
        let mut out = (1i64 << q_out) >> n;
        for k in 0..q_in as usize {
            let bit = (frac >> (q_in - 1 - k as i32)) & 1;
            if bit == 1 {
                out = smp1_rne_shift(out * chain[k], q_out);
            }
        }
        out.max(0)
    }).collect()
}

fn softmax_fx(v: &[i64], q: i32, big_q: i32, log2e: i64, chain: &[i64]) -> Vec<i64> {
    let m = *v.iter().max().unwrap();
    let t: Vec<i64> = v.iter().map(|&x| smp1_rne_shift((x - m) * log2e, q)).collect();
    let x: Vec<i64> = t.iter().map(|&ti| (-ti).clamp(0, 62 << big_q)).collect();
    let e = fx_exp2_neg(&x, big_q, big_q, chain);
    let s = e.iter().sum::<i64>().max(1);
    e.iter().map(|&ei| smp1_rne_div(ei << q, s)).collect()
}

fn order_desc_tie(v: &[i64]) -> Vec<usize> {
    let mut idx: Vec<usize> = (0..v.len()).collect();
    idx.sort_by(|&a, &b| v[b].cmp(&v[a]).then(a.cmp(&b)));
    idx
}

fn consume(p: &[i64], idx: &[usize], draw: u64, q: i32) -> usize {
    let tot: i64 = p.iter().sum();
    if tot <= 0 { return idx[0]; }
    let u = (draw & ((1u64 << q) - 1)) as i64;
    let mut cs = 0i64;
    let cumsum: Vec<i64> = p.iter().map(|&x| { cs += x; cs }).collect();
    let pick = cumsum.partition_point(|&c| c <= u).min(p.len() - 1);
    idx[pick]
}

fn sampler(logits: &[i64], draw: u64, mul: Option<i64>, shift: Option<i32>,
           top_k: Option<usize>, top_p_q: Option<i64>, q: i32,
           big_q: i32, log2e: i64, chain: &[i64]) -> usize {
    if mul.is_none() {
        let (best, _) = logits.iter().enumerate()
            .max_by(|(i, a), (j, b)| a.cmp(b).then(j.cmp(i))).unwrap();
        return best;
    }
    let (mu, sh) = (mul.unwrap(), shift.unwrap());
    let mut v: Vec<i64> = logits.iter().map(|&x| smp1_rne_shift(x * mu, sh)).collect();
    let mut idx: Vec<usize> = (0..v.len()).collect();
    if let Some(k) = top_k {
        if 0 < k && k < v.len() {
            let order = order_desc_tie(&v);
            let keep = &order[..k];
            v = keep.iter().map(|&i| v[i]).collect();
            idx = keep.to_vec();
        }
    }
    let p = softmax_fx(&v, q, big_q, log2e, chain);
    if let Some(tp) = top_p_q {
        let order = order_desc_tie(&p);
        let mut cs = 0i64;
        let cumsum: Vec<i64> = order.iter().map(|&i| { cs += p[i]; cs }).collect();
        let cut = (cumsum.partition_point(|&c| c < tp) + 1).min(p.len());
        let sel = &order[..cut];
        let psel: Vec<i64> = sel.iter().map(|&i| p[i]).collect();
        let isel: Vec<usize> = sel.iter().map(|&i| idx[i]).collect();
        return consume(&psel, &isel, draw, q);
    }
    consume(&p, &idx, draw, q)
}

fn isqrt_host(n: i64) -> i64 {
    if n <= 0 { return 0; }
    let mut x = 0i64;
    let mut bit = 1i64 << 62;
    while bit > n { bit >>= 2; }
    let mut rem = n;
    while bit != 0 {
        let t = x + bit;
        if rem >= t {
            rem -= t;
            x = (x >> 1) + bit;
        } else {
            x >>= 1;
        }
        bit >>= 2;
    }
    x
}

fn sqrt_chain_host() -> Vec<i64> {
    let mut v = 1i64 << 29; // 0.5 in Q30
    let mut chain = Vec::new();
    for _ in 0..30 {
        v = isqrt_host(v << 30);
        chain.push(v);
    }
    chain
}

/// DRAW1 reconciled (chacha20_block + draws_bytes copied verbatim).
fn chacha20_block(key: &[u8; 32], nonce: &[u8; 12], counter: u32) -> [u8; 64] {
    const C: [u32; 4] = [0x61707865, 0x3320646e, 0x79622d32, 0x6b206574];
    let mut st = [0u32; 16];
    st[0..4].copy_from_slice(&C);
    for i in 0..8 {
        st[4 + i] = u32::from_le_bytes([key[4 * i], key[4 * i + 1], key[4 * i + 2], key[4 * i + 3]]);
    }
    st[12] = counter;
    for i in 0..3 {
        st[13 + i] = u32::from_le_bytes([nonce[4 * i], nonce[4 * i + 1], nonce[4 * i + 2], nonce[4 * i + 3]]);
    }
    let mut x = st;
    macro_rules! qr {
        ($a:expr, $b:expr, $c:expr, $d:expr) => {
            x[$a] = x[$a].wrapping_add(x[$b]);
            x[$d] = (x[$d] ^ x[$a]).rotate_left(16);
            x[$c] = x[$c].wrapping_add(x[$d]);
            x[$b] = (x[$b] ^ x[$c]).rotate_left(12);
            x[$a] = x[$a].wrapping_add(x[$b]);
            x[$d] = (x[$d] ^ x[$a]).rotate_left(8);
            x[$c] = x[$c].wrapping_add(x[$d]);
            x[$b] = (x[$b] ^ x[$c]).rotate_left(7);
        };
    }
    for _ in 0..10 {
        qr!(0, 4, 8, 12);
        qr!(1, 5, 9, 13);
        qr!(2, 6, 10, 14);
        qr!(3, 7, 11, 15);
        qr!(0, 5, 10, 15);
        qr!(1, 6, 11, 12);
        qr!(2, 7, 8, 13);
        qr!(3, 4, 9, 14);
    }
    let mut out = [0u8; 64];
    for i in 0..16 {
        out[4 * i..4 * i + 4].copy_from_slice(&x[i].wrapping_add(st[i]).to_le_bytes());
    }
    out
}

fn draws_bytes(seed: &[u8], n: usize, domain: &[u8]) -> Vec<u8> {
    let mut h = Sha256::new();
    h.update(domain);
    h.update(b"|key|");
    h.update(seed);
    let k: [u8; 32] = h.finalize().into();
    let mut h = Sha256::new();
    h.update(domain);
    h.update(b"|nonce|");
    h.update(seed);
    let nz_full = h.finalize();
    let mut nz = [0u8; 12];
    nz.copy_from_slice(&nz_full[..12]);
    let mut buf = Vec::with_capacity(n * 8);
    let mut ctr: u32 = 0;
    while buf.len() < n * 8 {
        buf.extend_from_slice(&chacha20_block(&k, &nz, ctr));
        ctr += 1;
    }
    buf.truncate(n * 8);
    buf
}

// ---- dist-pack loader (ported from kernels-cuda Forward::load side-load) --

fn try_read(p: &Path) -> Result<Vec<u8>, String> {
    std::fs::read(p).map_err(|e| format!("read {}: {e}", p.display()))
}

fn tensor_shape(
    index: &serde_json::Map<String, serde_json::Value>,
    name: &str,
) -> Result<(usize, usize), String> {
    let e = index
        .get(name)
        .ok_or_else(|| format!("index missing '{name}'"))?;
    let shape = e
        .get("shape")
        .and_then(|s| s.as_array())
        .ok_or_else(|| format!("index '{name}': shape missing"))?;
    if shape.len() != 2 {
        return Err(format!("index '{name}': expected 2-shape, got {}", shape.len()));
    }
    Ok((
        shape[0].as_u64().unwrap_or(0) as usize,
        shape[1].as_u64().unwrap_or(0) as usize,
    ))
}

fn main() {
    let mut pack_dir = PathBuf::new();
    let mut u4dir = PathBuf::new();
    let mut seed_hex = String::new();
    let mut expect: Option<Vec<i64>> = None;
    let mut args = std::env::args().skip(1);
    while let Some(a) = args.next() {
        match a.as_str() {
            "--pack" => pack_dir = PathBuf::from(args.next().unwrap_or_default()),
            "--u4dir" => u4dir = PathBuf::from(args.next().unwrap_or_default()),
            "--seed" => seed_hex = args.next().unwrap_or_default(),
            "--expect" => {
                let s = args.next().unwrap_or_default();
                expect = Some(
                    s.split(',')
                        .map(|x| x.trim().parse::<i64>().expect("expect token"))
                        .collect(),
                );
            }
            other => {
                eprintln!("verify_envelope: unknown arg {other}");
                std::process::exit(2);
            }
        }
    }
    if !pack_dir.as_os_str().is_empty() && u4dir.as_os_str().is_empty() {
        u4dir = pack_dir
            .parent()
            .map(|p| p.join("u4-mining"))
            .unwrap_or_default();
    }
    if pack_dir.as_os_str().is_empty() || seed_hex.is_empty() {
        eprintln!("usage: verify_envelope --pack <dir> --seed <hex> [--u4dir <dir>] [--expect a,b,c,d]");
        std::process::exit(2);
    }
    let seed: [u8; 32] = {
        let b: Vec<u8> = (0..seed_hex.len())
            .step_by(2)
            .map(|i| u8::from_str_radix(&seed_hex[i..i + 2], 16).expect("seed hex"))
            .collect();
        b.try_into().expect("seed must be 32 bytes")
    };

    let man: serde_json::Value = serde_json::from_str(
        &String::from_utf8(try_read(&pack_dir.join("manifest.json")).expect("manifest"))
            .expect("manifest json"),
    )
    .expect("manifest json");

    // ---- dims + pack face (same file faces kernels-cuda loads)
    let cfg = &man["config"];
    let dims = vidi_kernels_ref::engine::Dims {
        h: cfg["h"].as_u64().expect("config.h") as usize,
        l: cfg["l"].as_u64().expect("config.l") as usize,
        nh: cfg["nh"].as_u64().expect("config.nh") as usize,
        kvh: cfg["kvh"].as_u64().expect("config.kvh") as usize,
        hd: cfg["hd"].as_u64().expect("config.hd") as usize,
        rep: cfg["rep"].as_u64().expect("config.rep") as usize,
        vocab: cfg["vocab"].as_u64().expect("config.vocab") as usize,
        inter: cfg["inter"].as_u64().expect("config.inter") as usize,
    };
    let vocab = dims.vocab;

    let index = man["weights"]["index"]
        .as_object()
        .expect("manifest weights.index")
        .clone();
    let tied = man["tied"].as_bool().unwrap_or(false);
    let freqs_q: Vec<i64> = man["freqs_q"]
        .as_array()
        .expect("freqs_q")
        .iter()
        .map(|v| v.as_i64().expect("freqs_q entry"))
        .collect();
    let bits_hex = man["sqrt_hd_bits"].as_str().expect("sqrt_hd_bits");
    let sqrt_hd_bits = u64::from_le_bytes(
        (0..8)
            .map(|i| u8::from_str_radix(&bits_hex[i * 2..i * 2 + 2], 16).expect("sqrt_hd_bits hex"))
            .collect::<Vec<u8>>()
            .try_into()
            .unwrap(),
    );

    let mut tensors: BTreeMap<String, vidi_kernels_ref::pack::TensorQ> = BTreeMap::new();
    let mut gains: BTreeMap<String, Vec<i64>> = BTreeMap::new();
    let mut loaded = 0usize;
    for (name, ent) in &index {
        let sani = name.replace('/', "__");
        let shape = ent["shape"].as_array().expect("shape");
        if shape.len() == 1 {
            // norm-gain face: expected/gains/<sani>.bin = i64 LE array
            let b = try_read(&pack_dir.join(format!("expected/gains/{sani}.bin")))
                .expect("gain file");
            let g: Vec<i64> = b
                .chunks_exact(8)
                .map(|c| i64::from_le_bytes(c.try_into().unwrap()))
                .collect();
            gains.insert(name.clone(), g);
            continue;
        }
        let is_norm = name.ends_with("q_norm.weight")
            || name.ends_with("k_norm.weight")
            || name.ends_with("input_layernorm.weight")
            || name.ends_with("post_attention_layernorm.weight")
            || name == "model.norm.weight";
        if is_norm {
            // norm tensors ride the gains face (same skip rule as kernels-cuda)
            continue;
        }
        let (rows, cols) = tensor_shape(&index, name).expect("tensor shape");
        let w8b = try_read(&pack_dir.join(format!("expected/pack/{sani}.w8.bin")))
            .expect("w8 file");
        let sb = try_read(&pack_dir.join(format!("expected/pack/{sani}.s.bin")))
            .expect("s file");
        if w8b.len() != rows * cols {
            panic!("'{name}': w8 len {} != rows*cols {}", w8b.len(), rows * cols);
        }
        if sb.len() != rows * 8 && sb.len() != 8 {
            panic!("'{name}': s len {} not rows*8 or scalar 8", sb.len());
        }
        let scalar = sb.len() == 8;
        let s: Vec<f64> = sb
            .chunks_exact(8)
            .map(|c| f64::from_le_bytes(c.try_into().unwrap()))
            .collect();
        let w8: Vec<i8> = w8b.iter().map(|&b| b as i8).collect();
        tensors.insert(
            name.clone(),
            vidi_kernels_ref::pack::TensorQ {
                rows,
                cols,
                kind: if scalar {
                    vidi_kernels_ref::pack::ScaleKind::Scalar
                } else {
                    vidi_kernels_ref::pack::ScaleKind::Row
                },
                w8,
                s,
            },
        );
        loaded += 1;
        if loaded % 12 == 0 {
            eprintln!("verify_envelope: loaded {loaded} tensors...");
        }
    }
    let lm_key = if tied {
        "model.embed_tokens.weight".to_string()
    } else {
        "lm_head.weight".to_string()
    };
    if !tensors.contains_key(&lm_key) {
        panic!("pack missing resolved lm_key '{lm_key}'");
    }
    if !gains.contains_key("model.norm.weight") {
        panic!("pack missing model.norm.weight gain");
    }
    eprintln!("verify_envelope: tensors={loaded} gains={} lm={lm_key}", gains.len());

    let pack = vidi_kernels_ref::pack::Pack {
        tensors,
        gains,
        freqs_q,
        sqrt_hd_bits,
        lm_key,
        tied,
    };
    let eng = vidi_kernels_ref::engine::Engine::new(&pack, dims);

    // ---- sampler params from the u4 fixtures (mine_8b_net.rs :1579-1595)
    let mfix: serde_json::Value = serde_json::from_str(
        &String::from_utf8(try_read(&u4dir.join("fixtures.json")).expect("fixtures"))
            .expect("fixtures json"),
    )
    .expect("fixtures json");
    let top_k = mfix["global"]["top_k"].as_u64().expect("top_k") as usize;
    let t_mul = mfix["global"]["temperature_ms"][0].as_i64().expect("t_mul");
    let t_shift = mfix["global"]["temperature_ms"][1].as_i64().expect("t_shift") as i32;
    let act_q = mfix["constants"]["ACT_Q"].as_i64().expect("ACT_Q") as i32;
    let big_q = mfix["constants"]["Q"].as_i64().expect("Q") as i32;
    let log2e_v = mfix["constants"]["LOG2E"].as_i64().expect("LOG2E");
    let chain = sqrt_chain_host();

    // ---- the verify-job recompute (mine_8b_net.rs :3538-3561 verbatim)
    let prompt = pow2_pcg64::prompt_from_seed(&seed, vocab as u64, 384);
    let dr = draws_bytes(&seed, 4, b"vidi/mainnet/v0/draws/v1");
    let mut seq: Vec<i64> = prompt;
    let mut toks: Vec<i64> = Vec::new();
    let mut logits_digest = String::new();
    for step in 0..(4 + 1) {
        let n = seq.len();
        eprintln!("verify_envelope: step {step} n={n} (prefill/forward...)");
        let t0 = std::time::Instant::now();
        let (_tape, lg_all) = eng.forward(&seq).expect("ref forward");
        eprintln!("verify_envelope: step {step} done in {:.1}s", t0.elapsed().as_secs_f64());
        let row_off: usize = (n - 1) * vocab;
        let last_row: Vec<i64> = lg_all[row_off..row_off + vocab].to_vec();
        if step == 4 {
            logits_digest = vidi_kernels_ref::digest::logits_digest(&lg_all, n, vocab);
        }
        if step < 4 {
            let draw_u = u64::from_le_bytes(dr[step * 8..step * 8 + 8].try_into().unwrap());
            let tok = sampler(
                &last_row,
                draw_u,
                Some(t_mul),
                Some(t_shift),
                Some(top_k),
                None,
                act_q,
                big_q,
                log2e_v,
                &chain,
            );
            toks.push(tok as i64);
            seq.push(tok as i64);
        }
    }

    println!("seed={seed_hex}");
    println!("toks={:?}", toks);
    println!("logits_digest={logits_digest}");
    match expect {
        Some(e) => {
            if e == toks {
                println!("VERDICT: ref toks == expected (on-chain canonical) — the deviating leg is NOT this math");
            } else {
                println!("VERDICT: ref toks != expected — the deviating leg IS this math family");
                println!("  expected={e:?}");
            }
        }
        None => println!("(no --expect given; compare manually)"),
    }
}
