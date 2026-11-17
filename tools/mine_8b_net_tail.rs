
    // =========================================================================
    // ===== Network loop (mine_8b_net new segment; clone discipline: see gen_mine_8b_net.py in the same tools/ directory) =====
    // Judge-loop semantics = the cloned segment above, verbatim (sampler/consume/draws_bytes/
    // chacha20_block/embed_x0/q16/gemm/layer loop); only the domain-string substitutions below
    // apply (annotated case by case):
    //   pow_seed:      b"norma/pow/seed/v1" -> b"vidi/test/v0/pow/seed/v1" (pow_seed_test_net)
    //   draws domain:  b"norma/draws/v1"    -> b"vidi/test/v0/draws/v1"   (call sites)
    //   fx prefix:     b"norma/fx/v1|"      -> b"vidi/test/v0/fx/v1|"     (logits/pow, two places)
    //   pow tag:       b"norma/pow/v1|"     -> b"vidi/test/v0/pow/v1|"    (tag assembly site)
    // Prompt generation = pow2-pcg64::prompt_from_seed (G1 gate 110/110 bit-exact; PCG64 ported to Rust).
    // =========================================================================
    use std::io::Write as _;
    use std::io::BufRead as _;

    /// [Domain-string substitution note] mine_8b.rs:1230 `pow_seed` wrapped in its testnet form:
    /// domain string b"norma/pow/seed/v1" -> b"vidi/test/v0/pow/seed/v1", everything else verbatim.
    /// Kept for the generator's clone-integrity probe (the substituted domain string lives here);
    /// v0.3 block seeds derive through tnet-core's pow_seed_v03 (envelope binding) instead.
    #[allow(dead_code)]
    fn pow_seed_test_net(prev: &[u8], miner: &[u8], nonce: u64, height: u64) -> [u8; 32] {
        let mut h = Sha256::new();
        h.update(b"vidi/test/v0/pow/seed/v1");
        h.update(prev);
        h.update(miner);
        h.update(nonce.to_le_bytes());
        h.update(&[0u8; 32]); // tx_root (v0 has no txs)
        h.update(height.to_le_bytes());
        h.finalize().into()
    }

    fn host_name() -> String {
        std::env::var("TN_MINER_ID")
            .or_else(|_| std::env::var("COMPUTERNAME"))
            .or_else(|_| std::env::var("HOSTNAME"))
            .unwrap_or_else(|_| "unknown".into())
    }

    // v0.2: miner key (TN_KEY -> 4896B private-key file; generated automatically if missing)
    let key_path = std::path::PathBuf::from(
        std::env::var("TN_KEY").unwrap_or_else(|_| "miner.key".into()),
    );
    let (miner_sk, miner_pk_bytes, miner_hex32, _addr_v1) = if key_path.exists() {
        if let Err(e) = tnet_core::keys::sk_permissions_ok(&key_path) {
            eprintln!("M8NET FATAL: {e}");
            std::process::exit(4);
        }
        let sk = tnet_core::keys::sk_load(&key_path).expect("failed to load miner key");
        let (addr_v1, pk) = tnet_core::keys::addr_of_sk(&sk).expect("failed to parse private key");
        let h = Sha256::digest(&pk);
        let m32: String = h.iter().take(32).map(|b| format!("{b:02x}")).collect();
        (sk, pk, m32, addr_v1)
    } else {
        let seed = tnet_core::keys::seed_random();
        let seed32: [u8; 32] = seed.try_into().expect("seed length");
        let (sk, pk) = tnet_core::keys::keypair_from_seed(&seed32);
        tnet_core::keys::bytes_save(&key_path, &sk).expect("failed to write miner key");
        let (addr_v1, pk) = tnet_core::keys::addr_of_sk(&sk).expect("failed to parse private key");
        let h = Sha256::digest(&pk);
        let m32: String = h.iter().take(32).map(|b| format!("{b:02x}")).collect();
        (sk, pk, m32, addr_v1)
    };
    let miner_pk_hex = hexs(&miner_pk_bytes);
    // v0.3: the header's miner field is the 33-byte address (ver byte + pk hash)
    let miner_addr: [u8; 33] = tnet_core::v03::addr_bytes_of_pk(&miner_pk_bytes);
    let miner_id: [u8; 32] = {
        let mut a = [0u8; 32];
        for i in 0..32 {
            a[i] = u8::from_str_radix(&miner_hex32[i * 2..i * 2 + 2], 16).unwrap();
        }
        a
    };

    let node_rpc = std::env::var("TN_NODE_RPC").unwrap_or_else(|_| "127.0.0.1:9111".into());
    let miner_rpc_listen =
        std::env::var("TN_MINER_RPC").unwrap_or_else(|_| "127.0.0.1:9121".into());
    let miner_hex: String = miner_hex32.clone();
    println!("M8NET miner={miner_hex}(v1:{_addr_v1}) node={node_rpc} host={}", host_name());

    // untied lm weight-name resolution, fail-closed (mine_8b.rs:2287 semantics; tied -> embed / untied -> lm_head.weight)
    let lm_wname: &'static str = if man["tied"].as_bool().unwrap_or(false) {
        "model.embed_tokens.weight"
    } else {
        "lm_head.weight"
    };

    // ---- verify RPC service thread (when the node accepts a remote block it asks this miner
    // for a full local-GPU recomputation; core of the G4 gate). Jobs are queued and handled in
    // the main loop's GPU idle windows (12G single-context discipline: mining and verification
    // run serially).
    let (job_tx, job_rx) = std::sync::mpsc::channel::<(
        [u8; 32],
        u64,
        u64,
        [u8; 33],
        std::sync::mpsc::Sender<String>,
    )>();
    {
        let l = std::net::TcpListener::bind(&miner_rpc_listen).expect("bind miner verify rpc");
        std::thread::spawn(move || {
            for st in l.incoming() {
                let Ok(s) = st else { continue };
                let job_tx = job_tx.clone();
                std::thread::spawn(move || {
                    // Every failure path answers {"vr":{"ok":false,"err":..}} — a
                    // silent drop makes "bad request" and "server dead"
                    // indistinguishable on the node side (v0.3 lesson: the 33B
                    // miner address used to be length-checked against 32 and the
                    // handler just returned, so the node read an empty line).
                    let fail = |w: &mut std::net::TcpStream, err: &str| {
                        let resp = serde_json::json!({"vr": {"ok": false, "err": err,
                            "toks": null, "logits_digest": null, "pow_digest": null,
                            "prompt_sha": null}});
                        let _ = w.write_all(format!("{resp}\n").as_bytes());
                    };
                    let mut w = match s.try_clone() {
                        Ok(w) => w,
                        Err(e) => {
                            eprintln!("M8NET verify: stream clone failed: {e}");
                            return; // no handle to answer on — the one allowed silent exit
                        }
                    };
                    let mut r = std::io::BufReader::new(s);
                    let mut line = String::new();
                    if r.read_line(&mut line).unwrap_or(0) == 0 {
                        fail(&mut w, "empty request line");
                        return;
                    }
                    let v: serde_json::Value = match serde_json::from_str(line.trim()) {
                        Ok(v) => v,
                        Err(e) => {
                            fail(&mut w, &format!("bad json: {e}"));
                            return;
                        }
                    };
                    let Some(vin) = v.get("verify") else {
                        fail(&mut w, "missing verify key");
                        return;
                    };
                    let seed_b = hexb_v(vin["seed"].as_str().unwrap_or(""));
                    let miner_b = hexb_v(vin["miner"].as_str().unwrap_or(""));
                    // v0.3 addresses are 33 bytes (ver byte + 32); seeds stay 32
                    if seed_b.len() != 32 || miner_b.len() != 33 {
                        fail(&mut w, &format!(
                            "field length: seed {}B / miner {}B (want 32/33)",
                            seed_b.len(),
                            miner_b.len()
                        ));
                        return;
                    }
                    let mut seed_a = [0u8; 32];
                    seed_a.copy_from_slice(&seed_b);
                    let mut miner_a = [0u8; 33];
                    miner_a.copy_from_slice(&miner_b);
                    let (back, rx) = std::sync::mpsc::channel::<String>();
                    let _ = job_tx.send((
                        seed_a,
                        vin["nonce"].as_u64().unwrap_or(0),
                        vin["height"].as_u64().unwrap_or(0),
                        miner_a,
                        back,
                    ));
                    match rx.recv_timeout(std::time::Duration::from_secs(590)) {
                        Ok(resp) => {
                            let _ = w.write_all(resp.as_bytes());
                        }
                        Err(_) => fail(&mut w, "verify job timed out"),
                    }
                });
            }
        });
    }

    // ---- backend selection (B1b-2): wgsl is the default and the live-network
    // behavior; cuda is an explicit requirement (startup KAT gate, NO silent
    // fallback); auto is the only spelling allowed to fall back to wgsl (with
    // a loud WARN). Sampling/RNG/digests stay on the shared CPU path.
    #[derive(Clone, Copy, PartialEq, Eq, Debug)]
    enum Backend { Wgsl, Cuda, Auto }
    let flag_backend: Option<Backend> = (|| {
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
    })();
    #[cfg(feature = "cuda")]
    let (backend, mut cuda_fwd): (Backend, Option<kernels_cuda::Forward>) = match flag_backend {
        None | Some(Backend::Wgsl) => (Backend::Wgsl, None),
        Some(want) => match kernels_cuda::kat_gemm() {
            Err(e) if want == Backend::Auto => {
                eprintln!("M8NET WARN: CUDA startup KAT failed ({e}); --backend auto falls back to WGSL");
                (Backend::Wgsl, None)
            }
            Err(e) => {
                eprintln!("M8NET FATAL: CUDA startup KAT failed: {e} (fail-closed; --backend cuda never falls back)");
                std::process::exit(3);
            }
            Ok(digest) => {
                println!("M8NET CUDA startup KAT ok (digest {digest})");
                let n_tok = man["n_tokens"].as_u64().unwrap_or(0) as usize;
                match kernels_cuda::Forward::load(&dir, n_tok) {
                    Ok(f) => (want, Some(f)),
                    Err(e) if want == Backend::Auto => {
                        eprintln!("M8NET WARN: CUDA Forward load failed ({e}); --backend auto falls back to WGSL");
                        (Backend::Wgsl, None)
                    }
                    Err(e) => {
                        eprintln!("M8NET FATAL: CUDA Forward load failed: {e}");
                        std::process::exit(3);
                    }
                }
            }
        },
    };
    #[cfg(not(feature = "cuda"))]
    let backend: Backend = match flag_backend {
        None | Some(Backend::Wgsl) => Backend::Wgsl,
        Some(_) => {
            eprintln!("M8NET FATAL: --backend cuda|auto requested but this binary is built without --features cuda (no CUDA toolkit link); refusing to run and refusing to fall back silently");
            std::process::exit(3);
        }
    };
    println!("M8NET backend={backend:?}");

    // ---- per-unit forward closure (cloned-segment layer-loop primitives; mining and full-GPU-recompute verify share the same path)
    let mut forward_unit = |seed: &[u8; 32],
         dr: &[u8],
         prompt: Vec<i64>|
         -> Result<(Vec<i64>, String), String> {
        // CUDA arm (B1b-2): the same judge-loop semantics through the
        // kernels-cuda Forward (int8-resident tensor-core path, bit-exact vs
        // the pack oracle). Digest computation and sampling stay on the
        // shared CPU code (SMP1/DRAW1/DIG1 — one source for both backends).
        // NOTE (B1b-2a): logits() downloads the full n x vocab rows every
        // step; correctness first, the last-row-only fast path lands with the
        // B1b-2b optimization pass.
        #[cfg(feature = "cuda")]
        {
            if let Some(f) = cuda_fwd.as_mut() {
                let mut seq: Vec<i64> = prompt;
                let mut toks: Vec<i64> = Vec::new();
                let mut logits_digest = String::new();
                for step in 0..(4 + 1) {
                    let n = seq.len();
                    f.set_ids(&seq).map_err(|e| format!("cuda set_ids: {e}"))?;
                    let lg_all: Vec<i64> = f.logits();
                    let row_off: usize = (n - 1) * vocab;
                    let last_row: Vec<i64> = lg_all[row_off..row_off + vocab].to_vec();
                    if step == 4 {
                        let mut hh = Sha256::new();
                        hh.update(b"vidi/test/v0/fx/v1|"); // [domain-string substitution note] same fx face as the wgsl arm
                        hh.update(b"logits");
                        hh.update(b"|");
                        hh.update(b"int64");
                        hh.update(b"|");
                        hh.update(format!("(1, {n}, {vocab})").as_bytes());
                        hh.update(b"|");
                        for v in &lg_all {
                            hh.update(&v.to_le_bytes());
                        }
                        hh.update(b";");
                        logits_digest = hh.finalize().iter().map(|b| format!("{b:02x}")).collect();
                    }
                    if step < 4 {
                        let draw_u = u64::from_le_bytes(dr[step * 8..step * 8 + 8].try_into().unwrap());
                        let tok = sampler(&last_row, draw_u, Some(t_mul), Some(t_shift), Some(top_k), None,
                                          act_q, big_q, log2e_v, &chain);
                        toks.push(tok as i64);
                        seq.push(tok as i64);
                    }
                }
                return Ok((toks, logits_digest));
            }
        }
        let mut seq: Vec<i64> = prompt;
        let mut toks: Vec<i64> = Vec::new();
        let mut logits_digest = String::new();
        for step in 0..(4 + 1) {
            let n = seq.len(); // shadows n_run (384..388); applies to the cloned-segment layer loop
            embed_x0(&seq, &mut x0_bytes);
            // [221 no-ReBAR compatibility v5] x0 (12.7MB) goes through bar1_write (MAP staging + retries)
            const EMB_CHUNK: usize = 4 * 1024 * 1024;
            for (i, chunk) in x0_bytes.chunks(EMB_CHUNK).enumerate() {
                bar1_write(&device, &queue, &x_b, (i * EMB_CHUNK) as u64, chunk);
            }
            let idb: Vec<u8> = seq.iter().flat_map(|v| (*v as i32).to_le_bytes()).collect();
            queue.write_buffer(&idsb, 0, &idb);
            for li in 0..layers {
                let pfx = format!("model.layers.{li}.");
                {
                    let prm = storage_buf(&device, &u32p(&[n as u32, h_dim as u32, 1, 1]), wgpu::BufferUsages::empty());
                    let gb = gain_bufs.get(&(pfx.clone() + "input_layernorm.weight")).unwrap();
                    if fastgemm { dispatch(&gpu, "norm2", &[&x_b, &x_b, gb, &h_b, &prm], n * 256, 256, 0); } else { dispatch(&gpu, "norm", &[&x_b, &x_b, gb, &h_b, &prm], n, 64, 0); }
                }
                q16(&h_b, n * h_dim, n, h_dim, &a_b, &step_b);
                for (wname, outb, rows) in [
                    (pfx.clone() + "self_attn.q_proj.weight", &q_raw_b, qdim),
                    (pfx.clone() + "self_attn.k_proj.weight", &k_raw_b, kvdim),
                    (pfx.clone() + "self_attn.v_proj.weight", &v_b, kvdim),
                ] {
                    gemm(&a_b, &a_b, n, h_dim, rows, 0, 0, &wname, outb, &dummy_b, &zero_f_b, &zero_f_b, &step_b);
                }
                for (wname, inb, rows, outb) in [
                    (pfx.clone() + "self_attn.q_norm.weight", &q_raw_b, n * nh, &qn_b),
                    (pfx.clone() + "self_attn.k_norm.weight", &k_raw_b, n * kvh, &kn_b),
                ] {
                    let prm = storage_buf(&device, &u32p(&[rows as u32, hd as u32, 0, 1]), wgpu::BufferUsages::empty());
                    let gb = gain_bufs.get(&wname).unwrap();
                    if fastgemm { dispatch(&gpu, "norm2", &[inb, inb, gb, outb, &prm], rows * 256, 256, 0); } else { dispatch(&gpu, "norm", &[inb, inb, gb, outb, &prm], rows, 64, 0); }
                }
                {
                    let cst = storage_buf(&device, &[pi, two_pi, cgain].iter().flat_map(|v| v.to_le_bytes()).collect::<Vec<u8>>(), wgpu::BufferUsages::empty());
                    let prmq = storage_buf(&device, &u32p(&[n as u32, nh as u32, hd as u32, 1]), wgpu::BufferUsages::empty());
                    dispatch2(&gpu, "rope", &[(0, vec![(0u32, &qn_b), (1u32, &q_fx_b), (2u32, &freqs_b), (3u32, &pos_b), (4u32, &prmq), (5u32, &cst)]), (1, vec![(1u32, &atan_b)])], n * nh * (hd / 2), 256);
                    let prmk = storage_buf(&device, &u32p(&[n as u32, kvh as u32, hd as u32, rep as u32]), wgpu::BufferUsages::empty());
                    dispatch2(&gpu, "rope", &[(0, vec![(0u32, &kn_b), (1u32, &k_fx_b), (2u32, &freqs_b), (3u32, &pos_b), (4u32, &prmk), (5u32, &cst)]), (1, vec![(1u32, &atan_b)])], n * nh * (hd / 2), 256);
                }
                q16(&q_fx_b, n * qdim, n, qdim, &qa_b, &qs_b);
                q16(&k_fx_b, n * qdim, n, qdim, &ka_b, &ks_b);
                q16(&v_b, n * kvdim, n, kvdim, &va_b, &vs_b);
                {
                    let scst = storage_buf(&device, &[sqrt_hd, 4096.0f64].iter().flat_map(|v| v.to_le_bytes()).collect::<Vec<u8>>(), wgpu::BufferUsages::empty());
                    if fastgemm && hd == 128 {
                        let qb = n.div_ceil(16);
                        let ntile = nh * qb * qb;
                        let d = (ntile as u32).min(65535);
                        let prm = storage_buf(&device, &u32p(&[n as u32, nh as u32, hd as u32, d, qb as u32]), wgpu::BufferUsages::empty());
                        dispatch(&gpu, "scores2", &[&qa_b, &ka_b, &qs_b, &ks_b, &sc_b, &prm, &scst], d as usize * 256, 256, 0);
                    } else {
                        let prm = storage_buf(&device, &u32p(&[n as u32, nh as u32, hd as u32, kvh as u32]), wgpu::BufferUsages::empty());
                        dispatch(&gpu, "scores", &[&qa_b, &ka_b, &qs_b, &ks_b, &sc_b, &prm, &scst], n * nh * n, 256, 0);
                    }
                }
                {
                    let prm = storage_buf(&device, &u32p(&[n as u32, nh as u32]), wgpu::BufferUsages::empty());
                    if fastgemm { dispatch2(&gpu, "softmax2", &[(0, vec![(0u32, &sc_b), (1u32, &probs_b), (2u32, &prm), (3u32, &log2e_b)]), (1, vec![(0u32, &chain_b)])], n * nh * 256, 256); } else { dispatch2(&gpu, "softmax", &[(0, vec![(0u32, &sc_b), (1u32, &probs_b), (2u32, &prm), (3u32, &log2e_b)]), (1, vec![(0u32, &chain_b)])], n * nh, 64); }
                }
                {
                    let prm = storage_buf(&device, &u32p(&[n as u32, nh as u32, kvh as u32, hd as u32]), wgpu::BufferUsages::empty());
                    dispatch(&gpu, "wsum2", &[&probs_b, &va_b, &attn_b, &prm], n * qdim, 256, 0);
                }
                gemm(&v_b, &attn_b, n, qdim, h_dim, 1, 1, &(pfx.clone() + "self_attn.o_proj.weight"), &dummy_b, &o_out_b, &vs_b, &gain_f_b, &zero_f_b);
                {
                    let prm = storage_buf(&device, &u32p(&[(n * h_dim) as u32]), wgpu::BufferUsages::empty());
                    dispatch(&gpu, "addres", &[&x_b, &o_out_b, &x2_b, &prm], n * h_dim, 256, 0);
                }
                std::mem::swap(&mut x_b, &mut x2_b);
                {
                    let prm = storage_buf(&device, &u32p(&[n as u32, h_dim as u32, 1, 1]), wgpu::BufferUsages::empty());
                    let gb = gain_bufs.get(&(pfx.clone() + "post_attention_layernorm.weight")).unwrap();
                    if fastgemm { dispatch(&gpu, "norm2", &[&x_b, &x_b, gb, &h_b, &prm], n * 256, 256, 0); } else { dispatch(&gpu, "norm", &[&x_b, &x_b, gb, &h_b, &prm], n, 64, 0); }
                }
                q16(&h_b, n * h_dim, n, h_dim, &a_b, &step_b);
                gemm(&a_b, &a_b, n, h_dim, inter, 0, 0, &(pfx.clone() + "mlp.gate_proj.weight"), &g_rawb, &dummy_b, &zero_f_b, &zero_f_b, &step_b);
                gemm(&a_b, &a_b, n, h_dim, inter, 0, 0, &(pfx.clone() + "mlp.up_proj.weight"), &u_rawb, &dummy_b, &zero_f_b, &zero_f_b, &step_b);
                {
                    let prm = storage_buf(&device, &u32p(&[(n * inter) as u32]), wgpu::BufferUsages::empty());
                    dispatch2(&gpu, "silumul", &[(0, vec![(0u32, &g_rawb), (1u32, &u_rawb), (2u32, &act_b), (3u32, &prm), (4u32, &log2e_b)]), (1, vec![(0u32, &chain_b)])], n * inter, 256);
                }
                gemm(&act_b, &act_b, n, inter, h_dim, 2, 1, &(pfx.clone() + "mlp.down_proj.weight"), &dummy_b, &d_outb, &zero_f_b, &gain_f_b, &zero_f_b);
                {
                    let prm = storage_buf(&device, &u32p(&[(n * h_dim) as u32]), wgpu::BufferUsages::empty());
                    dispatch(&gpu, "addres", &[&x_b, &d_outb, &x2_b, &prm], n * h_dim, 256, 0);
                }
                std::mem::swap(&mut x_b, &mut x2_b);
            }
            device.poll(wgpu::Maintain::Wait);
            {
                let prm = storage_buf(&device, &u32p(&[n as u32, h_dim as u32, 1, 1]), wgpu::BufferUsages::empty());
                let gb = gain_bufs.get("model.norm.weight").unwrap();
                if fastgemm { dispatch(&gpu, "norm2", &[&x_b, &x_b, gb, &h_b, &prm], n * 256, 256, 0); } else { dispatch(&gpu, "norm", &[&x_b, &x_b, gb, &h_b, &prm], n, 64, 0); }
                q16(&h_b, n * h_dim, n, h_dim, &a_b, &step_b); // placeholder (lm does not consume step; cloned-segment semantics)
                gemm(&h_b, &h_b, n, h_dim, vocab, 3, 0, lm_wname, &dummy_b, &logits_b, &zero_f_b, &gain_f_b, &zero_f_b);
            }
            let need_full = step == 4;
            let row_off = ((n - 1) * vocab * 8) as u64;
            let last_row: Vec<u8>;
            if need_full {
                // B1b-2b② measurement: split the step-4 cost into PCIe readback
                // vs CPU digest (the digest hashes ALL n x vocab rows — protocol
                // face; if it dominates, the cost is CPU hashing, not GPU work).
                let t_rb = std::time::Instant::now();
                let fb = readback(&device, &queue, &logits_b, (n * vocab * 8) as u64);
                let rb_ms = t_rb.elapsed().as_secs_f64() * 1e3;
                let t_dg = std::time::Instant::now();
                let mut hh = Sha256::new();
                hh.update(b"vidi/test/v0/fx/v1|"); // [domain-string substitution note] norma/fx/v1| -> test
                hh.update(b"logits");
                hh.update(b"|");
                hh.update(b"int64");
                hh.update(b"|");
                hh.update(format!("(1, {n}, {vocab})").as_bytes());
                hh.update(b"|");
                hh.update(&fb);
                hh.update(b";");
                logits_digest = hh.finalize().iter().map(|b| format!("{b:02x}")).collect();
                let dg_ms = t_dg.elapsed().as_secs_f64() * 1e3;
                eprintln!(
                    "M8NET step4 readback={rb_ms:.0}ms digest={dg_ms:.0}ms bytes={}",
                    fb.len()
                );
                last_row = fb[row_off as usize..row_off as usize + vocab * 8].to_vec();
            } else {
                last_row = readback_range(&device, &queue, &logits_b, row_off, (vocab * 8) as u64);
            }
            if step < 4 {
                let lg_row: Vec<i64> = last_row.chunks_exact(8)
                    .map(|c| i64::from_le_bytes(c.try_into().unwrap())).collect();
                let draw_u = u64::from_le_bytes(dr[step * 8..step * 8 + 8].try_into().unwrap());
                let tok = sampler(&lg_row, draw_u, Some(t_mul), Some(t_shift), Some(top_k), None,
                                  act_q, big_q, log2e_v, &chain);
                toks.push(tok as i64);
                seq.push(tok as i64);
            }
        }
        Ok((toks, logits_digest))
    };

    // ---- mining main loop
    let dom_draws: &[u8] = b"vidi/test/v0/draws/v1"; // [domain-string substitution note] norma/draws/v1 -> test
    let mut tip: Option<(u64, String)> = None; // (height, tip-hash hex — the v0.3 tip face)
    let mut nonce: u64 = {
        let t = std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .unwrap()
            .as_nanos() as u64;
        let d = Sha256::digest(t.to_le_bytes());
        u64::from_le_bytes(d[..8].try_into().unwrap())
    };
    let mut n_hit: u64 = 0;
    let mut t_win = std::time::Instant::now();
    let mut n_win: u64 = 0;

    loop {
        // (a) verify jobs first (served in GPU idle windows; peer-side full recomputation on block acceptance = core of v0 proof of work)
        while let Ok((vseed, _vnonce, vheight, _vminer, back)) = job_rx.try_recv() {
            let t0v = std::time::Instant::now();
            let resp = match (|| -> Result<(Vec<i64>, String, String, String), String> {
                let prompt = pow2_pcg64::prompt_from_seed(&vseed, 151936, 384);
                let ps = {
                    let mut hh = Sha256::new();
                    for t in &prompt {
                        hh.update(t.to_le_bytes());
                    }
                    hexs(&hh.finalize())
                };
                let dr = draws_bytes(&vseed, 4, dom_draws);
                let (toks, ld) = forward_unit(&vseed, &dr, prompt)?;
                let tag = format!("vidi/test/v0/pow/v1|{ld}"); // [domain-string substitution note]
                let pd = {
                    let mut hh = Sha256::new();
                    hh.update(b"vidi/test/v0/fx/v1|"); // [domain-string substitution note]
                    hh.update(tag.as_bytes());
                    hh.update(b"|int64|(4,)|");
                    for t in &toks {
                        hh.update(&t.to_le_bytes());
                    }
                    hh.update(b";");
                    hexs(&hh.finalize())
                };
                Ok((toks, ld, pd, ps))
            })() {
                Ok((toks, ld, pd, ps)) => serde_json::json!({"vr": {"ok": true, "err": null,
                    "toks": toks, "logits_digest": ld, "pow_digest": pd, "prompt_sha": ps}}),
                Err(e) => serde_json::json!({"vr": {"ok": false, "err": e, "toks": null,
                    "logits_digest": null, "pow_digest": null, "prompt_sha": null}}),
            };
            println!(
                "M8NET verify seed={}.. h={vheight} → {} ({:.1}s)",
                &hexs(&vseed)[..16],
                if resp["vr"]["ok"].as_bool().unwrap() { "PASS" } else { "FAIL" },
                t0v.elapsed().as_secs_f64()
            );
            let _ = back.send(serde_json::to_string(&resp).unwrap() + "\n");
        }

        // (b) tip refresh (peer disconnect -> fall back to local wait-and-keep-mining; G5 clause)
        let got: Option<(u64, String)> = (|| {
            let s = std::net::TcpStream::connect(&node_rpc).ok()?;
            s.set_read_timeout(Some(std::time::Duration::from_secs(5))).ok()?;
            let mut w = &s;
            w.write_all(b"{\"tip\":null}\n").ok()?;
            let mut r = std::io::BufReader::new(s);
            let mut line = String::new();
            r.read_line(&mut line).ok()?;
            let v: serde_json::Value = serde_json::from_str(line.trim()).ok()?;
            let t = v.get("tip")?;
            Some((t["height"].as_u64()?, t["hash"].as_str()?.to_string()))
        })();
        match got {
            Some(t) => tip = Some(t),
            None => {
                if tip.is_none() {
                    println!("M8NET node unreachable, retrying in 3s");
                    std::thread::sleep(std::time::Duration::from_secs(3));
                    continue;
                }
                // keep the old tip and keep mining locally (G5 degradation clause); retry the refresh next round
            }
        }
        let (tip_h, prev_hex) = tip.clone().unwrap();
        let h = tip_h + 1; // TIP returns the chain-top height; height to mine = +1
        // graceful-shutdown hook (§2.1-1 discipline): exit naturally once the stop file is detected (checked once per unit)
        if std::env::var("TN_STOP_FILE").ok()
            .map(|p| std::fs::metadata(p).is_ok())
            .unwrap_or(false)
        {
            println!("M8NET stop-file detected, exiting gracefully");
            break;
        }
        // v0.3: the block is built FROM THE TEMPLATE ({"template"} RPC). The
        // pinned six fields — height/prev/bits/prev_ts/state_root/txs — are
        // copied VERBATIM: template.state_root is computed by the node against
        // exactly that tx set, so mixing a pool read with a template read
        // yields blocks whose tx set and state root disagree (a failure that
        // masquerades as "wrong state root"). pool.txs stays an observation
        // face for scan/ops; it is NEVER a block-building source here.
        // Fallback when the template RPC is unavailable (pre-template node):
        // the interim path — pool.txs with state_root=None — is valid only
        // inside the first 30-block epoch and off checkpoints; beyond that the
        // miner pauses rather than guess a root.
        let ts_now = std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .unwrap()
            .as_secs();
        let tpl_req = serde_json::json!({"template": {"miner": hexs(&miner_addr)}});
        let got_tpl: Option<(u64, String, u8, Option<[u8; 32]>, Vec<tnet_core::v03::TxV03>, usize)> = (|| {
            let s = std::net::TcpStream::connect(&node_rpc).ok()?;
            s.set_read_timeout(Some(std::time::Duration::from_secs(10))).ok()?;
            let mut w = &s;
            w.write_all(format!("{tpl_req}\n").as_bytes()).ok()?;
            let mut r = std::io::BufReader::new(s);
            let mut line = String::new();
            r.read_line(&mut line).ok()?;
            let v: serde_json::Value = serde_json::from_str(line.trim()).ok()?;
            let t = v.get("template")?;
            let height = t["height"].as_u64()?;
            let prev = t["prev"].as_str()?.to_string();
            let bits = u8::try_from(t["bits"].as_u64()?).ok()?;
            let sr = match t["state_root"].as_str() {
                Some(x) if !x.is_empty() => {
                    let b = tnet_core::tx::hex_to_bytes(x).ok()?;
                    Some(<[u8; 32]>::try_from(b).ok()?)
                }
                _ => None,
            };
            let mut txs = Vec::new();
            for x in t["txs"].as_array()? {
                let b = tnet_core::tx::hex_to_bytes(x.as_str()?).ok()?;
                txs.push(tnet_core::v03::decode_tx_v03(&b).ok()?);
            }
            let echo = t["seals_echo"].as_array()?.len();
            // the escrow leaf is keyed by (address, height): a root computed
            // for another miner can never match ours — assert the echo
            if t["miner"].as_str()? != hexs(&miner_addr) {
                return None;
            }
            Some((height, prev, bits, sr, txs, echo))
        })();
        let (params, body_txs, seals_expected) = match got_tpl {
            Some((th, tprev, tbits, tsr, ttxs, techo)) => (
                tnet_core::v03::AssembleParams {
                    height: th,
                    prev: prev32(&tprev),
                    ts: ts_now, // > prev_ts by construction (wall clock ahead of the chain)
                    bits: tbits,
                    miner: miner_addr,
                    state_root: tsr,
                    base_fee: 0,
                    fee_burned: 0,
                },
                ttxs,
                techo,
            ),
            None => {
                // interim fallback: pool.txs with state_root=None; the pause
                // stub stays the fail-closed bottom line for heights the
                // interim path cannot answer for
                if h > 30 || h % 50 == 0 {
                    static PAUSED_AT: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
                    if PAUSED_AT.swap(h, std::sync::atomic::Ordering::Relaxed) != h {
                        eprintln!(
                            "M8NET paused at h={h}: template RPC unavailable and h>30 needs a bits feed / h%50==0 needs a state_root feed"
                        );
                    }
                    std::thread::sleep(std::time::Duration::from_secs(30));
                    tip = None; // force a refresh; the chain may have moved past it
                    continue;
                }
                let pool_txs: Vec<tnet_core::v03::TxV03> = (|| {
                    let s = std::net::TcpStream::connect(&node_rpc).ok()?;
                    s.set_read_timeout(Some(std::time::Duration::from_secs(5))).ok()?;
                    let mut w = &s;
                    w.write_all(b"{\"pool\":null}\n").ok()?;
                    let mut r = std::io::BufReader::new(s);
                    let mut line = String::new();
                    r.read_line(&mut line).ok()?;
                    let v: serde_json::Value = serde_json::from_str(line.trim()).ok()?;
                    let arr = v.get("pool")?["txs"].as_array()?.clone();
                    let mut out = Vec::new();
                    for t in arr.iter().take(32) {
                        let hex = match t.as_str() {
                            Some(x) => x,
                            None => continue,
                        };
                        let bytes = match tnet_core::tx::hex_to_bytes(hex) {
                            Ok(b) => b,
                            Err(_) => continue,
                        };
                        match tnet_core::v03::decode_tx_v03(&bytes) {
                            Ok(tx) => out.push(tx),
                            Err(e) => eprintln!("M8NET pool tx decode failed, skipping: {e}"),
                        }
                    }
                    Some(out)
                })()
                .unwrap_or_default();
                (
                    tnet_core::v03::AssembleParams {
                        height: h,
                        prev: prev32(&prev_hex),
                        ts: ts_now,
                        bits: tnet_core::START_BITS as u8,
                        miner: miner_addr,
                        state_root: None,
                        base_fee: 0,
                        fee_burned: 0,
                    },
                    pool_txs,
                    0,
                )
            }
        };
        let mut block = tnet_core::v03::assemble_block(
            &params,
            &tnet_core::v03::BodyV03 { txs: body_txs, seals: vec![], vouches: vec![] },
        )
        .expect("assemble v0.3 block skeleton");
        // template fidelity: the seal echo must match what we actually built
        assert_eq!(
            block.body.seals.len(),
            seals_expected,
            "seals_echo mismatch — the template and the block disagree on seals"
        );
        // (c) one mining attempt (judge loop: header skeleton -> seed -> prompt ->
        // draws -> 5x forward -> digests -> check_target). envelope_hash_v03
        // covers NO unit fields, so the seed derives from the assembled header
        // (zeroed unit) before the forward runs — no circularity; the node
        // recomputes the same seed from the submitted header via pow_seed_v03
        // (envelope binding, acceptance cheap layer).
        let seed = tnet_core::v03::pow_seed_v03(&block.header, nonce)
            .expect("seed derives from the envelope");
        block.header.unit.seed = seed;
        let prompt = pow2_pcg64::prompt_from_seed(&seed, 151936, 384);
        let psha: [u8; 32] = {
            let mut hh = Sha256::new();
            for t in &prompt {
                hh.update(t.to_le_bytes());
            }
            hh.finalize().into()
        };
        let dr = draws_bytes(&seed, 4, dom_draws);
        let u_t0 = std::time::Instant::now();
        let fwd = forward_unit(&seed, &dr, prompt);
        let unit_ms = u_t0.elapsed().as_secs_f64() * 1e3;
        n_win += 1;
        let (toks, logits_digest) = match fwd {
            Ok(v) => v,
            Err(e) => {
                println!("M8NET forward failed: {e}");
                std::thread::sleep(std::time::Duration::from_secs(2));
                continue;
            }
        };
        let ld_bytes: [u8; 32] = {
            let mut a = [0u8; 32];
            for i in 0..32 {
                a[i] = u8::from_str_radix(&logits_digest[i * 2..i * 2 + 2], 16)
                    .expect("logits_digest carries 64 hex chars");
            }
            a
        };
        // pow_digest (fx face; the same domains the node's cheap layer recomputes)
        let pd_hex: String = {
            let mut hh = Sha256::new();
            hh.update(b"vidi/test/v0/fx/v1|"); // [domain-string substitution note] same fx face as forward_unit
            hh.update(format!("vidi/test/v0/pow/v1|{logits_digest}").as_bytes());
            hh.update(b"|");
            hh.update(b"int64");
            hh.update(b"|");
            hh.update(b"(4,)");
            hh.update(b"|");
            for t in &toks {
                hh.update(&t.to_le_bytes());
            }
            hh.update(b";");
            hh.finalize().iter().map(|b| format!("{b:02x}")).collect()
        };
        let pd_bytes: [u8; 32] = {
            let mut a = [0u8; 32];
            for i in 0..32 {
                a[i] = u8::from_str_radix(&pd_hex[i * 2..i * 2 + 2], 16)
                    .expect("pow_digest carries 64 hex chars");
            }
            a
        };
        // Hit test: v0.3 is all-epoch bit-granularity v2 from genesis (leading
        // zero bits >= bits, 2^-bits per unit); the v1 hex-prefix branch and
        // the RETARGET2_HEIGHT gate are v0.2-only history.
        let hit = tnet_core::validate::check_target_v2(&pd_hex, tnet_core::START_BITS as usize);
        if t_win.elapsed().as_secs() >= 60 {
            println!(
                "M8NET stats: {n_win} units/{:.0}s ({:.2} u/s) nonce={nonce} hits={n_hit}",
                t_win.elapsed().as_secs_f64(),
                n_win as f64 / t_win.elapsed().as_secs_f64()
            );
            t_win = std::time::Instant::now();
            n_win = 0;
        }
        if !hit {
            nonce = nonce.wrapping_add(1);
            continue;
        }
        n_hit += 1;
        block.header.unit.nonce = nonce;
        block.header.unit.prompt_sha = psha;
        block.header.unit.toks = toks.clone();
        block.header.unit.logits_digest = ld_bytes;
        block.header.unit.pow_digest = pd_bytes;
        let face = match tnet_core::v03::encode_block_v03(&block) {
            Ok(f) => f,
            Err(e) => {
                eprintln!("M8NET FATAL: encode_block_v03 failed: {e}");
                std::process::exit(5);
            }
        };
        let my_hash = tnet_core::v03::block_hash_v03(&block).expect("local header hash");
        // (d) on hit -> submit the full block_wire hex face
        let req = serde_json::json!({"hit": {"face": hexs(&face)}});
        // Diagnosable submission: every failure names its step and carries the
        // raw answer. "hit rejected: None" once logged a SUCCESSFUL acceptance
        // as a rejection — five `.ok()?` collapsed read-timeout and decode
        // failure into one None while the node had committed the block (the
        // main loop was blocked waiting for the hitr that depends on the
        // verify job the same loop must serve; the 30s read timeout broke the
        // self-deadlock and the answer went to nobody).
        let hit_answer = (|| -> Result<serde_json::Value, String> {
            let s = std::net::TcpStream::connect(&node_rpc).map_err(|e| format!("connect: {e}"))?;
            s.set_read_timeout(Some(std::time::Duration::from_secs(30)))
                .map_err(|e| format!("set_read_timeout: {e}"))?;
            let mut w = &s;
            w.write_all(format!("{req}\n").as_bytes()).map_err(|e| format!("send: {e}"))?;
            let mut r = std::io::BufReader::new(s);
            let mut line = String::new();
            r.read_line(&mut line).map_err(|e| format!("read: {e}"))?;
            let raw = line.clone();
            serde_json::from_str::<serde_json::Value>(line.trim())
                .map_err(|e| format!("decode: {e} (raw={raw:?})"))
        })();
        let ok = hit_answer
            .as_ref()
            .ok()
            .and_then(|v| v.get("hitr"))
            .map(|o| o["ok"].as_bool().unwrap_or(false))
            .unwrap_or(false);
        if ok {
            let bh = hit_answer.as_ref().unwrap()["hitr"]["hash"].as_str().unwrap_or("?").to_string();
            // gate: the node's hash must equal the hash of what we built — a
            // mismatch means a wire-face bug and must never be shrugged off
            if bh != hexs(&my_hash) {
                eprintln!(
                    "M8NET FATAL: node hash {}.. != local hash {}.. (wire-face mismatch); stopping",
                    &bh[..16.min(bh.len())],
                    &hexs(&my_hash)[..16]
                );
                std::process::exit(6);
            }
            println!(
                "M8NET HIT h={h} nonce={nonce} unit_ms={unit_ms:.0} hash={}.. toks={toks:?}",
                &bh[..16.min(bh.len())]
            );
        } else if let Err(e) = &hit_answer {
            // accept-unknown: the node may still commit this block — never log
            // it as a plain rejection; refresh the tip and let the chain speak
            eprintln!("M8NET hit: no hitr answer ({e}); refreshing tip (accept-unknown)");
        } else {
            println!("M8NET hit rejected h={h}: {:?}", hit_answer);
        }
        tip = None; // force a tip refresh
        nonce = nonce.wrapping_add(1);
    }
}

// ---- network-loop helpers (new; not part of the cloned segment)
fn hexs(b: &[u8]) -> String {
    b.iter().map(|x| format!("{x:02x}")).collect()
}

fn prev_hex_bytes(s: &str) -> Vec<u8> {
    (0..s.len())
        .step_by(2)
        .map(|i| u8::from_str_radix(&s[i..i + 2], 16).unwrap())
        .collect()
}

/// Tip-hash hex -> the 32B prev a v0.3 header carries.
fn prev32(s: &str) -> [u8; 32] {
    let v = prev_hex_bytes(s);
    let mut a = [0u8; 32];
    a.copy_from_slice(&v);
    a
}

fn hexb_v(s: &str) -> Vec<u8> {
    prev_hex_bytes(s)
}
