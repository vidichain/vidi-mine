
    // =========================================================================
    // ===== Network loop (mine_8b_net new segment; clone discipline: see gen_mine_8b_net.py in the same tools/ directory) =====
    // Judge-loop semantics = the cloned segment above, verbatim (sampler/consume/draws_bytes/
    // chacha20_block/embed_x0/q16/gemm/layer loop); only the domain-string substitutions below
    // apply (annotated case by case):
    //   pow_seed:      b"norma/pow/seed/v1" -> b"vidi/mainnet/v0/pow/seed/v1" (pow_seed_test_net)
    //   draws domain:  b"norma/draws/v1"    -> b"vidi/mainnet/v0/draws/v1"   (call sites)
    //   fx prefix:     b"norma/fx/v1|"      -> b"vidi/mainnet/v0/fx/v1|"     (logits/pow, two places)
    //   pow tag:       b"norma/pow/v1|"     -> b"vidi/mainnet/v0/pow/v1|"    (tag assembly site)
    // Prompt generation = pow2-pcg64::prompt_from_seed (G1 gate 110/110 bit-exact; PCG64 ported to Rust).
    // =========================================================================
    use std::io::Write as _;
    // the cloned main() opening declares fixture-face constants the
    // net loop never reads (the base consumes them for fixture anchoring and
    // expected-value checks the network loop replaces). One suppression line
    // reads them so the frozen clone text stays verbatim (rustc
    // unused_variables on net-only faces).
    let _ = (&n_man, &target_bits, &height_v, &miner_b, &tx_root_b);

    /// [Domain-string substitution note] mine_8b.rs:1230 `pow_seed` wrapped in its testnet form:
    /// domain string b"norma/pow/seed/v1" -> b"vidi/mainnet/v0/pow/seed/v1", everything else verbatim.
    /// Kept for the generator's clone-integrity probe (the substituted domain string lives here);
    /// v0.3 block seeds derive through tnet-core's pow_seed_v03 (envelope binding) instead.
    #[allow(dead_code)]
    fn pow_seed_test_net(prev: &[u8], miner: &[u8], nonce: u64, height: u64) -> [u8; 32] {
        let mut h = Sha256::new();
        h.update(b"vidi/mainnet/v0/pow/seed/v1");
        h.update(prev);
        h.update(miner);
        h.update(nonce.to_le_bytes());
        h.update([0u8; 32]); // tx_root (v0 has no txs)
        h.update(height.to_le_bytes());
        h.finalize().into()
    }

    fn host_name() -> String {
        std::env::var("TN_MINER_ID")
            .or_else(|_| std::env::var("COMPUTERNAME"))
            .or_else(|_| std::env::var("HOSTNAME"))
            .unwrap_or_else(|_| "unknown".into())
    }

    /// Σ base_fee × tx_weight over the included txs (checked) —
    /// the header's fee_burned claim, which acceptance's
    /// check_header_fee_burned verifies against the same sum.
    fn body_fee_burned(base_fee: u64, txs: &[tnet_core::v03::TxV03]) -> u64 {
        let mut total: u64 = 0;
        for t in txs {
            let w = tnet_core::v03::tx_weight(t).unwrap_or(u64::MAX / 2);
            match base_fee.checked_mul(w).and_then(|c| total.checked_add(c)) {
                Some(x) => total = x,
                None => {
                    eprintln!("M8NET fee_burned overflow — clamping to u64::MAX (fail-closed)");
                    return u64::MAX;
                }
            }
        }
        total
    }

    /// the node's schedule demand for the next height
    /// ({"status"}.base_fee_next). Returns None on ANY failure — the caller
    /// must skip the round rather than mine a base_fee 0 block into a
    /// paying chain (a wasted round is cheaper than a guaranteed
    /// rejection). Only reached on nodes whose template face predates the
    /// fee fields; the template face is the primary source (same-lock, no
    /// tip race).
    fn status_base_fee_next(node_rpc: &str) -> Option<u64> {
        let mut link = dial_node_sel(node_rpc, None).ok()?;
        link.set_read_timeout(Some(std::time::Duration::from_secs(10)))
            .ok()?;
        link.write_all(b"{\"status\": null}\n").ok()?;
        let mut r = std::io::BufReader::new(link);
        let mut line = String::new();
        read_line_capped(&mut r, &mut line).ok()?;
        let v: serde_json::Value = serde_json::from_str(line.trim()).ok()?;
        v.pointer("/status/base_fee_next")
            .and_then(|x| x.as_u64())
    }

    // miner key, the same face since v0.2 (TN_KEY -> 4896B private-key file; generated automatically if missing)
    let key_path = std::path::PathBuf::from(
        std::env::var("TN_KEY").unwrap_or_else(|_| "miner.key".into()),
    );
    let (miner_sk, miner_pk_bytes, miner_hex32, _addr_v1) = if key_path.exists() {
        if let Err(e) = tnet_core::keys::sk_permissions_ok(&key_path) {
            eprintln!("M8NET FATAL: {e}");
            std::process::exit(4);
        }
        let sk = zeroize::Zeroizing::new(
            tnet_core::keys::sk_load(&key_path).expect("failed to load miner key"),
        );
        let (addr_v1, pk) = tnet_core::keys::addr_of_sk(&sk).expect("failed to parse private key");
        let h = Sha256::digest(&pk);
        let m32: String = h.iter().take(32).map(|b| format!("{b:02x}")).collect();
        (sk, pk, m32, addr_v1)
    } else {
        // the seed comes from the OS CSPRNG (getrandom) — the old
        // seed_random() hashed clock/pid inputs, predictable material, not
        // secret. The seed is zeroized after the keypair expansion and the
        // key rides a Zeroizing buffer for the whole run (UFCS paths: this
        // fragment carries no imports of its own).
        let mut seed32 = [0u8; 32];
        getrandom::fill(&mut seed32).expect("OS CSPRNG unavailable");
        let (sk, _pk) = tnet_core::keys::keypair_from_seed(&seed32);
        zeroize::Zeroize::zeroize(&mut seed32);
        let sk = zeroize::Zeroizing::new(sk);
        tnet_core::keys::bytes_save(&key_path, &sk).expect("failed to write miner key");
        // the fresh key must be BORN hardened. On Windows a new file
        // inherits the directory's loose ACL (Everyone / BUILTIN\Users /
        // Authenticated Users), which the load gate (tnet-core keys.rs,
        // sk_permissions_ok) refuses — so an auto-generated key deadlocked
        // the miner on its very first run. Strip inheritance and grant the
        // current user full control in-process, BEFORE the birth self-check
        // below; a failed harden is a FATAL at birth, never a silent
        // world-readable key.
        #[cfg(windows)]
        {
            let user = match std::env::var("USERNAME") {
                Ok(u) => u,
                Err(_) => {
                    eprintln!("M8NET FATAL: USERNAME env unset; cannot harden the fresh key ACL");
                    std::process::exit(4);
                }
            };
            let st = std::process::Command::new("icacls")
                .arg(&key_path)
                .arg("/inheritance:r")
                .arg("/grant:r")
                .arg(format!("{user}:F"))
                .status()
                .expect("failed to spawn icacls for key hardening");
            if !st.success() {
                eprintln!(
                    "M8NET FATAL: icacls key hardening failed (exit {:?})",
                    st.code()
                );
                std::process::exit(4);
            }
        }
        // rider: self-check the fresh key immediately — a generation
        // path that skips the permission gate only fails on the FIRST
        // RESTART (the lab FATAL). Fail at birth instead.
        if let Err(e) = tnet_core::keys::sk_permissions_ok(&key_path) {
            eprintln!("M8NET FATAL: {e}");
            std::process::exit(4);
        }
        let (addr_v1, pk) = tnet_core::keys::addr_of_sk(&sk).expect("failed to parse private key");
        let h = Sha256::digest(&pk);
        let m32: String = h.iter().take(32).map(|b| format!("{b:02x}")).collect();
        (sk, pk, m32, addr_v1)
    };
    let miner_pk_hex = hexs(&miner_pk_bytes);
    // (pack report): the running-pack fingerprint — the SAME recipe as
    // kernels-ref's Pack::wq_digest_full (ONE implementation: the byte-face
    // updaters below), streamed straight over the pack files in name order.
    // Nothing is retained, so the 12G single-context discipline is untouched.
    // The value is only ever a CLAIM about what this miner runs; the node
    // signature-binds it to this key and height.
    let pack_digest_full: String = {
        let mut h = Sha256::new();
        let mut tensors: Vec<(String, usize, usize)> = Vec::new();
        let mut gains: Vec<(String, usize)> = Vec::new();
        for name in index.keys() {
            let sani = name.replace('/', "__");
            if name.ends_with("q_norm.weight")
                || name.ends_with("k_norm.weight")
                || name.ends_with("input_layernorm.weight")
                || name.ends_with("post_attention_layernorm.weight")
                || name == "model.norm.weight"
            {
                let gb = read(&dir.join(format!("expected/gains/{sani}.bin")));
                gains.push((name.clone(), gb.len() / 8));
            } else {
                let shp = index.get(name).unwrap()["shape"].as_array().unwrap().clone();
                let rows = shp[0].as_u64().unwrap() as usize;
                let kk = shp[1].as_u64().unwrap() as usize;
                tensors.push((name.clone(), rows, kk));
            }
        }
        tensors.sort_by(|a, b| a.0.cmp(&b.0));
        gains.sort_by(|a, b| a.0.cmp(&b.0));
        for (name, rows, cols) in &tensors {
            let sani = name.replace('/', "__");
            let wb = read(&dir.join(format!("expected/pack/{sani}.w8.bin")));
            let sb = read(&dir.join(format!("expected/pack/{sani}.s.bin")));
            vidi_kernels_ref::pack::wq_update_tensor_bytes(&mut h, name, *rows, *cols, &wb, &sb);
        }
        for (name, count) in &gains {
            let sani = name.replace('/', "__");
            let gb = read(&dir.join(format!("expected/gains/{sani}.bin")));
            vidi_kernels_ref::pack::wq_update_gains(&mut h, name, *count, &gb);
        }
        vidi_kernels_ref::pack::wq_finish_hex(h)
    };
    println!("M8NET running pack digest: {pack_digest_full}");
    // (V3): the running pack digest must reproduce manifest.pack.wq —
    // fail-closed at boot, BEFORE any device is created (same face as the
    // CUDA loader pin): a swapped, truncated or edited tensor cannot boot
    // into either backend.
    {
        let want_wq = man["pack"]["wq"]
            .as_str()
            .unwrap_or_else(|| panic!("M8NET FATAL: manifest field 'pack.wq' missing"));
        if pack_digest_full[..16] != *want_wq {
            eprintln!(
                "M8NET FATAL: pack wq fingerprint mismatch: manifest {want_wq} != running {} — refusing to boot (V3)",
                &pack_digest_full[..16]
            );
            std::process::exit(3);
        }
        println!("M8NET pack wq ok ({want_wq})");
    }
    // v0.3: the header's miner field is the 33-byte address (ver byte + pk hash)
    let miner_addr: [u8; 33] = tnet_core::v03::addr_bytes_of_pk(&miner_pk_bytes);
    let _miner_id: [u8; 32] = {
        let mut a = [0u8; 32];
        for i in 0..32 {
            a[i] = u8::from_str_radix(&miner_hex32[i * 2..i * 2 + 2], 16).unwrap();
        }
        a
    };

    // S5: TN_NODE_RPC is an ORDERED comma-separated endpoint list (first =
    // the primary; a single value keeps the historical shape). The failover
    // ledger parses/trims/dedups it once here and the loud boot line names
    // the order, the strike limit and the probe period.
    let _node_failover = node_failover();
    // E6 RPC TLS: warm the node-RPC TLS face at boot — a misconfigured
    // TN_NODE_TLS/TN_NODE_PIN exits in milliseconds, not mid-round. dial_node
    // consults the same face per connection (TLS off = historical plaintext).
    // S5: the face is a boot-time OnceLock — TN_NODE_PIN must cover EVERY
    // candidate endpoint at boot; a pin missing mid-run is the permanent-
    // removal face (the Q9 lane), never a re-read.
    node_tls_face();
    // S5 health probe: samples every candidate with the tip poll's exact
    // wire face so a failover target is picked tip-first (a stale endpoint
    // is left before it can feed stale templates) and probe failures never
    // surprise the miner mid-round.
    spawn_node_probe();
    let miner_rpc_listen =
        std::env::var("TN_MINER_RPC").unwrap_or_else(|_| "127.0.0.1:9121".into());
    // A6 close: the verify face authenticates callers with a shared token.
    // An exposed listener without auth lets any peer queue recompute jobs
    // (starving mining through the pending-job gate) and collect signed
    // verdicts over attacker-chosen fields, so a non-loopback bind with no
    // token refuses to start instead of relying on operator discipline.
    let verify_token: Option<Vec<u8>> = match std::env::var("TN_VERIFY_TOKEN") {
        Ok(t) if !t.trim().is_empty() => match hexb_v(t.trim()) {
            Ok(b) if b.len() >= 16 => Some(b),
            Ok(_) => {
                eprintln!(
                    "M8NET FATAL: TN_VERIFY_TOKEN must be at least 16 bytes of hex (32 hex chars) - refusing a weak verify token"
                );
                std::process::exit(2);
            }
            Err(e) => {
                eprintln!("M8NET FATAL: TN_VERIFY_TOKEN is not valid hex ({e}) - refusing to bind the verify face");
                std::process::exit(2);
            }
        },
        _ => None,
    };
    if !bind_is_loopback(&miner_rpc_listen) && verify_token.is_none() {
        eprintln!(
            "M8NET FATAL: TN_MINER_RPC binds {miner_rpc_listen} (non-loopback) with no TN_VERIFY_TOKEN - an unauthenticated exposed verify face lets anyone queue jobs and collect signed verdicts; set the token or bind loopback"
        );
        std::process::exit(2);
    }
    let miner_hex: String = miner_hex32.clone();
    let node = node_rpc_current();
    println!("M8NET miner={miner_hex}(v1:{_addr_v1}) node={node} host={}", host_name());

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
    // Bounded verify-job queue: the drain is serial (one full forward per
    // job, ~70s), so an unbounded queue let a flood keep the drain non-empty
    // indefinitely — mining starved and the liveness face went silent. 16
    // pending jobs is generous; beyond it the request is refused busy.
    let (job_tx, job_rx) = std::sync::mpsc::sync_channel::<VerifyJob>(16);
    // live verify-connection cap: thread-per-connection with no bound let a
    // connection flood accumulate threads and fds
    let verify_conns = std::sync::Arc::new(std::sync::atomic::AtomicUsize::new(0));
    // jobs sitting in the verify queue right now (incremented before the
    // enqueue by the acceptor, decremented per drained job): the loop reads
    // it before fetching a template so verification never queues behind a
    // mining unit — see the yields gate at the template fetch.
    let pending_verify_jobs = std::sync::Arc::new(std::sync::atomic::AtomicUsize::new(0));
    // Wedge watchdog (driver-reset face): an nvlddmkm-class GPU reset can
    // wedge the main thread mid-unit or mid-seal — every stamp site below
    // goes silent, the verify listener dies with the queue, the STOP file
    // is never polled again, and the process holds its VRAM until an
    // operator force-kills it (2026-12-14: a 3h57m chain freeze this way).
    // The supervisor thread watches a heartbeat the main thread stamps at
    // the loop top and at every drain boundary; past the derived silence
    // budget — the M8NET_WATCHDOG_SECS unit bound (default 660 — above the
    // heaviest honest unit, a ~500s contended recompute, and above the
    // ~230s solo recompute) scaled by the forwards in flight — it exits the
    // process so the fleet SOP relaunches clean instead of zombie-holding
    // the GPU.
    static WEDGE_HEARTBEAT_MS: std::sync::atomic::AtomicU64 =
        std::sync::atomic::AtomicU64::new(0);
    let wedge_beat = || {
        WEDGE_HEARTBEAT_MS.store(
            std::time::SystemTime::now()
                .duration_since(std::time::UNIX_EPOCH)
                .map(|d| d.as_millis() as u64)
                .unwrap_or(0),
            std::sync::atomic::Ordering::Relaxed,
        );
    };
    wedge_beat(); // armed before the loop: startup init counts as alive
    {
        let watchdog_secs = std::env::var("M8NET_WATCHDOG_SECS")
            .ok()
            .and_then(|v| v.parse::<u64>().ok())
            .filter(|v| *v >= 60)
            .unwrap_or(660);
        std::thread::spawn(move || loop {
            std::thread::sleep(std::time::Duration::from_secs(30));
            let last = WEDGE_HEARTBEAT_MS.load(std::sync::atomic::Ordering::Relaxed);
            if last == 0 {
                continue; // unarmed
            }
            let now_ms = std::time::SystemTime::now()
                .duration_since(std::time::UNIX_EPOCH)
                .map(|d| d.as_millis() as u64)
                .unwrap_or(0);
            let silent = now_ms.saturating_sub(last) / 1000;
            // the silence budget derives from the live workload: the shipped
            // per-unit window scaled by the forwards in flight (see
            // watchdog_budget_secs) — in-flight 1 keeps the shipped 660s
            // wedge latency, a stamp-less burst cannot be false-killed
            let in_flight = FORWARDS_IN_FLIGHT.load(std::sync::atomic::Ordering::Relaxed);
            let budget_secs = watchdog_budget_secs(watchdog_secs, in_flight);
            if silent >= budget_secs {
                eprintln!(
                    "M8NET WATCHDOG: main-thread heartbeat silent for {silent}s (budget {budget_secs}s = {watchdog_secs}s × in-flight {in_flight}) — wedged (driver-reset face); exiting so the fleet relaunches clean"
                );
                std::process::exit(8);
            }
        });
    }
    {
        let l = std::net::TcpListener::bind(&miner_rpc_listen).expect("bind miner verify rpc");
        let verify_conns = verify_conns.clone();
        // the acceptor gets its own handle: the move closure below must not
        // take the main thread's Arc (the drain decrements through it)
        let pending_verify_jobs = std::sync::Arc::clone(&pending_verify_jobs);
        std::thread::spawn(move || {
            for st in l.incoming() {
                let Ok(s) = st else { continue };
                // slow-loris guard: a client that connects and sends nothing
                // (or half a line) used to park its thread and fd forever
                let _ = s.set_read_timeout(Some(std::time::Duration::from_secs(30)));
                if verify_conns.load(std::sync::atomic::Ordering::Relaxed) >= 32 {
                    // at cap: refuse without spawning (the socket closes on drop)
                    let _ = std::io::Write::write_all(
                        &mut &s,
                        b"{\"vr\":{\"ok\":false,\"err\":\"verify server at connection cap\"}}\n",
                    );
                    continue;
                }
                verify_conns.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
                let job_tx = job_tx.clone();
                let verify_token = verify_token.clone();
                let pending_verify_jobs = std::sync::Arc::clone(&pending_verify_jobs);
                let verify_conns = verify_conns.clone();
                std::thread::spawn(move || {
                    let _conn_guard = ConnGuard(verify_conns);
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
                    let req_ok = match read_line_capped(&mut r, &mut line) {
                        Ok(n) if n > 0 => true,
                        Ok(_) => {
                            fail(&mut w, "empty request line");
                            false
                        }
                        Err(ref e) if e.kind() == std::io::ErrorKind::InvalidData => {
                            fail(&mut w, "request line exceeds the wire cap");
                            false
                        }
                        Err(_) => {
                            fail(&mut w, "request read failed");
                            false
                        }
                    };
                    if !req_ok {
                        return;
                    }
                    let v: serde_json::Value = match serde_json::from_str(line.trim()) {
                        Ok(v) => v,
                        Err(e) => {
                            fail(&mut w, &format!("bad json: {e}"));
                            return;
                        }
                    };
                    // A6 close: token gate before any deeper request parsing.
                    // Replay is not a concern - the request is pinned to one
                    // block's fields, so a replayed line only re-verifies the
                    // same block.
                    if let Some(want) = &verify_token {
                        if let Err(e) =
                            verify_auth_check(Some(want), v.get("auth").and_then(|a| a.as_str()))
                        {
                            fail(&mut w, e);
                            return;
                        }
                    }
                    let Some(vin) = v.get("verify") else {
                        fail(&mut w, "missing verify key");
                        return;
                    };
                    // decode is typed: a malformed field answers a typed
                    // refusal to THIS peer and the miner lives on (a
                    // process exit here would make the verify port a
                    // one-line remote kill)
                    let (seed_b, miner_b) = match (hexb_v(vin["seed"].as_str().unwrap_or("")),
                        hexb_v(vin["miner"].as_str().unwrap_or("")) ) {
                        (Ok(s), Ok(m)) => (s, m),
                        (Err(e), _) | (_, Err(e)) => {
                            fail(&mut w, &format!("bad hex: {e}"));
                            return;
                        }
                    };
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
                    // A11: nonce and height must be present — a signed
                    // verdict binds them, and a zero-default let a request
                    // that omitted the fields mint a signed artifact over
                    // (seed, 0, 0) with an attacker-chosen miner field
                    let (Some(vnonce), Some(vheight)) = (
                        vin["nonce"].as_u64(),
                        vin["height"].as_u64(),
                    ) else {
                        fail(&mut w, "missing nonce/height");
                        return;
                    };
                    // Activation-gated additive section: the node may attach
                    // one prompt seed per body vouch ("extra_seeds", hex32 in
                    // body order) — the same round-trip then verifies the
                    // block unit plus every vouch claim. Absent key = a
                    // legacy request: no extra forwards, no extra key in the
                    // answer. A malformed entry is a typed refusal (the node
                    // retries later), never a partial job.
                    let extra_seeds: Vec<[u8; 32]> = match vin["extra_seeds"].as_array() {
                        None => Vec::new(),
                        Some(arr) => {
                            let mut out: Vec<[u8; 32]> = Vec::with_capacity(arr.len());
                            for (i, e) in arr.iter().enumerate() {
                                let Some(hx) = e.as_str() else {
                                    fail(&mut w, &format!("extra_seeds[{i}] is not a hex string"));
                                    return;
                                };
                                let eb = match hexb_v(hx) {
                                    Ok(eb) => eb,
                                    Err(e) => {
                                        fail(&mut w, &format!("extra_seeds[{i}] hex: {e}"));
                                        return;
                                    }
                                };
                                if eb.len() != 32 {
                                    fail(&mut w, &format!("extra_seeds[{i}] is {}B (want 32)", eb.len()));
                                    return;
                                }
                                let mut s = [0u8; 32];
                                s.copy_from_slice(&eb);
                                out.push(s);
                            }
                            out
                        }
                    };
                    // heartbeat gate judged before enqueue: the accepted
                    // frame below and the progress loop share it
                    let hb = match std::env::var("TN_VERIFY_HEARTBEAT") {
                        Ok(v) => !(v == "0" || v.eq_ignore_ascii_case("false")),
                        Err(_) => true,
                    };
                    // Dynamic verify job timeout: scale with total forward
                    // units (1 block + extra_seeds.len() full vouches), capped
                    // safely and overridable via TN_VERIFY_JOB_TIMEOUT_SECS so
                    // multi-vouch blocks do not time out mid-flight and stack
                    // duplicate retries.
                    let job_timeout_secs = verify_job_timeout_secs(
                        extra_seeds.len(),
                        std::env::var("TN_VERIFY_JOB_TIMEOUT_SECS").ok().as_deref(),
                    );
                    let cancelled = std::sync::Arc::new(std::sync::atomic::AtomicBool::new(false));
                    // Increment BEFORE the enqueue: the drain's decrement is
                    // then always preceded by this add (send happens-before
                    // recv), so the counter can never strand above zero and
                    // starve the yields gate. A failed send decrements its
                    // own add back.
                    pending_verify_jobs.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
                    if let Err(_full) = job_tx.try_send(VerifyJob {
                        seed: seed_a,
                        nonce: vnonce,
                        height: vheight,
                        miner: miner_a,
                        extra_seeds,
                        cancelled: std::sync::Arc::clone(&cancelled),
                        back,
                    }) {
                        pending_verify_jobs.fetch_sub(1, std::sync::atomic::Ordering::Relaxed);
                        // queue full: answer busy (the node retries later)
                        // instead of parking an unbounded pending set
                        fail(&mut w, "verify queue full (busy)");
                        return;
                    }
                    // RAII cancellation guard: any exit from this handler
                    // thread (caller disconnect, timeout, channel close, or
                    // panic) flips `cancelled` so the GPU worker aborts the
                    // orphaned verify job at the next step/seed boundary.
                    let _cancel_guard = CancelGuard(cancelled);
                    // accepted frame the moment the job is enqueued: the
                    // silent gap between "request delivered" and "recompute
                    // actually started" (pack I/O, jobs ahead in the queue)
                    // used to ride on the 90s quiet window with nothing
                    // re-arming it, so a slow startup looked like a dead
                    // session. Same frame type as the heartbeat — the
                    // ordering's line loop re-arms on the vrb key alone and
                    // never inspects the payload (verified in the node
                    // source), while TN_VERIFY_HEARTBEAT=0 keeps the old
                    // one-line face for a pre-line-loop ordering that
                    // cannot skip progress lines at all.
                    if hb {
                        if let Err(e) = w.write_all(b"{\"vrb\":{\"phase\":\"accepted\"}}\n") {
                            eprintln!(
                                "M8NET verify: caller disconnected before accepted frame ({e}); cancelling job"
                            );
                            return;
                        }
                    }
                    // V2-2: stream {"vrb":...} progress lines while the job
                    // runs. ON by default at release: the ordering's line loop
                    // re-arms its quiet deadline on each frame, and a slow GPU
                    // (a 3060 recomputes in ~350-550s solo or under mining
                    // load alike — the seed0 heartbeat distribution over
                    // genesis day, 2026-12-18; one 228s observation was the
                    // outlier) would otherwise be cut at the 90s silent
                    // window even though the peer is healthy and recomputing.
                    let answer = if hb {
                        let mut waited: u64 = 0;
                        loop {
                            let step_secs = job_timeout_secs.saturating_sub(waited).min(5);
                            if step_secs == 0 {
                                break Err("verify job timed out".to_string());
                            }
                            match rx.recv_timeout(std::time::Duration::from_secs(step_secs)) {
                                Ok(resp) => break Ok(resp),
                                Err(std::sync::mpsc::RecvTimeoutError::Timeout) => {
                                    waited += step_secs;
                                    if waited >= job_timeout_secs {
                                        break Err("verify job timed out".to_string());
                                    }
                                    if let Err(e) = w.write_all(
                                        format!(
                                            "{{\"vrb\":{{\"phase\":\"recompute\",\"waited\":{waited}}}}}\n"
                                        )
                                        .as_bytes(),
                                    ) {
                                        eprintln!(
                                            "M8NET verify: caller disconnected while waiting ({e}); cancelling job"
                                        );
                                        return;
                                    }
                                }
                                Err(std::sync::mpsc::RecvTimeoutError::Disconnected) => {
                                    break Err("verify job channel closed".to_string());
                                }
                            }
                        }
                    } else {
                        match rx.recv_timeout(std::time::Duration::from_secs(job_timeout_secs)) {
                            Ok(resp) => Ok(resp),
                            Err(_) => Err("verify job timed out".to_string()),
                        }
                    };
                    match answer {
                        Ok(resp) => {
                            // a verdict computed but written to a socket the
                            // peer already closed is a LOST item — the node
                            // re-dispatches and the local PASS line looks
                            // like a lie (the 2026-12-14 R4 scare: PASS ×2
                            // computed, no SIGNED for 30 min, zero trace of
                            // why). Fail loudly here.
                            if let Err(e) = w.write_all(resp.as_bytes()) {
                                eprintln!(
                                    "M8NET verify: verdict delivery failed (peer gone): {e} — item lost"
                                );
                            }
                        }
                        Err(e) => fail(&mut w, &e),
                    }
                });
            }
        });
    }

    // ---- S2-b pool client (TN_POOL_ADDR set = pool mode; unset = solo:
    // every pool face below is dormant and the loop is byte-identical with
    // the pre-pool behavior). The miner remains the block builder — the
    // pool hauls shares and keeps the settlement window only (DATUM no-go):
    // the template → assemble → hit path is untouched by this mode.
    let pool_addr_env = std::env::var("TN_POOL_ADDR").ok().filter(|s| !s.is_empty());
    let pool_wallet_env = std::env::var("TN_POOL_WALLET").ok().filter(|s| !s.is_empty());
    if pool_wallet_env.is_some() && pool_addr_env.is_none() {
        eprintln!("M8NET TN_POOL_WALLET set without TN_POOL_ADDR — a forwarding commitment needs a pool; ignoring");
    }
    let miner_addr_hex66 = hexs(&miner_addr);
    let (spot_tx, spot_rx) = std::sync::mpsc::channel::<(String, String, u64, u64, u32)>();
    let (pool_msg_tx, pool_msg_rx) = std::sync::mpsc::channel::<serde_json::Value>();
    let gpu_busy = std::sync::Arc::new(std::sync::atomic::AtomicBool::new(false));
    let mut pool: Option<PoolLink> = None;
    let mut pool_fail_streak: u32 = 0;
    let ping_epoch = std::time::Instant::now();
    let mut ping_gate = PingGate::default();
    let mut pool_last_try = std::time::Instant::now() - std::time::Duration::from_secs(3600);
    let mut pending_fwd: Vec<u64> = Vec::new();
    // (height, tx_id, reported_at): the pool acks forwards FIFO over one
    // connection, and a reconnect loses the acks but not the pool's
    // obligations (they are keyed off the miner pk, not the socket) — the tx
    // id is kept so a reconnect can RE-REPORT the same payment instead of
    // blind-clearing (see the reconnect arm and the fwd_rereport queue). The
    // timestamp bounds the wait: the pool answers a forward report on the
    // same socket, so an ack that never lands means a desynced FIFO (a stale
    // reply drained after a reconnect shifts every match by one) — without a
    // timeout that desync parked the forwarder forever and every later round
    // went DELINQUENT in silence.
    let mut awaiting_fwd_ack: Vec<(u64, String, std::time::Instant)> = Vec::new();
    // rounds whose report was written but whose ack died with the socket:
    // drained one per loop onto the fresh session (idempotent pool answers).
    let mut fwd_rereport: Vec<(u64, String)> = Vec::new();
    // Every built forward tx whose landing this process has not confirmed.
    // The node account nonce only advances when a tx MINES, so the next build
    // must skip past every one of these; the two queues above are scheduling
    // state and lose entries on ack/collision answers, which let a later
    // round rebuild the same byte-identical tx while the first was still
    // unmined (observed: one tx id offered for h=428..441, the pool's
    // one-tx-one-round guard refusing every extra binding). Each entry
    // carries the nonce the tx was built at: the acct-face prune retires
    // an entry the moment the face's nonce moves past it (proof of
    // mining), and an ack or a settlement naming the tx retires it the
    // same way. Reusing a nonce whose tx is still unmined would create a
    // conflicting tx, and a mined-but-unretired entry would wedge every
    // later build behind a nonce gap — so retirement follows the chain,
    // never the clock.
    let mut fwd_unmined: Vec<(u64, String, u64)> = Vec::new();
    // Closed obligations: heights whose forward the pool has answered with a
    // final face (our tx funded the round, the round was already funded or
    // paid, the verified transfer landed as excess, or the round is gone).
    // Re-enqueue paths (seal advance, journal replay, ack timeout) reopen
    // such rounds; the h=522 window of 2026-12-13 minted four redundant
    // forwards for one settled round that way. A resolved height never
    // mints another tx — the forwarder drains them before it looks.
    // PERSISTED (journal line `R <h>`): the set now survives a restart.
    // The h=535 orphan re-forward of 2026-12-14 was a restart whose journal
    // replay re-armed a round the pool had already settled — the replay
    // could not know the height was resolved because only the ack arms
    // (in-memory) wrote the set. The paid push and both ack arms insert;
    // the journal snapshot carries the face; the replay reloads it.
    let mut fwd_resolved: std::collections::HashSet<u64> =
        std::collections::HashSet::new();
    // Batch B: forwarder state must survive a process restart. The pool keys
    // obligations off the miner pk, so a restarted miner that forgot its
    // unreported rounds (and the tx ids already built for them) left those
    // rounds to age into DELINQUENT in silence. Journal next to the key:
    // `P <h>` pending funding, `A <h> <tx> [nonce]` built and awaiting the
    // ack — reloaded as re-reports so the pool's idempotent answers close
    // them. The optional nonce is the one the tx was built at: restored
    // entries carry it into fwd_unmined, so the acct-face prune retires a
    // tx that mined during the downtime the moment the first acct face
    // lands; journals written before the field existed restore as u64::MAX
    // and wait to be named, as before.
    let fwd_journal = {
        let mut p = key_path.clone().into_os_string();
        p.push(".fwd.journal");
        std::path::PathBuf::from(p)
    };
    if let Ok(text) = std::fs::read_to_string(&fwd_journal) {
        for line in text.lines() {
            let mut it = line.split_whitespace();
            match (it.next(), it.next(), it.next()) {
                (Some("P"), Some(h), None) => {
                    if let Ok(h) = h.parse::<u64>() {
                        if !pending_fwd.contains(&h) {
                            pending_fwd.push(h);
                        }
                    }
                }
                (Some("A"), Some(h), Some(tx)) => {
                    if let Ok(h) = h.parse::<u64>() {
                        if !fwd_rereport.iter().any(|(x, _)| *x == h) {
                            fwd_rereport.push((h, tx.to_string()));
                        }
                        // the built tx still occupies the node nonce until it
                        // mines: keep it in the offset across restarts too.
                        // A nonce on the line restores the entry fully armed
                        // (the acct prune drops it the moment the face moves
                        // past it); a nonce-less legacy line restores as
                        // u64::MAX and waits to be named by an ack or a
                        // settlement, as before.
                        let n = it.next().and_then(|n| n.parse::<u64>().ok());
                        if !fwd_unmined
                            .iter()
                            .any(|(x, t, _)| *x == h && t == tx)
                        {
                            fwd_unmined.push((h, tx.to_string(), n.unwrap_or(u64::MAX)));
                        }
                    }
                }
                (Some("R"), Some(h), None) => {
                    // persisted terminal face: the pool settled this round —
                    // never re-forward it, even across a restart
                    if let Ok(h) = h.parse::<u64>() {
                        fwd_resolved.insert(h);
                    }
                }
                _ => {}
            }
        }
        if !pending_fwd.is_empty() || !fwd_rereport.is_empty() || !fwd_resolved.is_empty() {
            println!(
                "M8NET fwd journal: {} pending round(s), {} re-report(s), {} resolved reloaded",
                pending_fwd.len(),
                fwd_rereport.len(),
                fwd_resolved.len()
            );
        }
    }
    let mut fwd_journal_last = String::new();
    let mut fwd_fail_streak: u32 = 0;
    let mut fwd_stopped = false;
    // S2-b index-latency discipline: the pool's per-tx verification can only
    // confirm a payment after it is mined and the index snapshot refreshes.
    // A refusal that merely says "not seen yet" is benign: park the height for
    // one refresh window and retry; only a non-benign refusal counts toward
    // the manual-intervention latch. An in-flight answer never becomes a
    // failure by the clock alone: the coinbase a forward spends sits in
    // mining escrow until the miner seals it, so a legitimate payment can
    // stay unmined far past any local threshold (the 900s give-up used to
    // escalate escrow lag into five straight "failures" and killed the
    // forwarder on a tx that mined minutes later). The pool's own forward
    // deadline is the only legitimate bound — it arrives as a terminal-state
    // answer ("round delinquent"), which the benign_absent arm discards
    // without a strike. The give-up constant now only paces the diagnostic
    // line that says the payment is still parking.
    const FWD_INDEX_RETRY_S: u64 = 130;
    const FWD_INDEX_GIVEUP_S: u64 = 900;
    let mut fwd_attempt_at: std::collections::HashMap<u64, std::time::Instant> =
        std::collections::HashMap::new();
    let mut fwd_retry_at: std::collections::HashMap<u64, std::time::Instant> =
        std::collections::HashMap::new();
    // Rate limiter for the blocked-gate state lines: (state key, last print).
    let mut fwd_note: Option<(String, std::time::Instant)> = None;
    // Payment serialization: one funding tx in flight at a time. With an
    // unmined predecessor the nonce has not advanced, so the next round's
    // payment would be byte-identical (the SAME tx id) — a phantom payment
    // that cannot pay a second round. Hold the following rounds until the
    // predecessor confirms (the pool's fwd ack), then pay them in order.
    let mut fwd_in_flight: Option<u64> = None;
    // the tx id behind fwd_in_flight (kept so a reconnect can re-report the
    // in-flight round instead of orphaning an already-submitted payment)
    let mut fwd_in_flight_tx: Option<String> = None;

    // ---- backend selection (B1b-2): wgsl is the default and the live-network
    // behavior; cuda is an explicit requirement (startup KAT gate, NO silent
    // fallback); auto is the only spelling allowed to fall back to wgsl (with
    // a loud WARN). Sampling/RNG/digests stay on the shared CPU path.
    // the ARG PARSE itself moved to the head of main() (generator
    // injection, right after the --print-pk face, BEFORE pack/model/GPU-stack
    // init) so an unknown argument is judged in milliseconds instead of after
    // the whole stack has been brought up. Same faces, same exit code (2);
    // `flag_backend` is computed there and consumed below.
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
                // The context size IS the manifest n_tokens (load validates it
                // exactly; smoke-run 3 proved a +4 request is refused). The
                // mining forward autoregresses the 384-token prompt four
                // steps deep, so a mining pack must carry that headroom in
                // its manifest — the shipping dist pack does (n_tokens=388),
                // the repo reference pack does not (384) and fails closed at
                // step 1. Warn HERE, loudly, instead of failing obscurely
                // two layers down (threshold per ruling: 388 itself is a
                // qualified headroom pack; only < 388 warns).
                const MINING_N_TOKENS_MIN: usize = 384 + 4;
                if n_tok < MINING_N_TOKENS_MIN {
                    eprintln!(
                        "M8NET WARN: this pack carries no autoregressive headroom (n_tokens={n_tok} < {MINING_N_TOKENS_MIN}); cuda mining will fail-closed at step 1 — use the n388 dist pack"
                    );
                }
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
    // B1b-2c localization instrument: TN_B2C_TRACE gates per-layer x digests at
    // step 0 in BOTH arms (wgsl reads back x after each layer; cuda uses the
    // P2-era tape via logits_with_tape). Default off: no digests, no extra
    // readbacks, byte path untouched.
    let b2c_trace = std::env::var("TN_B2C_TRACE").is_ok();
    // Initialize the WGSL/Vulkan stack ONLY when the WGSL backend is active
    // (default / `--backend wgsl` / `--backend auto` fallback). Under
    // `--backend cuda`, this skips wgpu/Vulkan init, the 7.63 GiB throwaway
    // weight upload, and the 593.5 MiB `w8_i8` host-RAM allocation completely.
    let mut wgsl_fwd: Option<WgslForwardFn> = if backend == Backend::Wgsl {
        Some(build_wgsl_forward(&WgslConfig {
            dir: &dir,
            index,
            lm_wname,
            h_dim,
            layers,
            nh,
            kvh,
            hd,
            rep,
            vocab,
            inter,
            qdim,
            kvdim,
            max_n,
            top_k,
            t_mul,
            t_shift,
            act_q,
            big_q,
            log2e_v,
            freqs: &freqs,
            chain: &chain,
            atan,
            pi,
            two_pi,
            cgain,
            log2e,
            sqrt_hd,
            b2c_trace,
        }))
    } else {
        #[cfg(feature = "cuda")]
        println!("M8NET wgsl stack skipped (CUDA active; 12G single-context discipline)");
        None
    };
    wedge_beat();

    // Bounded 256-entry LRU cache mapping 32-byte work seeds to
    // `(toks, logits_digest, pow_digest)` under the immutable startup-verified
    // `pack.wq` (~30 KiB total). Shared across verify `extra_seeds`, verify
    // block `vseed`, vouch grinding, pool spotchecks, and mining attempts.
    let mut seed_cache = SeedLruCache::new(SEED_CACHE_CAP);
    let mut forward_unit_raw = |_seed: &[u8; 32],
         dr: &[u8],
         prompt: Vec<i64>,
         cancelled: Option<&std::sync::atomic::AtomicBool>|
         -> Result<(Vec<i64>, String), String> {
        // the in-flight seat the wedge watchdog's derived budget reads: taken
        // here — the ONE shared forward path — so mining, verdict, seal and
        // grind forwards all account; dropped on every exit (early ? and
        // error arms included), so the seat tracks the GPU, not the caller
        let _forward_in_flight = ForwardInFlightGuard::take();
        // CUDA arm (B1b-2): the same judge-loop semantics through the
        // kernels-cuda Forward (int8-resident tensor-core path, bit-exact vs
        // the pack oracle). Steps 0..3 fetch only the last logits row (1.21 MB
        // via `logits_last_row`) and step 4 hashes logits directly on pinned
        // host staging via `logits_digest_and_last_row` (zero triple-471 MB
        // copies).
        #[cfg(feature = "cuda")]
        {
            if let Some(f) = cuda_fwd.as_mut() {
                let mut seq: Vec<i64> = prompt;
                let mut toks: Vec<i64> = Vec::new();
                let mut logits_digest = String::new();
                for step in 0..(4 + 1) {
                    if cancelled
                        .is_some_and(|c| c.load(std::sync::atomic::Ordering::Acquire))
                    {
                        return Err(VERIFY_CANCELLED_ERR.to_string());
                    }
                    let _up_step = unit_prof_step_guard(step);
                    f.set_ids(&seq).map_err(|e| format!("cuda set_ids: {e}"))?;
                    if step == 0 && b2c_trace {
                        // one taped forward = same compute + per-layer x hashes
                        let n = seq.len();
                        let (lg_all, tp) = f
                            .logits_with_tape()
                            .map_err(|e| format!("cuda logits_with_tape: {e}"))?;
                        for (li, h) in tp.iter().enumerate() {
                            println!("B2C C L{} x_mlp {h}", li + 1);
                        }
                        let row_off: usize = (n - 1) * vocab;
                        let last_row = &lg_all[row_off..row_off + vocab];
                        let draw_u = u64::from_le_bytes(dr[step * 8..step * 8 + 8].try_into().unwrap());
                        let tok = sampler(last_row, draw_u, Some(t_mul), Some(t_shift), Some(top_k), None,
                                          act_q, big_q, log2e_v, &chain);
                        toks.push(tok as i64);
                        seq.push(tok as i64);
                    } else if step < 4 {
                        let last_row = f
                            .logits_last_row()
                            .map_err(|e| format!("cuda logits_last_row: {e}"))?;
                        let draw_u = u64::from_le_bytes(dr[step * 8..step * 8 + 8].try_into().unwrap());
                        let tok = sampler(&last_row, draw_u, Some(t_mul), Some(t_shift), Some(top_k), None,
                                          act_q, big_q, log2e_v, &chain);
                        toks.push(tok as i64);
                        seq.push(tok as i64);
                    } else {
                        let (dg, _last_row) = f
                            .logits_digest_and_last_row()
                            .map_err(|e| format!("cuda logits_digest_and_last_row: {e}"))?;
                        logits_digest = dg;
                    }
                }
                return Ok((toks, logits_digest));
            }
        }
        let wgsl = wgsl_fwd
            .as_mut()
            .ok_or_else(|| "WGSL backend not initialized".to_string())?;
        wgsl(dr, prompt, cancelled)
    };
    let mut forward_unit_cached = |seed: &[u8; 32],
         dr: &[u8],
         prompt: Vec<i64>,
         cancelled: Option<&std::sync::atomic::AtomicBool>|
         -> Result<(Vec<i64>, String, String, bool), String> {
        if let Some(hit) = seed_cache.get(seed) {
            let toks: Vec<i64> = hit.toks.iter().map(|&t| t as i64).collect();
            return Ok((toks, hexs(&hit.logits_digest), hexs(&hit.pow_digest), true));
        }
        let (toks, ld) = forward_unit_raw(seed, dr, prompt, cancelled)?;
        let pd = {
            let _up = unit_prof_guard(&UNIT_PROF.digest);
            compute_pow_digest_hex(&toks, &ld)
        };
        if let Some(entry) = make_seed_cache_entry(&toks, &ld, &pd) {
            seed_cache.insert(*seed, entry);
        }
        Ok((toks, ld, pd, false))
    };

    // ---- mining main loop
    let dom_draws: &[u8] = b"vidi/mainnet/v0/draws/v1"; // [domain-string substitution note] norma/draws/v1 -> test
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
    // liveness heartbeat interval (env-tunable for short tests;
    // default 300s = the recommended five minutes). The stats line below
    // hangs AFTER a completed mining round, so a healthy miner whose node
    // is down (3s retry ring) or whose hit is in flight (500ms poll) can
    // sit silent for many minutes — and its log mtime then lies about
    // liveness (the 12-05 incident read a 19h-frozen mtime as a dead
    // miner). The heartbeat prints at the loop TOP instead, on every path.
    let alive_secs: u64 = std::env::var("M8NET_ALIVE_SECS")
        .ok()
        .and_then(|v| v.parse().ok())
        .filter(|v| *v >= 1) // 0 would print every loop iteration (and every
        // 500ms hit-poll spin) — treat it as unset
        .unwrap_or(300);
    let mut t_alive = std::time::Instant::now();

    // C3/C4 state: persisted seal-candidate memory (helpers below). A restart
    // restores "which blocks I mined" from disk; the sealed frontier moves
    // only when a seals>=1 block is accepted, and it is persisted BEFORE the
    // next seal is built (re-sealing a covered range is a DoubleSeal slash).
    //
    // AUTHORITY ORDER: the CHAIN is authoritative, this file is only a
    // HEIGHT-PRUNED cache with fail-closed refit — it speeds the seal up and
    // is pruned by height against the tip, but hash-level truth lives on the
    // node (there is no block-by-height RPC to check against). A hash-level
    // lie therefore surfaces LATER, as a template seal refusal (the node
    // validates block_root against ITS chain) — and the refusal bisects the
    // candidate set instead of nuking it, so one stale entry costs a few
    // extra rounds rather than the whole batch's escrow. Do NOT invert this:
    // file first, chain second would seal against reorged blocks and burn
    // the 64-block window.
    let mined_log_path = key_path.with_file_name("mined_blocks.jsonl");
    let mut mined: Vec<(u64, String)> = load_mined_log(&mined_log_path);
    if !mined.is_empty() {
        println!(
            "M8NET seal memory: {} unsealed mined block(s) restored from {}",
            mined.len(),
            mined_log_path.display()
        );
    }
    // Candidate seals awaiting acceptance: (wire hexes, first, last). On a
    // seal refusal the front candidate is bisected (see the drift arm).
    let mut seal_queue: Vec<(Vec<String>, u64, u64)> = Vec::new();
    let seal_trigger: usize = std::env::var("TN_SEAL_TRIGGER")
        .ok()
        .and_then(|v| v.parse().ok())
        .filter(|v| *v >= 1) // 0 fires the trigger with an empty workset —
        // the seal builder refuses ("no mined blocks") and the face exits 7
        .unwrap_or(16);
    // L-01 batch B: the opt-in escrow auto-claim mode (default OFF — unset
    // changes nothing). The mode and the session claim key live beside the
    // trigger state; CLAIM mode (=2) disarms the template-ride trigger
    // block below (two active seal paths over overlapping ranges with
    // different roots is the same-block DoubleSeal confiscation hazard).
    let auto_claim_mode: u8 = match auto_claim_mode_parse(std::env::var("TN_AUTO_CLAIM").ok()) {
        Ok(m) => m,
        Err(e) => {
            eprintln!("M8NET FATAL: {e}");
            std::process::exit(2);
        }
    };
    let mut auto_claim_last: Option<Vec<(u64, u64, usize)>> = None;
    if auto_claim_mode >= 2 {
        eprintln!(
            "M8NET auto-claim: TN_SEAL_TRIGGER template-ride sealing is disarmed; TN_AUTO_CLAIM=2 claims through the node's {{\"seal\"}} verb per accepted block"
        );
    }
    // C4: startup rebuild — the chain is authoritative for what is KNOWN to
    // be mined by us; the jsonl cache is corrected/normalized against it.
    // Entries the cache does NOT track are sealed history (we have no record
    // of whether a landed seal already covers them): they are counted for
    // the log but NEVER re-added to the seal workset — re-sealing history
    // is the exact mechanism of the 2026-11-18 DoubleSeal self-slash
    // incident (~194 tVIDI). Fail-closed direction: an honest under-count
    // only forgoes escrow that burns recoverably after the window; an
    // over-count costs the whole stake. TN_SEAL_REBUILD=0 disables.
    if std::env::var("TN_SEAL_REBUILD")
        .ok()
        .and_then(|v| v.parse::<u64>().ok())
        .unwrap_or(1)
        != 0
    {
        match rebuild_mined_from_chain(&node_rpc_current(), &miner_addr, &mut mined) {
            Ok((known_missing, corrected, pruned, collapsed)) => {
                if known_missing + corrected + pruned + collapsed > 0 {
                    println!(
                        "M8NET seal memory rebuild: +{known_missing} from chain (already-sealed history: excluded from the seal workset), {corrected} corrected, {pruned} ghost(s) pruned, {collapsed} duplicate-height entry(ies) collapsed; {} workset entries",
                        mined.len()
                    );
                    rewrite_mined_log(&mined_log_path, &mined);
                } else {
                    println!(
                        "M8NET seal memory rebuild: cache agrees with the chain ({} workset entries)",
                        mined.len()
                    );
                }
            }
            Err(e) => {
                eprintln!("M8NET seal memory rebuild skipped: {e} (cache stands alone)");
            }
        }
    }
    // L-01 batch B: the startup escrow pass — a restart may hold unsealed
    // entries from the previous run, and the accept-time hook only fires
    // on the next win. One probe covers the restart case (the pending
    // line, and CLAIM mode submits the claim) before the loop starts.
    if auto_claim_mode >= 1 {
        auto_claim_startup(
            &node_rpc_current(),
            &miner_addr,
            &miner_sk,
            &miner_pk_bytes,
            auto_claim_mode,
            &mut auto_claim_last,
        );
    }
    // A hit answer in flight: (height, local hash, nonce, unit_ms, toks,
    // face hex, receiver). The submission runs on a background thread because
    // the node answers hitr only after gpu_recompute — which asks THIS loop
    // to serve a verify job; an inline blocking read would self-deadlock on
    // the 30s read timeout (observed live: every hit logged accept-unknown
    // and the mined-block bookkeeping never ran). The face rides the record
    // so a stale-class rejection can arm the M-b ready-hit slot.
    let mut pending_hit: Option<InFlightHit> = None;
    // pool-relayed hit in flight (S2-b §2 wire contract): (height, local hash,
    // nonce, unit_ms, toks, submitted_at). The ack comes back as {"hit": …}
    // on the pool connection and is consumed at the loop top; a 60s silence
    // takes the accept-unknown tip reconciliation, same as the node path.
    type PoolHitSnapshot = (u64, String, u64, f64, Vec<i64>, String, std::time::Instant);
    let mut pending_hit_pool: Option<PoolHitSnapshot> = None;
    let mut pool_hit_ack: Option<serde_json::Value> = None;
    // M-b ready-hit slot: a mined face held for immediate resubmission —
    // either a height-mismatch/stale rejection (the work was real; the
    // ordering just was not on this height yet — resubmit the moment the
    // tip opens the height) or a second hit for a height whose primary is
    // still in flight (submitted only if the primary is refused). At most
    // one slot: the newest face wins, the stale sweep drops anything the
    // tip has already passed.
    #[derive(Clone)]
    struct ReadyHit {
        height: u64,
        hash_hex: String,
        nonce: u64,
        unit_ms: f64,
        face_hex: String,
    }
    let mut ready_hit: Option<ReadyHit> = None;

    // work-bound vouch producer state. The producer polls the node tip on a
    // short cadence and, once the vouch face activates on-chain, signs one
    // work-bound attestation per fresh tip: it grinds the unit nonce until
    // the forward's pow digest clears VOUCH_TARGET_BITS (expected
    // 2^VOUCH_TARGET_BITS forwards on this same GPU), signs the claim into
    // the face and submits it through the node's {"vouch"} RPC. Pre-
    // activation every tick is one clock check and one cheap tip query —
    // zero forwards, byte-path untouched. TN_VOUCH_DISABLE=1 parks it.
    let mut vouch_last_poll = std::time::Instant::now() - std::time::Duration::from_secs(10);
    let mut vouched_tips: std::collections::HashSet<String> = std::collections::HashSet::new();
    let mut vouch_grind_nonce: u128 = 0;
    let vouch_disabled = std::env::var("TN_VOUCH_DISABLE").ok().as_deref() == Some("1");
    // B5 window-batched producer (runs only in the batch lane; the legacy
    // per-tip branch above stays byte-identical on its own lane). The claim
    // journal rides the key path so a restarted miner re-arms its live/
    // ground claims instead of re-grinding them (S3 §2.5).
    let vouch_slice_forwards: u32 = std::env::var("M8NET_VOUCH_SLICE")
        .ok()
        .and_then(|v| v.parse::<u32>().ok())
        .unwrap_or(2)
        .clamp(1, 64);
    let vouch_journal = {
        let mut p = key_path.clone().into_os_string();
        p.push(".vouch.journal");
        std::path::PathBuf::from(p)
    };
    let mut producer = VouchProducer::restore(vouch_journal, &miner_addr);

    // verify-only mode (TN_VERIFY_ONLY=1): the main loop keeps running its
    // top-half machinery — verdict drain (GPU serves the committee), wedge
    // heartbeat, STOP sentinel — and only the block-lottery round is gated
    // off further down. Parking OUTSIDE the loop was the 2026-12-18 bug: the
    // verdict jobs drain in-loop, so an outer park starved both committee
    // legs and froze acceptance (h=65, ~50 min).
    let verify_only = std::env::var("TN_VERIFY_ONLY").ok().as_deref() == Some("1");
    if verify_only {
        eprintln!(
            "M8NET verify-only mode: mining rounds disabled; committee face serving on {miner_rpc_listen}"
        );
    }
    let mut prefetched_verify_job: Option<VerifyJob> = None;

    // doc-89 §3.2: the reused node link — one long-lived TCP(+TLS) connection
    // the in-loop faces take turns on (tip poll, vouch tick's tip face, the
    // template fetch). A fresh dial per request paid a full TCP+TLS handshake
    // every unit (measured 224ms per handshake on a ~227ms-RTT box, 2-3
    // requests per unit); the slot resets on any transport error and the next
    // request re-dials. Per-request read timeouts stay, and the wire face is
    // unchanged: one JSON request line in, one JSON reply line out. The hit
    // submits keep their own dials (background threads and the retry loop own
    // their connections; the reuse lane stays strictly sequential).
    let mut node_link: Option<NodeLink> = None;
    // S5: the endpoint the warm link / tip / template state was built on —
    // the loop top drops all of it the moment the selector moves elsewhere
    // (failover pickup below).
    let mut s5_seen_endpoint: String = node_rpc_current();
    // doc-89 §3.1: the template cache — one offer keyed by
    // (height, tip hash, requested seals). A hit skips the {"template"}
    // roundtrip while the key holds (same tip, same seal request = the node
    // would fold the same chain face into a fresh draft); a key change, a
    // fetch error, or any `tip = None` forced refresh drops it.
    let mut tpl_cache: Option<TplCache> = None;

    loop {
        // Persist forwarder state at the loop top (batched: rewrite only when
        // the serialized face changed). A crash between a push and this point
        // loses at most the current iteration; the pool's answers are
        // idempotent, so a re-reported duplicate is benign.
        {
            let mut snap = String::new();
            for h in &pending_fwd {
                snap.push_str(&format!("P {h}\n"));
            }
            for (h, tx, _) in &awaiting_fwd_ack {
                // the build nonce rides the line when fwd_unmined knows it,
                // so a restart restores the entry fully armed for the
                // acct-face prune; entries it cannot name stay nonce-less
                match fwd_unmined.iter().find(|(fh, ft, _)| fh == h && ft == tx) {
                    Some((_, _, n)) => snap.push_str(&format!("A {h} {tx} {n}\n")),
                    None => snap.push_str(&format!("A {h} {tx}\n")),
                }
            }
            for (h, tx) in &fwd_rereport {
                match fwd_unmined.iter().find(|(fh, ft, _)| fh == h && ft == tx) {
                    Some((_, _, n)) => snap.push_str(&format!("A {h} {tx} {n}\n")),
                    None => snap.push_str(&format!("A {h} {tx}\n")),
                }
            }
            for h in &fwd_resolved {
                snap.push_str(&format!("R {h}\n"));
            }
            if snap != fwd_journal_last {
                let tmp =
                    std::path::PathBuf::from(format!("{}.tmp", fwd_journal.display()));
                if std::fs::write(&tmp, snap.as_bytes()).is_ok()
                    && std::fs::rename(&tmp, &fwd_journal).is_ok()
                {
                    fwd_journal_last = snap;
                }
            }
        }
        // liveness heartbeat at the loop top — the node-down retry
        // ring, the hit-in-flight poll and the normal round all pass here,
        // so the log always moves and `M8NET alive` is externally
        // observable liveness (see the declaration above for why the
        // stats line alone cannot do this).
        wedge_beat();
        if t_alive.elapsed().as_secs() >= alive_secs {
            println!(
                "M8NET alive tip={} hits={n_hit}",
                tip.as_ref().map(|(th, _)| *th).unwrap_or(0)
            );
            let _ = std::io::stdout().flush();
            t_alive = std::time::Instant::now();
        }
        // S5 failover pickup: if the selector moved to a different endpoint
        // (dial-strike trip or probe-driven switch), rebuild the node view
        // from the NEW endpoint — drop the warm link (it is endpoint-bound),
        // force the tip re-poll and the template refetch: a block must be
        // rebuilt from the new endpoint's template verbatim, never carried
        // over from the old endpoint's draft.
        let s5_now = node_rpc_current();
        if s5_now != s5_seen_endpoint {
            eprintln!(
                "M8NET node endpoint now {s5_now} — link dropped, tip+template refresh forced (failover pickup)"
            );
            node_link = None;
            tpl_cache_force_refresh(&mut tpl_cache);
            tip = None;
            s5_seen_endpoint = s5_now;
        }
        // consume a hit answer if the background submitter finished one
        if let Some((ph, pbh, pnonce, punit_ms, ptoks, pface, rx)) = &mut pending_hit {
            match rx.try_recv() {
                Ok(answer) => {
                    let ok = answer
                        .as_ref()
                        .ok()
                        .and_then(|v| v.get("hitr"))
                        .map(|o| o["ok"].as_bool().unwrap_or(false))
                        .unwrap_or(false);
                    if ok {
                        // the height is won: a same-height reserve is dead
                        // weight now (the node accepts one block per height)
                        if ready_hit.as_ref().map(|r| r.height) == Some(*ph) {
                            println!("M8NET ready hit h={ph} discarded (the height just landed)");
                            ready_hit = None;
                        }
                        let hitr = &answer.as_ref().unwrap()["hitr"];
                        let bh_raw = hitr["hash"].as_str().unwrap_or("").to_string();
                        let forwarded = hitr["forwarded"].as_bool().unwrap_or(false);
                        // Wire-equality gate: the ordering node echoes the
                        // accepted hash; a hash-less forwarded ack records
                        // with the local hash and reconciles against the
                        // tip like the pool-ack face. See hitr_gate.
                        let (bh, forwarded_ack) = match hitr_gate(&bh_raw, forwarded, pbh) {
                            Ok(v) => v,
                            Err(()) => {
                                eprintln!(
                                    "M8NET FATAL: node hash {}.. != local hash {}.. (wire-face mismatch); stopping",
                                    if bh_raw.is_empty() { "?" } else { &bh_raw[..16.min(bh_raw.len())] },
                                    &pbh[..16]
                                );
                                std::process::exit(6);
                            }
                        };
                        println!(
                            "M8NET HIT h={ph}{} nonce={pnonce} unit_ms={punit_ms:.0} hash={}.. toks={ptoks:?}",
                            if forwarded_ack { " (forwarded ack)" } else { "" },
                            &bh[..16.min(bh.len())]
                        );
                        // C3/C4 bookkeeping: persist the mined block as a seal
                        // candidate, and move the sealed frontier when this
                        // block carried seals (covered entries leave the set
                        // BEFORE the next seal is built — re-sealing a covered
                        // range is a DoubleSeal slash).
                        record_mined(&mut mined, *ph, &bh);
                        append_mined_log(&mined_log_path, *ph, &bh);
                        // L-01 batch B: the opt-in escrow faces at accept
                        // time (claim-by line, pending probe, CLAIM-mode
                        // pass); every miss degrades to silence and never
                        // disturbs the bookkeeping below.
                        auto_claim_on_accept(
                            *ph,
                            auto_claim_mode,
                            &mined,
                            seal_trigger,
                            &seal_queue,
                            &node_rpc_current(),
                            &miner_addr,
                            &miner_sk,
                            &miner_pk_bytes,
                            &mut auto_claim_last,
                        );
                        // S2-b §4: the accepted block opens the forwarding
                        // obligation (settle pools, committed hello only —
                        // the liquidity-aware forwarder below moves the
                        // coinbase once it matures into spendable balance)
                        let fwd_h = *ph;
                        if pool.as_ref().map(|pl| pl.committed).unwrap_or(false)
                            && !pending_fwd.contains(&fwd_h)
                        {
                            pending_fwd.push(fwd_h);
                        }
                        if let Some((_, qf, ql)) = seal_queue.first().cloned() {
                            mined.retain(|(mh, _)| *mh > ql);
                            rewrite_mined_log(&mined_log_path, &mined);
                            seal_queue.remove(0);
                            println!(
                                "M8NET seal frontier advanced to h={ql} (seal covered [{qf}..={ql}]): {} candidate(s) remain",
                                mined.len()
                            );
                        }
                    } else if let Err(e) = &answer {
                        eprintln!("M8NET hit: no hitr answer ({e}); refreshing tip (accept-unknown)");
                    } else {
                        // hitr ok:false. V2-1: a stale-class rejection after a
                        // resubmit may still mean OUR block landed (lost reply
                        // + resubmit race). Check the chain: tip == our hash
                        // -> bookkeep as mined; otherwise a plain reject.
                        let err_text = answer
                            .as_ref()
                            .ok()
                            .and_then(|v| v.get("hitr"))
                            .and_then(|o| o["err"].as_str())
                            .unwrap_or("")
                            .to_string();
                        let stale_class = hit_stale_class(&err_text);
                        let landed = stale_class && tip_hash_is(&node_rpc_current(), pbh);
                        if landed {
                            if ready_hit.as_ref().map(|r| r.height) == Some(*ph) {
                                println!("M8NET ready hit h={ph} discarded (the height just landed)");
                                ready_hit = None;
                            }
                            println!(
                                "M8NET HIT h={ph} (recovered: hitr said {err_text:?} but tip == our hash) nonce={pnonce} unit_ms={punit_ms:.0} hash={}.. toks={ptoks:?}",
                                &pbh[..16.min(pbh.len())]
                            );
                            record_mined(&mut mined, *ph, pbh);
                            append_mined_log(&mined_log_path, *ph, pbh);
                            // L-01 batch B: same opt-in escrow faces on the
                            // recovered landing (the block is real).
                            auto_claim_on_accept(
                                *ph,
                                auto_claim_mode,
                                &mined,
                                seal_trigger,
                                &seal_queue,
                                &node_rpc_current(),
                                &miner_addr,
                                &miner_sk,
                                &miner_pk_bytes,
                                &mut auto_claim_last,
                            );
                            // S2-b §4: same obligation hook on the recovered
                            // landing (hitr said stale but the chain has our
                            // hash — the block is real, the forward is owed)
                            let fwd_h = *ph;
                            if pool.as_ref().map(|pl| pl.committed).unwrap_or(false)
                                && !pending_fwd.contains(&fwd_h)
                            {
                                pending_fwd.push(fwd_h);
                            }
                            if let Some((_, qf, ql)) = seal_queue.first().cloned() {
                                mined.retain(|(mh, _)| *mh > ql);
                                rewrite_mined_log(&mined_log_path, &mined);
                                seal_queue.remove(0);
                                println!(
                                    "M8NET seal frontier advanced to h={ql} (seal covered [{qf}..={ql}]): {} candidate(s) remain",
                                    mined.len()
                                );
                            }
                        } else {
                            println!("M8NET hit rejected h={ph}: {answer:?}");
                            // M-b: a stale-class rejection means the work was
                            // real but the ordering was not on this height (or
                            // already moved past it) — arm the ready slot so
                            // the face resubmits the moment its height opens
                            // again; the tip sweep drops it if the chain moved
                            // on. A typed non-stale rejection is a dead face —
                            // never held.
                            if stale_class && ready_hit.is_none() {
                                println!("M8NET hit h={ph} face retained for resubmit (ready slot)");
                                ready_hit = Some(ReadyHit {
                                    height: *ph,
                                    hash_hex: pbh.clone(),
                                    nonce: *pnonce,
                                    unit_ms: *punit_ms,
                                    face_hex: pface.clone(),
                                });
                            }
                        }
                    }
                    pending_hit = None;
                    tip = None; // force a tip refresh
                    tpl_cache_force_refresh(&mut tpl_cache);
                }
                Err(std::sync::mpsc::TryRecvError::Empty) => {}
                Err(std::sync::mpsc::TryRecvError::Disconnected) => {
                    pending_hit = None;
                    tip = None;
                    tpl_cache_force_refresh(&mut tpl_cache);
                }
            }
        }
        // (a) verify jobs first (served in GPU idle windows; peer-side full recomputation on block acceptance = core of v0 proof of work)
        // fix 3: every verdict is SIGNED over the shared vr preimage
        // (tnet_core::keys::vr_sig_* — the ONE implementation, same builder the
        // ordering verifies through). ok=false rejections sign through the
        // zeroed-slot branch: a lying rejection is attributable to this key.
        while let Some(VerifyJob {
            seed: vseed,
            nonce: vnonce,
            height: vheight,
            miner: vminer,
            extra_seeds,
            cancelled,
            back,
        }) = prefetched_verify_job.take().or_else(|| job_rx.try_recv().ok())
        {
            pending_verify_jobs.fetch_sub(1, std::sync::atomic::Ordering::Relaxed);
            // re-probe the stop file at EVERY job boundary — the queue
            // drains serially (one full forward per job) and the loop-bottom
            // probe is unreachable while it runs; without this a busy verify
            // queue holds the main loop for the whole queue depth and the
            // control plane goes silent (2026-11-30 stall family). Jobs left
            // queued stay in the channel: if the stop file is removed before
            // the loop-bottom probe fires, the next round serves them.
            if stop_file_set() {
                println!("M8NET stop-file detected in verify queue, exiting gracefully");
                break;
            }
            if cancelled.load(std::sync::atomic::Ordering::Acquire) {
                println!(
                    "M8NET verify seed={}.. h={vheight} -> CANCELLED before start (caller gone)",
                    &hexs(&vseed)[..16]
                );
                wedge_beat();
                continue;
            }
            let t0v = std::time::Instant::now();
            // The verdict version is decided ONCE per job, by the REQUEST
            // height the ordering carried (v2 at/after the verify-committee
            // pin, the shipped v1 below it — byte-identical legacy behavior).
            let v2_signed = matches!(
                tnet_core::v03::VERIFY_COMMITTEE_ACTIVATION_HEIGHT,
                Some(a) if vheight >= a
            );
            let mut cache_hits: usize = 0;
            // Activation-gated vouch-work answers: ONE forward per requested
            // extra seed (or 0 ms LRU cache hit), the exact same shape as the
            // block unit (prompt_from_seed(151936, 384) + draws + digest chain
            // — the node derived these seeds as
            // sha256(DOMAIN_VOUCH_WORK || block_hash || signer || nonce)).
            // A failed forward answers ok=false with zeroed digests — the
            // entry is never omitted (the signed preimage carries one
            // (seed, logits) pair per requested seed) and the node's
            // semantic layer rejects on ok=false. An empty list (legacy
            // request) runs no extra forwards and adds no key to the answer.
            // If the caller disconnects mid-job, abort immediately without
            // running the remaining seeds.
            let zero32 = "00".repeat(32);
            let Some(extra_answers) = extra_forward_answers_cancellable(
                    &extra_seeds,
                    &cancelled,
                    |es| {
                        let unit = (|| -> Result<(String, String, bool, bool), String> {
                            let prompt = pow2_pcg64::prompt_from_seed(es, 151936, 384);
                            let dr = draws_bytes(es, 4, dom_draws);
                            let (_toks, ld, pd, hit) =
                                forward_unit_cached(es, &dr, prompt, Some(&cancelled))?;
                            // the ok verdict reads the single height-derived
                            // source (S3 §6): vheight is the carrying block
                            // height the job tuple carries, so a batch-active
                            // height judges at the batch bits and every
                            // pre-batch height keeps today's constant —
                            // monotone, so an 8-bit claim can never be judged
                            // under a 4-bit target it fails
                            let ok = tnet_core::validate::check_target_v2(
                                &pd,
                                tnet_core::v03::vouch_target_bits_at(vheight),
                            );
                            Ok((ld, pd, ok, hit))
                        })();
                        match unit {
                            Ok((ld, pd, ok, hit)) => {
                                if hit {
                                    cache_hits += 1;
                                }
                                Some((*es, ld, pd, ok))
                            }
                            Err(_) if cancelled.load(std::sync::atomic::Ordering::Acquire) => None,
                            Err(_) => Some((*es, zero32.clone(), zero32.clone(), false)),
                        }
                    },
                    wedge_beat,
                )
            else {
                println!(
                    "M8NET verify seed={}.. h={vheight} -> CANCELLED during extra_seeds ({:.1}s)",
                    &hexs(&vseed)[..16],
                    t0v.elapsed().as_secs_f64()
                );
                wedge_beat();
                continue;
            };
            if cancelled.load(std::sync::atomic::Ordering::Acquire) {
                println!(
                    "M8NET verify seed={}.. h={vheight} -> CANCELLED before block unit ({:.1}s)",
                    &hexs(&vseed)[..16],
                    t0v.elapsed().as_secs_f64()
                );
                wedge_beat();
                continue;
            }
            // (seed, logits) pairs for the verdict preimage's extra section:
            // decoded from the answers above (a zeroed-digest failure entry
            // still binds — the node decodes the same hex it checks).
            let extra_pairs: Vec<([u8; 32], [u8; 32])> = extra_answers
                .iter()
                .map(|(s, ld, _, _)| {
                    let lg = hexb_v(ld)
                        .ok()
                        .filter(|b| b.len() == 32)
                        .map(|b| {
                            let mut a = [0u8; 32];
                            a.copy_from_slice(&b);
                            a
                        })
                        .unwrap_or([0u8; 32]);
                    (*s, lg)
                })
                .collect();
            // JSON answers, attached ONLY when the request carried
            // extra_seeds (a legacy request gets a byte-identical answer);
            // the node builds its expected signature fields from THESE
            // entries, so the pairs cannot ride unsigned.
            let extra_json: Vec<serde_json::Value> = extra_answers
                .iter()
                .map(|(s, ld, pd, ok)| {
                    serde_json::json!({
                        "seed": hexs(s), "logits_digest": ld, "pow_digest": pd, "ok": ok,
                    })
                })
                .collect();
            let block_fwd = (|| -> Result<(Vec<i64>, String, String, String, bool), String> {
                let prompt = pow2_pcg64::prompt_from_seed(&vseed, 151936, 384);
                let ps = {
                    let mut hh = Sha256::new();
                    for t in &prompt {
                        hh.update(t.to_le_bytes());
                    }
                    hexs(&hh.finalize())
                };
                let dr = draws_bytes(&vseed, 4, dom_draws);
                let (toks, ld, pd, hit) =
                    forward_unit_cached(&vseed, &dr, prompt, Some(&cancelled))?;
                Ok((toks, ld, pd, ps, hit))
            })();
            if block_fwd.is_err() && cancelled.load(std::sync::atomic::Ordering::Acquire) {
                println!(
                    "M8NET verify seed={}.. h={vheight} -> CANCELLED during block unit ({:.1}s)",
                    &hexs(&vseed)[..16],
                    t0v.elapsed().as_secs_f64()
                );
                wedge_beat();
                continue;
            }
            let resp = match block_fwd.map(|(toks, ld, pd, ps, hit)| {
                if hit {
                    cache_hits += 1;
                }
                (toks, ld, pd, ps)
            }) {
                Ok((toks, ld, pd, ps)) => {
                    let mut r = serde_json::json!({"vr": {"ok": true, "err": null,
                        "toks": toks, "logits_digest": ld, "pow_digest": pd, "prompt_sha": ps}});
                    // additive vouch answers ride only when requested (a
                    // legacy request keeps its byte-identical answer shape)
                    if !extra_seeds.is_empty() {
                        r["vr"]["extra"] = serde_json::Value::Array(extra_json.clone());
                    }
                    // The verdict version follows the REQUEST height: at/after
                    // the verify-committee pin the v2 preimage binds the
                    // measured recompute wall-clock (signature payload only);
                    // below the pin the v1 call and the answer face stay
                    // byte-identical to the shipped behavior.
                    let vduration_ms = t0v.elapsed().as_millis() as u64;
                    attach_duration_face(v2_signed, &mut r, vduration_ms);
                    match vr_sig_sign_for_height(&miner_sk, &tnet_core::keys::VrSignFields {
                        seed: &vseed, nonce: vnonce, height: vheight, miner: &vminer,
                        ok: true, toks: &r["vr"]["toks"].as_array().cloned().unwrap_or_default()
                            .iter().filter_map(|x| x.as_i64()).collect::<Vec<i64>>(),
                        logits_digest_hex: ld.as_str(), pow_digest_hex: pd.as_str(), prompt_sha_hex: ps.as_str(),
                        extra: &extra_pairs,
                    }, vheight, vduration_ms) {
                        Ok(sig) => {
                            r["vr"]["pk"] = serde_json::Value::String(hexs(&miner_pk_bytes));
                            r["vr"]["sig"] = serde_json::Value::String(hexs(&sig));
                        }
                        Err(e) => eprintln!("M8NET vr sign failed (unsigned response): {e}"),
                    }
                    // (pack report): the signed running-pack claim rides
                    // the verify response (channel A). Independent preimage from
                    // the frozen verdict preimage; bound to (addr, digest, height).
                    let pack_addr = tnet_core::v03::addr_bytes_of_pk(&miner_pk_bytes);
                    let pack_fields = tnet_core::keys::PackReportFields {
                        addr: &pack_addr,
                        digest_hex: &pack_digest_full,
                        height: vheight,
                    };
                    match tnet_core::keys::pack_report_sign(&miner_sk, &pack_fields) {
                        Ok(sig) => {
                            r["vr"]["pack"] = serde_json::json!({
                                "digest": pack_digest_full,
                                "height": vheight,
                                "sig": hexs(&sig),
                            });
                        }
                        Err(e) => eprintln!("M8NET pack report sign failed: {e}"),
                    }
                    // (K8): signed recompute receipt — carries the whole
                    // re-execution input so the receipt is itself a challenge
                    // artifact (a third party can re-run seed→toks and compare).
                    // Independent domain from vr_sig/pack; additive `vr.receipt`.
                    let rcpt_fields = tnet_core::keys::VerifyReceiptFields {
                        endpoint_addr: &pack_addr,
                        height: vheight,
                        seed: &vseed,
                        miner: &vminer,
                        toks: &r["vr"]["toks"].as_array().cloned().unwrap_or_default()
                            .iter().filter_map(|x| x.as_i64()).collect::<Vec<i64>>(),
                        logits_digest_hex: ld.as_str(),
                        pow_digest_hex: pd.as_str(),
                        ok: true,
                    };
                    match tnet_core::keys::verify_receipt_sign(&miner_sk, &rcpt_fields) {
                        Ok(sig) => {
                            r["vr"]["receipt"] = serde_json::Value::String(hexs(&sig));
                        }
                        Err(e) => eprintln!("M8NET vr receipt sign failed: {e}"),
                    }
                    r
                }
                Err(e) => {
                    let mut r = serde_json::json!({"vr": {"ok": false, "err": e, "toks": null,
                        "logits_digest": null, "pow_digest": null, "prompt_sha": null}});
                    // additive vouch answers ride a rejection verdict too (a
                    // legacy request keeps its byte-identical answer shape)
                    if !extra_seeds.is_empty() {
                        r["vr"]["extra"] = serde_json::Value::Array(extra_json.clone());
                    }
                    // Same height-keyed version choice as the PASS face: a
                    // lying rejection at/after the pin binds the recompute
                    // duration too (attributable either way).
                    let vduration_ms = t0v.elapsed().as_millis() as u64;
                    attach_duration_face(v2_signed, &mut r, vduration_ms);
                    match vr_sig_sign_for_height(&miner_sk, &tnet_core::keys::VrSignFields {
                        seed: &vseed, nonce: vnonce, height: vheight, miner: &vminer,
                        ok: false, toks: &[], logits_digest_hex: "", pow_digest_hex: "", prompt_sha_hex: "",
                        extra: &extra_pairs,
                    }, vheight, vduration_ms) {
                        Ok(sig) => {
                            r["vr"]["pk"] = serde_json::Value::String(hexs(&miner_pk_bytes));
                            r["vr"]["sig"] = serde_json::Value::String(hexs(&sig));
                        }
                        Err(e2) => eprintln!("M8NET vr sign failed (unsigned response): {e2}"),
                    }
                    // same signed pack report on a rejection verdict —
                    // the pack claim is about what this miner runs, not about
                    // the verdict.
                    let pack_addr = tnet_core::v03::addr_bytes_of_pk(&miner_pk_bytes);
                    let pack_fields = tnet_core::keys::PackReportFields {
                        addr: &pack_addr,
                        digest_hex: &pack_digest_full,
                        height: vheight,
                    };
                    match tnet_core::keys::pack_report_sign(&miner_sk, &pack_fields) {
                        Ok(sig) => {
                            r["vr"]["pack"] = serde_json::json!({
                                "digest": pack_digest_full,
                                "height": vheight,
                                "sig": hexs(&sig),
                            });
                        }
                        Err(e3) => eprintln!("M8NET pack report sign failed: {e3}"),
                    }
                    r
                }
            };
            println!(
                "M8NET verify seed={}.. h={vheight} → {} ({:.1}s, cache_hits={cache_hits}/{})",
                &hexs(&vseed)[..16],
                if resp["vr"]["ok"].as_bool().unwrap() { "PASS" } else { "FAIL" },
                t0v.elapsed().as_secs_f64(),
                1 + extra_seeds.len(),
            );
            let _ = back.send(serde_json::to_string(&resp).unwrap() + "\n");
            // liveness inside the drain: a deep verify queue used to hold the
            // main loop past the heartbeat interval (each job is a full
            // forward) and the log mtime went stale mid-drain — the exact
            // frozen-mtime false-alarm face the heartbeat was built to kill
            wedge_beat();
            if t_alive.elapsed().as_secs() >= alive_secs {
                println!("M8NET alive (verify drain) tip={} hits={n_hit}",
                    tip.as_ref().map(|(th, _)| *th).unwrap_or(0));
                let _ = std::io::stdout().flush();
                t_alive = std::time::Instant::now();
            }
        }

        // (a2) pool share/fwd acks (S2-b): the reader thread forwards every
        // non-spotcheck line here; the loop top is the single consumer — no
        // cross-thread mutable pool state. Share acks carry the vardiff
        // successor (the pool proxies the share difficulty); fwd acks
        // resolve FIFO against what this loop reported (one report per
        // loop, one connection, never reordered).
        while let Ok(mv) = pool_msg_rx.try_recv() {
            // any line back — share ack, fwd ack, tip answer, anything —
            // proves the session answers; the ping gate only dies on silence
            ping_gate.on_answer();
            if let Some(sh) = mv.get("share") {
                if sh["ok"].as_bool() == Some(true) {
                    if let Some(next) = sh["next_target_bits"].as_u64() {
                        // vardiff successor must stay in-domain: 0 (or huge)
                        // used to be accepted verbatim — a 0 floored at 1 bit
                        // by the classify clamp and turned ~half of all units
                        // into share lines; keep the last good target instead
                        if (1..=u32::MAX as u64).contains(&next) {
                            if let Some(pl) = pool.as_mut() {
                                pl.share_bits = next as u32;
                            }
                        } else {
                            eprintln!(
                                "M8NET pool: share ack carries out-of-domain next_target_bits ({next}); keeping the current target"
                            );
                        }
                    }
                } else {
                    eprintln!(
                        "M8NET pool share rejected: {}",
                        sh["err"].as_str().unwrap_or("?")
                    );
                }
            }
            if let Some(fw) = mv.get("fwd") {
                if awaiting_fwd_ack.is_empty() {
                    eprintln!(
                        "M8NET pool fwd ack with no outstanding report — ignored (state desync)"
                    );
                } else if let Some((ack_h, ack_tx, _)) = awaiting_fwd_ack.first().cloned() {
                    awaiting_fwd_ack.remove(0);
                    let fw_ok = fw["ok"].as_bool().unwrap_or(false);
                    let err_txt = fw["err"].as_str().unwrap_or("?").to_string();
                    // Success-shaped refusals: an explicit accept, or a named
                    // obligation state that means the round is ALREADY
                    // satisfied ("already funded" / "already paid"). A
                    // re-report after a lost ack lands here — the payment is
                    // on file, so neither may ever count as a failure.
                    let already_funded = err_txt.contains("already funded");
                    let already_paid = err_txt.contains("already paid");
                    // Same-nonce collision across rounds: the pool names a
                    // DIFFERENT round as the funded one and asks for a fresh
                    // tx. That is not "this round is satisfied" — it must
                    // retry once the nonce advances, or this round starves.
                    let funded_other_round = err_txt.contains("already funded round h=");
                    if fw_ok || (already_funded && !funded_other_round) || already_paid {
                        println!(
                            "M8NET pool fwd accepted h={ack_h} ({} ladder)",
                            fw["verified"]
                                .as_str()
                                .unwrap_or(if fw_ok { "?" } else { "prior report stands" })
                        );
                        fwd_fail_streak = 0;
                        fwd_attempt_at.remove(&ack_h);
                        fwd_retry_at.remove(&ack_h);
                        // our tx funded this round: the node nonce advanced
                        fwd_unmined.retain(|(h, t, _)| !(*h == ack_h && t == &ack_tx));
                        if fwd_in_flight == Some(ack_h) {
                            fwd_in_flight = None; // confirmed: the queue may advance
                            fwd_in_flight_tx = None;
                        }
                        // A final face: the round needs no further forward —
                        // seal it shut against every re-enqueue path.
                        fwd_resolved.insert(ack_h);
                    } else {
                        // Classification (S2-b index-latency discipline):
                        //  - unknown round (the pool restarted and its memory
                        //    state is gone): discard silently, never strike;
                        //  - our own payment still in flight (mined/index lag):
                        //    park for one refresh window, never strike until a
                        //    real timeout;
                        //  - everything else is a real failure.
                        // Terminal-state refusals: the round can never be
                        // funded by forwarding (deadline passed, escrow
                        // burned, roster empty, commitment expired) or the
                        // pool no longer knows it — drop the height: never a
                        // strike, never another tx.
                        let benign_absent = err_txt.contains("no obligation for this round")
                            || err_txt.contains("round delinquent")
                            || err_txt.contains("round burned")
                            || err_txt.contains("round skipped")
                            || err_txt.contains("round expired");
                        // Transient refusals: the payment or the pool's view
                        // of it is still in flight — the index has not seen
                        // the tx yet, the node already has it, the finder's
                        // liquidity clock has not opened on the pool's
                        // follower, or the tx funded a DIFFERENT round and a
                        // fresh one is required. All resolve on a later
                        // retry; none may count toward the failure latch (a
                        // follower-lag streak used to stop the forwarder).
                        let benign_inflight = err_txt.contains("tx not found by the index")
                            || err_txt.contains("already pooled")
                            || err_txt.contains("round still funding")
                            || funded_other_round;
                        if funded_other_round {
                            // the tx mined for ANOTHER round: it no longer
                            // occupies the nonce, but this round still needs
                            // a fresh forward
                            fwd_unmined.retain(|(_, t, _)| t != &ack_tx);
                        }
                        if benign_absent {
                            eprintln!(
                                "M8NET pool fwd dropped h={ack_h}: {err_txt} (benign: terminal/absent round, discarded)"
                            );
                            fwd_attempt_at.remove(&ack_h);
                            fwd_retry_at.remove(&ack_h);
                            if fwd_in_flight == Some(ack_h) {
                                fwd_in_flight = None; // the round is gone: release the queue
                                fwd_in_flight_tx = None;
                            }
                            // The round can never be forwarded again — seal
                            // it shut like any other final face.
                            fwd_resolved.insert(ack_h);
                        } else {
                            let first = *fwd_attempt_at
                                .entry(ack_h)
                                .or_insert_with(std::time::Instant::now);
                            // In-flight answers never arm the latch, however
                            // long they have been pending: escrow/seal lag is
                            // the pool's clock to judge, not ours (the pool's
                            // deadline answer is benign_absent above). The
                            // give-up mark only raises the diagnostic voice.
                            let real = fwd_refusal_counts(benign_inflight);
                            if benign_inflight
                                && first.elapsed().as_secs() >= FWD_INDEX_GIVEUP_S
                            {
                                eprintln!(
                                    "M8NET pool fwd h={ack_h}: still unverified after \
                                     {FWD_INDEX_GIVEUP_S}s ({err_txt}) — parking, not \
                                     striking (escrow/seal lag; the pool watcher binds \
                                     the tx when it mines)"
                                );
                                // one note per give-up window, not every retry
                                fwd_attempt_at.insert(ack_h, std::time::Instant::now());
                            }
                            if real {
                                fwd_fail_streak += 1;
                            }
                            eprintln!(
                                "M8NET pool fwd refused h={ack_h}: {err_txt} (retry in <= {FWD_INDEX_RETRY_S}s; streak {fwd_fail_streak}{})",
                                if real { "" } else { "; benign in-flight, not counted" }
                            );
                            if !pending_fwd.contains(&ack_h) {
                                pending_fwd.push(ack_h);
                            }
                            fwd_retry_at.insert(
                                ack_h,
                                std::time::Instant::now()
                                    + std::time::Duration::from_secs(FWD_INDEX_RETRY_S),
                            );
                            // The refusal is an ANSWER: the report is
                            // resolved (not accepted), so the single-
                            // in-flight gate must reopen or the paced retry
                            // below can never fire — the forwarder wedged
                            // here with no log line at all. The 130s pacing
                            // window keeps the retry from hot-looping; a
                            // rebuilt tx over the same nonce is byte-
                            // identical (the pool's first-binding credits
                            // that one payment, the node's dedupe answers
                            // "already pooled" benignly).
                            if fwd_in_flight == Some(ack_h) {
                                fwd_in_flight = None;
                                fwd_in_flight_tx = None;
                            }
                            if real && fwd_fail_streak >= 5 {
                                eprintln!("M8NET pool fwd: 5 consecutive failures — stopping auto-fwd (manual intervention face)");
                                fwd_stopped = true;
                                pending_fwd.clear();
                            }
                        }
                    }
                }
            }
            if let Some(pd) = mv.get("paid") {
                // the pool pushes the settlement face when the
                // window pays — the miner's own earnings receipt line.
                let tx = pd["tx_id"].as_str().unwrap_or("?");
                let pd_h = pd["height"].as_u64().unwrap_or(0);
                // a settlement naming OUR tx proves it mined: that forward
                // no longer occupies the node nonce
                fwd_unmined.retain(|(h, t, _)| !(*h == pd_h && t == tx));
                // terminal-state gate: the pool paid this round — the height
                // is resolved and never re-enters the forwarder, even after
                // a restart (the journal carries the face; the h=535 orphan
                // re-forward of 2026-12-14 was a restart without it)
                if pd_h != 0 {
                    fwd_resolved.insert(pd_h);
                }
                eprintln!(
                    "M8NET pool paid h={}: {} atoms (tx {}..) — settlement receipt landed",
                    pd["height"].as_u64().unwrap_or(0),
                    pd["amount"].as_u64().unwrap_or(0),
                    &tx[..16.min(tx.len())]
                );
            }
            if let Some(hit_ack) = mv.get("hit") {
                // an ack is only meaningful while a relayed hit is pending —
                // a late ack arriving after the 60s timeout (or a hostile
                // line while idle) used to sit in the slot and poison the
                // NEXT hit's bookkeeping (declared rejected without a chain
                // check; its obligation then never opened → DELINQUENT)
                if pending_hit_pool.is_some() {
                    pool_hit_ack = Some(hit_ack.clone());
                } else {
                    eprintln!(
                        "M8NET pool: hit ack with no relayed hit pending — dropped (stale or spurious)"
                    );
                }
            }
        }
        // pool-relayed hit ack (S2-b §2 wire contract): the pool answers
        // {"hit": …} once its node relay lands — normalized here into the
        // same bookkeeping faces as the node's hitr. No hash echo rides the
        // pool ack (the wire-equality gate is a node-direct face); a false
        // reject still reconciles against the chain tip, and a 60s-silent
        // relay takes the same accept-unknown fallback.
        if let Some((ph2, pbh2, pnonce2, punit2, ptoks2, pface2, submitted_at)) =
            pending_hit_pool.take()
        {
            let ack = pool_hit_ack.take();
            let timed_out =
                ack.is_none() && submitted_at.elapsed() >= std::time::Duration::from_secs(60);
            if ack.is_none() && !timed_out {
                // still in flight — put it back and carry on
                pending_hit_pool = Some((ph2, pbh2, pnonce2, punit2, ptoks2, pface2, submitted_at));
            } else {
                if timed_out {
                    eprintln!("M8NET hit: pool relay silent 60s (accept-unknown); reconciling against the chain tip");
                }
                let ok = ack
                    .as_ref()
                    .map(|a| a["ok"].as_bool().unwrap_or(false))
                    .unwrap_or(false);
                let tip_landed = !ok && tip_hash_is(&node_rpc_current(), &pbh2);
                if ok || tip_landed {
                    if ready_hit.as_ref().map(|r| r.height) == Some(ph2) {
                        println!("M8NET ready hit h={ph2} discarded (the height just landed)");
                        ready_hit = None;
                    }
                    println!(
                        "M8NET HIT h={ph2} (pool relay{}) nonce={pnonce2} unit_ms={punit2:.0} hash={}.. toks={ptoks2:?}",
                        if ok { " ack" } else { " tip-reconciled" },
                        &pbh2[..16.min(pbh2.len())]
                    );
                    record_mined(&mut mined, ph2, &pbh2);
                    append_mined_log(&mined_log_path, ph2, &pbh2);
                    // L-01 batch B: same opt-in escrow faces on the pool
                    // landing (ack or tip-reconciled — the block is real).
                    auto_claim_on_accept(
                        ph2,
                        auto_claim_mode,
                        &mined,
                        seal_trigger,
                        &seal_queue,
                        &node_rpc_current(),
                        &miner_addr,
                        &miner_sk,
                        &miner_pk_bytes,
                        &mut auto_claim_last,
                    );
                    if let Some((_, qf, ql)) = seal_queue.first().cloned() {
                        mined.retain(|(mh, _)| *mh > ql);
                        rewrite_mined_log(&mined_log_path, &mined);
                        seal_queue.remove(0);
                        println!(
                            "M8NET seal frontier advanced to h={ql} (seal covered [{qf}..={ql}]): {} candidate(s) remain",
                            mined.len()
                        );
                    }
                    let fwd_h = ph2;
                    if pool.as_ref().map(|pl| pl.committed).unwrap_or(false)
                        && !pending_fwd.contains(&fwd_h)
                    {
                        pending_fwd.push(fwd_h);
                    }
                } else if timed_out {
                    // The write into the old socket succeeded but the pool
                    // never saw (or never relayed) the hit, and the tip does
                    // not carry our block: ONE direct-node submit of the SAME
                    // face before the face goes stale. Node-side single
                    // acceptance per height makes the duplicate safe; without
                    // this the block reward was lost permanently.
                    eprintln!("M8NET hit: pool relay lost h={ph2}; one direct-node resubmit of the same face");
                    let req2 = hit_req(
                        &pface2,
                        pending_verify_jobs.load(std::sync::atomic::Ordering::Relaxed) == 0,
                        &miner_rpc_listen,
                    );
                    match hit_submit_once(&node_rpc_current(), &req2, 12) {
                        Ok(v) => {
                            let ok2 = v
                                .get("hitr")
                                .map(|o| o["ok"].as_bool().unwrap_or(false))
                                .unwrap_or(false);
                            let bh2s = v
                                .get("hitr")
                                .and_then(|o| o["hash"].as_str())
                                .unwrap_or("")
                                .to_string();
                            if ok2 && (bh2s.is_empty() || bh2s == pbh2) {
                                println!(
                                    "M8NET HIT h={ph2} (direct resubmit) nonce={pnonce2} unit_ms={punit2:.0} hash={}..",
                                    &pbh2[..16.min(pbh2.len())]
                                );
                                record_mined(&mut mined, ph2, &pbh2);
                                append_mined_log(&mined_log_path, ph2, &pbh2);
                                // L-01 batch B: same opt-in escrow faces on
                                // the direct-resubmit landing.
                                auto_claim_on_accept(
                                    ph2,
                                    auto_claim_mode,
                                    &mined,
                                    seal_trigger,
                                    &seal_queue,
                                    &node_rpc_current(),
                                    &miner_addr,
                                    &miner_sk,
                                    &miner_pk_bytes,
                                    &mut auto_claim_last,
                                );
                                if let Some((_, qf, ql)) = seal_queue.first().cloned() {
                                    mined.retain(|(mh, _)| *mh > ql);
                                    rewrite_mined_log(&mined_log_path, &mined);
                                    seal_queue.remove(0);
                                    println!(
                                        "M8NET seal frontier advanced to h={ql} (seal covered [{qf}..={ql}]): {} candidate(s) remain",
                                        mined.len()
                                    );
                                }
                                let fwd_h = ph2;
                                if pool.as_ref().map(|pl| pl.committed).unwrap_or(false)
                                    && !pending_fwd.contains(&fwd_h)
                                {
                                    pending_fwd.push(fwd_h);
                                }
                            } else {
                                let err2 = v
                                    .get("hitr")
                                    .and_then(|o| o["err"].as_str())
                                    .unwrap_or("")
                                    .to_string();
                                println!(
                                    "M8NET hit rejected h={ph2} (direct resubmit): hitr ok={ok2} hash={bh2s}"
                                );
                                // M-b: the face was real, the ordering was
                                // simply behind — arm the ready slot exactly
                                // like the node-path rejection above.
                                if hit_stale_class(&err2) && ready_hit.is_none() {
                                    println!("M8NET hit h={ph2} face retained for resubmit (ready slot)");
                                    ready_hit = Some(ReadyHit {
                                        height: ph2,
                                        hash_hex: pbh2.clone(),
                                        nonce: pnonce2,
                                        unit_ms: punit2,
                                        face_hex: pface2.clone(),
                                    });
                                }
                            }
                        }
                        Err(e) => {
                            println!(
                                "M8NET hit rejected h={ph2} (pool relay, direct resubmit also failed): {e} — the reward is lost if the block never landed"
                            );
                        }
                    }
                } else {
                    println!("M8NET hit rejected h={ph2} (pool relay): {ack:?}");
                    // M-b: the relay's height gate was behind the miner (the
                    // measured "got N+1 want N" flight-window reject) — the
                    // face is retained and resubmits the moment the tip opens
                    // its height, instead of being discarded and re-mined
                    // (30s+ of lead work lost per the pool deep-dive).
                    let err3 = ack
                        .as_ref()
                        .and_then(|a| a.get("err"))
                        .and_then(|e| e.as_str())
                        .unwrap_or("");
                    if hit_stale_class(err3) && ready_hit.is_none() {
                        println!("M8NET hit h={ph2} face retained for resubmit (ready slot)");
                        ready_hit = Some(ReadyHit {
                            height: ph2,
                            hash_hex: pbh2.clone(),
                            nonce: pnonce2,
                            unit_ms: punit2,
                            face_hex: pface2.clone(),
                        });
                    }
                }
                tip = None; // force a tip refresh
                tpl_cache_force_refresh(&mut tpl_cache);
            }
        }
        // (a3) pool spotchecks (S2-b §3): the same GPU idle window, the same
        // forward path as mining and verify — serial AFTER verify jobs
        // (mining priority, spotcheck next; a unit-owning window answers
        // busy from the reader thread, which the pool counts, never
        // punishes). Recompute → sign → answer on the pool connection.
        while let Ok((sc_id, seed_hex, sc_nonce, sc_height, expect_bits)) = spot_rx.try_recv() {
            // same per-job stop probe as the verify drain — a
            // spotcheck recompute is a full forward too.
            if stop_file_set() {
                println!("M8NET stop-file detected in spotcheck queue, exiting gracefully");
                break;
            }
            let _ = expect_bits; // the pool compares digests, not bits — informational
            let seed_b = match hexb_v(&seed_hex) {
                Ok(b) => b,
                Err(e) => {
                    eprintln!(
                        "M8NET pool spotcheck: malformed seed ({e}), skipped — the pool will age the id out"
                    );
                    continue;
                }
            };
            if seed_b.len() != 32 {
                eprintln!(
                    "M8NET pool spotcheck: malformed seed (len {}), skipped — the pool will age the id out",
                    seed_b.len()
                );
                continue;
            }
            let mut seed_a = [0u8; 32];
            seed_a.copy_from_slice(&seed_b);
            let t0s = std::time::Instant::now();
            let answer = (|| -> Result<String, String> {
                let prompt = pow2_pcg64::prompt_from_seed(&seed_a, 151936, 384);
                let dr = draws_bytes(&seed_a, 4, dom_draws);
                let (toks, ld, pd, _cached) =
                    forward_unit_cached(&seed_a, &dr, prompt, None)?;
                let toks_json = serde_json::to_string(&toks).unwrap_or_else(|_| "[]".into());
                let pre = spotcheck_preimage(&sc_id, &seed_hex, sc_nonce, sc_height, &toks_json, &ld);
                let sig = tnet_core::keys::sign(&miner_sk, &pre).map_err(|e| format!("sig: {e}"))?;
                Ok(serde_json::json!({"spotcheck": {"id": sc_id, "pk": miner_pk_hex,
                    "sig": hexs(&sig), "seed": seed_hex, "nonce": sc_nonce,
                    "height": sc_height, "toks": toks_json, "logits_digest": ld,
                    "pow_digest": pd}})
                    .to_string())
            })();
            match answer {
                Ok(line) => {
                    let sent = pool
                        .as_ref()
                        .map(|pl| pool_write_line(pl, &line))
                        .unwrap_or(false);
                    println!(
                        "M8NET spotcheck id={sc_id} h={sc_height} → {} ({:.1}s)",
                        if sent { "answered" } else { "computed, pool down" },
                        t0s.elapsed().as_secs_f64()
                    );
                }
                Err(e) => eprintln!("M8NET pool spotcheck recompute failed: {e}"),
            }
            // same drain-interior liveness face as the verify drain (a
            // spotcheck recompute is a full forward too)
            wedge_beat();
            if t_alive.elapsed().as_secs() >= alive_secs {
                println!("M8NET alive (spotcheck drain) tip={} hits={n_hit}",
                    tip.as_ref().map(|(th, _)| *th).unwrap_or(0));
                let _ = std::io::stdout().flush();
                t_alive = std::time::Instant::now();
            }
        }

        // (b) tip refresh (peer disconnect -> fall back to local wait-and-keep-mining; G5 clause)
        // Diagnosis rule (S8a): a connect failure is the NORMAL node-down
        // case (peer loading/restarting) and stays silent. Every OTHER
        // failure is a confused state — a lockstep miner silently mining on
        // a stale tip is a fork seed — so the failing step names itself and
        // echoes the raw line before the G5 fallback below takes over.
        // (The macro lives INSIDE the closure, after `line`: macro_rules!
        // binds local identifiers at the definition site's scope, so `line`
        // must be visible there.)
        // D-3: the route to the node drops packets in RTO-sized steps —
        // measured 150 probes against the pinned endpoint: ~58% carry a
        // +0.5..2.3s retransmission step (p99 connect 2.2s / read 3.3s),
        // so the old 3s/5s budgets sat BELOW the tail and the tail ended
        // as a failed poll. A failed poll is not cheap: the unit mines on
        // the stale tip and prices the wrong height's coinbase. One
        // immediate in-place retry absorbs the single-RTO shape (its
        // retransmission already burned the second), and the budgets
        // widen above the measured p99.
        let mut poll_once = || {
            // declared before the macro (macro_rules! binds local identifiers
            // at the definition site's scope); filled by the roundtrip below
            let line;
            macro_rules! poll_step {
                ($step:expr, $opt:expr) => {
                    match $opt {
                        Some(v) => v,
                        None => {
                            eprintln!("M8NET tip poll: failed at {} (raw={:?})", $step, line);
                            return None;
                        }
                    }
                };
            }
            // The reused link (doc-89 §3.2) skips the dial entirely while it
            // lives; a cold dial stays bounded to the shared 3s in-loop
            // connect budget (an OS-default SYN timeout would hold the loop
            // past the stop-file probe exactly when the node is restarting —
            // the 2026-11-30 stall family). Transport failure keeps the
            // silent node-down semantics (the slot resets inside
            // node_roundtrip and the retry below dials fresh).
            let raw = match node_roundtrip(
                &node_rpc_current(),
                &mut node_link,
                "{\"tip\":null}",
                std::time::Duration::from_secs(8),
            ) {
                Ok(s) => s,
                Err(_) => return None, // node down/loading: the normal case, silent
            };
            line = raw;
            let v: serde_json::Value = poll_step!("json", serde_json::from_str(line.trim()).ok());
            let t = poll_step!("tip key", v.get("tip"));
            let height = poll_step!("height u64", t["height"].as_u64());
            let hash = poll_step!("hash str", t["hash"].as_str());
            Some((height, hash.to_string()))
        };
        let mut got = poll_once();
        if got.is_none() {
            // the retry is immediate on purpose: the RTO that killed the
            // first attempt already burned its second, and the warmed path
            // answers within one RTT
            got = poll_once();
        }
        let got: Option<(u64, String)> = got;
        match got {
            Some(t) => tip = Some(t),
            None => {
                if tip.is_none() {
                    // graceful-shutdown hook must stay reachable in the startup
                    // livelock (miner launched while the node is down): this
                    // continue would otherwise spin past the stop-file check
                    // at the loop bottom forever
                    if stop_file_set() {
                        println!("M8NET stop-file detected, exiting gracefully");
                        break;
                    }
                    println!("M8NET node unreachable, retrying in 3s");
                    std::thread::sleep(std::time::Duration::from_secs(3));
                    continue;
                }
                // keep the old tip and keep mining locally (G5 degradation clause); retry the refresh next round
            }
        }
        let (tip_h, prev_hex) = tip.clone().unwrap();
        let h = tip_h + 1; // TIP returns the chain-top height; height to mine = +1
        // M-b ready-hit service: a retained face whose height just OPENED
        // resubmits FIRST — the forward work is already done, and the
        // ordering's single-acceptance-per-height makes the resubmit safe;
        // a retained face the tip has already passed is dead and dropped.
        // The slot never overlaps an in-flight hit (the promotion guard).
        if let Some(r) = ready_hit.clone() {
            if r.height < h {
                println!("M8NET ready hit h={} dropped (tip passed it)", r.height);
                ready_hit = None;
            } else if r.height == h
                && pending_hit.is_none()
                && pending_hit_pool.is_none()
            {
                println!("M8NET ready hit h={} resubmitting (height opened)", r.height);
                let advertise =
                    pending_verify_jobs.load(std::sync::atomic::Ordering::Relaxed) == 0;
                let mut dispatched = false;
                if let Some(pl) = &pool {
                    let hit_line = hit_req(&r.face_hex, advertise, &miner_rpc_listen)
                        .to_string();
                    if pool_write_line(pl, &hit_line) {
                        pending_hit_pool = Some((
                            r.height,
                            r.hash_hex.clone(),
                            r.nonce,
                            r.unit_ms,
                            Vec::new(),
                            r.face_hex.clone(),
                            std::time::Instant::now(),
                        ));
                        dispatched = true;
                    }
                }
                if !dispatched {
                    let req = hit_req(&r.face_hex, advertise, &miner_rpc_listen);
                    let rx = spawn_hit_submit(req);
                    pending_hit = Some((
                        r.height,
                        r.hash_hex.clone(),
                        r.nonce,
                        r.unit_ms,
                        Vec::new(),
                        r.face_hex,
                        rx,
                    ));
                }
                ready_hit = None;
                tip = None; // force a tip refresh
                tpl_cache_force_refresh(&mut tpl_cache);
                continue;
            }
        }
        // C4 partial reconciliation (chain-authoritative): entries beyond the
        // chain tip cannot be real — trim once, on the first tip we see
        {
            static TRIMMED: std::sync::atomic::AtomicBool =
                std::sync::atomic::AtomicBool::new(false);
            if !TRIMMED.swap(true, std::sync::atomic::Ordering::Relaxed) {
                let before = mined.len();
                mined.retain(|(mh, _)| *mh <= tip_h);
                if mined.len() != before {
                    println!(
                        "M8NET seal memory reconciled to the chain: {} stale entr(y/ies) dropped (beyond tip {tip_h})",
                        before - mined.len()
                    );
                    rewrite_mined_log(&mined_log_path, &mined);
                }
            }
        }
        // graceful-shutdown hook (§2.1-1 discipline): exit naturally once the stop file is detected (checked once per unit)
        if stop_file_set() {
            println!("M8NET stop-file detected, exiting gracefully");
            break;
        }
        // S2-b: keep the pool session alive — connect with backoff, degrade
        // to loud solo after 3 strikes, re-ring on the long clock (hello
        // re-entry is designed-in: the pool keys everything off the miner's
        // mini-swap: probe the session while it is up. Writes succeed on a
        // zombie socket, so liveness is proven only by an ANSWER: a minimal
        // `{"tip":null}` (the pool proxies it from the node) rides the
        // session every 60s, any line back clears the probe, and a probe
        // unanswered past 90s drops the liveness flag — the re-ring below
        // picks it up the same pass (re-hello, re-report, state survives
        // per the journal).
        // This face runs BEFORE the pending-hit drain below it: a pool
        // restart while a hit sits in flight used to wedge the loop inside
        // the drain (sleep + continue, pool faces starved), so the session
        // never noticed its own death — no zombie detection, no re-ring,
        // and the unit loop itself starved with it (the 2026-12-13 stall).
        let live = pool
            .as_ref()
            .filter(|pl| pl.up.load(std::sync::atomic::Ordering::Relaxed));
        if let Some(pl) = live {
            let now = ping_epoch.elapsed().as_secs();
            if ping_gate.is_dead(now, POOL_PING_DEADLINE_SECS) {
                eprintln!(
                    "M8NET pool: ping unanswered for {POOL_PING_DEADLINE_SECS}s — zombie session, re-ring"
                );
                pl.up.store(false, std::sync::atomic::Ordering::Relaxed);
                ping_gate.reset();
            } else if ping_gate.should_fire(now, POOL_PING_INTERVAL_SECS)
                && pool_write_line(pl, "{\"tip\":null}")
            {
                // short-circuit: the probe is only stamped when the write
                // actually went out
                ping_gate.mark(now);
                println!("M8NET pool ping");
            }
        }
        // pk, not the socket).
        if pool_addr_env.is_some() {
            let down = pool
                .as_ref()
                .map(|pl| !pl.up.load(std::sync::atomic::Ordering::Relaxed))
                .unwrap_or(true);
            if down {
                if pool.is_some() {
                    eprintln!("M8NET pool: connection lost; will re-ring");
                    pool_fail_streak += 1;
                    pool = None;
                }
                if pool_last_try.elapsed().as_secs() >= pool_backoff_secs(pool_fail_streak) {
                    pool_last_try = std::time::Instant::now();
                    match pool_connect(
                        pool_addr_env.as_deref().unwrap_or(""),
                        &miner_sk,
                        &miner_pk_hex,
                        &miner_pk_bytes,
                        pool_wallet_env.as_deref(),
                        &spot_tx,
                        &pool_msg_tx,
                        &gpu_busy,
                    ) {
                        Ok(l) => {
                            if pool_degrades(pool_fail_streak) {
                                println!("M8NET pool: back online (hello re-entry)");
                            } else {
                                println!(
                                    "M8NET pool: hello ok (share_bits={} committed={})",
                                    l.share_bits, l.committed
                                );
                            }
                            pool_fail_streak = 0;
                            fwd_stopped = false; // a fresh session re-arms the forwarder
                            // The pool keys obligations off the miner's pk, not
                            // the socket — they SURVIVE a connection blip. So a
                            // reconnect must not amnesia them away (the old
                            // blanket clear orphaned open obligations into
                            // pool-side DELINQUENT, and stranded payments whose
                            // report died with the socket):
                            //  - unreported rounds stay queued (pending_fwd);
                            //  - reported-but-unacked rounds move to the
                            //    re-report queue with their ORIGINAL tx id — the
                            //    pool's answers are idempotent (accept /
                            //    already funded / already paid / no obligation
                            //    are all success- or benign-shaped on this
                            //    face), and first-binding keeps the same tx
                            //    from funding a second round;
                            //  - the in-flight round re-reports too.
                            // Only the per-session pacing state is dropped.
                            fwd_rereport.extend(
                                awaiting_fwd_ack.drain(..).map(|(h, tx, _)| (h, tx)),
                            );
                            if let Some(fh) = fwd_in_flight.take() {
                                if let Some(ftx) = fwd_in_flight_tx.take() {
                                    if !fwd_rereport.iter().any(|(h, _)| *h == fh) {
                                        fwd_rereport.push((fh, ftx));
                                    }
                                }
                            } else {
                                fwd_in_flight_tx = None;
                            }
                            fwd_attempt_at.clear();
                            fwd_retry_at.clear();
                            pool = Some(l);
                            ping_gate.reset(); // fresh session, fresh probe cycle
                            tip = None; // the hello named a pool-side tip; refresh ours
                            tpl_cache_force_refresh(&mut tpl_cache);
                        }
                        Err(e) => {
                            pool_fail_streak += 1;
                            if pool_degrades(pool_fail_streak) {
                                eprintln!(
                                    "M8NET pool unreachable x{} ({e}) — DEGRADED to solo (loud); re-ring every {}s",
                                    pool_fail_streak, POOL_LOCKOUT_RETRY_S
                                );
                            }
                        }
                    }
                }
            }
        }
        // M-a (batch mining): the hit-in-flight PARK is gone. Mining another
        // unit while the acceptance is pending is exactly the throughput the
        // pool deep-dive measured as lost ("2 units/67s" against winners
        // producing a new hit within 2s): the loop now keeps refreshing the
        // tip and mining through the acceptance window, a same-height hit
        // lands in the M-b ready slot (submitted only if the primary is
        // refused), and a next-height hit rides the normal path. The
        // single-in-flight invariant is untouched — at most one primary hit
        // plus the ready slot — and the verdict-priority faces above (the
        // (a) drain and the yields gate at the template fetch) already
        // bound every GPU unit between committee jobs.
        // Ack-timeout sweep: the pool answers a forward report inline on the
        // same socket, so an ack that never lands means the FIFO desynced
        // (a stale reply drained after a reconnect shifts every match by
        // one). Waiting forever used to park the single-in-flight gate and
        // silently skip every later round — each one then went DELINQUENT at
        // the pool. Move the overdue report back onto the re-report queue
        // with its ORIGINAL tx id: first-binding keeps the same tx from
        // funding a second round, and building a fresh tx here would
        // double-pay the pool.
        if let Some((oh, otx, oat)) = awaiting_fwd_ack.first().cloned() {
            if fwd_ack_overdue(oat, std::time::Instant::now(), FWD_ACK_TIMEOUT_S) {
                awaiting_fwd_ack.remove(0);
                eprintln!(
                    "M8NET pool fwd ack timeout h={oh} after {FWD_ACK_TIMEOUT_S}s — re-reporting the same tx (tx {}..)",
                    &otx[..16.min(otx.len())]
                );
                if fwd_in_flight == Some(oh) {
                    fwd_in_flight = None;
                    fwd_in_flight_tx = None;
                }
                if !fwd_rereport.iter().any(|(h, _)| *h == oh) {
                    fwd_rereport.push((oh, otx));
                }
            }
        }
        // Observable forwarder (policy: a silent wait is a bug). Whenever a
        // round is queued and no fresh send can start, name the blocking
        // gate; state changes log at once, steady states repeat once a
        // minute. Fresh sends, refusals and drops keep their own lines.
        if !fwd_stopped && !pending_fwd.is_empty() {
            match pool.as_ref() {
                None => note_fwd_blocked(
                    &mut fwd_note,
                    "no-pool",
                    format!(
                        "M8NET fwd pending h={} — no pool session; re-ring in progress",
                        pending_fwd[0]
                    ),
                ),
                Some(pl) if !pl.committed => note_fwd_blocked(
                    &mut fwd_note,
                    "not-committed",
                    format!(
                        "M8NET fwd pending h={} — pool session not committed; forwarder idle",
                        pending_fwd[0]
                    ),
                ),
                Some(_) => {
                    if let Some(fh) = fwd_in_flight {
                        note_fwd_blocked(
                            &mut fwd_note,
                            &format!("in-flight-{fh}"),
                            format!(
                                "M8NET fwd pending h={} — waiting on in-flight ack h={fh}",
                                pending_fwd[0]
                            ),
                        );
                    }
                }
            }
        }
        // S2-b §4: the liquidity-aware forwarder. An accepted (or chain-
        // recovered) block of ours opened an obligation above; once the
        // coinbase has matured into spendable balance — the pool's own
        // clock definition, mirrored exactly: balance ≥ coinbase − margin —
        // move it to the pool wallet and report. The amount is exactly
        // coinbase − priced fee (pin 5), the fee must stay under
        // FWD_FEE_MARGIN, and one height per loop keeps the nonce/balance
        // arithmetic serial with FIFO ack resolution.
        // Re-report drain (one per loop, FIFO ahead of fresh reports): a
        // reconnect re-queues rounds whose ack died with the old socket.
        // No new tx is built — the stored tx id is re-reported verbatim, so
        // the node nonce is untouched and pool-side first-binding holds.
        if !fwd_stopped {
            if let Some(pl) = &pool {
                if pl.committed && !fwd_rereport.is_empty() {
                    if let Some((rh, rtx)) = fwd_rereport.first().cloned() {
                        let rline = serde_json::json!({"fwd": {"tx_id": rtx,
                            "height": rh, "from": miner_addr_hex66}})
                            .to_string();
                        if pool_write_line(pl, &rline) {
                            fwd_rereport.remove(0);
                            awaiting_fwd_ack.push((rh, rtx, std::time::Instant::now()));
                        }
                    }
                }
            }
        }
        // Closed obligations never re-enter the forwarder: drain resolved
        // heights before the builder looks, wherever a re-enqueue path left
        // them in the queue.
        pending_fwd.retain(|h| !fwd_resolved.contains(h));
        if !fwd_stopped && fwd_may_send(fwd_in_flight) {
            if let Some(pl) = &pool {
                if pl.committed && !pending_fwd.is_empty() {
                    let fwd_h = pending_fwd[0];
                    // Index-aligned pacing: a benign "our tx is still in
                    // flight" answer parks this height for one refresh window
                    // instead of re-submitting every loop.
                    let paced_out = fwd_retry_at
                        .get(&fwd_h)
                        .map(|at| std::time::Instant::now() < *at)
                        .unwrap_or(false);
                    if !paced_out {
                    let coin_m = tnet_core::v03::coinbase_for(fwd_h).0;
                    match node_acct_face(&node_rpc_current(), &miner_addr_hex66) {
                        Some((balance, acct_nonce, registered)) => {
                            // the tx debits amount + fee == coin exactly, so
                            // the gate must test the FULL debit: the old
                            // coin−margin gate admitted balances inside the
                            // margin band and produced a guaranteed
                            // insufficient-funds rejection — a real strike
                            // toward the 5-strike forwarder kill. Starting one
                            // acct-poll later costs nothing (block cadence).
                            if balance >= coin_m {
                                // Concurrent rounds must not re-use the node
                                // nonce: the first funding tx is unmined
                                // until the pool's ack (the watcher binds it
                                // when it lands), so a second build with the
                                // same acct nonce is byte-identical under
                                // deterministic signing and the pool's
                                // first-binding refuses it. Offset by the
                                // built-but-unacked forwards (the same
                                // discipline the wallet applies over the
                                // node pool face); txs land in nonce order.
                                // Entries built below the face's nonce have
                                // mined by the same invariant — retire them
                                // here, so a tx that lands without ever
                                // meeting an ack or a settlement (its round
                                // discarded, the pool restarted) cannot wedge
                                // every later build behind a nonce gap.
                                fwd_unmined.retain(|(_, _, n)| *n >= acct_nonce);
                                // The offset is the number of DISTINCT built-but-
                                // unmined forward txs (not the queue lengths:
                                // those lose entries on ack/collision answers
                                // while the tx still holds the nonce).
                                let fwd_nonce = acct_nonce + {
                                    let mut txs = std::collections::BTreeSet::new();
                                    for (_, t, _) in &fwd_unmined {
                                        txs.insert(t);
                                    }
                                    txs.len() as u64
                                };
                                match fwd_build_and_submit(
                                    &node_rpc_current(),
                                    &miner_sk,
                                    &miner_pk_bytes,
                                    coin_m,
                                    fwd_nonce,
                                    registered,
                                ) {
                                    Ok((tx_id, amount)) => {
                                        println!(
                                            "M8NET fwd h={fwd_h}: {amount} atoms → pool wallet (tx {}..)",
                                            &tx_id[..16.min(tx_id.len())]
                                        );
                                        let line = serde_json::json!({"fwd": {"tx_id": tx_id,
                                            "height": fwd_h, "from": miner_addr_hex66}})
                                            .to_string();
                                        if pool_write_line(pl, &line) {
                                            fwd_attempt_at
                                                .entry(fwd_h)
                                                .or_insert_with(std::time::Instant::now);
                                            fwd_in_flight = Some(fwd_h);
                                            fwd_in_flight_tx = Some(tx_id.clone());
                                            fwd_unmined.push((
                                                fwd_h,
                                                tx_id.clone(),
                                                fwd_nonce,
                                            ));
                                            awaiting_fwd_ack.push((
                                                fwd_h,
                                                tx_id,
                                                std::time::Instant::now(),
                                            ));
                                            pending_fwd.remove(0);
                                        }
                                    }
                                    Err(e) => {
                                        if e.contains("already pooled") {
                                            // Our own earlier attempt is in
                                            // flight (node dedupe): benign,
                                            // retry after the refresh window.
                                            eprintln!(
                                                "M8NET fwd h={fwd_h}: {e} (benign: in flight; retry in <= {FWD_INDEX_RETRY_S}s)"
                                            );
                                            fwd_attempt_at
                                                .entry(fwd_h)
                                                .or_insert_with(std::time::Instant::now);
                                            fwd_retry_at.insert(
                                                fwd_h,
                                                std::time::Instant::now()
                                                    + std::time::Duration::from_secs(
                                                        FWD_INDEX_RETRY_S,
                                                    ),
                                            );
                                        } else {
                                            fwd_fail_streak += 1;
                                            eprintln!(
                                                "M8NET fwd h={fwd_h} failed: {e} (streak {fwd_fail_streak})"
                                            );
                                            if fwd_fail_streak >= 5 {
                                                eprintln!("M8NET pool fwd: 5 consecutive failures — stopping auto-fwd (manual intervention face)");
                                                fwd_stopped = true;
                                                pending_fwd.clear();
                                            }
                                        }
                                    }
                                }
                            } else {
                                note_fwd_blocked(
                                    &mut fwd_note,
                                    &format!("not-liquid-{fwd_h}"),
                                    format!(
                                        "M8NET fwd pending h={fwd_h} — waiting for liquidity (balance {balance} < coinbase {coin_m})"
                                    ),
                                );
                            }
                            // else: not liquid yet — the pool's clock has not
                            // started either; the 64-block escrow burn line is
                            // the miner's own documented risk (Stage 2 docs)
                        }
                        None => eprintln!("M8NET fwd: acct unreachable; retrying next block"),
                    }
                    } else {
                        note_fwd_blocked(
                            &mut fwd_note,
                            &format!("paced-{fwd_h}"),
                            format!(
                                "M8NET fwd pending h={fwd_h} — parked by index-latency pacing (retry in <= {FWD_INDEX_RETRY_S}s)"
                            ),
                        );
                    }
                }
            }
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
        // C3: build a seal when enough own-mined blocks sit unsealed —
        // trigger default 16 of the 32 cap (TN_SEAL_TRIGGER overrides), far
        // inside the 64-block burn line. L-01 batch B: CLAIM mode
        // (TN_AUTO_CLAIM=2) disarms this block — it claims the same heights
        // through the node's {"seal"} verb per accepted block, and two
        // active seal paths over overlapping ranges with different roots is
        // the same-block DoubleSeal confiscation hazard (§4.3).
        if auto_claim_mode < 2 && mined.len() >= seal_trigger && seal_queue.is_empty() {
            match build_seal_hex_range(
                &mined,
                &miner_addr,
                &miner_sk,
                &miner_pk_bytes,
                mined[0].0,
                mined.last().unwrap().0,
            ) {
                Ok((hexes, ql)) => {
                    let qf = mined[0].0;
                    // D-4 precise face: hold the build against the chain's
                    // own face for the exact range before anything queues.
                    // A rebuild swaps the hexes; a REFUSED range (it overlaps
                    // sealed history, or the chain face leaves nothing to
                    // claim) queues NOTHING — the suppression is the whole
                    // point, a push here would be the DoubleSeal hazard
                    // re-opened behind a log line.
                    let queue = match seal_precise(
                        &node_rpc_current(),
                        &miner_addr,
                        &miner_sk,
                        &miner_pk_bytes,
                        &mined,
                        qf,
                        ql,
                    ) {
                        Ok(SealPrecise::Rebuilt(hexes, ql)) => Some((hexes, qf, ql)),
                        Ok(SealPrecise::Keep) => Some((hexes, qf, ql)),
                        Ok(SealPrecise::Refused) => None,
                        Err(e) => {
                            eprintln!("M8NET seal: chain face check skipped ({e})");
                            Some((hexes, qf, ql))
                        }
                    };
                    if let Some((hexes, qf, ql)) = queue {
                        println!(
                            "M8NET seal built over [{qf}..={ql}] ({} block(s)); submitting with the next template",
                            hexes.len()
                        );
                        seal_queue.push((hexes, qf, ql));
                    }
                }
                Err(e) => {
                    eprintln!("M8NET FATAL: seal build failed: {e}");
                    std::process::exit(7);
                }
            }
        }
        // miner pauses rather than guess a root.
        let ts_now = std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .unwrap()
            .as_secs();
        // the header's fee face comes FROM THE TEMPLATE (the
        // node prices the exact tx set under the same lock — no second RPC,
        // no tip race between a status poll and the template). The status
        // poll survives only as the fallback for pre-fee-face nodes
        // (status_base_fee_next), and a failed poll SKIPS the round: a
        // wasted GPU round is cheaper than a guaranteed acceptance
        // rejection of a base_fee 0 block on a paying chain. Pre-flip
        // (FEES_ACTIVE false) every face is 0, so the wire face stays
        // byte-identical to the zero-fee era. fee_burned claims the Σ base
        // charges of the included txs, matching what acceptance's
        // check_header_fee_burned verifies; the interim pool selection
        // rejects txs that cannot pay the base charge (fee < base_fee ×
        // weight).
        let tpl_seals = seal_queue.first().map(|c| c.0.clone()).unwrap_or_default();
        // Verify yields: a judgment queued behind a mining unit waits the
        // whole unit (~460s on a loaded 3060) and then recomputes UNDER the
        // next unit's GPU load (~500s measured vs ~230s solo) — the pair
        // blew every verify budget line and drove the 27-minute UNSIGNED
        // stall of 2026-12-14. Before fetching a template, hand the round
        // back to the loop top while verify work is pending: the drain runs
        // it on an idle GPU and the next loop mines. Bounded above by the
        // queue cap (16) — a hostile verify flood cannot pin the miner
        // forever, and the node's own judgment cadence is per accepted
        // block.
        // work-bound vouch producer tick — runs BEFORE the verify-only gate
        // so a verdict-only card still vouches (after 3400 its staking
        // income depends on exactly this). Verdict jobs always go first: the
        // grind breaks out whenever the committee queue is non-empty and
        // resumes on a later tick.
        if !vouch_disabled && vouch_last_poll.elapsed() >= std::time::Duration::from_secs(3) {
            vouch_last_poll = std::time::Instant::now();
            let tip_req = serde_json::json!({"tip": {}});
            let got_tip: Result<(u64, [u8; 32]), String> = (|| {
                // reused link (doc-89 §3.2): this tick face fires every 3s,
                // so a fresh dial here used to add a full handshake per tick
                let raw = node_roundtrip(
                    &node_rpc_current(),
                    &mut node_link,
                    &format!("{tip_req}"),
                    std::time::Duration::from_secs(5),
                )?;
                let v: serde_json::Value = serde_json::from_str(raw.trim())
                    .map_err(|e| format!("decode: {e} (raw={raw:?})"))?;
                let t = v.get("tip").ok_or("missing tip key")?;
                let th = t["height"].as_u64().ok_or("tip height")?;
                let hs = t["hash"].as_str().ok_or("tip hash")?;
                let hb = tnet_core::tx::hex_to_bytes(hs).map_err(|e| format!("tip hash hex: {e}"))?;
                let arr: [u8; 32] = hb.try_into().map_err(|_| "tip hash length".to_string())?;
                Ok((th, arr))
            })();
            if let Ok((tip_h, tip_hash)) = got_tip {
                match vouch_producer_lane(tip_h + 1) {
                    // shipped gates (both None): fully inert — no grind, no
                    // submit, no probe; even TN_VOUCH_DISABLE is redundant
                    // while the gates are shut (pinned by the lane test)
                    VouchLane::Inert => {}
                    VouchLane::LegacyPerTip => {
                        if !vouched_tips.contains(&hexs(&tip_hash))
                        {
                            let signer = miner_addr;
                            let (claim, next_nonce) = grind_vouch_work(
                                &tip_hash,
                                &signer,
                                vouch_grind_nonce,
                                dom_draws,
                                stop_file_set,
                                || pending_verify_jobs.load(std::sync::atomic::Ordering::Relaxed) > 0,
                                |s, dr, p| {
                                    forward_unit_cached(s, dr, p, None)
                                        .map(|(toks, ld, _, _)| (toks, ld))
                                },
                                wedge_beat,
                            );
                            vouch_grind_nonce = next_nonce;
                            if let Some((nonce_bytes, ldb)) = claim {
                                vouch_grind_nonce += 1;
                                let mut v = tnet_core::v03::VouchV03 {
                                    signer,
                                    block_hash: tip_hash,
                                    work_nonce: nonce_bytes,
                                    work_logits: ldb,
                                    sig: Vec::new(),
                                };
                                let built = tnet_core::v03::sign_vouch(&miner_sk, &miner_pk_bytes, &mut v)
                                    .and_then(|_| tnet_core::v03::encode_vouch_v03(&v));
                                match built {
                                    Ok(face) => {
                                        let req = serde_json::json!({"vouch": {"face": hexs(&face)}});
                                        let sent: Result<String, String> = (|| {
                                            let mut link =
                                                dial_node_sel(&node_rpc_current(), None).map_err(|e| format!("connect: {e}"))?;
                                            link.set_read_timeout(Some(std::time::Duration::from_secs(5)))
                                                .map_err(|e| format!("set_read_timeout: {e}"))?;
                                            link.write_all(format!("{req}\n").as_bytes())
                                                .map_err(|e| format!("send: {e}"))?;
                                            let mut r = std::io::BufReader::new(link);
                                            let mut line = String::new();
                                            read_line_capped(&mut r, &mut line).map_err(|e| format!("read: {e}"))?;
                                            Ok(line.trim().to_string())
                                        })();
                                        match sent {
                                            Ok(ans) if vouch_submit_accepted(&ans) => {
                                                println!("M8NET vouch h={tip_h} submitted: {ans}");
                                                // only an ACCEPTED submit marks the tip: an
                                                // interrupted grind (verdict contention /
                                                // STOP), a failed submit, or a node refusal
                                                // must retry on the next tick, resuming from
                                                // the monotonic grind nonce
                                                if vouched_tips.len() > 1024 {
                                                    vouched_tips.clear();
                                                }
                                                vouched_tips.insert(hexs(&tip_hash));
                                            }
                                            Ok(ans) => println!("M8NET vouch h={tip_h} refused: {ans}"),
                                            Err(e) => eprintln!("M8NET vouch h={tip_h} submit: {e}"),
                                        }
                                    }
                                    Err(e) => eprintln!("M8NET vouch build: {e}"),
                                }
                            }
                        }
                    }
                    VouchLane::BatchPipeline => {
                        // B5 window-batched producer (S3): one tick = advance
                        // (expiry / reorg probe / re-assert / ground promotion /
                        // grind abort / re-point) + one 2-forward grind slice.
                        // Verdict jobs always outrank the slice — the slice's
                        // per-iteration committee-busy probe breaks to the drain
                        // within one forward, so the tick can never starve the
                        // committee. The claim anchors to the tip AT GRIND
                        // START and the slice reuses that anchor across ticks
                        // (re-taking the tip mid-attempt would change the grind
                        // target and waste every forward already spent).
                        let submit = |face_hex: &str| -> VouchSubmitOutcome {
                            let req = serde_json::json!({"vouch": {"face": face_hex}});
                            (|| -> Result<String, String> {
                                let mut link = dial_node_sel(&node_rpc_current(), None)
                                    .map_err(|e| format!("connect: {e}"))?;
                                link.set_read_timeout(Some(std::time::Duration::from_secs(5)))
                                    .map_err(|e| format!("set_read_timeout: {e}"))?;
                                link.write_all(format!("{req}\n").as_bytes())
                                    .map_err(|e| format!("send: {e}"))?;
                                let mut r = std::io::BufReader::new(link);
                                let mut line = String::new();
                                read_line_capped(&mut r, &mut line)
                                    .map_err(|e| format!("read: {e}"))?;
                                Ok(line.trim().to_string())
                            })()
                            .map(|ans| {
                                if vouch_submit_accepted(&ans) {
                                    VouchSubmitOutcome::Accepted
                                } else {
                                    VouchSubmitOutcome::Refused
                                }
                            })
                            .unwrap_or(VouchSubmitOutcome::Transport)
                        };
                        let anchor_alive = |hash_hex: &str| -> Result<bool, ()> {
                            let req = serde_json::json!({"block": {"hash": hash_hex}});
                            let ans = (|| -> Result<String, String> {
                                let mut link = dial_node_sel(&node_rpc_current(), None)
                                    .map_err(|e| format!("connect: {e}"))?;
                                link.set_read_timeout(Some(std::time::Duration::from_secs(5)))
                                    .map_err(|e| format!("set_read_timeout: {e}"))?;
                                link.write_all(format!("{req}\n").as_bytes())
                                    .map_err(|e| format!("send: {e}"))?;
                                let mut r = std::io::BufReader::new(link);
                                let mut line = String::new();
                                read_line_capped(&mut r, &mut line)
                                    .map_err(|e| format!("read: {e}"))?;
                                Ok(line.trim().to_string())
                            })()
                            .map_err(|_| ())?;
                            let v: serde_json::Value =
                                serde_json::from_str(&ans).map_err(|_| ())?;
                            // the typed face: an unknown hash is a definitive
                            // orphan answer; any other err (or a transport
                            // failure above) is NOT evidence — the claim stays
                            if let Some(err) = v.get("err").and_then(|e| e.as_str()) {
                                if err.starts_with("unknown block hash") {
                                    Ok(false)
                                } else {
                                    Err(())
                                }
                            } else {
                                Ok(true)
                            }
                        };
                        let grind = |anchor: &[u8; 32],
                                         start_nonce: u128,
                                         bits: usize,
                                         max_forwards: u32|
                         -> (Option<VouchClaim>, u128) {
                            grind_vouch_work_sliced(
                                anchor,
                                &miner_addr,
                                start_nonce,
                                dom_draws,
                                stop_file_set,
                                || {
                                    pending_verify_jobs
                                        .load(std::sync::atomic::Ordering::Relaxed)
                                        > 0
                                },
                                |s, dr, p| {
                                    forward_unit_cached(s, dr, p, None)
                                        .map(|(toks, ld, _, _)| (toks, ld))
                                },
                                wedge_beat,
                                max_forwards,
                                bits,
                            )
                        };
                        let sign_encode = |claim: VouchClaim,
                                           anchor: [u8; 32]|
                         -> Result<String, String> {
                            let (nonce_bytes, ldb) = claim;
                            let mut v = tnet_core::v03::VouchV03 {
                                signer: miner_addr,
                                block_hash: anchor,
                                work_nonce: nonce_bytes,
                                work_logits: ldb,
                                sig: Vec::new(),
                            };
                            tnet_core::v03::sign_vouch(&miner_sk, &miner_pk_bytes, &mut v)
                                .and_then(|_| tnet_core::v03::encode_vouch_v03(&v))
                                .map(|f| hexs(&f))
                        };
                        producer.tick(
                            tip_h,
                            tip_hash,
                            vouch_slice_forwards,
                            grind,
                            submit,
                            anchor_alive,
                            sign_encode,
                        );
                    }
                }
            }
        }
        // verify-only gate: placed AFTER the verdict drain — the loop keeps
        // draining verdicts (the committee's GPU work), stamping the
        // heartbeat and honoring STOP; only the block-lottery round below is
        // skipped. Gating before the drain was the 2026-12-18 freeze.
        if verify_only {
            // Wake immediately when a verify job arrives instead of sleeping
            // blindly for 15s (saving 0-15s, avg 7.5s per block verification),
            // while still stamping wedge_beat(), polling STOP every 500ms, and
            // letting the outer loop tick VouchProducer at its normal 3s cadence.
            let wait_started = std::time::Instant::now();
            while wait_started.elapsed() < VERIFY_ONLY_IDLE_CYCLE {
                wedge_beat();
                if stop_file_set() {
                    eprintln!("M8NET STOP sentinel seen (verify-only); exiting");
                    std::process::exit(0);
                }
                if prefetched_verify_job.is_some() {
                    break;
                }
                if let Some(job) = verify_only_wait_job(&job_rx, VERIFY_ONLY_POLL_INTERVAL) {
                    prefetched_verify_job = Some(job);
                    break;
                }
            }
            continue;
        }
        if pending_verify_jobs.load(std::sync::atomic::Ordering::Relaxed) > 0 {
            continue;
        }
        let tpl_req = serde_json::json!({"template": {"miner": hexs(&miner_addr),
            "seals": tpl_seals}});
        // doc-89 §3.1: serve the draft from the cache while the key holds —
        // same height, same tip hash, same requested seals means the node
        // would fold the same chain face into a fresh template (later mempool
        // or vouch-echo drift only ADDS to a newer draft; a block carrying
        // the cached older sets still validates against its own state root
        // at acceptance), so the ~96KB roundtrip is skipped instead of
        // re-paid every unit.
        let cache_key = tpl_cache_key(h, &prev_hex, &tpl_seals);
        let got_tpl: Result<TemplateOffer, String> =
            if tpl_cache_matches(&tpl_cache, &cache_key) {
                let cached = tpl_cache.as_ref().expect("cache match checked");
                println!(
                    "M8NET tpl cache hit h={h} (age {}s)",
                    cached.fetched_at.elapsed().as_secs()
                );
                Ok(cached.offer.clone())
            } else {
                let fetched: Result<TemplateOffer, String> = (|| {
                    let raw = node_roundtrip(
                        &node_rpc_current(),
                        &mut node_link,
                        &format!("{tpl_req}"),
                        std::time::Duration::from_secs(10),
                    )?;
                    let v: serde_json::Value = serde_json::from_str(raw.trim())
                        .map_err(|e| format!("decode: {e} (raw={raw:?})"))?;
                    parse_template_offer(&v, &hexs(&miner_addr))
                })();
                // success arms the key; ANY failure (transport, decode, or
                // the node's own NODE_ERR face) drops the cache — a stale
                // cache must never outlive the error that says the world
                // moved (the reused link already reset its slot on transport
                // error; the cache travels with it here)
                tpl_cache_apply_fetch(&mut tpl_cache, cache_key, &fetched);
                fetched
            };
        let got_tpl = match got_tpl {
            Ok(t) => Some(t),
            // a seal refusal FROM THE NODE means the node's block_root
            // validation disagrees with our mined-block memory. Only
            // node-origin errors (NODE_ERR prefix) qualify: local parse
            // failures of the echo fields also used to match the bare
            // "seal" substring and then bisected/dropped candidates with
            // no chain disagreement anywhere. Bisect the front candidate
            // instead of nuking every candidate: one stale entry then
            // costs a few extra rounds, not the whole batch's escrow.
            // Floor rule first: entries beyond the burn window are ash
            // already — dropped outright, loudly.
            Err(e) if e.starts_with(NODE_ERR) && e.contains("seal") => {
                let before = mined.len();
                mined.retain(|(mh, _)| *mh + tnet_core::v03::ESCROW_WINDOW > tip_h);
                if mined.len() != before {
                    println!(
                        "M8NET seal memory: {} burned-window entr(y/ies) dropped (h+64 <= tip)",
                        before - mined.len()
                    );
                }
                if let Some((_, qf, ql)) = seal_queue.first().cloned() {
                    seal_queue.remove(0);
                    if qf == ql {
                        eprintln!(
                            "M8NET seal refused for h={qf}; dropping that entry (its escrow is unrecoverable via this seal)"
                        );
                        mined.retain(|(mh, _)| *mh != qf);
                        // the drop must reach DISK now, not at the next accept:
                        // a dropped entry left in the log resurrects on restart
                        // and re-enters a seal candidate (harmless — the node
                        // refuses it again — but it burns rounds and violates
                        // the frontier-persisted-before-next-seal contract)
                        rewrite_mined_log(&mined_log_path, &mined);
                    } else {
                        // S8 gate found this: the old `qf + (ql-qf+1)/2` maps a
                        // 2-entry range to mid=ql, so lo equals the FULL range
                        // and hi is empty — a refused 2-entry candidate (the
                        // trigger=2 norm) retried itself forever. floor-halving
                        // gives lo=[qf..=mid], hi=[mid+1..=ql] with lo strictly
                        // smaller for every range size >= 2.
                        let mid = qf + (ql - qf) / 2;
                        let lo = build_seal_hex_range(
                            &mined,
                            &miner_addr,
                            &miner_sk,
                            &miner_pk_bytes,
                            qf,
                            mid,
                        );
                        let hi = build_seal_hex_range(
                            &mined,
                            &miner_addr,
                            &miner_sk,
                            &miner_pk_bytes,
                            mid + 1,
                            ql,
                        );
                        match (lo, hi) {
                            (Ok((l, llast)), Ok((h, hlast))) => {
                                // retry the low half first, then the high half
                                seal_queue.insert(0, (h, mid + 1, hlast));
                                seal_queue.insert(0, (l, qf, llast));
                                eprintln!(
                                    "M8NET seal refused ({e}); bisecting [{qf}..={ql}] -> [{qf}..={llast}] + [{}..={hlast}]",
                                    mid + 1
                                );
                            }
                            (Ok((l, llast)), Err(_)) => {
                                seal_queue.insert(0, (l, qf, llast));
                                eprintln!(
                                    "M8NET seal refused ({e}); high half has no own blocks, retrying low half"
                                );
                            }
                            (Err(_), Ok((h, hlast))) => {
                                seal_queue.insert(0, (h, mid + 1, hlast));
                                eprintln!(
                                    "M8NET seal refused ({e}); low half has no own blocks, retrying high half"
                                );
                            }
                            (Err(le), Err(he)) => {
                                eprintln!(
                                    "M8NET seal bisect built nothing ({le}; {he}); candidates dropped"
                                );
                            }
                        }
                    }
                }
                None
            }
            Err(_) => None,
        };
        let (params, body_txs, body_seals, body_vouches, _seals_hex, _vouches_hex) =
            match got_tpl {
            Some((
                th, tprev, tbits, tsr, ttxs, tseals, _tseals_hex, tvouches, _tvouches_hex, tf_base,
                tf_burned,
            )) => {
                // S2-a pin 1: trusted-face sentinel at the assemble site
                // (defense in depth beside the fetch-closure domain check —
                // the assert re-fires if a refactor ever bypasses the fetch
                // path). Protocol domain, not a monotonicity claim: bits 1-3
                // are legitimate retargeted difficulty and must mine.
                let tbits = require_template_bits(tbits);
                // stale-template diagnostic: a template at or BEHIND a tip we
                // already polled cannot be the node's next height (the other
                // direction — node ahead of our poll — is a normal race).
                // Mining it anyway is safe (acceptance arbitrates), but the
                // silent wasted-GPU-round face used to have no log line.
                if let Some((pth, _)) = &tip {
                    if th <= *pth {
                        eprintln!(
                            "M8NET template h={th} is at/behind the polled tip h={pth} — stale template; mining it as authoritative (acceptance will arbitrate)"
                        );
                    }
                }
                // echo the template's fee face verbatim — the
                // node priced THIS tx set under the same lock, so there is
                // no tip race and no second computation. Only a pre-fee-face
                // node (fields absent) falls back to the status poll, and a
                // failed poll skips the round: never mine base_fee 0 into a
                // paying chain.
                let (fee_base, fee_burned) = match (tf_base, tf_burned) {
                    (Some(b), Some(bn)) => (b, bn),
                    _ => match status_base_fee_next(&node_rpc_current()) {
                        Some(b) => {
                            eprintln!(
                                "M8NET template carries no fee face (pre-fee node); status poll base_fee_next={b}"
                            );
                            (b, body_fee_burned(b, &ttxs))
                        }
                        None => {
                            eprintln!(
                                "M8NET status poll failed and the template has no fee face; skipping this round (never mining base_fee 0)"
                            );
                            std::thread::sleep(std::time::Duration::from_secs(2));
                            tip = None; // force a refresh; the chain may have moved
                            tpl_cache_force_refresh(&mut tpl_cache);
                            continue;
                        }
                    },
                };
                // typed prev decode: node-controlled hex degrades to a loud
                // round skip (no process exit on the mining path)
                let tprev_b = match prev32(&tprev) {
                    Ok(b) => b,
                    Err(e) => {
                        eprintln!("M8NET template prev hash malformed ({e}); skipping this round");
                        std::thread::sleep(std::time::Duration::from_secs(2));
                        tip = None; // force a refresh
                        tpl_cache_force_refresh(&mut tpl_cache);
                        continue;
                    }
                };
                (
                    tnet_core::v03::AssembleParams {
                        height: th,
                        prev: tprev_b,
                        ts: ts_now, // > prev_ts by construction (wall clock ahead of the chain)
                        bits: tbits,
                        miner: miner_addr,
                        state_root: tsr,
                        base_fee: fee_base,
                        fee_burned,
                    },
                    ttxs,
                    tseals,
                    tvouches,
                    _tseals_hex,
                    _tvouches_hex,
                )
            }
            None => {
                // interim fallback, retired to its epoch-1 validity window
                // (bits three-site fix ②, S2-a): with no template the
                // difficulty is only knowable while the tip still sits on
                // the genesis START_BITS floor — past that horizon a guessed
                // constant mines the wrong difficulty, so the round is
                // refused loudly: no assemble, no submit. h % 50 == 0
                // additionally needs a state_root feed the interim path
                // cannot provide (the interim window is tip < EPOCH2_BLOCKS,
                // strict — h=30 itself needs a template).
                if !interim_path_allowed(h) {
                    static PAUSED_AT: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
                    if PAUSED_AT.swap(h, std::sync::atomic::Ordering::Relaxed) != h {
                        eprintln!(
                            "M8NET template unavailable, not mining on unknown bits: h={h} outside the interim window (h < {} and h % 50 != 0); waiting for the node",
                            tnet_core::EPOCH2_BLOCKS
                        );
                    }
                    std::thread::sleep(std::time::Duration::from_secs(30));
                    tip = None; // force a refresh; the chain may have moved past it
                    tpl_cache_force_refresh(&mut tpl_cache);
                    continue;
                }
                // the interim path has no template face, so
                // the status poll is the only source — and a failed poll
                // skips the round (never mine base_fee 0 on a paying chain)
                let interim_base = match status_base_fee_next(&node_rpc_current()) {
                    Some(b) => b,
                    None => {
                        eprintln!(
                            "M8NET interim path: status poll failed; skipping this round (never mining base_fee 0)"
                        );
                        std::thread::sleep(std::time::Duration::from_secs(2));
                        tip = None; // force a refresh; the chain may have moved
                        tpl_cache_force_refresh(&mut tpl_cache);
                        continue;
                    }
                };
                // Same diagnosis rule as the tip poll (S8a): connect is the
                // normal node-down case (silent); every other failure names
                // itself and echoes the raw line — an empty pool silently
                // mined into blocks would look like throughput loss, not a
                // node confusion. Macro inside the closure after `line`
                // (macro_rules binds locals at the definition site).
                let pool_txs: Vec<tnet_core::v03::TxV03> = (|| {
                    let mut line = String::new();
                    macro_rules! pool_step {
                        ($step:expr, $opt:expr) => {
                            match $opt {
                                Some(v) => v,
                                None => {
                                    eprintln!("M8NET pool poll: failed at {} (raw={:?})", $step, line);
                                    return None;
                                }
                            }
                        };
                    }
                    let Ok(mut link) = dial_node_sel(&node_rpc_current(), None) else {
                        return None; // node down/loading: normal, silent
                    };
                    pool_step!("set_read_timeout", link.set_read_timeout(Some(std::time::Duration::from_secs(5))).ok());
                    pool_step!("send", link.write_all(b"{\"pool\":null}\n").ok());
                    let mut r = std::io::BufReader::new(link);
                    pool_step!("read", read_line_capped(&mut r, &mut line).ok());
                    let v: serde_json::Value = pool_step!("json", serde_json::from_str(line.trim()).ok());
                    let p = pool_step!("pool key", v.get("pool"));
                    let arr = pool_step!("pool txs", p["txs"].as_array()).clone();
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
                            Ok(tx) => {
                                // the base charge rides the
                                // header's base_fee — a tx whose fee cannot
                                // cover it would reject at acceptance and
                                // waste the slot; skip it here. Unknown
                                // weight fails CLOSED (MAX/2 charge → skip),
                                // the same direction body_fee_burned takes —
                                // the old unwrap_or(0) included fee-less txs
                                // the header would then overclaim for
                                let charge = interim_base.saturating_mul(
                                    tnet_core::v03::tx_weight(&tx).unwrap_or(u64::MAX / 2),
                                );
                                if tx.fee < charge {
                                    eprintln!(
                                        "M8NET pool tx skipped: fee {} below base charge {}",
                                        tx.fee, charge
                                    );
                                    continue;
                                }
                                out.push(tx);
                            }
                            Err(e) => eprintln!("M8NET pool tx decode failed, skipping: {e}"),
                        }
                    }
                    Some(out)
                })()
                .unwrap_or_default();
                let prev_b = match prev32(&prev_hex) {
                    Ok(b) => b,
                    Err(e) => {
                        eprintln!("M8NET interim prev hash malformed ({e}); skipping this round");
                        std::thread::sleep(std::time::Duration::from_secs(2));
                        tip = None;
                        tpl_cache_force_refresh(&mut tpl_cache);
                        continue;
                    }
                };
                (
                    tnet_core::v03::AssembleParams {
                        height: h,
                        prev: prev_b,
                        ts: ts_now,
                        bits: tnet_core::START_BITS as u8,
                        miner: miner_addr,
                        state_root: None,
                        // schedule echo (interim_base above)
                        base_fee: interim_base,
                        fee_burned: body_fee_burned(interim_base, &pool_txs),
                    },
                    pool_txs,
                    Vec::new(),
                    Vec::new(),
                    Vec::new(),
                    Vec::new(),
                )
            }
        };
        let mut block = tnet_core::v03::assemble_block(
            &params,
            &tnet_core::v03::BodyV03 {
                txs: body_txs,
                seals: body_seals,
                vouches: body_vouches,
                service_vouches: Vec::new(),
                seal_votes: Vec::new(),
            },
        )
        .expect("assemble v0.3 block skeleton");
        // template fidelity is proven TYPED in the fetch closure now (each
        // echo entry must re-encode byte-for-byte, encoder skew = a loud
        // round skip); the body here is built from exactly those decoded
        // entries, so the old loop-side assert_eq!/expect pairs — which
        // panicked the miner on node-controlled echo data — are retired.
        // (c) one mining attempt (judge loop: header skeleton -> seed -> prompt ->
        // draws -> 5x forward -> digests -> check_target). envelope_hash_v03
        // covers NO unit fields, so the seed derives from the assembled header
        // (zeroed unit) before the forward runs — no circularity; the node
        // recomputes the same seed from the submitted header via pow_seed_v03
        // (envelope binding, acceptance cheap layer).
        let up_t0 = if unit_prof_enabled() {
            Some(std::time::Instant::now())
        } else {
            None
        };
        let seed = {
            let _up = unit_prof_guard(&UNIT_PROF.seed);
            tnet_core::v03::pow_seed_v03(&block.header, nonce)
                .expect("seed derives from the envelope")
        };
        block.header.unit.seed = seed;
        let prompt = {
            let _up = unit_prof_guard(&UNIT_PROF.prompt);
            pow2_pcg64::prompt_from_seed(&seed, 151936, 384)
        };
        let psha: [u8; 32] = {
            let _up = unit_prof_guard(&UNIT_PROF.prompt);
            let mut hh = Sha256::new();
            for t in &prompt {
                hh.update(t.to_le_bytes());
            }
            hh.finalize().into()
        };
        let dr = {
            let _up = unit_prof_guard(&UNIT_PROF.prompt);
            draws_bytes(&seed, 4, dom_draws)
        };
        let u_t0 = std::time::Instant::now();
        // the busy flag tells the pool reader to answer spotchecks inline
        // (busy — counted, never punished) while this unit owns the GPU
        gpu_busy.store(true, std::sync::atomic::Ordering::Relaxed);
        let fwd = forward_unit_cached(&seed, &dr, prompt, None);
        gpu_busy.store(false, std::sync::atomic::Ordering::Relaxed);
        let unit_ms = u_t0.elapsed().as_secs_f64() * 1e3;
        n_win += 1;
        let (toks, logits_digest, pd_hex, _cached) = match fwd {
            Ok(v) => v,
            Err(e) => {
                println!("M8NET forward failed: {e}");
                std::thread::sleep(std::time::Duration::from_secs(2));
                continue;
            }
        };
        unit_prof_emit(up_t0, unit_ms);
        let ld_bytes: [u8; 32] = {
            let mut a = [0u8; 32];
            for i in 0..32 {
                a[i] = u8::from_str_radix(&logits_digest[i * 2..i * 2 + 2], 16)
                    .expect("logits_digest carries 64 hex chars");
            }
            a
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
        // Bits three-site fix ① (S2-a): the filter follows the assembled
        // template bits (params.bits — the same source as the block this
        // attempt would submit). It used to test the genesis START_BITS
        // constant, so past the first retarget every attempt cleared a test
        // 2^(bits-4)× easier than the node's — submissions the node would
        // reject, wasted GPU work and a lying hit face.
        // S2-b: pool mode feeds the share target in — clamped into
        // [1, tbits] inside classify_attempt (a hostile pool cannot hide
        // hit-level work in shares, nor flood zero-bit junk); solo passes
        // None and the loop is byte-identical with the pre-pool behavior.
        let share_target = pool.as_ref().map(|pl| pl.share_bits);
        let (hit, share_met) = classify_attempt(&pd_hex, params.bits, share_target);
        // the share goes first: a mined block's attempt is window work too
        // (a hit-level digest always clears the share band — share target
        // ≤ tbits structurally — so hits credit and submit, draft §2-3)
        if share_met {
            if let Some(pl) = &pool {
                let toks_json = serde_json::to_string(&toks).unwrap_or_else(|_| "[]".into());
                let share_line = serde_json::json!({"share": {
                    "seed": hexs(&seed), "nonce": nonce, "height": params.height,
                    "miner": miner_pk_hex, "pow_digest": pd_hex,
                    "toks": toks_json, "logits_digest": logits_digest}})
                    .to_string();
                // a failed share write is a lost settlement credit for this
                // unit's work — loud, never silent (the write already flipped
                // the liveness flag; the loop top reconnects and the next
                // unit reports normally)
                if !pool_write_line(pl, &share_line) {
                    eprintln!(
                        "M8NET pool: share write FAILED h={} (unit lost from settlement window)",
                        params.height
                    );
                }
            }
        }
        if t_win.elapsed().as_secs() >= 60 {
            // rate below 0.01 u/s displayed as 0.00 at {:.2} (the
            // 8B judge loop runs ~70s/unit on the fleet) — dual scale keeps
            // rates readable at any pace: u/s to 4 decimals + u/h at
            // human scale. Display-only; no computed value changes.
            let secs = t_win.elapsed().as_secs_f64();
            let ups = n_win as f64 / secs;
            println!(
                "M8NET stats: {n_win} units/{:.0}s ({:.4} u/s, {:.1} u/h) nonce={nonce} hits={n_hit} {}",
                secs,
                ups,
                ups * 3600.0,
                // S5: the current endpoint + the failover count ride the
                // periodic face ("captured in stats")
                stats_failover_suffix()
            );
            // explicit flush on the periodic face (std's Stdout is
            // already line-buffered even under redirection, so this is a
            // belt-and-suspenders pin, not a fix — the real fix is the
            // heartbeat above covering the silent paths).
            let _ = std::io::stdout().flush();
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
        let bh = hexs(&my_hash);
        // M-a (batch mining): with a hit already in flight, this face is the
        // same-height reserve — it goes to the M-b ready slot instead of the
        // wire, and submits the moment the primary is refused. The lottery
        // itself keeps mining through the acceptance window (the park is
        // gone below), so this is the natural second hit of the height.
        if pending_hit.is_some() || pending_hit_pool.is_some() {
            if let Some(old) = &ready_hit {
                println!(
                    "M8NET ready hit h={} discarded (a newer face takes the slot)",
                    old.height
                );
            }
            println!(
                "M8NET hit h={h} held as the ready reserve (a hit for this height is already in flight)"
            );
            ready_hit = Some(ReadyHit {
                height: h,
                hash_hex: bh.clone(),
                nonce: nonce.wrapping_sub(1),
                unit_ms,
                face_hex: hexs(&face),
            });
            tip = None; // force a tip refresh
            tpl_cache_force_refresh(&mut tpl_cache);
            nonce = nonce.wrapping_add(1);
            continue;
        }
        // S2-b §2 (wire contract): pool mode relays the hit THROUGH the pool —
        // route_hit forwards it (with the L2 delegation advertisement) to the
        // node and opens the settlement obligation keyed by the block's
        // miner field. The answer comes back on this connection and is
        // consumed at the loop top. A failed pool write falls through to the
        // direct-node submit below (degradation face — the block must not be
        // lost on a pool hiccup).
        if let Some(pl) = &pool {
            let hit_line = hit_req(
                &hexs(&face),
                pending_verify_jobs.load(std::sync::atomic::Ordering::Relaxed) == 0,
                &miner_rpc_listen,
            )
            .to_string();
            if pool_write_line(pl, &hit_line) {
                tip = None; // force a tip refresh
                tpl_cache_force_refresh(&mut tpl_cache);
                nonce = nonce.wrapping_add(1);
                pending_hit_pool = Some((
                    h,
                    bh.clone(),
                    nonce - 1,
                    unit_ms,
                    toks.clone(),
                    hexs(&face),
                    std::time::Instant::now(),
                ));
                continue;
            }
        }
        // (d) on hit -> submit the face from a BACKGROUND thread: the node
        // answers hitr only after gpu_recompute, which asks THIS loop to serve
        // a verify job — an inline blocking read self-deadlocks (30s stall per
        // hit, then the answer goes to nobody and the acceptance is logged as
        // accept-unknown). The main loop keeps serving verify jobs and
        // consumes the answer at the loop top.
        // L2 verify delegation: advertise this miner's verify RPC so the
        // ordering recomputes THIS block on the hitting miner (same backend
        // that produced the hit) instead of its configured fallback verifier.
        // Old orderings ignore the extra field — wire compatible both ways.
        // N1: the advertisement yields to a busy verify queue (hit_req).
        let req = hit_req(
            &hexs(&face),
            pending_verify_jobs.load(std::sync::atomic::Ordering::Relaxed) == 0,
            &miner_rpc_listen,
        );
        let hit_rx = spawn_hit_submit(req);
        // the answer is consumed at the loop top while verify jobs keep being
        // served; the block is already submitted, so nothing may be mined for
        // this height again
        tip = None; // force a tip refresh
        tpl_cache_force_refresh(&mut tpl_cache);
        nonce = nonce.wrapping_add(1);
        pending_hit = Some((h, bh, nonce - 1, unit_ms, toks.clone(), hexs(&face), hit_rx));
        continue;
    }
}

// ---- network-loop helpers (new; not part of the cloned segment)
/// The stale rejection class: the face was REAL work but the ordering/pool
/// was not on this height yet (or already moved past it) — the M-b ready
/// slot retains such a face for resubmit, never a typed non-stale refusal.
/// Sign a verify verdict at the right signature VERSION for the request
/// height: below the verify-committee pin the shipped v1 call runs
/// byte-identical; at/after the pin the v2 preimage ([0x02]-prefixed v1
/// field sequence plus the u64-LE recompute duration) attributes the
/// wall-clock this leg spent on the verdict. The duration is SIGNATURE
/// PAYLOAD ONLY — never consensus arithmetic (the recompute itself stays
/// bit-exact int8 on every path).
fn vr_sig_sign_for_height(
    sk: &[u8],
    f: &tnet_core::keys::VrSignFields,
    height: u64,
    duration_ms: u64,
) -> Result<Vec<u8>, String> {
    if matches!(
        tnet_core::v03::VERIFY_COMMITTEE_ACTIVATION_HEIGHT,
        Some(a) if height >= a
    ) {
        tnet_core::keys::vr_sig_sign_v2(sk, f, duration_ms)
    } else {
        tnet_core::keys::vr_sig_sign(sk, f)
    }
}

/// Attach the measured recompute duration to the verdict JSON face — the
/// v2 face only: a legacy (below-pin) answer keeps its byte-identical
/// shape with no new key.
fn attach_duration_face(v2_signed: bool, r: &mut serde_json::Value, duration_ms: u64) {
    if v2_signed {
        r["vr"]["duration_ms"] = serde_json::Value::from(duration_ms);
    }
}

fn hit_stale_class(err_text: &str) -> bool {
    ["height mismatch", "chain advanced", "stale"]
        .iter()
        .any(|s| err_text.contains(s))
}

/// The hitr wire-equality gate: `Ok((bh, forwarded_ack))` with the hash to
/// record — the echoed hash, or the local hash for a hash-less forwarded
/// ack (a follower answers ok:true with only "forwarded":true, the same
/// additive shape as the pool-relay ack) — or `Err(())` for a wire-face
/// mismatch (FATAL): a present-but-different hash is corruption on any
/// face, and a hash-less ack without the forwarded flag is an unknown face.
fn hitr_gate(bh_raw: &str, forwarded: bool, pbh: &str) -> Result<(String, bool), ()> {
    let forwarded_ack = bh_raw.is_empty() && forwarded;
    let bh = if forwarded_ack {
        pbh.to_string()
    } else if bh_raw.is_empty() {
        "?".to_string()
    } else {
        bh_raw.to_string()
    };
    if bh != pbh {
        return Err(());
    }
    Ok((bh, forwarded_ack))
}

/// Forwards started but not yet completed (the in-flight forward count the
/// wedge watchdog's silence budget scales by). Incremented by every
/// [`ForwardInFlightGuard`] construction — the guard lives at the top of the
/// shared `forward_unit` closure, so mining units, verdict legs, seal and
/// grind forwards all account through one site — and decremented by its
/// `Drop` on every exit path (early `?`, error arm, panic unwind included).
/// Serial execution keeps this at 1 during any live forward; only a burst
/// driver that forgets its per-forward heartbeat stamps lets it grow, and
/// that is exactly the burst the derived budget must stop the supervisor
/// from false-killing (the vouch-verdict 1+N window, 34z stake-gate batch).
static FORWARDS_IN_FLIGHT: std::sync::atomic::AtomicU64 =
    std::sync::atomic::AtomicU64::new(0);

/// RAII seat for one running forward: construction takes the in-flight
/// seat, drop releases it. Bind it to a NAMED local (`let _guard = ..`) —
/// `let _ = ..` would drop immediately and seat nothing. No field, no
/// constructor arguments: the counter is the process-wide static above.
struct ForwardInFlightGuard;

impl ForwardInFlightGuard {
    fn take() -> Self {
        FORWARDS_IN_FLIGHT.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
        Self
    }
}

impl Drop for ForwardInFlightGuard {
    fn drop(&mut self) {
        // saturating: the counter never underflows even if a future edit
        // unbalances take/drop — the budget degrades to the base window
        // (fail toward today's shipped behavior, never toward a wider one)
        // (fetch_update: kept for the crate MSRV; the newer std renamed it
        // try_update and deprecates this spelling — allowed here)
        #[allow(deprecated)]
        FORWARDS_IN_FLIGHT.fetch_update(
            std::sync::atomic::Ordering::Relaxed,
            std::sync::atomic::Ordering::Relaxed,
            |v| v.checked_sub(1).or(Some(0)),
        ).ok();
    }
}

/// The wedge watchdog's derived silence budget (watchdog repair, design 39
/// Option C): the shipped `M8NET_WATCHDOG_SECS` window already means "one
/// heaviest honest unit" (~500s contended recompute under the 660 default),
/// so the budget for a silence span is that unit bound scaled by the
/// forwards in flight — with the per-forward heartbeat stamps feeding every
/// completion, a live span holds in-flight 1 and the budget is byte-identical
/// to the shipped 660; a burst driver that loses its stamps (the regression
/// face this repair exists for) lets the budget grow with the real workload
/// instead of killing healthy committee legs. A wedge still holds exactly
/// the hung forward's seat (in-flight 1) and trips at the shipped 660s —
/// detection latency does not move. Derived only from constants that
/// already exist; no new constant, no wire, no consensus surface.
fn watchdog_budget_secs(base: u64, in_flight: u64) -> u64 {
    base.saturating_mul(std::cmp::max(in_flight, 1))
}

/// STOP-file probe (): one helper so every starvation-prone drain and
/// wait path probes the SAME file the SAME way. The control plane
/// (restart-a4/watchdog) signals only through this file; drains that can hold
/// the main loop for minutes (busy verify queue, spotchecks, tip connect)
/// must re-probe at every job boundary — the loop-bottom check alone is
/// unreachable under a busy queue (2026-11-30 chain-stall + silent control
/// plane family).
fn stop_file_set() -> bool {
    std::env::var("TN_STOP_FILE").ok()
        .map(|p| std::fs::metadata(p).is_ok())
        .unwrap_or(false)
}

/// One completed forward's output: tokens + logits digest hex (the same
/// (toks, ld) pair every forward path returns).
type VouchForward = Result<(Vec<i64>, String), String>;

/// A cleared work claim: the nonce the hit ran at + the forward's own
/// logits digest (both ride the signed vouch face).
type VouchClaim = ([u8; 32], [u8; 32]);

/// The verdict job's extra forward driver (vouch-work answers): ONE
/// forward per requested seed, in request order, with the wedge
/// watchdog fed after EACH forward completes. A vouch-bearing verdict
/// job runs 1+N full forwards inside one watchdog window — without a
/// per-extra stamp both committee legs sit silent past
/// M8NET_WATCHDOG_SECS mid-verdict and the supervisor kills a healthy
/// miner, so the chain cannot accept vouch-carrying blocks. The beat
/// is the same stamp the drain boundary uses: a deterministic stamp
/// per completed forward, no latency guesses. An empty seed list (a
/// legacy request) runs no forward and stamps nothing.
/// Cancellable variant of [`extra_forward_answers_with_beats`]: checks
/// `cancelled` before starting each extra seed (and after each forward).
/// Returns `None` as soon as cancellation is observed so an orphaned verify
/// job aborts immediately without running the remaining seeds.
fn extra_forward_answers_cancellable<T>(
    seeds: &[[u8; 32]],
    cancelled: &std::sync::atomic::AtomicBool,
    mut forward: impl FnMut(&[u8; 32]) -> Option<T>,
    mut beat: impl FnMut(),
) -> Option<Vec<T>> {
    let mut out = Vec::with_capacity(seeds.len());
    for s in seeds {
        if cancelled.load(std::sync::atomic::Ordering::Acquire) {
            return None;
        }
        let r = forward(s)?;
        // the forward may hold this job for another full-forward
        // wall clock: stamp the heartbeat at each completion so a
        // (1+N)-forward job cannot go silent past the watchdog
        beat();
        out.push(r);
    }
    if cancelled.load(std::sync::atomic::Ordering::Acquire) {
        return None;
    }
    Some(out)
}

#[cfg(test)]
fn extra_forward_answers_with_beats<T>(
    seeds: &[[u8; 32]],
    mut forward: impl FnMut(&[u8; 32]) -> T,
    beat: impl FnMut(),
) -> Vec<T> {
    let never = std::sync::atomic::AtomicBool::new(false);
    extra_forward_answers_cancellable(seeds, &never, |s| Some(forward(s)), beat)
        .expect("uncancellable extra_forward_answers_with_beats never cancels")
}

const VERIFY_CANCELLED_ERR: &str = "verify job cancelled (caller disconnected)";
const SEED_CACHE_CAP: usize = 256;
const DEFAULT_VERIFY_JOB_TIMEOUT_SECS: u64 = 590;
const MIN_VERIFY_JOB_TIMEOUT_SECS: u64 = 10;
const MAX_VERIFY_JOB_TIMEOUT_SECS: u64 = 10_800;
const VERIFY_ONLY_POLL_INTERVAL: std::time::Duration = std::time::Duration::from_millis(500);
const VERIFY_ONLY_IDLE_CYCLE: std::time::Duration = std::time::Duration::from_secs(3);

struct VerifyJob {
    seed: [u8; 32],
    nonce: u64,
    height: u64,
    miner: [u8; 33],
    // activation-gated vouch-work seeds (one per body vouch, hex32 in the
    // request's "extra_seeds"); empty = legacy request, no extra forwards
    extra_seeds: Vec<[u8; 32]>,
    cancelled: std::sync::Arc<std::sync::atomic::AtomicBool>,
    back: std::sync::mpsc::Sender<String>,
}

/// RAII guard that marks a verify job cancelled when the TCP handler thread
/// exits (caller disconnect, timeout, channel close, or panic).
struct CancelGuard(std::sync::Arc<std::sync::atomic::AtomicBool>);

impl Drop for CancelGuard {
    fn drop(&mut self) {
        self.0.store(true, std::sync::atomic::Ordering::Release);
    }
}

/// Scale the verify-RPC handler timeout by total forward units
/// (`1 + extra_seed_count`), capped safely and overridable via
/// `TN_VERIFY_JOB_TIMEOUT_SECS`.
fn verify_job_timeout_secs(extra_seed_count: usize, env_override: Option<&str>) -> u64 {
    let base = env_override
        .and_then(|s| s.trim().parse::<u64>().ok())
        .filter(|&v| v >= MIN_VERIFY_JOB_TIMEOUT_SECS)
        .unwrap_or(DEFAULT_VERIFY_JOB_TIMEOUT_SECS);
    let units = (extra_seed_count as u64).saturating_add(1);
    base.saturating_mul(units)
        .min(MAX_VERIFY_JOB_TIMEOUT_SECS.max(base))
}

/// Wait up to `timeout` for a queued verify job in `TN_VERIFY_ONLY=1` mode.
/// Wakes immediately when a job arrives instead of sleeping blindly, while
/// still returning `None` at `timeout` so the main loop stamps `wedge_beat()`,
/// checks `stop_file_set()`, and ticks `VouchProducer`.
fn verify_only_wait_job<T>(
    job_rx: &std::sync::mpsc::Receiver<T>,
    timeout: std::time::Duration,
) -> Option<T> {
    match job_rx.recv_timeout(timeout) {
        Ok(job) => Some(job),
        Err(std::sync::mpsc::RecvTimeoutError::Timeout)
        | Err(std::sync::mpsc::RecvTimeoutError::Disconnected) => None,
    }
}

/// Compact cached forward result for a 32-byte work seed under the immutable
/// startup-verified `pack.wq` (~96 B per entry; ~30 KiB total at cap 256).
#[derive(Clone, Debug, PartialEq, Eq)]
struct SeedCacheEntry {
    toks: Vec<u32>,
    logits_digest: [u8; 32],
    pow_digest: [u8; 32],
}

/// Bounded deterministic LRU cache keyed by 32-byte work seed (ordered LRU at
/// front, MRU at back).
struct SeedLruCache {
    cap: usize,
    entries: std::collections::VecDeque<([u8; 32], SeedCacheEntry)>,
}

impl SeedLruCache {
    fn new(cap: usize) -> Self {
        Self {
            cap,
            entries: std::collections::VecDeque::with_capacity(cap),
        }
    }

    fn get(&mut self, seed: &[u8; 32]) -> Option<SeedCacheEntry> {
        let pos = self.entries.iter().position(|(k, _)| k == seed)?;
        let item = self.entries.remove(pos)?;
        let val = item.1.clone();
        self.entries.push_back(item);
        Some(val)
    }

    fn insert(&mut self, seed: [u8; 32], entry: SeedCacheEntry) {
        if self.cap == 0 {
            return;
        }
        if let Some(pos) = self.entries.iter().position(|(k, _)| *k == seed) {
            self.entries.remove(pos);
        } else if self.entries.len() >= self.cap {
            self.entries.pop_front();
        }
        self.entries.push_back((seed, entry));
    }

    #[cfg(test)]
    fn len(&self) -> usize {
        self.entries.len()
    }

    #[cfg(test)]
    fn contains_key(&self, seed: &[u8; 32]) -> bool {
        self.entries.iter().any(|(k, _)| k == seed)
    }
}

// ---- E1 unit-stage profiler (M8NET_UNIT_PROFILE=1) -----------------------
// Five wall-clock segments per mining attempt — seed (header->seed hash),
// prompt (prompt build + its sha + draws bytes), prefill (forward step 0,
// the 384-token prompt ingest), decode5 (forward steps 1-4, one token each),
// digest (pow digest over toks+logits) — one stderr line per unit. Default
// off: the flag is read exactly once, every Instant is gated on it, and no
// judge-loop value is touched (the bit-exact faces are byte-identical with
// and without the flag). Forward slots are shared atomics: a spotcheck or
// verify forward that interleaves between units can land in the next
// unit's snapshot — a profiling-window attribution artifact only.
struct UnitProfSlots {
    seed: std::sync::atomic::AtomicU64,
    prompt: std::sync::atomic::AtomicU64,
    prefill: std::sync::atomic::AtomicU64,
    decode5: std::sync::atomic::AtomicU64,
    digest: std::sync::atomic::AtomicU64,
}
static UNIT_PROF: UnitProfSlots = UnitProfSlots {
    seed: std::sync::atomic::AtomicU64::new(0),
    prompt: std::sync::atomic::AtomicU64::new(0),
    prefill: std::sync::atomic::AtomicU64::new(0),
    decode5: std::sync::atomic::AtomicU64::new(0),
    digest: std::sync::atomic::AtomicU64::new(0),
};
fn unit_prof_enabled() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var("M8NET_UNIT_PROFILE").as_deref() == Ok("1"))
}
// scoped guards: Drop fires at scope or iteration end (early `?` returns
// included), so timing wraps the existing bodies without restructuring them
struct UnitProfGuard {
    slot: &'static std::sync::atomic::AtomicU64,
    t0: Option<std::time::Instant>,
}
impl Drop for UnitProfGuard {
    fn drop(&mut self) {
        if let Some(t0) = self.t0 {
            self.slot.fetch_add(
                t0.elapsed().as_nanos() as u64,
                std::sync::atomic::Ordering::Relaxed,
            );
        }
    }
}
fn unit_prof_guard(slot: &'static std::sync::atomic::AtomicU64) -> UnitProfGuard {
    UnitProfGuard {
        slot,
        t0: if unit_prof_enabled() {
            Some(std::time::Instant::now())
        } else {
            None
        },
    }
}
fn unit_prof_step_guard(step: usize) -> UnitProfGuard {
    if step == 0 {
        unit_prof_guard(&UNIT_PROF.prefill)
    } else {
        unit_prof_guard(&UNIT_PROF.decode5)
    }
}
// emit: swap the slots out and print one stderr line; `other` = the
// unattributed remainder (cache lookup, hex parses, loop bookkeeping)
fn unit_prof_emit(up_t0: Option<std::time::Instant>, unit_ms: f64) {
    if !unit_prof_enabled() {
        return;
    }
    let swap = |s: &std::sync::atomic::AtomicU64| {
        s.swap(0, std::sync::atomic::Ordering::Relaxed) as f64 / 1e6
    };
    let seed = swap(&UNIT_PROF.seed);
    let prompt = swap(&UNIT_PROF.prompt);
    let prefill = swap(&UNIT_PROF.prefill);
    let decode5 = swap(&UNIT_PROF.decode5);
    let digest = swap(&UNIT_PROF.digest);
    let total = up_t0
        .map(|t| t.elapsed().as_secs_f64() * 1e3)
        .unwrap_or(unit_ms);
    let other = (total - (seed + prompt + prefill + decode5 + digest)).max(0.0);
    eprintln!(
        "M8NET UNIT_PROFILE: total={total:.1}ms seed={seed:.1} prompt={prompt:.1} prefill={prefill:.1} decode5={decode5:.1} digest={digest:.1} other={other:.1} unit_ms={unit_ms:.1}"
    );
}

fn compute_pow_digest_hex(toks: &[i64], logits_digest_hex: &str) -> String {
    let tag = format!("vidi/mainnet/v0/pow/v1|{logits_digest_hex}"); // [domain-string substitution note]
    let mut hh = Sha256::new();
    hh.update(b"vidi/mainnet/v0/fx/v1|"); // [domain-string substitution note]
    hh.update(tag.as_bytes());
    hh.update(b"|int64|(4,)|");
    for t in toks {
        hh.update(t.to_le_bytes());
    }
    hh.update(b";");
    hexs(&hh.finalize())
}

fn parse_hex32(hex: &str) -> Option<[u8; 32]> {
    let b = hexb_v(hex).ok()?;
    if b.len() != 32 {
        return None;
    }
    let mut arr = [0u8; 32];
    arr.copy_from_slice(&b);
    Some(arr)
}

fn make_seed_cache_entry(
    toks: &[i64],
    logits_digest_hex: &str,
    pow_digest_hex: &str,
) -> Option<SeedCacheEntry> {
    let toks_u32: Option<Vec<u32>> = toks.iter().map(|&t| u32::try_from(t).ok()).collect();
    Some(SeedCacheEntry {
        toks: toks_u32?,
        logits_digest: parse_hex32(logits_digest_hex)?,
        pow_digest: parse_hex32(pow_digest_hex)?,
    })
}

type WgslForwardFn = Box<
    dyn FnMut(
        &[u8],
        Vec<i64>,
        Option<&std::sync::atomic::AtomicBool>,
    ) -> Result<(Vec<i64>, String), String>,
>;

struct WgslConfig<'a> {
    dir: &'a std::path::Path,
    index: &'a serde_json::Map<String, serde_json::Value>,
    lm_wname: &'static str,
    h_dim: usize,
    layers: usize,
    nh: usize,
    kvh: usize,
    hd: usize,
    rep: usize,
    vocab: usize,
    inter: usize,
    qdim: usize,
    kvdim: usize,
    max_n: usize,
    top_k: usize,
    t_mul: i64,
    t_shift: i32,
    act_q: i32,
    big_q: i32,
    log2e_v: i64,
    freqs: &'a [i64],
    chain: &'a [i64],
    atan: [i32; 32],
    pi: i64,
    two_pi: i64,
    cgain: i64,
    log2e: i64,
    sqrt_hd: f64,
    b2c_trace: bool,
}

fn wgsl_bar1_write(
    device: &wgpu::Device,
    queue: &wgpu::Queue,
    target: &wgpu::Buffer,
    offset: u64,
    chunk: &[u8],
) {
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
            s.get_mapped_range_mut()
                .expect("buffer map")
                .copy_from_slice(chunk);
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
}

fn wgsl_storage_buf(
    device: &wgpu::Device,
    queue: &wgpu::Queue,
    bytes: &[u8],
    extra: wgpu::BufferUsages,
) -> wgpu::Buffer {
    let b = device.create_buffer(&wgpu::BufferDescriptor {
        label: None,
        size: (bytes.len() as u64).max(4),
        usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_DST | extra,
        mapped_at_creation: false,
    });
    const CHUNK: usize = 4 * 1024 * 1024;
    for (i, chunk) in bytes.chunks(CHUNK).enumerate() {
        wgsl_bar1_write(device, queue, &b, (i * CHUNK) as u64, chunk);
    }
    b
}

fn wgsl_empty_buf(device: &wgpu::Device, size: u64, _extra: wgpu::BufferUsages) -> wgpu::Buffer {
    device.create_buffer(&wgpu::BufferDescriptor {
        label: None,
        size,
        usage: wgpu::BufferUsages::STORAGE
            | wgpu::BufferUsages::COPY_DST
            | wgpu::BufferUsages::COPY_SRC,
        mapped_at_creation: false,
    })
}

fn wgsl_readback_at(
    device: &wgpu::Device,
    queue: &wgpu::Queue,
    b: &wgpu::Buffer,
    src: u64,
    size: u64,
) -> Vec<u8> {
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
            let mut enc =
                device.create_command_encoder(&wgpu::CommandEncoderDescriptor { label: None });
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

fn wgsl_readback(device: &wgpu::Device, queue: &wgpu::Queue, b: &wgpu::Buffer, size: u64) -> Vec<u8> {
    wgsl_readback_at(device, queue, b, 0, size)
}

fn wgsl_readback_range(
    device: &wgpu::Device,
    queue: &wgpu::Queue,
    b: &wgpu::Buffer,
    offset: u64,
    size: u64,
) -> Vec<u8> {
    wgsl_readback_at(device, queue, b, offset, size)
}

struct WgslProf {
    qs: wgpu::QuerySet,
    counter: std::cell::Cell<u32>,
    names: std::cell::RefCell<Vec<&'static str>>,
}

const WGSL_PROF_SLOTS: u32 = 2048;

fn wgsl_dispatch(
    gpu: &Gpu,
    prof: &Option<WgslProf>,
    entry: &'static str,
    bufids: &[&wgpu::Buffer],
    threads: usize,
    wg: usize,
    group: u32,
) {
    let pipeline = gpu.pipelines.get(entry).unwrap();
    let layout = pipeline.get_bind_group_layout(group);
    let entries: Vec<wgpu::BindGroupEntry> = bufids
        .iter()
        .enumerate()
        .map(|(i, b)| wgpu::BindGroupEntry {
            binding: i as u32,
            resource: b.as_entire_binding(),
        })
        .collect();
    let bg = gpu.device.create_bind_group(&wgpu::BindGroupDescriptor {
        label: Some(entry),
        layout: &layout,
        entries: &entries,
    });
    let tw = if let Some(p) = prof {
        if p.counter.get() + 2 <= WGSL_PROF_SLOTS {
            let i = p.counter.get();
            p.counter.set(i + 2);
            p.names.borrow_mut().push(entry);
            Some(wgpu::ComputePassTimestampWrites {
                query_set: &p.qs,
                beginning_of_pass_write_index: Some(i),
                end_of_pass_write_index: Some(i + 1),
            })
        } else {
            None
        }
    } else {
        None
    };
    let mut enc = gpu
        .device
        .create_command_encoder(&wgpu::CommandEncoderDescriptor { label: None });
    {
        let mut pass = enc.begin_compute_pass(&wgpu::ComputePassDescriptor {
            label: None,
            timestamp_writes: tw,
        });
        pass.set_pipeline(pipeline);
        pass.set_bind_group(group, &bg, &[]);
        pass.dispatch_workgroups((threads as u32).div_ceil(wg as u32), 1, 1);
    }
    gpu.queue.submit(Some(enc.finish()));
}

fn wgsl_dispatch2(
    gpu: &Gpu,
    prof: &Option<WgslProf>,
    entry: &'static str,
    groups: &[(u32, Vec<(u32, &wgpu::Buffer)>)],
    threads: usize,
    wg: usize,
) {
    let pipeline = gpu.pipelines.get(entry).unwrap();
    let mut bgs = Vec::new();
    for (gi, bufs) in groups {
        let layout = pipeline.get_bind_group_layout(*gi);
        let entries: Vec<wgpu::BindGroupEntry> = bufs
            .iter()
            .map(|(bi, b)| wgpu::BindGroupEntry {
                binding: *bi,
                resource: b.as_entire_binding(),
            })
            .collect();
        bgs.push((
            *gi,
            gpu.device.create_bind_group(&wgpu::BindGroupDescriptor {
                label: Some(entry),
                layout: &layout,
                entries: &entries,
            }),
        ));
    }
    let tw = if let Some(p) = prof {
        if p.counter.get() + 2 <= WGSL_PROF_SLOTS {
            let i = p.counter.get();
            p.counter.set(i + 2);
            p.names.borrow_mut().push(entry);
            Some(wgpu::ComputePassTimestampWrites {
                query_set: &p.qs,
                beginning_of_pass_write_index: Some(i),
                end_of_pass_write_index: Some(i + 1),
            })
        } else {
            None
        }
    } else {
        None
    };
    let mut enc = gpu
        .device
        .create_command_encoder(&wgpu::CommandEncoderDescriptor { label: None });
    {
        let mut pass = enc.begin_compute_pass(&wgpu::ComputePassDescriptor {
            label: None,
            timestamp_writes: tw,
        });
        pass.set_pipeline(pipeline);
        for (gi, bg) in &bgs {
            pass.set_bind_group(*gi, bg, &[]);
        }
        pass.dispatch_workgroups((threads as u32).div_ceil(wg as u32), 1, 1);
    }
    gpu.queue.submit(Some(enc.finish()));
}

/// Build the WGSL/wgpu forward runtime lazily (called ONLY when `Backend::Wgsl`
/// is selected). Preserves the exact bit-identical WGSL pipelines, BAR1
/// staging, host `embed_x0`, and layer loop while avoiding all Vulkan/wgpu
/// init, 7.63 GiB tensor upload, and 593.5 MiB `w8_i8` host-RAM allocation
/// when `--backend cuda` is active.
fn build_wgsl_forward(cfg: &WgslConfig<'_>) -> WgslForwardFn {
    let dir = cfg.dir;
    let index = cfg.index;
    let lm_wname = cfg.lm_wname;
    let h_dim = cfg.h_dim;
    let layers = cfg.layers;
    let nh = cfg.nh;
    let kvh = cfg.kvh;
    let hd = cfg.hd;
    let rep = cfg.rep;
    let vocab = cfg.vocab;
    let inter = cfg.inter;
    let qdim = cfg.qdim;
    let kvdim = cfg.kvdim;
    let max_n = cfg.max_n;
    let top_k = cfg.top_k;
    let t_mul = cfg.t_mul;
    let t_shift = cfg.t_shift;
    let act_q = cfg.act_q;
    let big_q = cfg.big_q;
    let log2e_v = cfg.log2e_v;
    let chain = cfg.chain.to_vec();
    let pi = cfg.pi;
    let two_pi = cfg.two_pi;
    let cgain = cfg.cgain;
    let sqrt_hd = cfg.sqrt_hd;
    let b2c_trace = cfg.b2c_trace;

    let mut gains_host: HashMap<String, Vec<u8>> = HashMap::new();
    for (name, ent) in index {
        if ent["shape"]
            .as_array()
            .unwrap_or_else(|| {
                eprintln!("mine_8b: json: shape: missing or wrong type");
                std::process::exit(1);
            })
            .len()
            == 1
        {
            let sani = name.replace('/', "__");
            gains_host.insert(
                name.clone(),
                read(&dir.join(format!("expected/gains/{sani}.bin"))),
            );
        }
    }
    let w8_raw = read(&dir.join("expected/pack/model.embed_tokens.weight.w8.bin"));
    let s_bytes = read(&dir.join("expected/pack/model.embed_tokens.weight.s.bin"));

    let mut instance_desc = wgpu::InstanceDescriptor::new_without_display_handle();
    instance_desc.backend_options.dx12.shader_compiler = wgpu::Dx12Compiler::Fxc;
    let instance = wgpu::Instance::new(instance_desc);
    let adapter = pollster::block_on(instance.request_adapter(&wgpu::RequestAdapterOptions {
        power_preference: wgpu::PowerPreference::HighPerformance,
        compatible_surface: None,
        force_fallback_adapter: false,
        apply_limit_buckets: false,
    }))
    .unwrap_or_else(|e| {
        eprintln!("mine_8b: no adapter: {e}");
        std::process::exit(1);
    });
    let feats = adapter.features();
    assert!(
        feats.contains(wgpu::Features::SHADER_F64 | wgpu::Features::SHADER_INT64),
        "fail-closed: missing SHADER_F64/SHADER_INT64"
    );
    let al = adapter.limits();
    let limits = wgpu::Limits {
        max_buffer_size: al.max_buffer_size,
        max_storage_buffer_binding_size: al.max_storage_buffer_binding_size,
        max_storage_buffers_per_shader_stage: al.max_storage_buffers_per_shader_stage,
        ..Default::default()
    };
    let profiling_env = std::env::var("P1_PROFILE").is_ok();
    let (device, queue) = pollster::block_on(adapter.request_device(&wgpu::DeviceDescriptor {
        label: Some("p1"),
        required_features: wgpu::Features::SHADER_F64
            | wgpu::Features::SHADER_INT64
            | if profiling_env {
                wgpu::Features::TIMESTAMP_QUERY
            } else {
                wgpu::Features::empty()
            },
        required_limits: limits,
        ..Default::default()
    }))
    .unwrap_or_else(|e| {
        eprintln!("mine_8b: request_device: {e}");
        std::process::exit(1);
    });

    let module = device.create_shader_module(wgpu::ShaderModuleDescriptor {
        label: Some("p1"),
        source: wgpu::ShaderSource::Wgsl(std::borrow::Cow::Owned(format!("{COMMON}{SHADERS}"))),
    });
    let mk_pipe = |device: &wgpu::Device, module: &wgpu::ShaderModule, entry: &'static str| {
        device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
            label: Some(entry),
            layout: None,
            module,
            entry_point: Some(entry),
            compilation_options: wgpu::PipelineCompilationOptions::default(),
            cache: None,
        })
    };
    let mut pipelines = HashMap::new();
    for e in [
        "norm", "norm2", "q16amax", "q16amax2", "q16quant", "gemm", "gemm2", "gemm2i", "rope",
        "scores", "scores2", "softmax", "softmax2", "wsum", "wsum2", "silumul", "embed", "addres",
    ] {
        pipelines.insert(e, mk_pipe(&device, &module, e));
    }
    for m in 0..4u32 {
        let key: &'static str = Box::leak(format!("gemm2_m{m}").into_boxed_str());
        pipelines.insert(key, mk_pipe(&device, &module, "gemm2"));
        let key2: &'static str = Box::leak(format!("gemm2i_m{m}").into_boxed_str());
        pipelines.insert(key2, mk_pipe(&device, &module, "gemm2i"));
    }
    for r in [nh * hd, kvh * hd, inter] {
        let key: &'static str = Box::leak(format!("gemm2_m0_r{r}").into_boxed_str());
        pipelines.insert(key, mk_pipe(&device, &module, "gemm2"));
    }

    let profiling = profiling_env;
    let prof = if profiling_env {
        Some(WgslProf {
            qs: device.create_query_set(&wgpu::QuerySetDescriptor {
                label: Some("p1-prof"),
                ty: wgpu::QueryType::Timestamp,
                count: WGSL_PROF_SLOTS,
            }),
            counter: std::cell::Cell::new(0),
            names: std::cell::RefCell::new(Vec::new()),
        })
    } else {
        None
    };

    let _trace = std::env::var("P1_TRACE").is_ok();
    let dbg_layer_now: std::cell::Cell<u32> = std::cell::Cell::new(u32::MAX);

    let freqs_b = wgsl_storage_buf(
        &device,
        &queue,
        &cfg.freqs
            .iter()
            .flat_map(|v| v.to_le_bytes())
            .collect::<Vec<u8>>(),
        wgpu::BufferUsages::empty(),
    );
    let chain_b = wgsl_storage_buf(
        &device,
        &queue,
        &chain
            .iter()
            .flat_map(|v| v.to_le_bytes())
            .collect::<Vec<u8>>(),
        wgpu::BufferUsages::empty(),
    );
    let atan_b = wgsl_storage_buf(
        &device,
        &queue,
        &cfg.atan
            .iter()
            .flat_map(|v| v.to_le_bytes())
            .collect::<Vec<u8>>(),
        wgpu::BufferUsages::empty(),
    );
    let pos_b = wgsl_storage_buf(
        &device,
        &queue,
        &(0..max_n as i64)
            .map(|v| v as i32)
            .flat_map(|v| v.to_le_bytes())
            .collect::<Vec<u8>>(),
        wgpu::BufferUsages::empty(),
    );
    let _emb_sb = wgsl_storage_buf(&device, &queue, &s_bytes, wgpu::BufferUsages::empty());
    let idsb = wgsl_storage_buf(
        &device,
        &queue,
        &vec![0u8; max_n * 4],
        wgpu::BufferUsages::empty(),
    );

    let fastgemm = std::env::var("P1_GEMM2").map(|v| v != "0").unwrap_or(true);
    let m0t4 = std::env::var("P1_M0T4").map(|v| v != "0").unwrap_or(false);
    let mut tb_w8: HashMap<String, wgpu::Buffer> = HashMap::new();
    let mut tb_wt: HashMap<String, wgpu::Buffer> = HashMap::new();
    let mut tb_s: HashMap<String, wgpu::Buffer> = HashMap::new();
    let mut tcount = 0;
    for name in index.keys() {
        let sani = name.replace('/', "__");
        if name.ends_with("q_norm.weight")
            || name.ends_with("k_norm.weight")
            || name.ends_with("input_layernorm.weight")
            || name.ends_with("post_attention_layernorm.weight")
            || name == "model.norm.weight"
        {
            continue;
        }
        let wb = read(&dir.join(format!("expected/pack/{sani}.w8.bin")));
        let sb = read(&dir.join(format!("expected/pack/{sani}.s.bin")));
        if fastgemm {
            let shp = index.get(name).unwrap()["shape"]
                .as_array()
                .unwrap_or_else(|| {
                    eprintln!("mine_8b: json: shape: missing or wrong type");
                    std::process::exit(1);
                })
                .clone();
            let rows = shp[0].as_u64().unwrap_or_else(|| {
                eprintln!("mine_8b: json: shape: missing or wrong type");
                std::process::exit(1);
            }) as usize;
            let kk = shp[1].as_u64().unwrap_or_else(|| {
                eprintln!("mine_8b: json: shape: missing or wrong type");
                std::process::exit(1);
            }) as usize;
            assert_eq!(
                wb.len(),
                rows * kk,
                "pack w8 size does not match manifest shape: {name}"
            );
            let r4 = rows.div_ceil(4);
            let mut wt = vec![0u32; kk * r4];
            for ki in 0..kk {
                for q in 0..r4 {
                    let mut w = 0u32;
                    for j in 0..4 {
                        let rr = q * 4 + j;
                        if rr < rows {
                            w |= (wb[rr * kk + ki] as u32) << (8 * j);
                        }
                    }
                    wt[ki * r4 + q] = w;
                }
            }
            let bytes: Vec<u8> = wt.iter().flat_map(|v| v.to_le_bytes()).collect();
            tb_wt.insert(
                name.clone(),
                wgsl_storage_buf(&device, &queue, &bytes, wgpu::BufferUsages::empty()),
            );
        } else {
            let mut w32 = Vec::with_capacity(wb.len() * 4);
            for &b in &wb {
                w32.extend_from_slice(&(b as i8 as i32).to_le_bytes());
            }
            tb_w8.insert(
                name.clone(),
                wgsl_storage_buf(&device, &queue, &w32, wgpu::BufferUsages::empty()),
            );
        }
        tb_s.insert(
            name.clone(),
            wgsl_storage_buf(&device, &queue, &sb, wgpu::BufferUsages::empty()),
        );
        tcount += 1;
    }
    let mut gain_bufs: HashMap<String, wgpu::Buffer> = HashMap::new();
    for (name, bytes) in &gains_host {
        gain_bufs.insert(
            name.clone(),
            wgsl_storage_buf(&device, &queue, bytes, wgpu::BufferUsages::empty()),
        );
    }
    println!("tensors uploaded: {tcount}");

    let w8_i8: Vec<i8> = w8_raw.into_iter().map(|b| b as i8).collect();
    let s_emb: Vec<f64> = s_bytes
        .as_chunks::<8>()
        .0
        .iter()
        .map(|c| f64::from_le_bytes(*c))
        .collect();
    let gain_emb = 4096.0f64;
    let mut x0_bytes: Vec<u8> = Vec::with_capacity(max_n * h_dim * 8);

    let mut x_b = wgsl_empty_buf(&device, (max_n * h_dim * 8) as u64, wgpu::BufferUsages::empty());
    let mut x2_b = wgsl_empty_buf(&device, (max_n * h_dim * 8) as u64, wgpu::BufferUsages::empty());
    let h_b = wgsl_empty_buf(&device, (max_n * h_dim * 4) as u64, wgpu::BufferUsages::empty());
    let a_b = wgsl_empty_buf(&device, (max_n * h_dim * 4) as u64, wgpu::BufferUsages::empty());
    let step_b = wgsl_empty_buf(&device, 8, wgpu::BufferUsages::empty());
    let amax_b = wgsl_empty_buf(&device, 4, wgpu::BufferUsages::empty());
    let q_raw_b = wgsl_empty_buf(&device, (max_n * qdim * 4) as u64, wgpu::BufferUsages::empty());
    let k_raw_b = wgsl_empty_buf(&device, (max_n * kvdim * 4) as u64, wgpu::BufferUsages::empty());
    let v_b = wgsl_empty_buf(&device, (max_n * kvdim * 4) as u64, wgpu::BufferUsages::empty());
    let qn_b = wgsl_empty_buf(&device, (max_n * qdim * 4) as u64, wgpu::BufferUsages::empty());
    let kn_b = wgsl_empty_buf(&device, (max_n * kvdim * 4) as u64, wgpu::BufferUsages::empty());
    let q_fx_b = wgsl_empty_buf(&device, (max_n * qdim * 4) as u64, wgpu::BufferUsages::empty());
    let k_fx_b = wgsl_empty_buf(&device, (max_n * qdim * 4) as u64, wgpu::BufferUsages::empty());
    let qa_b = wgsl_empty_buf(&device, (max_n * qdim * 4) as u64, wgpu::BufferUsages::empty());
    let ka_b = wgsl_empty_buf(&device, (max_n * qdim * 4) as u64, wgpu::BufferUsages::empty());
    let qs_b = wgsl_empty_buf(&device, 8, wgpu::BufferUsages::empty());
    let ks_b = wgsl_empty_buf(&device, 8, wgpu::BufferUsages::empty());
    let va_b = wgsl_empty_buf(&device, (max_n * kvdim * 4) as u64, wgpu::BufferUsages::empty());
    let vs_b = wgsl_empty_buf(&device, 8, wgpu::BufferUsages::empty());
    let sc_b = wgsl_empty_buf(
        &device,
        (max_n * nh * max_n * 4) as u64,
        wgpu::BufferUsages::empty(),
    );
    let probs_b = wgsl_empty_buf(
        &device,
        (max_n * nh * max_n * 8) as u64,
        wgpu::BufferUsages::empty(),
    );
    let attn_b = wgsl_empty_buf(&device, (max_n * qdim * 8) as u64, wgpu::BufferUsages::empty());
    let o_out_b = wgsl_empty_buf(&device, (max_n * h_dim * 8) as u64, wgpu::BufferUsages::empty());
    let act_b = wgsl_empty_buf(&device, (max_n * inter * 8) as u64, wgpu::BufferUsages::empty());
    let g_rawb = wgsl_empty_buf(&device, (max_n * inter * 4) as u64, wgpu::BufferUsages::empty());
    let u_rawb = wgsl_empty_buf(&device, (max_n * inter * 4) as u64, wgpu::BufferUsages::empty());
    let d_outb = wgsl_empty_buf(&device, (max_n * h_dim * 8) as u64, wgpu::BufferUsages::empty());
    let err_b = wgsl_empty_buf(&device, 4, wgpu::BufferUsages::empty());
    queue.write_buffer(&err_b, 0, &[0u8; 4]);
    let dummy_b = wgsl_empty_buf(&device, 8, wgpu::BufferUsages::empty());
    let gdbg_b = wgsl_empty_buf(&device, 64, wgpu::BufferUsages::empty());
    let qdbg_b = wgsl_empty_buf(&device, 16, wgpu::BufferUsages::empty());
    let logits_b = wgsl_empty_buf(&device, (max_n * vocab * 8) as u64, wgpu::BufferUsages::empty());

    let gain_f_b = wgsl_storage_buf(
        &device,
        &queue,
        &4096f64.to_le_bytes(),
        wgpu::BufferUsages::empty(),
    );
    let zero_f_b = wgsl_storage_buf(
        &device,
        &queue,
        &0f64.to_le_bytes(),
        wgpu::BufferUsages::empty(),
    );
    let _sqrt_hd_b = wgsl_storage_buf(
        &device,
        &queue,
        &sqrt_hd.to_le_bytes(),
        wgpu::BufferUsages::empty(),
    );
    let log2e_b = wgsl_storage_buf(
        &device,
        &queue,
        &cfg.log2e.to_le_bytes(),
        wgpu::BufferUsages::empty(),
    );

    Box::new(
        move |dr: &[u8],
              prompt: Vec<i64>,
              cancelled: Option<&std::sync::atomic::AtomicBool>|
              -> Result<(Vec<i64>, String), String> {
            let gpu = Gpu {
                device: &device,
                queue: &queue,
                pipelines: &pipelines,
            };
            let embed_x0 = |seq_ids: &[i64], out: &mut Vec<u8>| {
                out.clear();
                for &sid in seq_ids.iter() {
                    if sid < 0 || (sid as usize) >= w8_i8.len() / h_dim {
                        eprintln!(
                            "mine_8b: token id {sid} out of embed range (rows {})",
                            w8_i8.len() / h_dim
                        );
                        std::process::exit(1);
                    }
                    let row = sid as usize;
                    let s_row = if s_emb.len() == 1 {
                        s_emb[0]
                    } else {
                        s_emb[row]
                    };
                    for j in 0..h_dim {
                        let v = (w8_i8[row * h_dim + j] as f64 * s_row) * gain_emb;
                        let f = v.floor();
                        let diff = v - f;
                        let r: i64 = if diff > 0.5 {
                            f as i64 + 1
                        } else if diff < 0.5 || (f as i64) % 2 == 0 {
                            f as i64
                        } else {
                            f as i64 + 1
                        };
                        out.extend_from_slice(&r.to_le_bytes());
                    }
                }
            };
            let q16 = |input: &wgpu::Buffer,
                       nelem: usize,
                       trows: usize,
                       k: usize,
                       out: &wgpu::Buffer,
                       step: &wgpu::Buffer| {
                let p1 = wgsl_storage_buf(
                    &device,
                    &queue,
                    &u32p(&[trows as u32, k as u32]),
                    wgpu::BufferUsages::empty(),
                );
                queue.write_buffer(&amax_b, 0, &0u32.to_le_bytes());
                if fastgemm {
                    wgsl_dispatch(&gpu, &prof, "q16amax2", &[input, &amax_b, &p1], trows * 256, 256, 0);
                } else {
                    wgsl_dispatch(&gpu, &prof, "q16amax", &[input, &amax_b, &p1], trows, 64, 0);
                }
                let p2 = wgsl_storage_buf(
                    &device,
                    &queue,
                    &u32p(&[nelem as u32]),
                    wgpu::BufferUsages::empty(),
                );
                wgsl_dispatch(
                    &gpu,
                    &prof,
                    "q16quant",
                    &[input, &amax_b, out, step, &p2, &qdbg_b],
                    nelem,
                    256,
                    0,
                );
            };
            #[allow(clippy::too_many_arguments)]
            let gemm = |in32: &wgpu::Buffer,
                        in64: &wgpu::Buffer,
                        trows: usize,
                        k: usize,
                        rows: usize,
                        mode: u32,
                        in_i64: u32,
                        wname: &str,
                        out32: &wgpu::Buffer,
                        out64: &wgpu::Buffer,
                        gsc0: &wgpu::Buffer,
                        gsc1: &wgpu::Buffer,
                        gsc2: &wgpu::Buffer| {
                let sb = tb_s.get(wname).unwrap();
                if fastgemm {
                    let rb = rows.div_ceil(1024);
                    let d = ((trows * rb) as u32).min(65535);
                    let rowsp4 = rows.div_ceil(4) as u32;
                    let win: u32 = if mode == 0 { 512 } else { 8 };
                    let gate: u32 = 2113664;
                    let f4t: u32 = if mode == 0 && m0t4 { 1 } else { 0 };
                    let wt = tb_wt.get(wname).unwrap();
                    let prm = wgsl_storage_buf(
                        &device,
                        &queue,
                        &u32p(&[
                            trows as u32,
                            k as u32,
                            rows as u32,
                            mode,
                            in_i64,
                            d,
                            rb as u32,
                            rowsp4,
                            win,
                            gate,
                            f4t,
                        ]),
                        wgpu::BufferUsages::empty(),
                    );
                    let ename: &'static str = if in_i64 == 1 {
                        if profiling {
                            Box::leak(format!("gemm2i_m{mode}").into_boxed_str())
                        } else {
                            "gemm2i"
                        }
                    } else if profiling {
                        if mode == 0 {
                            Box::leak(format!("gemm2_m0_r{rows}").into_boxed_str())
                        } else {
                            Box::leak(format!("gemm2_m{mode}").into_boxed_str())
                        }
                    } else {
                        "gemm2"
                    };
                    if in_i64 == 1 {
                        wgsl_dispatch2(
                            &gpu,
                            &prof,
                            ename,
                            &[(
                                0,
                                vec![
                                    (1u32, in64),
                                    (2u32, wt),
                                    (4u32, sb),
                                    (6u32, out64),
                                    (8u32, &prm),
                                    (9u32, gsc0),
                                    (10u32, gsc1),
                                ],
                            )],
                            d as usize * 256,
                            256,
                        );
                    } else {
                        wgsl_dispatch(
                            &gpu,
                            &prof,
                            ename,
                            &[
                                in32, in64, wt, &amax_b, sb, out32, out64, &err_b, &prm, gsc0,
                                gsc1, gsc2,
                            ],
                            d as usize * 256,
                            256,
                            0,
                        );
                    }
                } else {
                    let wg = ((trows * rows) as u32).div_ceil(256).min(65535);
                    let stride = wg * 256u32;
                    let dbg_layer: u32 = dbg_layer_now.get();
                    let prm = wgsl_storage_buf(
                        &device,
                        &queue,
                        &u32p(&[
                            trows as u32,
                            k as u32,
                            rows as u32,
                            mode,
                            in_i64,
                            stride,
                            dbg_layer,
                            0,
                        ]),
                        wgpu::BufferUsages::empty(),
                    );
                    let wb = tb_w8.get(wname).unwrap();
                    wgsl_dispatch(
                        &gpu,
                        &prof,
                        "gemm",
                        &[
                            in32, in64, wb, sb, out32, out64, &err_b, &prm, gsc0, gsc1, gsc2,
                            &gdbg_b,
                        ],
                        (wg * 256) as usize,
                        256,
                        0,
                    );
                }
            };

            let mut seq: Vec<i64> = prompt;
            let mut toks: Vec<i64> = Vec::new();
            let mut logits_digest = String::new();
            for step in 0..(4 + 1) {
                if cancelled
                    .is_some_and(|c| c.load(std::sync::atomic::Ordering::Acquire))
                {
                    return Err(VERIFY_CANCELLED_ERR.to_string());
                }
                let _up_step = unit_prof_step_guard(step);
                let n = seq.len();
                queue.write_buffer(&err_b, 0, &[0u8; 4]);
                embed_x0(&seq, &mut x0_bytes);
                if step == 0 && b2c_trace {
                    let mut hh = Sha256::new();
                    hh.update(&x0_bytes);
                    let d = hh.finalize();
                    println!(
                        "B2C W L0 x_in {}",
                        d.iter().take(8).map(|b| format!("{b:02x}")).collect::<String>()
                    );
                }
                const EMB_CHUNK: usize = 4 * 1024 * 1024;
                for (i, chunk) in x0_bytes.chunks(EMB_CHUNK).enumerate() {
                    wgsl_bar1_write(&device, &queue, &x_b, (i * EMB_CHUNK) as u64, chunk);
                }
                let idb: Vec<u8> = seq.iter().flat_map(|v| (*v as i32).to_le_bytes()).collect();
                queue.write_buffer(&idsb, 0, &idb);
                for li in 0..layers {
                    let pfx = format!("model.layers.{li}.");
                    {
                        let prm = wgsl_storage_buf(
                            &device,
                            &queue,
                            &u32p(&[n as u32, h_dim as u32, 1, 1]),
                            wgpu::BufferUsages::empty(),
                        );
                        let gb = gain_bufs
                            .get(&(pfx.clone() + "input_layernorm.weight"))
                            .unwrap();
                        if fastgemm {
                            wgsl_dispatch(&gpu, &prof, "norm2", &[&x_b, &x_b, gb, &h_b, &prm], n * 256, 256, 0);
                        } else {
                            wgsl_dispatch(&gpu, &prof, "norm", &[&x_b, &x_b, gb, &h_b, &prm], n, 64, 0);
                        }
                    }
                    q16(&h_b, n * h_dim, n, h_dim, &a_b, &step_b);
                    for (wname, outb, rows) in [
                        (pfx.clone() + "self_attn.q_proj.weight", &q_raw_b, qdim),
                        (pfx.clone() + "self_attn.k_proj.weight", &k_raw_b, kvdim),
                        (pfx.clone() + "self_attn.v_proj.weight", &v_b, kvdim),
                    ] {
                        gemm(
                            &a_b, &a_b, n, h_dim, rows, 0, 0, &wname, outb, &dummy_b, &zero_f_b,
                            &zero_f_b, &step_b,
                        );
                    }
                    for (wname, inb, rows, outb) in [
                        (pfx.clone() + "self_attn.q_norm.weight", &q_raw_b, n * nh, &qn_b),
                        (pfx.clone() + "self_attn.k_norm.weight", &k_raw_b, n * kvh, &kn_b),
                    ] {
                        let prm = wgsl_storage_buf(
                            &device,
                            &queue,
                            &u32p(&[rows as u32, hd as u32, 0, 1]),
                            wgpu::BufferUsages::empty(),
                        );
                        let gb = gain_bufs.get(&wname).unwrap();
                        if fastgemm {
                            wgsl_dispatch(&gpu, &prof, "norm2", &[inb, inb, gb, outb, &prm], rows * 256, 256, 0);
                        } else {
                            wgsl_dispatch(&gpu, &prof, "norm", &[inb, inb, gb, outb, &prm], rows, 64, 0);
                        }
                    }
                    {
                        let cst = wgsl_storage_buf(
                            &device,
                            &queue,
                            &[pi, two_pi, cgain]
                                .iter()
                                .flat_map(|v| v.to_le_bytes())
                                .collect::<Vec<u8>>(),
                            wgpu::BufferUsages::empty(),
                        );
                        let prmq = wgsl_storage_buf(
                            &device,
                            &queue,
                            &u32p(&[n as u32, nh as u32, hd as u32, 1]),
                            wgpu::BufferUsages::empty(),
                        );
                        wgsl_dispatch2(
                            &gpu,
                            &prof,
                            "rope",
                            &[
                                (
                                    0,
                                    vec![
                                        (0u32, &qn_b),
                                        (1u32, &q_fx_b),
                                        (2u32, &freqs_b),
                                        (3u32, &pos_b),
                                        (4u32, &prmq),
                                        (5u32, &cst),
                                    ],
                                ),
                                (1, vec![(1u32, &atan_b)]),
                            ],
                            n * nh * (hd / 2),
                            256,
                        );
                        let prmk = wgsl_storage_buf(
                            &device,
                            &queue,
                            &u32p(&[n as u32, kvh as u32, hd as u32, rep as u32]),
                            wgpu::BufferUsages::empty(),
                        );
                        wgsl_dispatch2(
                            &gpu,
                            &prof,
                            "rope",
                            &[
                                (
                                    0,
                                    vec![
                                        (0u32, &kn_b),
                                        (1u32, &k_fx_b),
                                        (2u32, &freqs_b),
                                        (3u32, &pos_b),
                                        (4u32, &prmk),
                                        (5u32, &cst),
                                    ],
                                ),
                                (1, vec![(1u32, &atan_b)]),
                            ],
                            n * nh * (hd / 2),
                            256,
                        );
                    }
                    q16(&q_fx_b, n * qdim, n, qdim, &qa_b, &qs_b);
                    q16(&k_fx_b, n * qdim, n, qdim, &ka_b, &ks_b);
                    q16(&v_b, n * kvdim, n, kvdim, &va_b, &vs_b);
                    {
                        let scst = wgsl_storage_buf(
                            &device,
                            &queue,
                            &[sqrt_hd, 4096.0f64]
                                .iter()
                                .flat_map(|v| v.to_le_bytes())
                                .collect::<Vec<u8>>(),
                            wgpu::BufferUsages::empty(),
                        );
                        if fastgemm && hd == 128 {
                            let qb = n.div_ceil(16);
                            let ntile = nh * qb * qb;
                            let d = (ntile as u32).min(65535);
                            let prm = wgsl_storage_buf(
                                &device,
                                &queue,
                                &u32p(&[n as u32, nh as u32, hd as u32, d, qb as u32]),
                                wgpu::BufferUsages::empty(),
                            );
                            wgsl_dispatch(
                                &gpu,
                                &prof,
                                "scores2",
                                &[&qa_b, &ka_b, &qs_b, &ks_b, &sc_b, &prm, &scst],
                                d as usize * 256,
                                256,
                                0,
                            );
                        } else {
                            let prm = wgsl_storage_buf(
                                &device,
                                &queue,
                                &u32p(&[n as u32, nh as u32, hd as u32, kvh as u32]),
                                wgpu::BufferUsages::empty(),
                            );
                            wgsl_dispatch(
                                &gpu,
                                &prof,
                                "scores",
                                &[&qa_b, &ka_b, &qs_b, &ks_b, &sc_b, &prm, &scst],
                                n * nh * n,
                                256,
                                0,
                            );
                        }
                    }
                    {
                        let prm = wgsl_storage_buf(
                            &device,
                            &queue,
                            &u32p(&[n as u32, nh as u32]),
                            wgpu::BufferUsages::empty(),
                        );
                        if fastgemm {
                            wgsl_dispatch2(
                                &gpu,
                                &prof,
                                "softmax2",
                                &[
                                    (
                                        0,
                                        vec![
                                            (0u32, &sc_b),
                                            (1u32, &probs_b),
                                            (2u32, &prm),
                                            (3u32, &log2e_b),
                                        ],
                                    ),
                                    (1, vec![(0u32, &chain_b)]),
                                ],
                                n * nh * 256,
                                256,
                            );
                        } else {
                            wgsl_dispatch2(
                                &gpu,
                                &prof,
                                "softmax",
                                &[
                                    (
                                        0,
                                        vec![
                                            (0u32, &sc_b),
                                            (1u32, &probs_b),
                                            (2u32, &prm),
                                            (3u32, &log2e_b),
                                        ],
                                    ),
                                    (1, vec![(0u32, &chain_b)]),
                                ],
                                n * nh,
                                64,
                            );
                        }
                    }
                    {
                        let prm = wgsl_storage_buf(
                            &device,
                            &queue,
                            &u32p(&[n as u32, nh as u32, kvh as u32, hd as u32]),
                            wgpu::BufferUsages::empty(),
                        );
                        wgsl_dispatch(
                            &gpu,
                            &prof,
                            "wsum2",
                            &[&probs_b, &va_b, &attn_b, &prm],
                            n * qdim,
                            256,
                            0,
                        );
                    }
                    gemm(
                        &v_b,
                        &attn_b,
                        n,
                        qdim,
                        h_dim,
                        1,
                        1,
                        &(pfx.clone() + "self_attn.o_proj.weight"),
                        &dummy_b,
                        &o_out_b,
                        &vs_b,
                        &gain_f_b,
                        &zero_f_b,
                    );
                    {
                        let prm = wgsl_storage_buf(
                            &device,
                            &queue,
                            &u32p(&[(n * h_dim) as u32]),
                            wgpu::BufferUsages::empty(),
                        );
                        wgsl_dispatch(
                            &gpu,
                            &prof,
                            "addres",
                            &[&x_b, &o_out_b, &x2_b, &prm],
                            n * h_dim,
                            256,
                            0,
                        );
                    }
                    std::mem::swap(&mut x_b, &mut x2_b);
                    {
                        let prm = wgsl_storage_buf(
                            &device,
                            &queue,
                            &u32p(&[n as u32, h_dim as u32, 1, 1]),
                            wgpu::BufferUsages::empty(),
                        );
                        let gb = gain_bufs
                            .get(&(pfx.clone() + "post_attention_layernorm.weight"))
                            .unwrap();
                        if fastgemm {
                            wgsl_dispatch(&gpu, &prof, "norm2", &[&x_b, &x_b, gb, &h_b, &prm], n * 256, 256, 0);
                        } else {
                            wgsl_dispatch(&gpu, &prof, "norm", &[&x_b, &x_b, gb, &h_b, &prm], n, 64, 0);
                        }
                    }
                    q16(&h_b, n * h_dim, n, h_dim, &a_b, &step_b);
                    gemm(
                        &a_b,
                        &a_b,
                        n,
                        h_dim,
                        inter,
                        0,
                        0,
                        &(pfx.clone() + "mlp.gate_proj.weight"),
                        &g_rawb,
                        &dummy_b,
                        &zero_f_b,
                        &zero_f_b,
                        &step_b,
                    );
                    gemm(
                        &a_b,
                        &a_b,
                        n,
                        h_dim,
                        inter,
                        0,
                        0,
                        &(pfx.clone() + "mlp.up_proj.weight"),
                        &u_rawb,
                        &dummy_b,
                        &zero_f_b,
                        &zero_f_b,
                        &step_b,
                    );
                    {
                        let prm = wgsl_storage_buf(
                            &device,
                            &queue,
                            &u32p(&[(n * inter) as u32]),
                            wgpu::BufferUsages::empty(),
                        );
                        wgsl_dispatch2(
                            &gpu,
                            &prof,
                            "silumul",
                            &[
                                (
                                    0,
                                    vec![
                                        (0u32, &g_rawb),
                                        (1u32, &u_rawb),
                                        (2u32, &act_b),
                                        (3u32, &prm),
                                        (4u32, &log2e_b),
                                    ],
                                ),
                                (1, vec![(0u32, &chain_b)]),
                            ],
                            n * inter,
                            256,
                        );
                    }
                    gemm(
                        &act_b,
                        &act_b,
                        n,
                        inter,
                        h_dim,
                        2,
                        1,
                        &(pfx.clone() + "mlp.down_proj.weight"),
                        &dummy_b,
                        &d_outb,
                        &zero_f_b,
                        &gain_f_b,
                        &zero_f_b,
                    );
                    {
                        let prm = wgsl_storage_buf(
                            &device,
                            &queue,
                            &u32p(&[(n * h_dim) as u32]),
                            wgpu::BufferUsages::empty(),
                        );
                        wgsl_dispatch(
                            &gpu,
                            &prof,
                            "addres",
                            &[&x_b, &d_outb, &x2_b, &prm],
                            n * h_dim,
                            256,
                            0,
                        );
                    }
                    std::mem::swap(&mut x_b, &mut x2_b);
                    if step == 0 && b2c_trace {
                        let xb = wgsl_readback(&device, &queue, &x_b, (n * h_dim * 8) as u64);
                        let mut hh = Sha256::new();
                        hh.update(&xb);
                        let d = hh.finalize();
                        println!(
                            "B2C W L{} x_mlp {}",
                            li + 1,
                            d.iter().take(8).map(|b| format!("{b:02x}")).collect::<String>()
                        );
                        if li == 0 {
                            if let Ok(p) = std::env::var("TN_B2C_DUMP_L1") {
                                std::fs::write(&p, &xb).expect("write wgsl L1 dump");
                                println!("B2C W L1 dump: {} bytes -> {p}", xb.len());
                            }
                        }
                    }
                }
                let _ = device.poll(wgpu::PollType::wait_indefinitely());
                {
                    let prm = wgsl_storage_buf(
                        &device,
                        &queue,
                        &u32p(&[n as u32, h_dim as u32, 1, 1]),
                        wgpu::BufferUsages::empty(),
                    );
                    let gb = gain_bufs.get("model.norm.weight").unwrap();
                    if fastgemm {
                        wgsl_dispatch(&gpu, &prof, "norm2", &[&x_b, &x_b, gb, &h_b, &prm], n * 256, 256, 0);
                    } else {
                        wgsl_dispatch(&gpu, &prof, "norm", &[&x_b, &x_b, gb, &h_b, &prm], n, 64, 0);
                    }
                    q16(&h_b, n * h_dim, n, h_dim, &a_b, &step_b);
                    gemm(
                        &h_b, &h_b, n, h_dim, vocab, 3, 0, lm_wname, &dummy_b, &logits_b,
                        &zero_f_b, &gain_f_b, &zero_f_b,
                    );
                    {
                        let eb = wgsl_readback(&device, &queue, &err_b, 4);
                        if eb.iter().any(|&x| x != 0) {
                            eprintln!("mine_8b_net: C5 overflow flag set by a WGSL kernel — reject (fail-closed)");
                            std::process::exit(1);
                        }
                    }
                }
                let need_full = step == 4;
                let row_off = ((n - 1) * vocab * 8) as u64;
                let last_row: Vec<u8> = if need_full {
                    let t_rb = std::time::Instant::now();
                    let fb = wgsl_readback(&device, &queue, &logits_b, (n * vocab * 8) as u64);
                    let rb_ms = t_rb.elapsed().as_secs_f64() * 1e3;
                    let t_dg = std::time::Instant::now();
                    logits_digest =
                        vidi_kernels_ref::digest::logits_digest_from_bytes(&fb, n, vocab);
                    let dg_ms = t_dg.elapsed().as_secs_f64() * 1e3;
                    eprintln!(
                        "M8NET step4 readback={rb_ms:.0}ms digest={dg_ms:.0}ms bytes={}",
                        fb.len()
                    );
                    fb[row_off as usize..row_off as usize + vocab * 8].to_vec()
                } else {
                    wgsl_readback_range(&device, &queue, &logits_b, row_off, (vocab * 8) as u64)
                };
                if step < 4 {
                    let lg_row: Vec<i64> = last_row
                        .as_chunks::<8>()
                        .0
                        .iter()
                        .map(|c| i64::from_le_bytes(*c))
                        .collect();
                    let draw_u =
                        u64::from_le_bytes(dr[step * 8..step * 8 + 8].try_into().unwrap());
                    let tok = sampler(
                        &lg_row,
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
            Ok((toks, logits_digest))
        },
    )
}

/// One vouch-producer grind tick: derive the work unit from
/// (anchor hash, signer, monotonic nonce), forward it, and return the
/// claim whose pow digest clears [`VOUCH_TARGET_BITS`]. Three liveness
/// faces ride every iteration:
/// - verdict-first: the committee queue outranks the grind;
/// - the STOP sentinel, probed at EVERY iteration boundary with the
///   drain loop's graceful-exit semantics — a 4096-miss grind at one
///   full forward per miss would hold the main loop for hours with
///   the control plane silent; an interrupted tick leaves the claim
///   empty, so it submits nothing and the tip stays unmarked;
/// - the wedge beat, stamped after each completed forward, so a miss
///   streak cannot chain forwards inside a single watchdog window and
///   get killed mid-grind (~660s watchdog vs one forward per stamp).
///
/// Returns (claim, next nonce): claim None leaves the tip unmarked so
/// the next tick resumes from the monotonic nonce; a hit advances
/// past its own nonce (the producer's post-claim advance, kept
/// byte-identical).
///
/// Legacy full-attempt shape: the 4096 cap and the shipped
/// [`VOUCH_TARGET_BITS`] constant, exactly as the A3 liveness pins call
/// it. The window-batched producer drives [`grind_vouch_work_sliced`]
/// directly.
#[allow(clippy::too_many_arguments)] // three liveness probes + the forward/beat pair ride one tick; bundling them hides the face the call site feeds
fn grind_vouch_work(
    tip_hash: &[u8; 32],
    signer: &[u8; 33],
    start_nonce: u128,
    dom_draws: &[u8],
    stop: impl Fn() -> bool,
    committee_busy: impl Fn() -> bool,
    forward: impl FnMut(&[u8; 32], &[u8], Vec<i64>) -> VouchForward,
    beat: impl FnMut(),
) -> (Option<VouchClaim>, u128) {
    grind_vouch_work_sliced(
        tip_hash,
        signer,
        start_nonce,
        dom_draws,
        stop,
        committee_busy,
        forward,
        beat,
        4096,
        tnet_core::v03::VOUCH_TARGET_BITS,
    )
}

/// Sliced grind core (B5 producer, S3 §2.4): the same loop, forward and
/// digest face as [`grind_vouch_work`], bounded by `max_forwards` per call
/// (the producer passes a 2-forward slice so the grind, the mining lottery
/// and the verdict drain rotate inside the main loop instead of one grind
/// holding the card for hours) and targeting `bits` — the producer feeds
/// `vouch_target_bits_at(anchor_h + 1)` so the grind target stays on the
/// single height-derived source. Exhausting `max_forwards` without a hit
/// returns (None, next nonce): the caller keeps the anchor and the nonce in
/// its continuation state and the next slice resumes exactly where this one
/// stopped. An anchor change (re-grind) restarts from the monotonic nonce —
/// the seed binds (hash, signer, nonce), so no work is silently reused.
#[allow(clippy::too_many_arguments)] // three liveness probes + the forward/beat pair ride one tick; bundling them hides the face the call site feeds
fn grind_vouch_work_sliced(
    tip_hash: &[u8; 32],
    signer: &[u8; 33],
    start_nonce: u128,
    dom_draws: &[u8],
    stop: impl Fn() -> bool,
    committee_busy: impl Fn() -> bool,
    mut forward: impl FnMut(&[u8; 32], &[u8], Vec<i64>) -> VouchForward,
    mut beat: impl FnMut(),
    max_forwards: u32,
    bits: usize,
) -> (Option<VouchClaim>, u128) {
    let mut nonce = start_nonce;
    for _ in 0..max_forwards {
        // verdict-first: the committee queue outranks the grind
        if committee_busy() {
            break;
        }
        // stop-file probe at every iteration boundary — the loop-bottom
        // check is unreachable inside a long grind (2026-11-30 starvation
        // family). Nothing is submitted from an interrupted tick.
        if stop() {
            println!("M8NET stop-file detected in vouch grind, stopping (nothing submitted)");
            break;
        }
        let mut nonce_bytes = [0u8; 32];
        nonce_bytes[16..].copy_from_slice(&nonce.to_be_bytes());
        let ps = tnet_core::v03::vouch_work_prompt_seed(tip_hash, signer, &nonce_bytes);
        let prompt = pow2_pcg64::prompt_from_seed(
            &ps,
            tnet_core::v03::VOUCH_WORK_VOCAB,
            tnet_core::v03::VOUCH_WORK_SEQ,
        );
        let dr = draws_bytes(&ps, 4, dom_draws);
        let fwd = forward(&ps, &dr, prompt);
        // the forward may hold the card for a full unit wall clock:
        // feed the watchdog per completed forward, miss or hit
        beat();
        let (toks, ld) = match fwd {
            Ok(x) => x,
            Err(e) => {
                eprintln!("M8NET vouch forward: {e}");
                break;
            }
        };
        let pow_hex = tnet_core::validate::pow_digest_of(&toks, &ld);
        if tnet_core::validate::check_target_v2(&pow_hex, bits) {
            let mut ldb = [0u8; 32];
            let mut ok = true;
            for i in 0..32 {
                match u8::from_str_radix(&ld[i * 2..i * 2 + 2], 16) {
                    Ok(b) => ldb[i] = b,
                    Err(e) => {
                        eprintln!("M8NET vouch ld hex: {e}");
                        ok = false;
                        break;
                    }
                }
            }
            if ok {
                return (Some((nonce_bytes, ldb)), nonce + 1);
            }
            break;
        }
        nonce += 1;
    }
    (None, nonce)
}

/// The node's vouch-receive answer face: ONLY `{"vouch":{"ok":true,...}}`
/// counts as a submitted vouch. A connect error, an undecodable body, or
/// the node's typed `ok:false` refusal all leave the tip unmarked so the
/// producer retries on the next tick — recording a refused face as vouched
/// retired that tip's vouch on a failed send (the face never reached the
/// chain and the tick never came back for it).
fn vouch_submit_accepted(ans: &str) -> bool {
    serde_json::from_str::<serde_json::Value>(ans)
        .ok()
        .and_then(|v| v.get("vouch")?.get("ok")?.as_bool())
        .unwrap_or(false)
}

// ---- B5 window-batched vouch producer (S3; seams ruled 2026-12-18) ----
// The miner grinds ONE claim at a time against a fixed anchor (the tip at
// grind start), signs it, and submits the FULL face (seam #6: the node, not
// the miner, assembles Refs — the miner never sees or submits the 97B form).
// The claim then covers K consecutive carrying bodies anchor-relatively
// (1 <= carrying - anchor <= vouch_window_at(carrying)); the producer keeps
// the pipeline full — at most one LIVE (node-accepted, in-window) claim, one
// GROUND (signed, awaiting promotion) claim and one GRINDING attempt —
// because at K=8 and the measured 4-7 min block cadence a serial grinder
// covers only ~72.7% of the duty window (< the 75% compliance line); the
// overlap cadence is mandatory, not an optimization.

/// The producer lane at a carrying height. Shipped gates are both `None`,
/// so every height is [`VouchLane::Inert`]: no grind, no submit, no probe —
/// the producer is fully inert even without TN_VOUCH_DISABLE (pinned).
/// [`VouchLane::LegacyPerTip`] (vouch gate lit, batch gate shut) keeps the
/// pre-batch per-tip semantics byte for byte; [`VouchLane::BatchPipeline`]
/// (batch gate lit) runs the state machine below.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum VouchLane {
    Inert,
    LegacyPerTip,
    BatchPipeline,
}

fn vouch_producer_lane_from(
    vouch_gate: Option<u64>,
    batch_gate: Option<u64>,
    carrying_h: u64,
) -> VouchLane {
    if tnet_core::v03::vouch_batch_active_from(batch_gate, carrying_h) {
        VouchLane::BatchPipeline
    } else if tnet_core::v03::vouches_active_from(vouch_gate, carrying_h) {
        VouchLane::LegacyPerTip
    } else {
        VouchLane::Inert
    }
}

fn vouch_producer_lane(carrying_h: u64) -> VouchLane {
    vouch_producer_lane_from(
        tnet_core::v03::VOUCH_ACTIVATION_HEIGHT,
        tnet_core::v03::VOUCH_BATCH_ACTIVATION_HEIGHT,
        carrying_h,
    )
}

/// The node's vouch-receive answer, classified for the producer:
/// only an ACCEPTED submit may ever mark a claim live (A3). `Refused` is a
/// deterministic, node-signed semantic failure (poisoning); `Transport` is
/// a delivery failure (never poisons — the claim retries on a later tick).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum VouchSubmitOutcome {
    Accepted,
    Refused,
    Transport,
}

/// Re-assert cadence (S3 §5.1): re-send the live face every ceil(K/2)
/// carrying heights so a node restart (RAM buffer lost) re-buffers the
/// claim within at most half a window.
fn vouch_reassert_every(window: u64) -> u64 {
    window.div_ceil(2)
}

/// Off-by-one (S3 §1.2): the claim's carriers are [anchor+1, anchor+K]; the
/// body being mined at `tip_h` is the last carrier when
/// `tip_h == anchor+K-1`; the tip REACHING anchor+K means the last carrier
/// exists and the claim retires. The `*_from` variant is the injectable
/// test seam (same convention as the core's `*_from` gates).
fn vouch_claim_expired_from(anchor_h: u64, tip_h: u64, window: u64) -> bool {
    tip_h.saturating_sub(anchor_h) >= window
}

fn vouch_claim_expired_at(anchor_h: u64, tip_h: u64) -> bool {
    vouch_claim_expired_from(anchor_h, tip_h, tnet_core::v03::vouch_window_at(tip_h))
}

/// Submission guard (S3 §1.3): only submit while the claim still covers the
/// NEXT body (tip+1 must be a carrier): `tip - anchor <= K-1`. A claim that
/// aged past the guard is dropped, never submitted to a guaranteed refusal.
fn vouch_submit_in_guard_from(anchor_h: u64, tip_h: u64, window: u64) -> bool {
    match tip_h.checked_sub(anchor_h) {
        Some(d) => d < window,
        None => false, // tip behind the anchor: fail-closed, never submit
    }
}

fn vouch_submit_in_guard(anchor_h: u64, tip_h: u64) -> bool {
    vouch_submit_in_guard_from(
        anchor_h,
        tip_h,
        tnet_core::v03::vouch_window_at(tip_h.saturating_add(1)),
    )
}

/// Where a finished grind goes: FOR{LIVE} products submit immediately (no
/// live claim exists); FOR{GROUND} products are held for promotion.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum VouchGrindFor {
    Live,
    Ground,
}

#[derive(Clone, Debug, PartialEq, Eq)]
struct VouchLiveClaim {
    face_hex: String,
    anchor_hash: [u8; 32],
    anchor_h: u64,
    last_submit_tip: u64,
    reasserts: u8,
}

#[derive(Clone, Debug, PartialEq, Eq)]
struct VouchGroundClaim {
    face_hex: String,
    anchor_hash: [u8; 32],
    anchor_h: u64,
}

#[derive(Clone, Debug, PartialEq, Eq)]
struct VouchGrindAttempt {
    anchor: [u8; 32],
    anchor_h: u64,
    purpose: VouchGrindFor,
}

/// Cap: at most 1 live + 1 ground + 1 grinding (ruled seam #9). The struct
/// fields ARE the cap — there is no representation for a second claim of
/// any kind.
#[derive(Default)]
struct VouchProducer {
    live: Option<VouchLiveClaim>,
    ground: Option<VouchGroundClaim>,
    grinding: Option<VouchGrindAttempt>,
    /// Monotonic grind nonce (u128), continuous across attempts and claims.
    /// Not journaled: the seed binds (anchor, signer, nonce), so a restart
    /// restarting the count is safe — at worst it re-derives an identical
    /// face for the same anchor, which the node answers idempotently.
    next_nonce: u128,
    journal_path: std::path::PathBuf,
    journal_last: String,
}

impl VouchProducer {
    /// Boot replay (S3 §2.5): restore Live/Ground from the journal. A face
    /// that no longer decodes, or decodes to a DIFFERENT signer, is dropped
    /// (fail-closed — a swapped key file must not resurrect a foreign
    /// claim). `expires` is re-derived from anchor_h + K on the fly, never
    /// journaled, so a K change cannot serve stale arithmetic.
    fn restore(path: std::path::PathBuf, signer: &[u8; 33]) -> Self {
        let mut p = VouchProducer {
            journal_path: path,
            ..Default::default()
        };
        if let Ok(text) = std::fs::read_to_string(&p.journal_path) {
            for line in text.lines() {
                let mut it = line.split_whitespace();
                let kind = it.next();
                let face = it.next();
                let anchor_h = it.next().and_then(|h| h.parse::<u64>().ok());
                let (kind, face, anchor_h) = match (kind, face, anchor_h) {
                    (Some(k), Some(f), Some(h)) if k == "L" || k == "G" => (k, f, h),
                    _ => continue,
                };
                let claim = (|| -> Option<VouchGroundClaim> {
                    let bytes = tnet_core::tx::hex_to_bytes(face).ok()?;
                    let v = tnet_core::v03::decode_vouch_v03(&bytes).ok()?;
                    if &v.signer != signer {
                        return None; // foreign identity: fail-closed
                    }
                    Some(VouchGroundClaim {
                        face_hex: face.to_string(),
                        anchor_hash: v.block_hash,
                        anchor_h,
                    })
                })();
                let Some(claim) = claim else {
                    eprintln!(
                        "M8NET vouch journal: undecodable/foreign {kind} line dropped"
                    );
                    continue;
                };
                if kind == "L" {
                    p.live = Some(VouchLiveClaim {
                        face_hex: claim.face_hex.clone(),
                        anchor_hash: claim.anchor_hash,
                        anchor_h: claim.anchor_h,
                        // unknown submit history after a restart: anchor-honest
                        // baseline — the re-assert cadence re-buffers within
                        // half a window, capped by VOUCH_MAX_REASSERTS
                        last_submit_tip: claim.anchor_h,
                        reasserts: 0,
                    });
                } else {
                    p.ground = Some(claim);
                }
            }
            if p.live.is_some() || p.ground.is_some() {
                println!(
                    "M8NET vouch journal: restored {} live, {} ground claim(s)",
                    p.live.is_some() as u8,
                    p.ground.is_some() as u8
                );
            }
        }
        p.journal_last = p.journal_snapshot();
        p
    }

    fn journal_snapshot(&self) -> String {
        let mut s = String::new();
        if let Some(l) = &self.live {
            s.push_str(&format!("L {} {}\n", l.face_hex, l.anchor_h));
        }
        if let Some(g) = &self.ground {
            s.push_str(&format!("G {} {}\n", g.face_hex, g.anchor_h));
        }
        s
    }

    /// Persist the Live/Ground face after every transition (fwd_journal
    /// discipline: tmp + rename, write only on change). Grinding attempts
    /// are deliberately not journaled — an in-flight grind restarts from
    /// the monotonic nonce at zero cost.
    fn journal(&mut self) {
        let snap = self.journal_snapshot();
        if snap != self.journal_last {
            let tmp =
                std::path::PathBuf::from(format!("{}.tmp", self.journal_path.display()));
            if std::fs::write(&tmp, snap.as_bytes()).is_ok()
                && std::fs::rename(&tmp, &self.journal_path).is_ok()
            {
                self.journal_last = snap;
            }
        }
    }

    /// One producer tick at a fresh (tip_h, tip_hash), in S3 §5.3's fixed
    /// order: advance (expiry / reorg / re-assert / promotion / grind abort
    /// / re-point), then slice-or-refill. Every RPC face is injected so the
    /// transition table is unit-testable: `submit` posts a face to the
    /// node's vouch RPC, `anchor_alive` asks the node's block-by-hash face
    /// whether the anchor is still held (`Err` = probe failed, fail-safe
    /// keep), `grind` runs one sliced attempt, `sign_encode` builds the
    /// signed Full face from a hit.
    #[allow(clippy::too_many_arguments)] // the four injected RPC faces ride one tick; bundling them hides the machine's seams
    fn tick<G, S, P, E>(
        &mut self,
        tip_h: u64,
        tip_hash: [u8; 32],
        slice_forwards: u32,
        grind: G,
        mut submit: S,
        mut anchor_alive: P,
        sign_encode: E,
    ) where
        G: FnMut(&[u8; 32], u128, usize, u32) -> (Option<VouchClaim>, u128),
        S: FnMut(&str) -> VouchSubmitOutcome,
        P: FnMut(&str) -> Result<bool, ()>,
        E: FnMut(VouchClaim, [u8; 32]) -> Result<String, String>,
    {
        // -- advance 1: live expiry (S3 §1.2 off-by-one) --
        if let Some(l) = &self.live {
            if vouch_claim_expired_at(l.anchor_h, tip_h) {
                println!(
                    "M8NET vouch live claim retired (window exhausted) anchor_h={} tip_h={tip_h}",
                    l.anchor_h
                );
                self.live = None;
                self.journal();
            }
        }
        // -- advance 2: live reorg probe (ruled posture: the node's existing
        // block-by-hash face; a definitive "not held" drops the claim, a
        // failed probe keeps it) --
        if let Some(l) = &self.live {
            match anchor_alive(&hexs(&l.anchor_hash)) {
                Err(()) => {} // probe failed: the claim stays (fail-safe)
                Ok(true) => {}
                Ok(false) => {
                    println!(
                        "M8NET vouch live anchor orphaned (node does not hold it) anchor_h={} — dropping to re-grind",
                        l.anchor_h
                    );
                    self.live = None;
                    self.journal();
                }
            }
        }
        // -- advance 3: re-assert (S3 §5.1; a typed refusal poisons — seam #9
        // keeps logits divergence and transport failures OUT of the
        // poisoning set, and `Refused` here is exactly the node's typed
        // ok:false, never a divergence signal) --
        if let Some(l) = self.live.clone() {
            let window = tnet_core::v03::vouch_window_at(tip_h);
            if tip_h.saturating_sub(l.last_submit_tip) >= vouch_reassert_every(window)
                && l.reasserts < VOUCH_MAX_REASSERTS
            {
                match submit(&l.face_hex) {
                    VouchSubmitOutcome::Accepted => {
                        if let Some(l) = &mut self.live {
                            l.reasserts += 1;
                            l.last_submit_tip = tip_h;
                        }
                        println!("M8NET vouch re-assert h={tip_h} accepted (buffered)");
                    }
                    VouchSubmitOutcome::Refused => {
                        println!(
                            "M8NET vouch re-assert h={tip_h} refused (typed) — poisoning the live claim"
                        );
                        self.live = None;
                        self.journal();
                    }
                    VouchSubmitOutcome::Transport => {
                        // the claim stays; the cadence retries next tick
                    }
                }
            }
        }
        // -- advance 4: ground promotion (the live slot is empty — either it
        // never was or advance 1-3 just freed it; the same tick promotes,
        // S3 §5.3) --
        if self.live.is_none() {
            if let Some(g) = self.ground.clone() {
                if !vouch_submit_in_guard(g.anchor_h, tip_h) {
                    println!(
                        "M8NET vouch ground claim aged out of the submission guard anchor_h={} — dropping",
                        g.anchor_h
                    );
                    self.ground = None;
                    self.journal();
                } else {
                    match submit(&g.face_hex) {
                        VouchSubmitOutcome::Accepted => {
                            println!(
                                "M8NET vouch ground promoted to live anchor_h={} at tip_h={tip_h}",
                                g.anchor_h
                            );
                            let g = self.ground.take().expect("ground held above");
                            self.live = Some(VouchLiveClaim {
                                face_hex: g.face_hex,
                                anchor_hash: g.anchor_hash,
                                anchor_h: g.anchor_h,
                                last_submit_tip: tip_h,
                                reasserts: 0,
                            });
                            self.journal();
                        }
                        VouchSubmitOutcome::Refused => {
                            println!(
                                "M8NET vouch ground promotion refused (typed) — dropping the claim"
                            );
                            self.ground = None;
                            self.journal();
                        }
                        VouchSubmitOutcome::Transport => {
                            // keep the signed face; the next tick retries
                        }
                    }
                }
            }
        }
        // -- advance 5: grind expiry (an attempt whose anchor aged past the
        // guard can never submit its product — abort; the nonce stays
        // consumed) --
        if let Some(g) = &self.grinding {
            if vouch_claim_expired_at(g.anchor_h, tip_h) {
                println!(
                    "M8NET vouch grind attempt window exhausted anchor_h={} — aborting",
                    g.anchor_h
                );
                self.grinding = None;
            }
        }
        // -- advance 6: live-death grind re-point (ruled seam #9, the S3
        // blocker): an in-flight FOR{GROUND} grind re-points to FOR{LIVE}
        // when no claim holds any slot — its product submits immediately
        // instead of stalling in a slot that no longer exists --
        if self.live.is_none() && self.ground.is_none() {
            if let Some(g) = &mut self.grinding {
                if g.purpose == VouchGrindFor::Ground {
                    g.purpose = VouchGrindFor::Live;
                    println!(
                        "M8NET vouch grind re-pointed to FOR{{LIVE}} (live died mid-grind; the product submits immediately)"
                    );
                }
            }
        }
        // -- slice / refill (S3 §2.2 step 4) --
        let attempt = self.grinding.clone();
        match attempt {
            Some(g) => self.run_slice(
                tip_h,
                &g.anchor,
                g.anchor_h,
                g.purpose,
                slice_forwards,
                grind,
                submit,
                sign_encode,
            ),
            None => {
                let purpose = if self.live.is_none() && self.ground.is_none() {
                    Some(VouchGrindFor::Live)
                } else if self.live.is_some() && self.ground.is_none() {
                    Some(VouchGrindFor::Ground)
                } else {
                    None // live + ground already held: no grind this tick (save the card)
                };
                if let Some(purpose) = purpose {
                    self.grinding = Some(VouchGrindAttempt {
                        anchor: tip_hash,
                        anchor_h: tip_h,
                        purpose,
                    });
                    self.run_slice(
                        tip_h,
                        &tip_hash,
                        tip_h,
                        purpose,
                        slice_forwards,
                        grind,
                        submit,
                        sign_encode,
                    );
                }
            }
        }
    }

    /// Run one grind slice against a fixed anchor and disposition the hit.
    #[allow(clippy::too_many_arguments)]
    fn run_slice<G, S, E>(
        &mut self,
        tip_h: u64,
        anchor: &[u8; 32],
        anchor_h: u64,
        purpose: VouchGrindFor,
        slice_forwards: u32,
        mut grind: G,
        mut submit: S,
        mut sign_encode: E,
    ) where
        G: FnMut(&[u8; 32], u128, usize, u32) -> (Option<VouchClaim>, u128),
        S: FnMut(&str) -> VouchSubmitOutcome,
        E: FnMut(VouchClaim, [u8; 32]) -> Result<String, String>,
    {
        // the grind target comes from the single height-derived source
        // (S3 §6): the claim's first carrying height is anchor+1
        let bits = tnet_core::v03::vouch_target_bits_at(anchor_h.saturating_add(1));
        let (claim, ret_nonce) = grind(anchor, self.next_nonce, bits, slice_forwards);
        self.next_nonce = ret_nonce;
        let Some((nonce_bytes, ldb)) = claim else {
            return; // miss (or interrupted): the attempt continues next tick
        };
        // a hit consumes AND skips its own nonce (the legacy producer's
        // post-claim advance, byte-identical)
        self.next_nonce = ret_nonce + 1;
        let face = sign_encode((nonce_bytes, ldb), *anchor);
        let face_hex = match face {
            Ok(f) => f,
            Err(e) => {
                eprintln!("M8NET vouch build: {e}");
                self.grinding = None;
                return;
            }
        };
        match purpose {
            VouchGrindFor::Live => {
                if self.live.is_some() {
                    // a promotion raced in mid-grind: the product becomes the
                    // next ground if the slot is free, else it is discarded
                    // (the older ground is closer to its own promotion)
                    if self.ground.is_some() {
                        println!("M8NET vouch grind hit has no free slot — discarding the fresh face");
                    } else {
                        println!("M8NET vouch grind hit held as ground (a live claim exists)");
                        self.ground = Some(VouchGroundClaim {
                            face_hex,
                            anchor_hash: *anchor,
                            anchor_h,
                        });
                    }
                } else if !vouch_submit_in_guard(anchor_h, tip_h) {
                    println!("M8NET vouch grind hit aged out of the submission guard — dropping");
                } else {
                    match submit(&face_hex) {
                        VouchSubmitOutcome::Accepted => {
                            println!("M8NET vouch live anchor_h={anchor_h} submitted at tip_h={tip_h}");
                            self.live = Some(VouchLiveClaim {
                                face_hex,
                                anchor_hash: *anchor,
                                anchor_h,
                                last_submit_tip: tip_h,
                                reasserts: 0,
                            });
                        }
                        // A3: only an ACCEPTED submit marks the claim live. A
                        // typed refusal poisons this claim (deterministic
                        // semantic failure); a transport failure holds the
                        // signed face as ground so the work is not wasted.
                        VouchSubmitOutcome::Refused => {
                            println!("M8NET vouch submit refused (typed) — claim dropped, nothing marked live");
                        }
                        VouchSubmitOutcome::Transport => {
                            if self.ground.is_none() {
                                println!("M8NET vouch submit transport failure — face held as ground for the next tick");
                                self.ground = Some(VouchGroundClaim {
                                    face_hex,
                                    anchor_hash: *anchor,
                                    anchor_h,
                                });
                            }
                        }
                    }
                }
            }
            VouchGrindFor::Ground => {
                if self.ground.is_some() {
                    println!("M8NET vouch grind hit but the ground slot is occupied — discarding the fresh face");
                } else {
                    println!("M8NET vouch grind hit held as ground anchor_h={anchor_h}");
                    self.ground = Some(VouchGroundClaim {
                        face_hex,
                        anchor_hash: *anchor,
                        anchor_h,
                    });
                }
            }
        }
        self.grinding = None;
        self.journal();
    }
}

/// Re-assert cadence cap per claim (S3 §2.2): a typed-refusal poison loop
/// cannot re-buffer forever.
const VOUCH_MAX_REASSERTS: u8 = 8;

/// Payment serialization: at most one funding tx may be in flight. Until the
/// predecessor confirms (the pool's fwd ack), a following round's payment
/// would reuse the same nonce and identical payload — byte-identical, the
/// SAME tx id — so it must wait in the queue (the 10h deadline is far longer
/// than the block cadence; waiting does not strike).
fn fwd_may_send(in_flight: Option<u64>) -> bool {
    in_flight.is_none()
}
/// Ack-timeout predicate for a pending forward report: the pool answers a
/// report inline on the same socket, so a report older than the bound has
/// lost its ack (a stale reply drained after a reconnect shifts the FIFO by
/// one) and must be re-reported with its ORIGINAL tx id instead of wedging
/// the single-in-flight gate forever.
const FWD_ACK_TIMEOUT_S: u64 = 180;
/// Blocked-gate state lines repeat at this cadence; state changes log at
/// once. A silent forwarder is a bug by policy, an unthrottled one would
/// flood the log at block cadence.
const FWD_STATE_NOTE_S: u64 = 60;

fn fwd_ack_overdue(
    reported_at: std::time::Instant,
    now: std::time::Instant,
    timeout_s: u64,
) -> bool {
    now.duration_since(reported_at).as_secs() >= timeout_s
}

/// Whether a forward refusal advances the five-strike latch. Only a
/// refusal that names a REAL fault does; an in-flight answer (payment not
/// yet in the pool's index because escrow/seal has not released the
/// coinbase, the round's liquidity clock is unopened on the pool's
/// follower, or a same-nonce tx funded a sibling round) stays benign
/// without a time bound. The pool's forwarding deadline is the sole
/// legitimate clock and it answers as a terminal state, which the
/// benign_absent arm drops without a strike.
fn fwd_refusal_counts(benign_inflight: bool) -> bool {
    !benign_inflight
}

fn fwd_blocked_note_due(
    last: Option<&(String, std::time::Instant)>,
    state: &str,
    now: std::time::Instant,
    interval_s: u64,
) -> bool {
    match last {
        None => true,
        Some((key, at)) => key != state || now.duration_since(*at).as_secs() >= interval_s,
    }
}

fn note_fwd_blocked(
    last: &mut Option<(String, std::time::Instant)>,
    state: &str,
    msg: String,
) {
    let now = std::time::Instant::now();
    if fwd_blocked_note_due(last.as_ref(), state, now, FWD_STATE_NOTE_S) {
        eprintln!("{msg}");
        *last = Some((state.to_string(), now));
    }
}
/// Trusted-face difficulty sentinel (S2-a pin 1): a node template's bits must
/// sit inside the protocol domain [1, BITS_MAX]. Deliberately NOT
/// "tbits >= START_BITS": the retarget legitimately walks below the genesis
/// 4 (v1 clamps at BITS_MIN=2, v2 at 1 — bits_for_height in tnet-core
/// lib.rs), and mining at retargeted-low bits is the chain working as
/// designed, not an attack. Impossible bits (0, or above the ceiling) mean
/// the peer sent garbage: loud fail-closed, the domain named in the panic.
fn require_template_bits(tbits: u8) -> u8 {
    assert!(
        tbits >= 1 && tbits as u32 <= tnet_core::BITS_MAX,
        "M8NET template bits {tbits} outside the protocol domain [1, {}] — refusing to mine on impossible difficulty",
        tnet_core::BITS_MAX
    );
    tbits
}

/// Prefix stamped on node-origin RPC errors so error classifiers can tell a
/// node refusal from a local parse failure of the same reply (the seal-memory
/// bisection classifier must only ever react to the former).
const NODE_ERR: &str = "node: ";

// named aliases for the two wide protocol tuple types (clippy
// type_complexity; layout and semantics unchanged). The in-flight hit
// carries its face hex so a stale-class rejection can arm the M-b
// ready-hit slot.
type InFlightHit = (
    u64,
    String,
    u64,
    f64,
    Vec<i64>,
    String,
    std::sync::mpsc::Receiver<Result<serde_json::Value, String>>,
);
type TemplateOffer = (
    u64,
    String,
    u8,
    Option<[u8; 32]>,
    Vec<tnet_core::v03::TxV03>,
    Vec<tnet_core::v03::SealV03>,
    Vec<String>,
    // the DUAL-FORM echo entries (FULL claims and, at batch-active heights,
    // 97-byte REF pointers the node assembled — the producer skips Refs for
    // every decision and the body carries them face-for-face)
    Vec<tnet_core::v03::VouchEntryV03>,
    Vec<String>,
    Option<u64>,
    Option<u64>,
);

/// Parse one `{"template"}` reply into the offer tuple (doc-89 §3.1: the
/// same face a cache hit serves, so a cached draft and a fresh fetch are
/// indistinguishable downstream). Node-origin errors carry the NODE_ERR
/// prefix so downstream classification can tell a node refusal from a LOCAL
/// parse error — both used to collide on the bare substring "seal", and a
/// parse failure then mutated the seal memory (dropping real escrow) with
/// no chain disagreement anywhere.
fn parse_template_offer(v: &serde_json::Value, miner_hex: &str) -> Result<TemplateOffer, String> {
    if let Some(err) = v.get("err").and_then(|e| e.as_str()) {
        return Err(format!("{NODE_ERR}{err}"));
    }
    let t = v.get("template").ok_or("missing template key")?;
    let height = t["height"].as_u64().ok_or("template height")?;
    let prev = t["prev"].as_str().ok_or("template prev")?.to_string();
    let bits =
        u8::try_from(t["bits"].as_u64().ok_or("template bits")?).map_err(|e| format!("bits: {e}"))?;
    // S2-a pin 1 (bits three-site fix): impossible difficulty is node
    // confusion, not a slow day — refuse the template for the round
    // (the fail-closed fallback below owns the loud pause). The
    // domain is [1, BITS_MAX], deliberately NOT ">= START_BITS": the
    // retarget legitimately walks below the genesis 4 (v1 clamps at
    // BITS_MIN=2, v2 at 1 — bits_for_height), and mining at
    // retargeted-low bits is the chain working as designed.
    if bits == 0 || bits as u32 > tnet_core::BITS_MAX {
        return Err(format!(
            "template bits {bits} outside the protocol domain [1, {}]",
            tnet_core::BITS_MAX
        ));
    }
    let sr = match t["state_root"].as_str() {
        Some(x) if !x.is_empty() => {
            let b = tnet_core::tx::hex_to_bytes(x).map_err(|e| format!("state_root hex: {e}"))?;
            Some(<[u8; 32]>::try_from(b).map_err(|_| "state_root not 32B")?)
        }
        _ => None,
    };
    let mut txs = Vec::new();
    for x in t["txs"].as_array().ok_or("missing template txs")? {
        let b = tnet_core::tx::hex_to_bytes(x.as_str().ok_or("tx hex")?)
            .map_err(|e| format!("tx hex: {e}"))?;
        txs.push(tnet_core::v03::decode_tx_v03(&b)?);
    }
    // seals_echo: the wire hex of the seals that entered the state
    // root — the block must carry exactly these, byte for byte
    let mut seals = Vec::new();
    let mut seals_hex = Vec::new();
    for x in t["seals_echo"].as_array().ok_or("missing seals_echo")? {
        let hex = x.as_str().ok_or("seals_echo entry")?.to_string();
        let b = tnet_core::tx::hex_to_bytes(&hex).map_err(|e| format!("seal hex: {e}"))?;
        let dec = tnet_core::v03::decode_seal_v03(&b)?;
        // template-fidelity, typed: the echo must re-encode
        // byte-for-byte to what the node used for the state root
        // (this check used to live behind loop-side asserts that
        // panicked on encoder skew — a crash-restart loop instead
        // of a typed round skip)
        let re = tnet_core::v03::encode_seal_v03(&dec).map_err(|e| format!("seal re-encode: {e}"))?;
        if hexs(&re) != hex {
            return Err("seal echo does not re-encode byte-identically (encoder skew)".into());
        }
        seals.push(dec);
        seals_hex.push(hex);
    }
    // vouches_echo: the verified vouch ENTRIES riding this
    // draft — see vouches_of_template (DEFAULT EMPTY: a pre-vouch
    // template carries no field, byte-compatible both ways; the
    // height gates the dual-form REF echo at the batch activation)
    let (vouches, vouches_hex) = vouches_of_template(t, height)?;
    // the escrow leaf is keyed by (address, height): a root computed
    // for another miner can never match ours — assert the echo
    if t["miner"].as_str().ok_or("template miner")? != miner_hex {
        return Err("template miner is not us".into());
    }
    // the fee face: the schedule demand and the
    // fee_burned claim for THIS tx set, priced under the same lock.
    // Options: absent on pre-fee-face nodes (the poll fallback
    // covers those).
    let tf_base = t["base_fee"].as_u64();
    let tf_burned = t["fee_burned"].as_u64();
    Ok((
        height, prev, bits, sr, txs, seals, seals_hex, vouches, vouches_hex, tf_base, tf_burned,
    ))
}

/// Epoch-1 interim window (S2-a pin 8, bits three-site fix ②): with no
/// template, mining on the genesis START_BITS floor is only allowed while
/// the tip is strictly inside the first retarget horizon (h < EPOCH2_BLOCKS)
/// and the height needs no state_root feed (h % 50 != 0). Past the window
/// the round is refused loudly — the chain's difficulty is unknown without
/// a template, and guessing it mines the wrong chain.
fn interim_path_allowed(h: u64) -> bool {
    h < tnet_core::EPOCH2_BLOCKS && !h.is_multiple_of(50)
}

/// Share/hit dual-target discriminator (Stage 2 §5; S2-a lands the pure
/// skeleton with solo semantics, S2-b wires the pool share bits in).
/// `tbits` is the assembled template difficulty; `share_target` is the
/// pool-issued share difficulty, re-clamped into [1, tbits] here — the
/// hostile-pool clamp: a pool must not push the share test above the hit
/// test (that would hide hit-level work inside mere shares) nor down to 0
/// (that would flood every attempt as a share). Solo mode passes None and
/// the loop behaves exactly as before pools existed.
fn classify_attempt(pd_hex: &str, tbits: u8, share_target: Option<u32>) -> (bool, bool) {
    let hit_met = tnet_core::validate::check_target_v2(pd_hex, tbits as usize);
    let share_met = match share_target {
        Some(sb) => {
            let sb = sb.clamp(1, tbits.max(1) as u32);
            tnet_core::validate::check_target_v2(pd_hex, sb as usize)
        }
        None => false,
    };
    (hit_met, share_met)
}

// ---- S2-b pool-client faces -------------------------------------------------
// The wire strings below are the pool bin's OWN consts
// (vidi-pool/src/bin/vidi_pool.rs) re-declared here: vidi-mine takes no
// vidi-pool dependency (the forward tx builds self-contained in fwd_tx; the
// sdk rides as a dev-dependency for the byte-equality conformance tests),
// so the same-source-doc rule pins both sides, and the preimage pin below
// fails loudly on any divergence.

/// Pin 5 (dispatcher pin): the forwarding reserve. Frozen at the pool's
/// POOL_FWD_FEE_ALLOWANCE default (2,000,000 atoms — the pool bin pins the
/// same literal), so a forward that clears the miner's own margin can never
/// die on the pool's floor: amount = expected − fee ≥ expected − margin
/// ≥ expected − allowance, structurally, on both sides.
const FWD_FEE_MARGIN: u64 = 2_000_000;
const DOM_POOL_HELLO: &[u8] = b"vidi/pool/v0.3/hello";
const DOM_POOL_FWD_COMMIT: &[u8] = b"vidi/pool/v0.4/fwdcommit";
const DOM_POOL_SPOTCHECK: &[u8] = b"vidi/pool/v0.4/spotcheck";

/// Pin 5: the forwarded amount is exactly the round's 70% miner coinbase
/// minus the priced fee — and only while the fee stays under the margin.
fn fwd_amount_for(coinbase_miner_share: u64, fee: u64) -> Option<u64> {
    if fee >= FWD_FEE_MARGIN {
        return None; // the fee ate the margin — a forward would breach the pool floor
    }
    Some(coinbase_miner_share.saturating_sub(fee))
}

/// Pin 3: the spotcheck signature preimage, ONE builder for the live path
/// and the pin. Byte order is the pool bin's route_spotcheck, verbatim:
/// DOM ‖ id ‖ seed ‖ nonce(u64le) ‖ height(u64le) ‖ toks ‖ logits_digest.
fn spotcheck_preimage(
    id: &str,
    seed_hex: &str,
    nonce: u64,
    height: u64,
    toks_json: &str,
    logits_digest: &str,
) -> Vec<u8> {
    let mut p = DOM_POOL_SPOTCHECK.to_vec();
    p.extend_from_slice(id.as_bytes());
    p.extend_from_slice(seed_hex.as_bytes());
    p.extend_from_slice(&nonce.to_le_bytes());
    p.extend_from_slice(&height.to_le_bytes());
    p.extend_from_slice(toks_json.as_bytes());
    p.extend_from_slice(logits_digest.as_bytes());
    p
}

/// Pin 4: the busy answer. The pool reads `sc["err"] == "busy"` and counts
/// it, never punishes: a unit owning the single GPU context is a structural
/// constraint, not an evasion (design §4.2).
fn spotcheck_busy_answer(id: &str) -> String {
    serde_json::json!({"spotcheck": {"id": id, "err": "busy"}}).to_string()
}

/// Pin 7: degradation arithmetic — M=3 consecutive failures lock pool mode
/// out (loud solo fallback); the lockout re-rings the pool on a long clock
/// (hello re-entry is designed-in, the pool keys everything off the pk).
const POOL_DEGRADE_AFTER: u32 = 3;
const POOL_LOCKOUT_RETRY_S: u64 = 600;
fn pool_degrades(streak: u32) -> bool {
    streak >= POOL_DEGRADE_AFTER
}
fn pool_backoff_secs(streak: u32) -> u64 {
    if pool_degrades(streak) {
        POOL_LOCKOUT_RETRY_S
    } else {
        0
    }
}

/// One live pool session: the shared write half (main loop sends shares /
/// fwd reports / spotcheck answers), the pool's share bits (vardiff proxy,
/// updated from share acks at the loop top), whether hello carried a
/// forwarding commitment, and the reader thread's liveness flag.
/// Pool-session ping gate (mini-swap): a socket that writes fine but never
/// answers is a zombie session — shares, hit relays and forwards all stay
/// mute until the OS-level timeouts, which run to minutes. While the
/// session is up, a minimal request the pool always answers
/// (`{"tip":null}`, proxied from the node) rides it every
/// PING_INTERVAL_SECS; any line back clears the outstanding stamp; a stamp
/// older than PING_DEADLINE_SECS means the session is a zombie and the
/// liveness flag drops so the loop-top re-ring takes over (it re-hellos
/// and re-reports through the existing faces, state surviving per the
/// journal). The clock is injected (u64 seconds) so the state machine
/// pins deterministically.
#[derive(Default)]
struct PingGate {
    last_ping_start: Option<u64>,
    outstanding: bool,
}

impl PingGate {
    fn reset(&mut self) {
        *self = Self::default();
    }
    /// true when a ping should fire now: none is waiting on its answer and
    /// the interval has elapsed since the last cycle began (an idle session
    /// pings on the first check)
    fn should_fire(&self, now: u64, interval: u64) -> bool {
        !self.outstanding
            && self
                .last_ping_start
                .is_none_or(|t| now.saturating_sub(t) >= interval)
    }
    fn mark(&mut self, now: u64) {
        self.last_ping_start = Some(now);
        self.outstanding = true;
    }
    /// any line back from the pool proves the session answers
    fn on_answer(&mut self) {
        self.outstanding = false;
    }
    /// true when a ping has been outstanding longer than the deadline —
    /// writes still succeed, nothing ever comes back: zombie
    fn is_dead(&self, now: u64, deadline: u64) -> bool {
        self.outstanding
            && self
                .last_ping_start
                .is_some_and(|t| now.saturating_sub(t) > deadline)
    }
}

const POOL_PING_INTERVAL_SECS: u64 = 60;
const POOL_PING_DEADLINE_SECS: u64 = 90;

struct PoolLink {
    w: std::sync::Arc<std::sync::Mutex<std::net::TcpStream>>,
    share_bits: u32,
    committed: bool,
    up: std::sync::Arc<std::sync::atomic::AtomicBool>,
}

/// One write onto the pool connection; a failure flips the liveness flag
/// (the loop top reconnects — no inline retry on a dead socket).
fn pool_write_raw(
    w: &std::sync::Mutex<std::net::TcpStream>,
    up: &std::sync::atomic::AtomicBool,
    line: &str,
) -> bool {
    use std::io::Write as _;
    let Ok(mut guard) = w.lock() else {
        return false;
    };
    let ok = guard
        .write_all(format!("{line}\n").as_bytes())
        .and_then(|_| guard.flush())
        .is_ok();
    if !ok {
        up.store(false, std::sync::atomic::Ordering::Relaxed);
    }
    ok
}

fn pool_write_line(link: &PoolLink, line: &str) -> bool {
    pool_write_raw(&link.w, &link.up, line)
}

/// Open a pool session: TCP + hello (pk, sig over the hello domain; with
/// TN_POOL_WALLET set the signed forwarding commitment rides along — the
/// pool only accepts it with settlement on, and refuses the COMMITMENT, not
/// the miner, otherwise: retry once without it, solo accounting mode,
/// loud). Returns the live link; the reader thread is already running.
#[allow(clippy::too_many_arguments)]
fn pool_connect(
    addr: &str,
    miner_sk: &[u8],
    miner_pk_hex: &str,
    miner_pk: &[u8],
    pool_wallet_hex: Option<&str>,
    spot_tx: &std::sync::mpsc::Sender<(String, String, u64, u64, u32)>,
    pool_rx_tx: &std::sync::mpsc::Sender<serde_json::Value>,
    gpu_busy: &std::sync::Arc<std::sync::atomic::AtomicBool>,
) -> Result<PoolLink, String> {
    use std::io::Write as _;
    // bounded connect: the pool dial runs on the main loop — an
    // OS-default connect against a SYN-dropping endpoint stalls the whole
    // loop (stop-file probe, verify queue, heartbeat included)
    let s = {
        let sa = std::net::ToSocketAddrs::to_socket_addrs(addr)
            .map_err(|e| format!("resolve: {e}"))?
            .next()
            .ok_or_else(|| "resolve: no address".to_string())?;
        std::net::TcpStream::connect_timeout(&sa, std::time::Duration::from_secs(3))
    }
    .map_err(|e| format!("connect: {e}"))?;
    s.set_read_timeout(Some(std::time::Duration::from_secs(10)))
        .map_err(|e| format!("set_read_timeout: {e}"))?;
    s.set_write_timeout(Some(std::time::Duration::from_secs(10)))
        .map_err(|e| format!("set_write_timeout: {e}"))?;
    let mut committed_wanted = pool_wallet_hex.is_some();
    let share_bits;
    let committed;
    loop {
        let sig = tnet_core::keys::sign(miner_sk, DOM_POOL_HELLO)
            .map_err(|e| format!("hello sig: {e}"))?;
        // the wire envelope is {"hello": {pk, sig, ...}} — the pool's
        // dispatcher reads req["hello"] and answers {"hello": …}; an
        // unwrapped body falls through every route (smoke-run finding)
        let mut hello = serde_json::json!({"hello": {
            "pk": miner_pk_hex, "sig": hexs(&sig)}});
        if committed_wanted {
            let fa = pool_wallet_hex.unwrap_or("");
            let fa_b = tnet_core::tx::hex_to_bytes(fa)
                .map_err(|e| format!("TN_POOL_WALLET hex: {e}"))?;
            let mut pre = DOM_POOL_FWD_COMMIT.to_vec();
            pre.extend_from_slice(miner_pk);
            pre.extend_from_slice(&fa_b);
            let fsig = tnet_core::keys::sign(miner_sk, &pre)
                .map_err(|e| format!("fwd commitment sig: {e}"))?;
            hello["hello"]["fwd_addr"] = serde_json::Value::String(fa.to_string());
            hello["hello"]["fwd_sig"] = serde_json::Value::String(hexs(&fsig));
        }
        {
            let mut w = &s;
            w.write_all(format!("{hello}\n").as_bytes())
                .map_err(|e| format!("hello send: {e}"))?;
        }
        let mut r = std::io::BufReader::new(&s);
        let mut line = String::new();
        read_line_capped(&mut r, &mut line).map_err(|e| format!("hello read: {e}"))?;
        let v: serde_json::Value = serde_json::from_str(line.trim())
            .map_err(|e| format!("hello decode: {e} (raw={line:?})"))?;
        let h = v.get("hello").ok_or("missing hello key")?;
        if h["ok"].as_bool() == Some(true) {
            // share target is REQUIRED and in-domain: a missing/zero value
            // used to default to 0, which the classify clamp floors at 1
            // bit — ~half of all units becoming share lines (the flood the
            // clamp comment claimed could not happen)
            share_bits = match h["share_bits"].as_u64() {
                Some(v) if (1..=u32::MAX as u64).contains(&v) => v as u32,
                _ => {
                    return Err(
                        "hello answer missing/invalid share_bits — refusing the session (a zero share target would turn half the units into junk shares)"
                            .to_string(),
                    )
                }
            };
            committed = h["committed"].as_bool().unwrap_or(false);
            break;
        }
        let err = h["err"].as_str().unwrap_or("?").to_string();
        if committed_wanted {
            eprintln!(
                "M8NET pool: hello with commitment refused ({err}); retrying without it (solo accounting mode)"
            );
            committed_wanted = false;
            continue;
        }
        return Err(format!("hello refused: {err}"));
    }
    // 2026-12-10: the hello exchange needs the short read timeout, but the
    // long-lived session must not inherit it — an idle session is not a dead
    // one. The inherited 10 s timeout made every miner treat silence as a
    // lost connection (re-ring every ~10 s, hits landing in the gap dropped).
    let _ = s.set_read_timeout(None);
    let up = std::sync::Arc::new(std::sync::atomic::AtomicBool::new(true));
    let rt = s.try_clone().map_err(|e| format!("stream clone: {e}"))?;
    let w = std::sync::Arc::new(std::sync::Mutex::new(s));
    let up2 = up.clone();
    let w2 = w.clone();
    let spot_tx2 = spot_tx.clone();
    let rx_tx2 = pool_rx_tx.clone();
    let gpu_busy2 = gpu_busy.clone();
    std::thread::spawn(move || {
        let mut r = std::io::BufReader::new(rt);
        loop {
            let mut line = String::new();
            match read_line_capped(&mut r, &mut line) {
                Ok(0) => {
                    up2.store(false, std::sync::atomic::Ordering::Relaxed);
                    break;
                }
                Err(ref e)
                    if e.kind() == std::io::ErrorKind::WouldBlock
                        || e.kind() == std::io::ErrorKind::TimedOut =>
                {
                    // no timeout is set after the hello, but a platform may
                    // still surface a transient one — never treat it as death
                    continue;
                }
                Err(_) => {
                    up2.store(false, std::sync::atomic::Ordering::Relaxed);
                    break;
                }
                Ok(_) => {}
            }
            let Ok(v) = serde_json::from_str::<serde_json::Value>(line.trim()) else {
                continue;
            };
            if let Some(sc) = v.get("spotcheck") {
                let id = sc["id"].as_str().unwrap_or("").to_string();
                if id.is_empty() {
                    continue;
                }
                // busy: a unit owns the GPU — answer busy NOW (the pool
                // counts, never punishes); idle: queue for the loop-top
                // drain, where the answer recomputes the unit bit-exactly
                if gpu_busy2.load(std::sync::atomic::Ordering::Relaxed) {
                    pool_write_raw(&w2, &up2, &spotcheck_busy_answer(&id));
                } else if spot_tx2
                    .send((
                        id,
                        sc["seed"].as_str().unwrap_or("").to_string(),
                        sc["nonce"].as_u64().unwrap_or(0),
                        sc["height"].as_u64().unwrap_or(0),
                        sc["expect_bits"].as_u64().unwrap_or(0).min(u32::MAX as u64) as u32,
                    ))
                    .is_err()
                {
                    up2.store(false, std::sync::atomic::Ordering::Relaxed);
                    break;
                }
            } else {
                // share acks / fwd acks / anything new: the loop top owns
                // them (single consumer, no cross-thread mutable pool state)
                if rx_tx2.send(v).is_err() {
                    up2.store(false, std::sync::atomic::Ordering::Relaxed);
                    break;
                }
            }
        }
    });
    Ok(PoolLink {
        w,
        share_bits,
        committed,
        up,
    })
}

// ---- E6 RPC TLS (C4/C5): the node-RPC dial face --------------------
// The miner dials the node RPC plane through the node's OWN transport module
// (path-included by the generator: `mod tls` in the assembled product) — the
// same pinned client the faucet and the light client run, no second
// implementation. Opt-in via TN_NODE_TLS=1; pins via TN_NODE_PIN (comma-
// separated sha256-cert-DER first-16-hex fingerprints, the Q5 pin form). With
// TLS off (default) every dial is the historical plaintext connect — the
// transition window keeps both faces alive until T3.

/// The node-RPC TLS client face, initialized once from the environment at the
/// first dial (the boot face in main warms it so a misconfig exits in
/// milliseconds instead of mid-round). Empty pins fall through the Q1 policy
/// inside client_face: warn-allow on the testnet identity, refuse on mainnet.
fn node_tls_face() -> &'static Option<std::sync::Arc<rustls::ClientConfig>> {
    static FACE: std::sync::OnceLock<Option<std::sync::Arc<rustls::ClientConfig>>> =
        std::sync::OnceLock::new();
    FACE.get_or_init(|| {
        match std::env::var("TN_NODE_TLS").unwrap_or_default().as_str() {
            "" => return None,
            "1" | "true" => {}
            other => {
                eprintln!("M8NET FATAL: TN_NODE_TLS expects unset|1|true, got {other:?}");
                std::process::exit(2);
            }
        }
        let pins: Vec<String> = std::env::var("TN_NODE_PIN")
            .unwrap_or_default()
            .split(',')
            .map(|p| p.trim().to_string())
            .filter(|p| !p.is_empty())
            .collect();
        // Q1 three-state lives in the transport module (client_face) — the
        // miner reuses it verbatim rather than re-deciding locally.
        let face = tls::client_face(&pins, tnet_core::keys::NETWORK);
        match face {
            Ok(f) => {
                if pins.is_empty() {
                    eprintln!(
                        "M8NET warn: TN_NODE_TLS=1 with empty TN_NODE_PIN — dialing unpinned (testnet warn-allow)"
                    );
                }
                println!("M8NET node rpc plane: TLS 1.3 (pins={})", pins.len());
                Some(f.config)
            }
            Err(e) => {
                eprintln!("M8NET FATAL: TN_NODE_TLS client face refused: {e}");
                std::process::exit(2);
            }
        }
    })
}

// ---- S5: multi-endpoint failover over TN_NODE_RPC --------------------------
// TN_NODE_RPC carries an ORDERED comma-separated endpoint list (first entry
// = the primary; a single value keeps the historical shape). The selector
// below is the single failover convergence point: every node dial rides
// dial_node_sel, which counts consecutive connect-level failures per
// endpoint (strikes, POOL_DEGRADE_AFTER semantics) and advances to the next
// candidate in order once the limit trips — immediately, with no backoff
// (the backoff only ever delays a re-PROBE of the same endpoint). Failover
// is STICKY: the primary is never auto-re-rung on recovery; a healthy
// endpoint wins current only through the probe's tip rule. A background
// probe samples every candidate with the tip poll's exact wire face
// ({"tip":null}) so a failover target is picked tip-height first, latency
// second, and a stale endpoint is left before it feeds stale templates (the
// node's S4 gate would refuse them anyway).

/// The historical default endpoint, used when TN_NODE_RPC is unset or
/// trims/dedups down to nothing (the pre-S5 unwrap_or_else default).
const S5_DEFAULT_NODE_RPC: &str = "127.0.0.1:9111";

/// Parse the TN_NODE_RPC env face into the ordered candidate list: split on
/// ',', trim, drop empties, dedup preserving order (the TN_NODE_PIN parsing
/// habit). One flat sequence — endpoint-internal address iteration lives in
/// dial_node, not here.
fn parse_node_rpc_list(raw: &str) -> Vec<String> {
    let mut out: Vec<String> = Vec::new();
    for part in raw.split(',') {
        let part = part.trim();
        if !part.is_empty() && !out.iter().any(|e| e == part) {
            out.push(part.to_string());
        }
    }
    out
}

/// The probe request: byte-identical to the tip poll's request line (the
/// wire gate — the probe introduces no new RPC face).
const S5_PROBE_REQ: &str = "{\"tip\":null}";

/// Same-endpoint re-probe backoff bounds in millis: base 2s, x2, cap 8s
/// (the hit resubmit precedent), +/-20% jitter. Returns (min, max).
/// strike 1 = the first failure -> 2s, 2 -> 4s, 3+ -> the 8s cap.
fn failover_backoff_bounds(strike: u32) -> (u64, u64) {
    let base = 2u64.saturating_pow(strike).min(8) * 1000;
    (base * 8 / 10, base * 12 / 10)
}

/// Draw the actual backoff inside the bounds (cheap non-crypto entropy —
/// this only paces probes, never guards anything).
fn failover_backoff_millis(strike: u32) -> u64 {
    let (lo, hi) = failover_backoff_bounds(strike);
    let t = std::time::SystemTime::now()
        .duration_since(std::time::UNIX_EPOCH)
        .unwrap_or_default();
    let mix = t.subsec_nanos() as u64 ^ t.as_secs().wrapping_mul(2654435761);
    lo + mix % (hi - lo + 1)
}

/// Consecutive connect failures before the switch (the pool's
/// POOL_DEGRADE_AFTER=3 ruling; env-tunable for the failover drill).
const S5_FAILOVER_STRIKES_DEFAULT: u32 = 3;
fn s5_failover_strike_limit() -> u32 {
    std::env::var("TN_NODE_FAILOVER_STRIKES")
        .ok()
        .and_then(|v| v.parse().ok())
        .unwrap_or(S5_FAILOVER_STRIKES_DEFAULT)
        .clamp(1, 10)
}

/// Probe period seconds (env TN_NODE_PROBE_SECS; the drill shortens it).
const S5_PROBE_PERIOD_DEFAULT: u64 = 30;
fn s5_probe_period() -> u64 {
    std::env::var("TN_NODE_PROBE_SECS")
        .ok()
        .and_then(|v| v.parse().ok())
        .unwrap_or(S5_PROBE_PERIOD_DEFAULT)
        .clamp(5, 600)
}

/// Per-candidate probe health (the probe thread's view).
#[derive(Clone, Default)]
struct ProbeState {
    // last healthy sample: (tip height, rtt micros)
    ok: Option<(u64, u64)>,
    // consecutive probe failures (drives the re-probe backoff and the
    // probe-side switch)
    strikes: u32,
    // earliest instant this endpoint should be probed again
    next_at: Option<std::time::Instant>,
}

/// The failover ledger: the ordered candidates plus who is current, who is
/// removed, who is on a failure streak, and what the probe last saw.
struct NodeFailover {
    candidates: Vec<String>,
    // permanently removed endpoints (Q9: a TLS pin rejection is a CONFIG
    // error — the pin list is a boot-time OnceLock — never a backoff face)
    dead: Vec<bool>,
    current: usize,
    // consecutive connect-level failures per candidate (dial-site lane)
    strikes: Vec<u32>,
    failovers: u64,
    probe: Vec<ProbeState>,
}

impl NodeFailover {
    /// Parse the TN_NODE_RPC env face; an explicitly empty value falls back
    /// to the historical default (env unset never reaches here — the caller
    /// supplies the same default first).
    fn parse(raw: &str) -> Self {
        let mut candidates = parse_node_rpc_list(raw);
        if candidates.is_empty() {
            candidates.push(S5_DEFAULT_NODE_RPC.to_string());
        }
        let n = candidates.len();
        NodeFailover {
            dead: vec![false; n],
            current: 0,
            strikes: vec![0; n],
            failovers: 0,
            probe: vec![ProbeState::default(); n],
            candidates,
        }
    }

    /// Next candidate in the configured order, cyclically, skipping removed
    /// endpoints. None = every other candidate is gone (or this is the only
    /// one): keep ringing current, the historical face.
    fn next_candidate(&self, from: usize) -> Option<usize> {
        (1..=self.candidates.len())
            .map(|k| (from + k) % self.candidates.len())
            .find(|&j| !self.dead[j] && j != from)
    }

    /// Perform the switch and build the loud line (the pool-face form).
    fn switch_to(&mut self, next: usize, cause: &str) -> String {
        let old = self.candidates[self.current].clone();
        let new = self.candidates[next].clone();
        self.current = next;
        self.strikes[next] = 0;
        self.failovers += 1;
        format!("M8NET node {old} {cause} — FAILOVER to {new} (loud); sticky (no auto-return to the primary)")
    }

    /// Feed one dial-site outcome for `endpoint`. Returns the loud line when
    /// this call tripped a state change worth shouting about (a switch, a
    /// removal, or a strike on an endpoint with nowhere to go).
    fn note_dial_failure(&mut self, endpoint: &str, err: &str, strike_limit: u32) -> Option<String> {
        let idx = self.candidates.iter().position(|c| c == endpoint)?;
        if self.dead[idx] {
            // already removed: the selector refuses before dialing, so a
            // dial outcome for a dead endpoint cannot happen — nothing to count
            return None;
        }
        // Q9: a TLS pin rejection is config-level — remove outright, no
        // backoff loop (the marker text comes from the transport module's
        // pin verifier, the same frozen face on both ends).
        if err.contains("not in the pin list") {
            self.dead[idx] = true;
            let ep = self.candidates[idx].clone();
            return Some(if idx == self.current {
                match self.next_candidate(self.current) {
                    Some(next) => {
                        let line = self.switch_to(next, "TLS pin rejection — endpoint REMOVED");
                        format!("{line}; fix TN_NODE_PIN and restart")
                    }
                    None => format!(
                        "M8NET node {ep} TLS pin rejection — REMOVED from the candidate order (loud); no other candidate left, fix TN_NODE_PIN and restart"
                    ),
                }
            } else {
                format!("M8NET node {ep} TLS pin rejection — REMOVED from the candidate order (loud); fix TN_NODE_PIN and restart")
            });
        }
        self.strikes[idx] += 1;
        if idx != self.current {
            return None;
        }
        if self.strikes[idx] >= strike_limit {
            let n = self.strikes[idx];
            let old = self.candidates[idx].clone();
            return Some(match self.next_candidate(idx) {
                Some(next) => self.switch_to(next, &format!("unreachable x{n} ({err})")),
                None => format!(
                    "M8NET node {old} unreachable x{n} ({err}) — no other candidate in TN_NODE_RPC (loud)"
                ),
            });
        }
        None
    }

    fn note_dial_success(&mut self, endpoint: &str) {
        if let Some(idx) = self.candidates.iter().position(|c| c == endpoint) {
            self.strikes[idx] = 0;
        }
    }

    /// Feed one probe outcome for candidate `idx` and re-arm its schedule:
    /// healthy → next full period; failed → re-probe the SAME endpoint after
    /// the backoff (2/4/8s x2 cap, +/-20% jitter — the backoff only ever
    /// delays a re-probe, never the switch itself).
    fn probe_report(&mut self, idx: usize, result: Result<(u64, u64), String>) {
        if idx >= self.candidates.len() {
            return;
        }
        let period = std::time::Duration::from_secs(s5_probe_period());
        match result {
            Ok((h, lat)) => {
                self.probe[idx] = ProbeState {
                    ok: Some((h, lat)),
                    strikes: 0,
                    next_at: Some(std::time::Instant::now() + period),
                };
            }
            Err(_) => {
                let strikes = self.probe[idx].strikes + 1;
                let wait = std::time::Duration::from_millis(failover_backoff_millis(strikes));
                self.probe[idx].strikes = strikes;
                self.probe[idx].next_at = Some(std::time::Instant::now() + wait);
            }
        }
    }

    /// The probe-side switch (tip-first per the ruling): a current endpoint
    /// beyond the probe strike limit hands over to the healthiest candidate
    /// (highest tip, then lowest latency); a healthy current stays unless a
    /// candidate reports a STRICTLY higher tip (stale avoidance — the node's
    /// own S4 gate would refuse what a stale endpoint feeds). STICKY: a
    /// recovered primary with an equal tip is never re-rung — only the tip
    /// rule moves current off a healthy endpoint.
    fn probe_decide(&mut self, strike_limit: u32) -> Option<String> {
        let cur = self.current;
        if self.dead[cur] {
            return None; // the dial lane owns dead-endpoint switches
        }
        // best healthy non-current candidate: tip height first, latency second
        let mut best: Option<(usize, u64, u64)> = None; // (idx, height, rtt)
        for j in 0..self.candidates.len() {
            if j == cur || self.dead[j] {
                continue;
            }
            if let Some((h, lat)) = self.probe[j].ok {
                let better = match best {
                    None => true,
                    Some((_, bh, blat)) => h > bh || (h == bh && lat < blat),
                };
                if better {
                    best = Some((j, h, lat));
                }
            }
        }
        if self.probe[cur].strikes >= strike_limit {
            return best.map(|(j, _, _)| {
                self.switch_to(
                    j,
                    &format!(
                        "unreachable x{} (probe) — probe lane",
                        self.probe[cur].strikes
                    ),
                )
            });
        }
        if let (Some((cur_h, _)), Some((j, j_h, _))) = (self.probe[cur].ok, best) {
            if j_h > cur_h {
                return Some(self.switch_to(j, &format!("tip behind: {j_h} vs {cur_h} (tip-first)")));
            }
        }
        None
    }
}

/// The failover ledger (S5), parsed once at boot from TN_NODE_RPC and shared
/// by the dial sites (strike lane), the hit threads and the probe thread.
fn node_failover() -> &'static std::sync::Mutex<NodeFailover> {
    static S5: std::sync::OnceLock<std::sync::Mutex<NodeFailover>> = std::sync::OnceLock::new();
    S5.get_or_init(|| {
        let raw = std::env::var("TN_NODE_RPC").unwrap_or_else(|_| S5_DEFAULT_NODE_RPC.into());
        let fo = NodeFailover::parse(&raw);
        println!(
            "M8NET node endpoints={} strikes={} probe={}s sticky (TN_NODE_RPC ordered; first is the primary)",
            fo.candidates.join(","),
            s5_failover_strike_limit(),
            s5_probe_period()
        );
        std::sync::Mutex::new(fo)
    })
}

/// The endpoint the miner should talk to right now. Resolved PER CALL —
/// never cached in a local (a failover must be visible to every caller that
/// captured the old value; the one legitimate cache is the main loop's warm
/// link, which the failover pickup drops on a switch).
fn node_rpc_current() -> String {
    let fo = node_failover().lock().expect("node failover lock");
    fo.candidates[fo.current].clone()
}

/// S5 selector wrapper — the single failover convergence point. dial_node's
/// signature is untouched; every production node dial rides THIS wrapper, so
/// connect-level failures strike (the limit trips the sticky switch to the
/// next candidate, immediately, no backoff) and a TLS pin rejection removes
/// the endpoint outright (Q9). A removed endpoint is refused here without a
/// dial — the loud line named it once at removal.
fn dial_node_sel(
    node_rpc: &str,
    connect_timeout: Option<std::time::Duration>,
) -> Result<NodeLink, String> {
    {
        let fo = node_failover().lock().expect("node failover lock");
        if let Some(idx) = fo.candidates.iter().position(|c| c == node_rpc) {
            if fo.dead[idx] {
                return Err(format!(
                    "endpoint {node_rpc} removed (TLS pin rejection) — update TN_NODE_PIN and restart"
                ));
            }
        }
    }
    let r = dial_node(node_rpc, connect_timeout);
    let loud = {
        let mut fo = node_failover().lock().expect("node failover lock");
        match &r {
            Ok(_) => {
                fo.note_dial_success(node_rpc);
                None
            }
            Err(e) => fo.note_dial_failure(node_rpc, e, s5_failover_strike_limit()),
        }
    };
    if let Some(line) = loud {
        eprintln!("{line}");
    }
    r
}

/// One probe sample: dial 3s + read 5s (the probe precedents) with the tip
/// poll's exact wire face, returning (tip height, rtt micros). Rides
/// dial_node DIRECTLY — probe failures are tracked in the probe table only,
/// never double-counted into the dial-strike lane.
fn probe_once(endpoint: &str) -> Result<(u64, u64), String> {
    use std::io::Write as _;
    let t0 = std::time::Instant::now();
    let mut link = dial_node(endpoint, Some(std::time::Duration::from_secs(3)))?;
    link.set_read_timeout(Some(std::time::Duration::from_secs(5)))
        .map_err(|e| format!("set_read_timeout: {e}"))?;
    link.write_all(format!("{S5_PROBE_REQ}\n").as_bytes())
        .map_err(|e| format!("send: {e}"))?;
    let mut r = std::io::BufReader::new(link);
    let mut line = String::new();
    read_line_capped(&mut r, &mut line).map_err(|e| format!("read: {e}"))?;
    let v: serde_json::Value = serde_json::from_str(line.trim()).map_err(|e| format!("decode: {e}"))?;
    let h = v["tip"]["height"]
        .as_u64()
        .ok_or_else(|| "no tip height in the probe answer".to_string())?;
    Ok((h, t0.elapsed().as_micros() as u64))
}

/// S5 health probe (background): samples every live candidate with the tip
/// poll's exact wire face. Drives (a) the tip-first failover target choice
/// and (b) the stale-endpoint switch. Probe traffic is one tiny RPC per
/// candidate per period (default 30s) — negligible against the node's RPC
/// caps (per-IP 512 / total 1024).
fn spawn_node_probe() {
    std::thread::Builder::new()
        .name("s5-node-probe".into())
        .spawn(|| loop {
            // collect the due candidates under the lock, probe WITHOUT it (a
            // probe can burn its full 8s budget — never hold the ledger)
            let due: Vec<(usize, String)> = {
                let fo = node_failover().lock().expect("node failover lock");
                let now = std::time::Instant::now();
                fo.candidates
                    .iter()
                    .enumerate()
                    .filter(|(i, _)| {
                        !fo.dead[*i] && fo.probe[*i].next_at.map(|t| t <= now).unwrap_or(true)
                    })
                    .map(|(i, c)| (i, c.clone()))
                    .collect()
            };
            let limit = s5_failover_strike_limit();
            for (i, ep) in due {
                let res = probe_once(&ep);
                let loud = {
                    let mut fo = node_failover().lock().expect("node failover lock");
                    fo.probe_report(i, res);
                    fo.probe_decide(limit)
                };
                if let Some(line) = loud {
                    eprintln!("{line}");
                }
            }
            // sleep until the earliest due probe, capped at the period
            let period = std::time::Duration::from_secs(s5_probe_period());
            let nap = {
                let fo = node_failover().lock().expect("node failover lock");
                let now = std::time::Instant::now();
                fo.probe
                    .iter()
                    .enumerate()
                    .filter(|(i, _)| !fo.dead[*i])
                    .filter_map(|(_, p)| p.next_at.map(|t| t.saturating_duration_since(now)))
                    .min()
                    .unwrap_or(period)
                    .min(period)
            };
            std::thread::sleep(nap.max(std::time::Duration::from_millis(200)));
        })
        .expect("spawn the S5 node probe thread");
}

/// S5 stats face: the current endpoint + the failover count ride the 60s
/// stats line (the plan's "captured in stats" criterion).
fn stats_failover_suffix() -> String {
    let fo = node_failover().lock().expect("node failover lock");
    format!("node={} failovers={}", fo.candidates[fo.current], fo.failovers)
}

#[cfg(test)]
mod s5_failover_tests {
    use super::*;

    // #1 single value keeps the historical shape
    #[test]
    fn s5_single_value_is_a_one_entry_list() {
        assert_eq!(
            parse_node_rpc_list("127.0.0.1:9111"),
            vec!["127.0.0.1:9111".to_string()]
        );
        assert_eq!(
            parse_node_rpc_list("  seed0.vidichain.com:9211  "),
            vec!["seed0.vidichain.com:9211".to_string()]
        );
    }

    // #2/#6 parse: trim, drop empties, dedup preserving order — one flat
    // sequence, no endpoint-vs-address tiering
    #[test]
    fn s5_parse_trims_drops_empty_and_dedups() {
        assert_eq!(
            parse_node_rpc_list(" a.example:1 , b.example:2 ,, b.example:2 ,a.example:1,"),
            vec!["a.example:1".to_string(), "b.example:2".to_string()]
        );
        assert!(parse_node_rpc_list(",,").is_empty());
        assert_eq!(
            NodeFailover::parse(",,").candidates,
            vec!["127.0.0.1:9111".to_string()]
        );
    }

    // #3 three consecutive connect failures trip the switch, in candidate
    // order, immediately (no backoff before the switch)
    #[test]
    fn s5_three_strikes_fail_over_in_order() {
        let mut fo = NodeFailover::parse("a:1,b:2,c:3");
        assert!(fo
            .note_dial_failure("a:1", "connection refused", 3)
            .is_none());
        assert!(fo
            .note_dial_failure("a:1", "connection refused", 3)
            .is_none());
        let loud = fo.note_dial_failure("a:1", "connection refused", 3);
        assert!(loud.is_some(), "the third strike shouts");
        assert!(loud.expect("loud").contains("FAILOVER to b:2"));
        assert_eq!(fo.current, 1);
        assert_eq!(fo.failovers, 1);
        // success on the new endpoint clears its streak
        fo.note_dial_success("b:2");
        assert_eq!(fo.strikes[1], 0);
        // a fourth failure of the OLD endpoint (a caller still holding its
        // string) does not move current again
        assert!(fo
            .note_dial_failure("a:1", "connection refused", 3)
            .is_none());
        assert_eq!(fo.current, 1);
    }

    // #4 backoff bounds: 2s / 4s / 8s cap, +/-20% jitter window
    #[test]
    fn s5_backoff_bounds_two_four_eight_with_jitter() {
        assert_eq!(failover_backoff_bounds(1), (1600, 2400));
        assert_eq!(failover_backoff_bounds(2), (3200, 4800));
        assert_eq!(failover_backoff_bounds(3), (6400, 9600));
        assert_eq!(failover_backoff_bounds(9), (6400, 9600));
        let m = failover_backoff_millis(1);
        assert!(
            (1600..=2400).contains(&m),
            "the draw stays inside the +/-20% window: {m}"
        );
    }

    // #5 probe selection: tip height first, latency second
    #[test]
    fn s5_probe_picks_tip_height_first_latency_second() {
        // current = the fast-but-STALE endpoint: latency never wins over tip
        let mut fo = NodeFailover::parse("fast-stale:1,slow-latest:2");
        fo.probe_report(0, Ok((100, 1_000)));
        fo.probe_report(1, Ok((101, 900_000)));
        let loud = fo.probe_decide(3);
        assert!(loud.is_some(), "the strictly higher tip wins");
        assert_eq!(fo.current, 1);
        // a replacement is chosen by tip first, latency second
        let mut fo = NodeFailover::parse("a:1,b:2,c:3");
        fo.probe_report(0, Ok((100, 1_000)));
        fo.probe[0].strikes = 3; // current beyond the probe limit
        fo.probe_report(1, Ok((101, 50_000)));
        fo.probe_report(2, Ok((101, 5_000)));
        let loud = fo.probe_decide(3);
        assert!(loud.is_some());
        assert_eq!(fo.current, 2, "equal tip -> the lower latency wins");
    }

    // #7 pin miss = permanent removal + loud, skipped by the switch order
    #[test]
    fn s5_pin_miss_removed_permanently() {
        let mut fo = NodeFailover::parse("a:1,b:2");
        let err = "tls handshake: tls: peer cert fingerprint deadbeef not in the pin list (2 pins configured) — refusing";
        let loud = fo.note_dial_failure("a:1", err, 3);
        assert!(fo.dead[0], "the endpoint is condemned outright");
        assert!(loud.expect("loud").contains("REMOVED"));
        assert_eq!(fo.current, 1, "the switch off a removed endpoint is immediate");
        // the removal survives: the switch order never lands back on a:1
        assert_eq!(fo.next_candidate(1), None);
        // and no backoff-loop strikes accumulate for it
        assert!(fo.note_dial_failure("a:1", "connection refused", 3).is_none());
        assert_eq!(fo.strikes[0], 0);
    }

    // #8 sticky: no auto-return to the recovered primary
    #[test]
    fn s5_primary_recovery_sticky() {
        let mut fo = NodeFailover::parse("a:1,b:2");
        for _ in 0..3 {
            fo.note_dial_failure("a:1", "connection refused", 3);
        }
        assert_eq!(fo.current, 1);
        // primary recovers with the SAME tip as the backup: current stays
        fo.probe_report(0, Ok((42, 1_000)));
        fo.probe_report(1, Ok((42, 50_000)));
        assert!(fo.probe_decide(3).is_none());
        assert_eq!(fo.current, 1);
        // a strictly higher tip elsewhere still wins (correctness > sticky)
        fo.probe_report(0, Ok((43, 1_000)));
        assert!(fo.probe_decide(3).is_some());
        assert_eq!(fo.current, 0);
        assert_eq!(fo.failovers, 2);
    }

    // #9 stats suffix carries the current endpoint and the failover count
    #[test]
    fn s5_stats_suffix_names_node_and_failovers() {
        let s = stats_failover_suffix();
        assert!(s.starts_with("node="), "{s}");
        assert!(s.contains(" failovers="), "{s}");
    }

    // #12 protocol face zero change: the probe request bytes and the hit
    // wire shape are pinned
    #[test]
    fn s5_wire_faces_unchanged() {
        assert_eq!(S5_PROBE_REQ, "{\"tip\":null}");
        assert_eq!(
            hit_req("ab", false, "9121").to_string(),
            "{\"hit\":{\"face\":\"ab\"}}"
        );
        assert_eq!(
            hit_req("ab", true, "9121").to_string(),
            "{\"hit\":{\"face\":\"ab\",\"verify_rpc\":\"9121\"}}"
        );
    }

    // Q6 flat sequence: a refused first address falls through to the next
    // resolved address within ONE dial (plain face — the TLS face is
    // consulted only in dial_node, keeping this test off the process-global
    // face latch)
    #[test]
    fn s5_dial_iterates_resolved_addresses() {
        let live = std::net::TcpListener::bind("127.0.0.1:0").expect("bind");
        let live_addr = live.local_addr().expect("addr");
        let dead = std::net::SocketAddr::from(([127, 0, 0, 1], 1)); // port 1: refused
        let link = dial_addrs_plain(&[dead, live_addr], std::time::Duration::from_secs(2));
        assert!(
            link.is_ok(),
            "the live address answers after the refused one: {:?}",
            link.err()
        );
        let err = dial_addrs_plain(&[dead], std::time::Duration::from_secs(2));
        assert!(err.is_err(), "a lone refused address stays an error");
    }
}


/// One node-RPC connection: plain TCP with TLS off, pinned TLS 1.3 with the
/// face on (handshake refusal = a typed Err, never a plaintext fallback).
/// `connect_timeout = Some(t)` bounds DNS+SYN the way the tip poll's
/// lane does; `None` now means the shared 3s in-loop default rather than
/// OS-default connect semantics — a SYN-dropping path stalls the main loop
/// ~21s on Windows (minutes on Linux) per dial, which starves the stop-file
/// probe, the verify queue and the heartbeat (the 2026-11-30 stall family;
/// only the tip poll used to be bounded — now every dial site is).
/// S5 (the Q6 flat sequence): EVERY resolved address of the endpoint is
/// tried in order within this one dial — a refused A record falls through
/// to the next one (mine.vidichain.com's three A records are three units of
/// the same flat sequence; stats still report at config level). A cap of 4
/// keeps the worst-case dial bounded (~4x the per-address budget in an
/// all-blackhole scenario) so the loop-top stop-file probe never starves.
fn dial_node(
    node_rpc: &str,
    connect_timeout: Option<std::time::Duration>,
) -> Result<NodeLink, String> {
    let connect_timeout = connect_timeout.unwrap_or(std::time::Duration::from_secs(3));
    let addrs: Vec<std::net::SocketAddr> = std::net::ToSocketAddrs::to_socket_addrs(node_rpc)
        .map_err(|e| format!("resolve: {e}"))?
        .take(4)
        .collect();
    if addrs.is_empty() {
        return Err("resolve: no address".to_string());
    }
    match node_tls_face() {
        Some(cfg) => dial_addrs_tls(&addrs, connect_timeout, cfg),
        None => dial_addrs_plain(&addrs, connect_timeout),
    }
}

/// Plain (TLS-off) dial across the resolved addresses in order: the first
/// successful connect wins; every failure rides along so the final Err
/// names the whole flat attempt.
fn dial_addrs_plain(
    addrs: &[std::net::SocketAddr],
    connect_timeout: std::time::Duration,
) -> Result<NodeLink, String> {
    let mut last: Option<String> = None;
    for a in addrs {
        match std::net::TcpStream::connect_timeout(a, connect_timeout) {
            Ok(s) => return Ok(NodeLink::Plain(s)),
            Err(e) => last = Some(format!("{a}: {e}")),
        }
    }
    Err(last.unwrap_or_else(|| "resolve: no address".to_string()))
}

/// Pinned-TLS dial across the resolved addresses in order. A CONNECT failure
/// falls through to the next address; a HANDSHAKE failure is config-level
/// (the pin list either covers the cert or it does not — a sibling address
/// of the same service carries the same cert), so it aborts the iteration
/// with the typed Err the Q9 removal lane keys on.
fn dial_addrs_tls(
    addrs: &[std::net::SocketAddr],
    connect_timeout: std::time::Duration,
    cfg: &std::sync::Arc<rustls::ClientConfig>,
) -> Result<NodeLink, String> {
    let mut last: Option<String> = None;
    for a in addrs {
        let sock = match std::net::TcpStream::connect_timeout(a, connect_timeout) {
            Ok(s) => s,
            Err(e) => {
                last = Some(format!("{a}: {e}"));
                continue;
            }
        };
        return tls::client_handshake(sock, cfg)
            .map(NodeLink::Tls)
            .map_err(|e| format!("tls handshake: {e}"));
    }
    Err(last.unwrap_or_else(|| "resolve: no address".to_string()))
}

/// The reader/writer half of one node-RPC connection. `Read`/`Write` are
/// implemented for the owned link, so a dial site keeps the historical shape:
/// write the request, move the link into a BufReader for the reply line.
// the tls variant is intrinsically the bigger face (the rustls connection
// state); boxing it would heap-allocate every node dial for no benefit
#[allow(clippy::large_enum_variant)]
enum NodeLink {
    Plain(std::net::TcpStream),
    // rustls::StreamOwned named at the rustls root (the transport module's own
    // import of it is private — the public type is identical).
    Tls(rustls::StreamOwned<rustls::ClientConnection, std::net::TcpStream>),
}

impl NodeLink {
    fn set_read_timeout(&self, d: Option<std::time::Duration>) -> std::io::Result<()> {
        match self {
            NodeLink::Plain(s) => s.set_read_timeout(d),
            NodeLink::Tls(s) => s.sock.set_read_timeout(d),
        }
    }
}

impl std::io::Read for NodeLink {
    fn read(&mut self, buf: &mut [u8]) -> std::io::Result<usize> {
        match self {
            NodeLink::Plain(s) => s.read(buf),
            NodeLink::Tls(s) => std::io::Read::read(s, buf),
        }
    }
}

impl std::io::Write for NodeLink {
    fn write(&mut self, buf: &[u8]) -> std::io::Result<usize> {
        match self {
            NodeLink::Plain(s) => s.write(buf),
            NodeLink::Tls(s) => std::io::Write::write(s, buf),
        }
    }
    fn flush(&mut self) -> std::io::Result<()> {
        match self {
            NodeLink::Plain(s) => s.flush(),
            NodeLink::Tls(s) => std::io::Write::flush(s),
        }
    }
}

/// One request/response line over the REUSED node link (doc-89 §3.2). The
/// slot holds the long-lived connection between the sequential in-loop
/// faces (tip poll, vouch tick's tip face, template fetch): a miss dials
/// once, every later request rides the warm link, and any transport error
/// resets the slot so the next request dials fresh. The per-request read
/// timeout stays (set before every write — the historical semantics), and
/// the wire shape is unchanged: one JSON request line in, one JSON reply
/// line out (the node RPC answers strictly one line per request, so the
/// temporary BufReader cannot swallow a pipelined reply).
fn node_roundtrip(
    node_rpc: &str,
    link_slot: &mut Option<NodeLink>,
    req_line: &str,
    read_timeout: std::time::Duration,
) -> Result<String, String> {
    use std::io::Write as _;
    if link_slot.is_none() {
        *link_slot = Some(dial_node_sel(node_rpc, None)?);
    }
    let outcome = (|| -> Result<String, String> {
        let link = link_slot.as_mut().expect("link dialed above");
        link.set_read_timeout(Some(read_timeout))
            .map_err(|e| format!("set_read_timeout: {e}"))?;
        link.write_all(format!("{req_line}\n").as_bytes())
            .map_err(|e| format!("send: {e}"))?;
        let mut r = std::io::BufReader::new(&mut *link);
        let mut line = String::new();
        read_line_capped(&mut r, &mut line).map_err(|e| format!("read: {e}"))?;
        Ok(line.trim().to_string())
    })();
    if outcome.is_err() {
        // a broken or half-open link poisons every later request on it:
        // drop it here so the next roundtrip dials fresh (the template
        // cache invalidation travels with the caller's own error face)
        *link_slot = None;
    }
    outcome
}

/// One cached template offer (doc-89 §3.1). The key mirrors what the node
/// folds into the template at fetch time: the height to mine, the tip hash
/// the draft builds on, and the requested seal candidate list. The rest of
/// the offer — mempool txs, vouch echo, the checkpoint state root (keyed by
/// our own miner address in the request) — is either pinned transitively by
/// that triple or legal to reuse within one tip: acceptance checks the
/// block body against its own state root, not against the fetch time, so a
/// same-key cached draft mines an equally valid block.
struct TplCache {
    key: (u64, String, String),
    offer: TemplateOffer,
    fetched_at: std::time::Instant,
}

/// The template cache key: (height, tip hash, requested seals), the seals
/// joined in order (order matters — the node folds them into the state root
/// in the given order, so a re-ordered list is a different request face).
fn tpl_cache_key(height: u64, prev_hex: &str, tpl_seals: &[String]) -> (u64, String, String) {
    (height, prev_hex.to_string(), tpl_seals.join(","))
}

/// True when the cached offer answers this key (same height, same tip hash,
/// same requested seals) — the skip-the-request face of doc-89 §3.1. A cold
/// cache never matches.
fn tpl_cache_matches(cache: &Option<TplCache>, key: &(u64, String, String)) -> bool {
    cache.as_ref().map(|c| &c.key == key).unwrap_or(false)
}

/// Fold a fetch outcome into the cache (doc-89 §3.1 invalidations ② ③ ⑤):
/// success arms the key, ANY failure — transport, decode, or the node's own
/// NODE_ERR face — drops a previous entry, so a stale cache never outlives
/// the error that says the world moved.
fn tpl_cache_apply_fetch(
    cache: &mut Option<TplCache>,
    key: (u64, String, String),
    fetched: &Result<TemplateOffer, String>,
) {
    match fetched {
        Ok(offer) => {
            *cache = Some(TplCache {
                key,
                offer: offer.clone(),
                fetched_at: std::time::Instant::now(),
            });
        }
        Err(_) => *cache = None,
    }
}

/// The `tip = None` face (doc-89 §3.1 invalidation ④): every forced tip
/// refresh — a hit commit, an accepted hit answer, any error-driven skip —
/// also drops the template cache, so the next round re-fetches even when
/// the chain has not moved yet.
fn tpl_cache_force_refresh(cache: &mut Option<TplCache>) {
    *cache = None;
}

/// The node's acct face for one address: (balance, nonce, registered) —
/// the fwd liquidity mirror and the tx nonce read from the same face the
/// pool uses.
fn node_acct_face(node_rpc: &str, addr_hex66: &str) -> Option<(u64, u64, bool)> {
    use std::io::Write as _;
    let mut link = dial_node_sel(node_rpc, None).ok()?;
    link.set_read_timeout(Some(std::time::Duration::from_secs(5))).ok()?;
    link.write_all(format!("{{\"acct\":{{\"a\":\"{addr_hex66}\"}}}}\n").as_bytes())
        .ok()?;
    let mut r = std::io::BufReader::new(link);
    let mut line = String::new();
    read_line_capped(&mut r, &mut line).ok()?;
    let v: serde_json::Value = serde_json::from_str(line.trim()).ok()?;
    let a = v.get("acct")?;
    // missing / wrong-type balance, nonce or registry bit = a garbled
    // answer, not a zero balance: return None (unreachable) like every
    // other face — zero-defaults used to silently stall forwarding
    // (balance 0) or feed nonce 0 into tx builds that then strike the
    // forwarder dead. The registry bit rides along because an
    // unregistered account's FIRST spend must carry the pk witness; the
    // 221's every forward was rejected without it.
    match (
        a["balance"].as_u64(),
        a["nonce"].as_u64(),
        a["registered"].as_bool(),
    ) {
        (Some(b), Some(n), Some(reg)) => Some((b, n, reg)),
        _ => None,
    }
}

/// The node's status face (fee schedule) — ONE source for fwd pricing, the
/// same request the pool's payout batch and the sdk examples use.
/// The forward-tx builder, self-contained: a v0.3 batch of one send, signed
/// with the miner's key. Mirrors the sdk's builder face byte-for-byte — the
/// conformance test below pins the equality, and the sdk stays a
/// dev-dependency solely for that cross-check.
mod fwd_tx {
    use tnet_core::keys::{sign_checked, PK_LEN};
    use tnet_core::v03::{
        addr_bytes_of_pk, min_fee_at, next_base_fee, tx_body_bytes, tx_sign_msg, BatchOp, TxV03,
        TX_KIND_BATCH,
    };

    fn check_addr_ver(a: &[u8; 33]) -> Result<(), String> {
        if a[0] != 0x01 {
            return Err(format!(
                "recipient address ver byte {:02x} != 0x01 (fail-closed)",
                a[0]
            ));
        }
        Ok(())
    }

    fn witness_of(pk: &[u8], first_pk: Option<&[u8]>) -> Result<Option<Vec<u8>>, String> {
        match first_pk {
            Some(p) if p == pk => Ok(Some(p.to_vec())),
            Some(_) => Err(
                "first_pk must be the signer's own public key (registry first-spend)".into(),
            ),
            None => Ok(None),
        }
    }

    fn finish(sk: &[u8], pk: &[u8], mut tx: TxV03) -> Result<TxV03, String> {
        if pk.len() != PK_LEN {
            return Err(format!("pk length {} != PK_LEN {}", pk.len(), PK_LEN));
        }
        // canonical body check: these are the exact bytes the node hashes —
        // shape errors (zero recipient, ops caps) fail here, before signing
        tx_body_bytes(&tx)?;
        let msg = tx_sign_msg(&tx)?;
        tx.sig = sign_checked(sk, pk, &msg).map_err(|e| e.to_string())?;
        Ok(tx)
    }

    /// v0.3 batch of one send with an explicit fee (fee is preimage input,
    /// set before signing; fee 0 = the pricing-probe face).
    pub(crate) fn batch_send(
        sk: &[u8],
        pk: &[u8],
        to: &[u8; 33],
        amount: u64,
        fee: u64,
        nonce: u64,
        first_pk: Option<&[u8]>,
    ) -> Result<TxV03, String> {
        check_addr_ver(to)?;
        let witness = witness_of(pk, first_pk)?;
        finish(
            sk,
            pk,
            TxV03 {
                htlc: None,
                kind: TX_KIND_BATCH,
                from: addr_bytes_of_pk(pk),
                nonce,
                fee,
                to: [0u8; 33],
                amount,
                ops: vec![BatchOp::Send { to: *to, amount }],
                gov: None,
                challenge: None,
                first_pk: witness,
                sig: Vec::new(),
            },
        )
    }

    /// The forward fee: base = the HIGHER of the status face's base_fee and
    /// base_fee_next (the admission floor charges at the next height's
    /// base — the launch-day seam a live-fire drill found), walked `blocks`
    /// heights out through the compound ±1/8 walk, fixed point via
    /// min_fee_at — the node's floor quotes the SAME number. The fee is
    /// written into `tx` (preimage input).
    pub(crate) fn fee_from_status(
        status: &serde_json::Value,
        tx: &mut TxV03,
        blocks: u64,
    ) -> Result<u64, String> {
        let base_fee = status
            .pointer("/status/base_fee")
            .and_then(serde_json::Value::as_u64)
            .ok_or_else(|| {
                "the status face carries no base_fee key — this node cannot price \
                 txs; refusing to guess a fee"
                    .to_string()
            })?;
        let base_fee_next = status
            .pointer("/status/base_fee_next")
            .and_then(serde_json::Value::as_u64)
            .unwrap_or(0);
        let base = base_fee.max(base_fee_next);
        if base == 0 {
            tx.fee = 0;
            return Ok(0);
        }
        let mut worst_base = base;
        for _ in 0..blocks {
            worst_base = next_base_fee(worst_base, u64::MAX);
        }
        let fee = min_fee_at(worst_base, tx)?;
        tx.fee = fee;
        Ok(fee)
    }
}

fn node_status_face(node_rpc: &str) -> Option<serde_json::Value> {
    use std::io::Write as _;
    let mut link = dial_node_sel(node_rpc, None).ok()?;
    link.set_read_timeout(Some(std::time::Duration::from_secs(5))).ok()?;
    link.write_all(b"{\"status\":null}\n").ok()?;
    let mut r = std::io::BufReader::new(link);
    let mut line = String::new();
    read_line_capped(&mut r, &mut line).ok()?;
    serde_json::from_str(line.trim()).ok()
}

/// Build + submit the forwarding transfer (the pool's own payout recipe:
/// the self-contained builder — batch_send probe → fee_from_status pricing
/// → batch_send re-sign with the priced fee; the fee is preimage input).
/// The amount is exactly the round's 70% miner coinbase minus the priced
/// fee (pin 5), and a fee that reaches the margin refuses: below-the-floor
/// money helps nobody — it would die on the pool's floor check anyway.
fn fwd_build_and_submit(
    node_rpc: &str,
    miner_sk: &[u8],
    miner_pk: &[u8],
    coinbase_miner_share: u64,
    acct_nonce: u64,
    registered: bool,
) -> Result<(String, u64), String> {
    use std::io::Write as _;
    let pool_wallet_hex = std::env::var("TN_POOL_WALLET")
        .ok()
        .filter(|s| !s.is_empty())
        .ok_or_else(|| "TN_POOL_WALLET unset".to_string())?;
    let fa_b = tnet_core::tx::hex_to_bytes(&pool_wallet_hex)
        .map_err(|e| format!("TN_POOL_WALLET hex: {e}"))?;
    let to33: [u8; 33] = fa_b
        .try_into()
        .map_err(|_| "TN_POOL_WALLET not 33 bytes".to_string())?;
    let status = node_status_face(node_rpc).ok_or_else(|| "status unreachable".to_string())?;
    // An unregistered account's FIRST spend must carry the pk witness or
    // the node refuses it (doomed spend: no registration, no forward ever —
    // the 221 sat at nonce 0 with every forward rejected). Once registered
    // the witness is dropped: a later spend must not pretend to be first.
    let witness: Option<&[u8]> = if registered { None } else { Some(miner_pk) };
    // the pricing probe carries the pre-fee amount shape (the weight depends
    // on the ops, not the fee — the fee is priced against this exact body)
    let mut probe = fwd_tx::batch_send(
        miner_sk,
        miner_pk,
        &to33,
        coinbase_miner_share,
        0,
        acct_nonce,
        witness,
    )?;
    let fee = fwd_tx::fee_from_status(&status, &mut probe, 2)?;
    let amount = fwd_amount_for(coinbase_miner_share, fee).ok_or_else(|| {
        format!("fee {fee} >= margin {FWD_FEE_MARGIN} — refusing to forward below the pool floor")
    })?;
    if amount == 0 {
        return Err("forward amount rounds to zero — refusing".into());
    }
    let tx = fwd_tx::batch_send(miner_sk, miner_pk, &to33, amount, fee, acct_nonce, witness)?;
    let face = tnet_core::v03::encode_tx_v03(&tx).map_err(|e| e.to_string())?;
    // submit (the pool's submit_payout face: a duplicate ack is success —
    // the tx is already on chain, which is all the forward needs)
    let mut link = dial_node_sel(node_rpc, None).map_err(|e| format!("connect: {e}"))?;
    link.set_read_timeout(Some(std::time::Duration::from_secs(15)))
        .map_err(|e| format!("timeout: {e}"))?;
    link.write_all(format!("{{\"submit\":{{\"tx\":\"{}\"}}}}\n", hexs(&face)).as_bytes())
        .map_err(|e| format!("send: {e}"))?;
    let mut r = std::io::BufReader::new(link);
    let mut line = String::new();
    read_line_capped(&mut r, &mut line).map_err(|e| format!("read: {e}"))?;
    let v: serde_json::Value =
        serde_json::from_str(line.trim()).map_err(|e| format!("decode: {e}"))?;
    let err = v["err"].as_str().unwrap_or("");
    // "already pooled" = our own earlier attempt is in flight (the
    // sender+nonce twin is ours by construction, and the rebuild above is
    // deterministic, so the id below matches the pooled tx byte for byte) —
    // an in-flight success face: report it, don't strike (smoke run 4: both
    // "failed" forwards actually mined, h=3/h=4 txs=1).
    if !v["ok"].as_bool().unwrap_or(false)
        && !err.starts_with("duplicate")
        && !err.contains("already pooled")
    {
        return Err(if err.is_empty() {
            "submit failed".into()
        } else {
            err.to_string()
        });
    }
    let id = tnet_core::v03::tx_id_v03(&tx).map_err(|e| e.to_string())?;
    Ok((tnet_core::v03::hash_str(&id), amount))
}

fn hexs(b: &[u8]) -> String {
    b.iter().map(|x| format!("{x:02x}")).collect()
}

/// per the recorded vouches_echo spec decision + the B5 batched-claim
/// adjudication: parse the template's vouch echo into DUAL-FORM entries —
/// each wire hex face decodes by the node's own per-entry dispatch
/// ([`tnet_core::v03::decode_vouch_entry_face`]: 4756 → FULL claim, 97 →
/// REF pointer to an already-tabled claim), paired with its hex (the miner
/// asserts face-for-face on re-encode). DEFAULT EMPTY: a pre-vouch template
/// carries no field and the miner mines an empty vouch body, byte-compatible
/// with old nodes in both directions. Fail-closed: any malformed entry fails
/// the whole round — never a silently half-populated body. A REF face is
/// legal only at a batch-active height (the same gate the body encoder
/// enforces): there it rides the body face-for-face and is SKIPPED for every
/// producer decision — the node is telling the miner "this claim is already
/// tabled", not "your claim was rejected"; the producer never builds or
/// submits a REF itself (design seam #6). `batch_activation` is the
/// injectable test seam (the `*_from` convention): the shipped wrapper reads
/// the protocol constant.
fn vouches_of_template_from(
    t: &serde_json::Value,
    height: u64,
    batch_activation: Option<u64>,
) -> Result<(Vec<tnet_core::v03::VouchEntryV03>, Vec<String>), String> {
    let batch_active = tnet_core::v03::vouch_batch_active_from(batch_activation, height);
    let mut entries = Vec::new();
    let mut hex = Vec::new();
    if let Some(arr) = t["vouches_echo"].as_array() {
        if arr.len() > tnet_core::v03::MAX_VOUCHES {
            return Err(format!(
                "vouches count {} exceeds MAX_VOUCHES={}",
                arr.len(),
                tnet_core::v03::MAX_VOUCHES
            ));
        }
        for x in arr {
            let h = x
                .as_str()
                .ok_or("vouches_echo entry")?
                .to_string();
            let b = tnet_core::tx::hex_to_bytes(&h).map_err(|e| format!("vouch hex: {e}"))?;
            let dec = tnet_core::v03::decode_vouch_entry_face(&b)?;
            // a REF echo before the batch activation height is node confusion
            // (the node's own codec refuses to write one there): typed round
            // skip, not a body the assembler would refuse
            if matches!(dec, tnet_core::v03::VouchEntryV03::Ref(_)) && !batch_active {
                return Err(
                    "ref-form vouch echo is fail-closed before the batch activation height".into(),
                );
            }
            // template-fidelity, typed: the echo must re-encode byte-for-byte
            // (encoder skew = a typed round skip, not a panic later at the
            // assemble site) — both forms, FULL and REF alike
            let re = tnet_core::v03::vouch_entry_face_bytes(&dec)
                .map_err(|e| format!("vouch re-encode: {e}"))?;
            if hexs(&re) != h {
                return Err("vouch echo does not re-encode byte-identically (encoder skew)".into());
            }
            entries.push(dec);
            hex.push(h);
        }
    }
    Ok((entries, hex))
}

/// Shipped-gate wrapper: the batch activation is the protocol constant
/// (`None` today — every height refuses a REF echo, byte-path identical to
/// the pre-batch miner; the flip is a release constant, not a code change).
fn vouches_of_template(
    t: &serde_json::Value,
    height: u64,
) -> Result<(Vec<tnet_core::v03::VouchEntryV03>, Vec<String>), String> {
    vouches_of_template_from(t, height, tnet_core::v03::VOUCH_BATCH_ACTIVATION_HEIGHT)
}

/// Verify-connection cap bookkeeping: the count is incremented at accept and
/// decremented on handler exit (whatever path it exits by).
struct ConnGuard(std::sync::Arc<std::sync::atomic::AtomicUsize>);
impl Drop for ConnGuard {
    fn drop(&mut self) {
        self.0.fetch_sub(1, std::sync::atomic::Ordering::Relaxed);
    }
}

/// Wire-line cap: no honest node/pool/verify line is anywhere near 1 MiB;
/// a peer streaming one giant line without a newline used to grow the
/// read buffer without bound (remote memory DoS). Oversize = InvalidData;
/// the caller drops the connection (the buffered remainder dies with it).
const MAX_WIRE_LINE: usize = 1 << 20;
fn read_line_capped(
    r: &mut impl std::io::BufRead,
    line: &mut String,
) -> std::io::Result<usize> {
    use std::io::{BufRead as _, Read as _};
    // take() consumes the &mut reader (nothing uses it afterwards): reads
    // are bounded to cap+1 bytes, so a newline-less flood cannot grow the
    // String past the cap before the check fires
    let mut limited = r.take((MAX_WIRE_LINE + 1) as u64);
    let n = limited.read_line(line)?;
    if n > MAX_WIRE_LINE {
        return Err(std::io::Error::new(
            std::io::ErrorKind::InvalidData,
            "wire line exceeds the 1 MiB cap",
        ));
    }
    Ok(n)
}

/// One hit submission with the V2-2 heartbeat-aware read loop. Returns the
/// hitr answer, or Err on transport failure (connect / send / quiet deadline /
/// EOF). Progress lines ({"hitp":...}) re-arm the quiet deadline.
fn hit_submit_once(
    node_rpc: &str,
    req: &serde_json::Value,
    quiet_secs: u64,
) -> Result<serde_json::Value, String> {
    use std::io::Write as _;
    let mut link = dial_node_sel(node_rpc, None).map_err(|e| format!("connect: {e}"))?;
    link.set_read_timeout(Some(std::time::Duration::from_secs(quiet_secs)))
        .map_err(|e| format!("set_read_timeout: {e}"))?;
    link.write_all(format!("{req}\n").as_bytes())
        .map_err(|e| format!("send: {e}"))?;
    let mut r = std::io::BufReader::new(link);
    // budget on non-answer lines: any received line re-arms the quiet
    // deadline, so a node streaming endless junk (or hitp forever) used to
    // hang the hit in flight indefinitely while the liveness face kept
    // claiming alive — never reaching the capped-resubmit path
    let mut junk_lines = 0usize;
    let mut junk_bytes = 0usize;
    loop {
        let mut line = String::new();
        let n = match read_line_capped(&mut r, &mut line) {
            Ok(n) => n,
            Err(e) => return Err(format!("read: {e}")),
        };
        if n == 0 {
            return Err(format!(
                "connection closed without hitr (quiet window {quiet_secs}s class)"
            ));
        }
        junk_lines += 1;
        junk_bytes += n;
        if junk_lines > 64 || junk_bytes > 256 * 1024 {
            return Err(format!(
                "hit reply stream produced no hitr answer in {junk_lines} lines / {junk_bytes} bytes — treating as transport failure"
            ));
        }
        let v: serde_json::Value = match serde_json::from_str(line.trim()) {
            Ok(v) => v,
            Err(_) => continue,
        };
        if v.get("hitr").is_some() {
            return Ok(v);
        }
        if v.get("hitp").is_some() {
            // ordering progress (V2-2): verifying — re-arm the wait
            eprintln!("M8NET hit: ordering progress {}", line.trim());
            r.get_ref()
                .set_read_timeout(Some(std::time::Duration::from_secs(quiet_secs)))
                .map_err(|e| format!("re-arm read timeout: {e}"))?;
            continue;
        }
    }
}

/// N1 (verify_rpc yield): the hit face carries this miner's verify RPC as
/// the L2 primary-delegation advertisement ONLY while the local verify
/// queue is EMPTY. A busy queue means the ordering's recompute would land
/// behind queued committee verdicts on the same GPU — advertising then
/// would stall both the verdicts (N1's yield must never starve them) and
/// the hit's own acceptance. Omitting the field is wire-compatible both
/// ways (old orderings ignore it; a present-or-absent field is the same
/// optional face) and the ordering falls back to its configured verifier.
fn hit_req(face_hex: &str, advertise_verify_rpc: bool, listen: &str) -> serde_json::Value {
    if advertise_verify_rpc {
        serde_json::json!({"hit": {"face": face_hex, "verify_rpc": listen}})
    } else {
        serde_json::json!({"hit": {"face": face_hex}})
    }
}

/// The capped same-face background submit (V2-1/V2-2): the ordering answers
/// hitr only after its GPU recompute — which asks THIS loop to serve a
/// verify job — so the blocking read rides a background thread and the main
/// loop keeps draining; a quiet reply re-submits the SAME face (attempts
/// capped by TN_HIT_SUBMIT_ATTEMPTS, backoff 2/4/8s). The answer is
/// consumed at the loop top.
/// S5: each attempt resolves the CURRENT endpoint at attempt start — an
/// in-flight attempt drains on its own endpoint up to the quiet window
/// (the clamp is unchanged), and only a timed-out/failed re-report follows
/// the candidate order. A same-nonce cross-endpoint resubmit is safe: the
/// server's duplicate-in-flight adjudication is honest on both endpoints.
fn spawn_hit_submit(
    req: serde_json::Value,
) -> std::sync::mpsc::Receiver<Result<serde_json::Value, String>> {
    let (hit_tx, hit_rx) = std::sync::mpsc::channel::<Result<serde_json::Value, String>>();
    std::thread::spawn(move || {
            let answer = (|| -> Result<serde_json::Value, String> {
                let attempts: u32 = std::env::var("TN_HIT_SUBMIT_ATTEMPTS")
                    .ok()
                    .and_then(|v| v.parse().ok())
                    .unwrap_or(3)
                    .clamp(1, 5);
                let quiet: u64 = std::env::var("TN_HIT_REPLY_QUIET_S")
                    .ok()
                    .and_then(|v| v.parse().ok())
                    // 0 → set_read_timeout(ZERO) is Err(InvalidInput) in
                    // std, which failed EVERY attempt before the request
                    // was even written; huge values parked the hit (and
                    // mining) for that long. Sane window: 1..=600s.
                    .unwrap_or(12)
                    .clamp(1, 600);
                let mut last_err = String::new();
                for attempt in 1..=attempts {
                    if attempt > 1 {
                        let backoff = 2u64.saturating_pow(attempt - 1).min(8);
                        eprintln!(
                            "M8NET hit: quiet reply — resubmit attempt {attempt}/{attempts} (same face, nonce unchanged) after {backoff}s"
                        );
                        std::thread::sleep(std::time::Duration::from_secs(backoff));
                    }
                    // S5: resolve the endpoint per attempt — the in-flight
                    // attempt drains on its own endpoint up to the quiet
                    // window; a re-report follows the candidate order
                    match hit_submit_once(&node_rpc_current(), &req, quiet) {
                        Ok(v) => return Ok(v),
                        Err(e) => last_err = e,
                    }
                }
                Err(last_err)
            })();
            let _ = hit_tx.send(answer);
        });
    hit_rx
}

/// True when the node's current tip hash equals `hash_hex` (V2-1 recovered-hit
/// detection after a resubmit race; any probe error reads as false).
fn tip_hash_is(node_rpc: &str, hash_hex: &str) -> bool {
    (|| -> Result<bool, String> {
        use std::io::Write as _;
        let mut link = dial_node_sel(node_rpc, None).map_err(|e| format!("connect: {e}"))?;
        link.set_read_timeout(Some(std::time::Duration::from_secs(5)))
            .map_err(|e| e.to_string())?;
        link.write_all(b"{\"tip\":null}\n").map_err(|e| e.to_string())?;
        let mut r = std::io::BufReader::new(link);
        let mut line = String::new();
        read_line_capped(&mut r, &mut line).map_err(|e| e.to_string())?;
        let v: serde_json::Value = serde_json::from_str(line.trim()).map_err(|e| e.to_string())?;
        Ok(v["tip"]["hash"]
            .as_str()
            .map(|h| h == hash_hex)
            .unwrap_or(false))
    })()
    .unwrap_or(false)
}

// (typed-decode contract): the tip hash is NODE-CONTROLLED input — a malformed
// (odd-length, non-hex, wrong-size) answer used to panic the miner at three
// points below (slice, radix decode, copy_from_slice). All three now die
// typed instead — and the decode returns a Result rather than exiting the
// process: the same decoder sits on the verify-RPC and pool-spotcheck faces,
// where network-reachable input must degrade (a typed refusal to one peer)
// and never kill the whole miner (full-repo audit 2026-12-12).
fn prev_hex_bytes(s: &str) -> Result<Vec<u8>, String> {
    if !s.len().is_multiple_of(2) {
        return Err(format!("hex has odd length {}", s.len()));
    }
    (0..s.len())
        .step_by(2)
        .map(|i| {
            u8::from_str_radix(&s[i..i + 2], 16)
                .map_err(|e| format!("hex decode failed at byte {i}: {e}"))
        })
        .collect()
}

/// Tip-hash hex -> the 32B prev a v0.3 header carries.
fn prev32(s: &str) -> Result<[u8; 32], String> {
    let v = prev_hex_bytes(s)?;
    let mut a = [0u8; 32];
    if v.len() != 32 {
        return Err(format!("hash hex is {} bytes, want 32", v.len()));
    }
    a.copy_from_slice(&v);
    Ok(a)
}

// ---- C3/C4: mined-block memory (seal candidates) -------------------------
// Persisted so a restart does not lose "which blocks I mined": the seal
// needs (height, header hash) pairs, and re-sealing a covered range is a
// DoubleSeal SLASH (the miner's whole stake), so the sealed frontier is
// written BEFORE a seal is ever submitted — an honest under-count costs
// escrow that burns after the window (recoverable nothing, slash nothing);
// an over-count costs everything. The node's seal validation is the
// authority: a refusal means our memory disagrees with the chain, and the
// memory is cleared and rebuilt honestly.

/// A well-formed 32-byte hash hex — the only shape a mined-log or
/// chain-pair hash may take. Anything else is disk/node corruption and is
/// skipped loudly at the entry points, never sliced by the seal builder
/// (a short or non-hex string used to panic the slice or exit(7) the
/// whole miner at the next seal trigger).
fn is_hash64(s: &str) -> bool {
    s.len() == 64 && s.bytes().all(|b| b.is_ascii_hexdigit())
}

fn load_mined_log(path: &std::path::Path) -> Vec<(u64, String)> {
    let content = match std::fs::read_to_string(path) {
        Ok(c) => c,
        Err(_) => return Vec::new(),
    };
    let mut out = Vec::new();
    let mut skipped = 0usize;
    for (i, line) in content.lines().enumerate() {
        let l = line.trim();
        if l.is_empty() {
            continue;
        }
        // Corrupt / torn lines (a crash mid-append leaves a truncated final
        // line) are SKIPPED loudly, not fatal: the seal-memory doctrine is
        // that an honest under-count costs escrow but never slashes, and a
        // boot panic used to park the miner until a human repaired the file
        // by hand. A large skip count still shows up verbatim in the log.
        let parsed = serde_json::from_str::<serde_json::Value>(l).ok().and_then(|v| {
            let h = v["h"].as_u64()?;
            let hash = v["hash"].as_str()?;
            if !is_hash64(hash) {
                return None;
            }
            Some((h, hash.to_string()))
        });
        match parsed {
            Some((h, hash)) => {
                if v_sealed_is_true(l) {
                    continue; // covered by a landed seal: not a candidate any more
                }
                out.push((h, hash));
            }
            None => {
                skipped += 1;
                eprintln!(
                    "mined log {} line {}: corrupt/torn/invalid entry skipped (under-count, safe direction)",
                    path.display(),
                    i + 1
                );
            }
        }
    }
    if skipped > 0 {
        eprintln!(
            "mined log {} : {} damaged line(s) skipped on load — seal candidates restored: {}",
            path.display(),
            skipped,
            out.len()
        );
    }
    out
}

/// the sealed flag, re-parsed from the raw line (kept beside the skip logic
/// so a damaged line never reaches the sealed check at all)
fn v_sealed_is_true(line: &str) -> bool {
    serde_json::from_str::<serde_json::Value>(line)
        .ok()
        .and_then(|v| v["sealed"].as_bool())
        .unwrap_or(false)
}

fn append_mined_log(path: &std::path::Path, h: u64, hash_hex: &str) {
    use std::io::Write as _;
    let mut f = std::fs::OpenOptions::new()
        .create(true)
        .append(true)
        .open(path)
        .expect("mined log open for append");
    writeln!(f, "{{\"h\":{h},\"hash\":\"{hash_hex}\",\"sealed\":false}}")
        .expect("mined log append");
    f.sync_all().expect("mined log fsync");
}

fn rewrite_mined_log(path: &std::path::Path, mined: &[(u64, String)]) {
    use std::io::Write as _;
    let mut out = String::new();
    for (h, hash_hex) in mined {
        out.push_str(&format!("{{\"h\":{h},\"hash\":\"{hash_hex}\",\"sealed\":false}}\n"));
    }
    // Atomic replace: the old truncate-in-place rewrite
    // had a crash window that left a torn log — and a torn log makes the next
    // boot panic ("refusing to mine on damaged seal memory"), i.e. the miner
    // sits down until a human repairs the file. tmp + fsync + rename (the
    // house atomic-replace idiom) closes that window; the line format is
    // byte-identical, so old readers see exactly what they always saw.
    let tmp = path.with_extension("jsonl.tmp");
    let mut f = std::fs::OpenOptions::new()
        .write(true)
        .create(true)
        .truncate(true)
        .open(&tmp)
        .expect("mined log tmp open for rewrite");
    f.write_all(out.as_bytes()).expect("mined log tmp rewrite");
    f.sync_all().expect("mined log tmp rewrite fsync");
    drop(f);
    // the rename is the atomic-replace commit point; on Windows a reader
    // (tail/log shipper) holding the target open without FILE_SHARE_DELETE
    // makes it fail — retry, and on final failure keep the tmp (full new
    // content preserved for recovery) instead of panicking the miner at the
    // frontier-advance moment
    for attempt in 1..=3 {
        match std::fs::rename(&tmp, path) {
            Ok(()) => return,
            Err(e) if attempt < 3 => {
                eprintln!(
                    "mined log rename failed (attempt {attempt}): {e}; retrying"
                );
                std::thread::sleep(std::time::Duration::from_millis(150));
            }
            Err(e) => {
                eprintln!(
                    "mined log rename failed after retries: {e} — new content preserved at {} (the in-memory frontier stays authoritative)",
                    tmp.display()
                );
            }
        }
    }
}

/// Build the seal hex for the oldest unsealed run (cap SEAL_RUN_MAX per
/// seal). count = the leaves actually covering OWN blocks — never the
/// interval length. The seal bytes are stable (it covers past blocks), so
/// the caller caches them until a seals>=1 acceptance lands.
/// One mine-face answer: the (height, hash) pairs and, when the node
/// carries the seal-state face, the already-covered heights.
type MinedFace = (Vec<(u64, String)>, Option<Vec<u64>>);

/// Chain-authoritative face for this miner in [from..=to]: the mined
/// (height, hash) pairs plus — when the node carries the seal-state face —
/// the heights already covered by an accepted seal. The second element is
/// None against a pre-face node: the caller must then stay in
/// diagnose-only mode, because adding chain-known blocks without knowing
/// their seal state is exactly the DoubleSeal hazard.
fn chain_own_mined_face(
    node_rpc: &str,
    miner_addr: &[u8; 33],
    from: u64,
    to: u64,
) -> Result<MinedFace, String> {
    use std::io::Write as _;
    let mut link = dial_node_sel(node_rpc, Some(std::time::Duration::from_secs(3)))
        .map_err(|e| format!("connect: {e}"))?;
    link.set_read_timeout(Some(std::time::Duration::from_secs(5)))
        .map_err(|e| format!("set_read_timeout: {e}"))?;
    let req = serde_json::json!({"mine": {"miner": hexs(miner_addr), "from": from, "to": to}});
    link.write_all(format!("{req}\n").as_bytes())
        .map_err(|e| format!("send: {e}"))?;
    let mut r = std::io::BufReader::new(link);
    let mut line = String::new();
    read_line_capped(&mut r, &mut line).map_err(|e| format!("read: {e}"))?;
    let v: serde_json::Value =
        serde_json::from_str(line.trim()).map_err(|e| format!("decode: {e}"))?;
    let pairs: Vec<(u64, String)> = v["mine"]["pairs"]
        .as_array()
        .ok_or_else(|| "no pairs in answer".to_string())?
        .iter()
        .filter_map(|p| {
            let h = p[0].as_u64()?;
            let hash = p[1].as_str()?.to_string();
            Some((h, hash))
        })
        .collect();
    let sealed = v["mine"]["sealed"]
        .as_array()
        .map(|a| a.iter().filter_map(|x| x.as_u64()).collect::<Vec<u64>>());
    Ok((pairs, sealed))
}

/// Merge of the seal-candidate set for one trigger. The chain face is the
/// AUTHORITY for the exact range: the candidates come out as exactly the
/// chain's own-mined, unsealed heights in [qf..=ql] with the chain's own
/// hashes — a chain-known height the workset lost rejoins, a stale hash
/// yields to the chain's, and a ghost the stale workset still holds (a
/// reorged-away block) is DROPPED instead of riding into a seal the chain
/// will refuse. The sealed heights are a hard guard first: a range that
/// numerically overlaps a sealed range can only be judged duplicate (same
/// root, impossible here) or DoubleSeal (different root), so the merge
/// refuses it loudly instead of building a slashable seal. Unchanged means
/// the workset already equals the chain face: the seal builds exactly as
/// it did before this face existed.
#[derive(Debug)]
enum SealMerge {
    Unchanged,
    Rebuilt(Vec<(u64, String)>),
    Overlap(Vec<u64>),
}

fn merge_seal_candidates(
    workset: &[(u64, String)],
    pairs: &[(u64, String)],
    sealed: &[u64],
    qf: u64,
    ql: u64,
) -> SealMerge {
    let in_range = |h: &u64| *h >= qf && *h <= ql;
    let overlap: Vec<u64> = sealed.iter().filter(|h| in_range(h)).copied().collect();
    if !overlap.is_empty() {
        return SealMerge::Overlap(overlap);
    }
    let mut merged: Vec<(u64, String)> = pairs
        .iter()
        .filter(|(h, _)| in_range(h))
        .map(|(h, s)| (*h, s.clone()))
        .collect();
    merged.sort_by_key(|(h, _)| *h);
    let mut base: Vec<(u64, String)> = workset
        .iter()
        .filter(|(h, _)| in_range(h))
        .cloned()
        .collect();
    base.sort_by_key(|(h, _)| *h);
    if merged == base {
        SealMerge::Unchanged
    } else {
        SealMerge::Rebuilt(merged)
    }
}

/// The outcome of the precise chain-face check for one seal trigger.
#[derive(Debug)]
enum SealPrecise {
    /// the caller's original build stands (pre-face node, or the workset
    /// already equals the chain face)
    Keep,
    /// the chain face rebuilt the candidate set; submit these hexes instead
    Rebuilt(Vec<String>, u64),
    /// the trigger is REFUSED — nothing may be queued this round (the range
    /// overlaps already-sealed heights, or the chain face leaves nothing
    /// unsealed to claim)
    Refused,
}

/// The seal trigger's chain-authoritative gate: hold the built seal against
/// the chain's own face for the exact range before anything queues. When
/// the node carries the seal-state face, the candidate set is REBUILT as
/// the chain-known unsealed set — a chain-known block the workset lost (a
/// torn log line before any seal covered it) rejoins from the chain's own
/// hash, a ghost the workset can no longer justify is dropped, and the
/// count gate's recount (which counts every mined height in range) matches
/// the claim by construction. A range overlapping sealed history is
/// REFUSED outright — and the refusal must suppress the caller's queue
/// push, otherwise a crash between a seal acceptance and the mined-log
/// rewrite would re-seal covered heights (the 2026-11-18 DoubleSeal
/// incident). Against a pre-face node the check stays diagnostic: the gap
/// is named but nothing is added or removed, because seal state is unknown
/// there.
fn seal_precise(
    node_rpc: &str,
    miner_addr: &[u8; 33],
    miner_sk: &[u8],
    miner_pk: &[u8],
    mined: &[(u64, String)],
    qf: u64,
    ql: u64,
) -> Result<SealPrecise, String> {
    let (pairs, sealed) = chain_own_mined_face(node_rpc, miner_addr, qf, ql)?;
    let Some(sealed) = sealed else {
        let ws = mined
            .iter()
            .filter(|(h, _)| *h >= qf && *h <= ql)
            .count() as u64;
        if pairs.len() as u64 > ws {
            eprintln!(
                "M8NET seal: node lacks the sealed face — chain shows {} own-mined in [{qf}..={ql}] vs {ws} claimed; NOT adding (seal-state unknown, DoubleSeal discipline)",
                pairs.len()
            );
        }
        return Ok(SealPrecise::Keep);
    };
    match merge_seal_candidates(mined, &pairs, &sealed, qf, ql) {
        SealMerge::Unchanged => Ok(SealPrecise::Keep),
        SealMerge::Overlap(overlap) => {
            eprintln!(
                "M8NET seal: range [{qf}..={ql}] overlaps already-sealed heights {overlap:?} — REFUSED, nothing queued (a seal over covered heights is the DoubleSeal hazard; clear the workset above sealed history manually)"
            );
            Ok(SealPrecise::Refused)
        }
        SealMerge::Rebuilt(merged) => {
            if merged.is_empty() {
                eprintln!(
                    "M8NET seal: chain face shows no unsealed own-mined heights in [{qf}..={ql}] — REFUSED, nothing queued (the workset claims {ws} the chain does not confirm)",
                    ws = mined.iter().filter(|(h, _)| *h >= qf && *h <= ql).count()
                );
                return Ok(SealPrecise::Refused);
            }
            eprintln!(
                "M8NET seal: chain face rebuilds the candidate set for [{qf}..={ql}] ({} workset -> {} chain-authoritative leaves)",
                mined
                    .iter()
                    .filter(|(h, _)| *h >= qf && *h <= ql)
                    .count(),
                merged.len()
            );
            // Invariant right before the build: the rebuilt candidate set
            // is height-unique and its leaf count equals the chain's own
            // count for the exact range. A mismatch fails loud (the miner
            // exits; the boot reconcile dedupes) rather than reaching the
            // node's count gate and bisecting into drops.
            let chain_n = pairs.iter().filter(|(h, _)| *h >= qf && *h <= ql).count();
            if let Err(e) = seal_workset_invariant(&merged, qf, ql, Some(chain_n)) {
                eprintln!("M8NET FATAL: {e}");
                std::process::exit(9);
            }
            let (hexes, ql) = build_seal_hex_range(
                &merged,
                miner_addr,
                miner_sk,
                miner_pk,
                qf,
                ql,
            )?;
            Ok(SealPrecise::Rebuilt(hexes, ql))
        }
    }
}

/// The pre-build invariant for one seal range: the candidate heights in
/// [first..=last] are strictly unique, and when the chain face was
/// reachable (`chain_count = Some(n)`) the leaf count equals the chain's
/// own count for that range. A violation means the seal would claim a
/// count the node is certain to refuse ("seal count mismatch" — the old
/// silent refusal path bisected and dropped the esccrow: h=651..656,
/// 2026-12-14). Returns the leaf count.
fn seal_workset_invariant(
    workset: &[(u64, String)],
    first: u64,
    last: u64,
    chain_count: Option<usize>,
) -> Result<usize, String> {
    let mut seen: Vec<u64> = Vec::new();
    for (h, _) in workset {
        if *h < first || *h > last {
            continue;
        }
        if let Some(prev) = seen.last() {
            if *h <= *prev {
                return Err(format!(
                    "seal workset invariant: heights in [{first}..={last}] are not strictly unique (saw h={h} after h={prev}) — a duplicate leaf would claim two blocks for one chain block"
                ));
            }
        }
        seen.push(*h);
    }
    if let Some(n) = chain_count {
        if seen.len() != n {
            return Err(format!(
                "seal workset invariant: {} leaf(ves) in [{first}..={last}] vs chain-confirmed count {n} — the node's count gate would refuse this seal",
                seen.len()
            ));
        }
    }
    Ok(seen.len())
}

fn build_seal_hex_range(
    mined: &[(u64, String)],
    miner_addr: &[u8; 33],
    miner_sk: &[u8],
    miner_pk: &[u8],
    first: u64,
    last: u64,
) -> Result<(Vec<String>, u64), String> {
    if mined.is_empty() {
        return Err("no mined blocks".into());
    }
    // Invariant right before the build: strictly unique heights in the
    // range (and, when the chain face was reachable, the count matches it).
    // A trip is a seal the node is certain to refuse; fail loud here
    // instead of letting the refusal path silently bisect into drops.
    seal_workset_invariant(mined, first, last, None)?;
    let last = mined.last().unwrap().0.min(last);
    let mut leaves = Vec::new();
    let mut actual_last = last;
    let mut prev_mh = 0u64;
    for (mh, hash_hex) in mined {
        if *mh > actual_last {
            break;
        }
        if *mh < first {
            continue;
        }
        if leaves.len() as u64 >= tnet_core::v03::SEAL_RUN_MAX {
            // C3: the doc always claimed a SEAL_RUN_MAX cap but the code never
            // clamped — >32 own blocks in range built a seal the chain rejects
            // for sure (count gate). Keep the OLDEST 32 (escrow burns by age,
            // so oldest-first is also the economically right order); the
            // remainder stays in `mined` and the trigger seals it next round.
            eprintln!(
                "M8NET seal: range [{first}..={last}] exceeds SEAL_RUN_MAX; clamping to 32 leaves (oldest-first), remainder waits for the next trigger"
            );
            actual_last = prev_mh;
            break;
        }
        if !is_hash64(hash_hex) {
            return Err(format!(
                "mined hash for h={mh} is not 64 hex chars (entries are validated at load/merge — this is an internal invariant break)"
            ));
        }
        let mut hb = [0u8; 32];
        for i in 0..32 {
            hb[i] = u8::from_str_radix(&hash_hex[i * 2..i * 2 + 2], 16)
                .map_err(|e| format!("mined hash hex: {e}"))?;
        }
        leaves.push(tnet_core::v03::seal_leaf(*mh, &hb));
        prev_mh = *mh;
    }
    if leaves.is_empty() {
        return Err(format!("no own-mined blocks in [{first}..={last}]"));
    }
    let mut seal = tnet_core::v03::SealV03 {
        carries_pk: true,
        miner: *miner_addr,
        first_height: first,
        last_height: actual_last,
        count: leaves.len() as u32,
        block_root: tnet_core::v03::merkle_root(&leaves),
        pk: Some(miner_pk.to_vec()),
        sig: Vec::new(),
    };
    tnet_core::v03::sign_seal(miner_sk, miner_pk, &mut seal)?;
    Ok((
        vec![hexs(&tnet_core::v03::encode_seal_v03(&seal)?)],
        actual_last,
    ))
}

/// Merge one page of chain-known mined (height, hash) pairs into the
/// seal-candidate workset. `mined` must be sorted by height (the caller
/// sorts). Cache-tracked entries keep their candidate status and are
/// hash-corrected to the chain when they disagree (jsonl flag semantics
/// unchanged). Cache-missing entries are sealed history: the chain proves
/// the block was mined by us, but this miner has no record of whether a
/// landed seal already covers it, so it is NEVER inserted — memory loss
/// must never lead to re-sealing history. That is the exact mechanism of
/// the 2026-11-18 DoubleSeal self-slash incident (~194 tVIDI): chain
/// entries rebuilt as unsealed candidates, oldest-first selection re-sealed
/// already-covered ranges, four seals slashed under §4.3. Fail-closed
/// direction (per the seal-memory authority order): an honest under-count
/// only forgoes escrow that burns recoverably after the window; an
/// over-count costs the whole stake. Returns (excluded, corrected).
fn merge_chain_pairs(
    mined: &mut [(u64, String)],
    pairs: &[serde_json::Value],
    corrected: &mut usize,
    excluded: &mut usize,
) -> Result<(), String> {
    for p in pairs {
        let h = p[0].as_u64().ok_or("pair: no height")?;
        let hash = p[1].as_str().ok_or("pair: no hash")?.to_string();
        // a malformed hash must never correct a workset entry (it would
        // poison the seal builder); skip it loudly instead
        if !is_hash64(&hash) {
            eprintln!(
                "M8NET seal memory reconcile: chain pair h={h} carries a malformed hash (len {}), skipped",
                hash.len()
            );
            continue;
        }
        match mined.binary_search_by(|(mh, _)| mh.cmp(&h)) {
            Ok(i) => {
                if mined[i].1 != hash {
                    mined[i].1 = hash;
                    *corrected += 1;
                }
            }
            Err(_) => {
                // chain-known, cache-missing = sealed history: counted, but
                // NOT added to the workset (DoubleSeal fix, 2026-11-18)
                *excluded += 1;
            }
        }
    }
    Ok(())
}

/// C4: chain-authoritative seal-memory reconciliation. The chain decides
/// "which blocks are known mined by us"; the jsonl is the only source of
/// seal WORKSET entries. Pages {"mine":{miner,from,to}} over [1..=tip] and
/// reconciles `mined` with the chain's word: cache hash mismatches are
/// corrected to the chain; cache-missing heights are counted (excluded)
/// but never inserted (see merge_chain_pairs — DoubleSeal fix). Returns
/// (known_missing, corrected, pruned, collapsed).
/// P1: after the merge, cache entries at heights the chain does NOT
/// confirm as mined by us are pruned as duplicate-era ghosts — unlanded
/// candidates the pre-832906d pool answered ok:true to. Pruning is the
/// under-count direction (an honest under-count only forgoes escrow that
/// burns recoverably after the window; an over-count poisons seals — the
/// 2026-11-18 doctrine, same fail-closed side).
/// P2 (2026-12-14): after the prune, duplicate heights collapse to ONE
/// entry (see dedupe_mined_heights) — the single canonical dedupe point.
fn rebuild_mined_from_chain(
    node_rpc: &str,
    miner_addr: &[u8; 33],
    mined: &mut Vec<(u64, String)>,
) -> Result<(usize, usize, usize, usize), String> {
    let q = |msg: &str| -> Result<serde_json::Value, String> {
        use std::io::Write as _;
        let mut link = dial_node_sel(node_rpc, None).map_err(|e| format!("connect: {e}"))?;
        link.set_read_timeout(Some(std::time::Duration::from_secs(10)))
            .map_err(|e| format!("set_read_timeout: {e}"))?;
        link.write_all(format!("{msg}\n").as_bytes())
            .map_err(|e| format!("send: {e}"))?;
        let mut r = std::io::BufReader::new(link);
        let mut line = String::new();
        read_line_capped(&mut r, &mut line).map_err(|e| format!("read: {e}"))?;
        serde_json::from_str::<serde_json::Value>(line.trim())
            .map_err(|e| format!("decode: {e} (raw={line:?})"))
    };
    let tip = q("{\"tip\":null}")?["tip"]["height"]
        .as_u64()
        .ok_or("tip: no height")?;
    // sanity bound on the node-reported tip: the walk is page-sequential
    // and a confused/hostile tip used to make it effectively unbounded and
    // silent (thousands of RPCs, no output, no stop probe). 10M heights is
    // ~40k pages — far beyond any chain this binary will ever point at;
    // beyond it the cache stands alone (the documented safe failure).
    if tip > 10_000_000 {
        return Err(format!(
            "reconcile: node reports tip h={tip} — outside the sane domain; the jsonl cache stands alone this boot"
        ));
    }
    mined.sort_by_key(|(mh, _)| *mh);
    let mut corrected = 0usize;
    let mut excluded = 0usize;
    let mut confirmed: std::collections::HashMap<u64, String> = std::collections::HashMap::new();
    let mut from = 1u64;
    let mut pages = 0usize;
    while from <= tip {
        // stop-file probe at every page boundary: the walk can take a
        // while on a long chain and a graceful stop must not wait for it
        if stop_file_set() {
            return Err("reconcile interrupted by the stop file".into());
        }
        pages += 1;
        if pages.is_multiple_of(16) {
            eprintln!("M8NET seal memory reconcile: paged through h={from}..");
        }
        let to = (from + 255).min(tip);
        let req = serde_json::json!({"mine": {"miner": hexs(miner_addr), "from": from, "to": to}});
        let resp = q(&req.to_string())?;
        let pairs = resp["mine"]["pairs"]
            .as_array()
            .ok_or_else(|| format!("mine: no pairs in {resp}"))?;
        for p in pairs {
            if let (Some(h), Some(hash)) = (p[0].as_u64(), p[1].as_str()) {
                confirmed.insert(h, hash.to_string());
            }
        }
        merge_chain_pairs(mined, pairs, &mut corrected, &mut excluded)?;
        from = to + 1;
    }
    // P1: the prune pass — a workset entry at a height the chain
    // does not confirm for this miner is a ghost (it poisons the seal
    // aggregation: "claimed N but chain shows M" / the circularity guard).
    let before = mined.len();
    mined.retain(|(mh, _)| confirmed.contains_key(mh));
    let pruned = before - mined.len();
    if pruned > 0 {
        eprintln!(
            "M8NET seal memory reconcile: pruned {pruned} ghost entry(ies)              (chain-unconfirmed heights — duplicate-era candidates)"
        );
    }
    // P2: one entry per height. A double-hit-era jsonl can hold two
    // candidates for the same height (two relay acks, one landed: 651x2..
    // 654x2 + 655 on the 2026-12-14 4090 jsonl). A duplicate leaf makes the
    // seal claim two blocks for one chain block, the node refuses it with
    // "seal count mismatch", and the old silent bisect path then dropped
    // every entry (h=651..656 escrow lost). Chain-confirmed hash wins.
    // This runs on every reconcile, not only at load, so it stays the one
    // canonical dedupe point even if a double-hit is recorded mid-session.
    let collapsed = dedupe_mined_heights(mined, &confirmed);
    if collapsed > 0 {
        eprintln!(
            "M8NET seal memory reconcile: collapsed {collapsed} duplicate-height entry(ies) to one per height (chain-confirmed hash kept)"
        );
    }
    Ok((excluded, corrected, pruned, collapsed))
}

// ---- L-01 batch B: opt-in escrow auto-claim faces ------------------------
// TN_AUTO_CLAIM (default OFF — unset changes nothing, byte for byte):
//   1 = WARN  — the per-accept claim-by deadline line plus the escrow
//               pending line from one acct-face probe per accepted block
//   2 = CLAIM — WARN plus the wallet claim path invoked internally: the
//               outstanding escrow is read from the acct face, partitioned
//               against the tip, walled by the mine face's sealed list,
//               grouped under the count/span caps, and submitted through
//               the node's {"seal"} verb (the v0.4.0 claim transport —
//               free, no nonce). This SUPERSEDES the TN_SEAL_TRIGGER
//               template-ride path: two active seal paths over overlapping
//               ranges with different roots is the same-block DoubleSeal
//               confiscation hazard (state_v03 §4.3), so the trigger
//               block is disarmed while CLAIM mode runs. Re-submitting a
//               still-pooled identical seal is idempotent node-side
//               (duplicate -> ok:true); the session dedup key only keeps
//               the log quiet.
//
// The chain faces decide everything (the wallet's stance, mirrored): no
// claim is ever built without the sealed wall, an entry the wall already
// covers refuses the pass loudly, and any face miss means "no claim this
// pass" — these faces are advisory (WARN) or best-effort (CLAIM) and must
// never disturb the accept bookkeeping they ride on.

/// Parsed TN_AUTO_CLAIM: 0 = off, 1 = warn, 2 = warn + claim. Junk values
/// fail loud (the caller exits 2, the argument-parse face) instead of
/// silently mining with an unintended mode.
fn auto_claim_mode_parse(raw: Option<String>) -> Result<u8, String> {
    match raw.as_deref() {
        None | Some("") | Some("0") => Ok(0),
        Some("1") => Ok(1),
        Some("2") => Ok(2),
        Some(other) => Err(format!("TN_AUTO_CLAIM expects unset|0|1|2, got {other:?}")),
    }
}

/// The node's escrow projection for this miner, decoded from the acct
/// face. `list` is None when the node predates the claim-transport build's
/// additive `escrow_list` (the v0.4.0 line): the count still warns, but no
/// claim can be planned — the heights are unknown and are never
/// reconstructed by guesswork (the wallet's typed refusal, mirrored).
#[derive(Debug, Clone, PartialEq, Eq)]
struct EscrowFace {
    entries: u64,
    list: Option<Vec<(u64, u64)>>,
}

/// Typed decode of the acct face's escrow projection. The `escrow_list`
/// shape is an array of exactly `[height, amount]` u64 pairs (the wallet's
/// parse, mirrored); any other shape is version drift or corruption and
/// refuses — never guesses. The list is cross-checked against the two
/// aggregate projections of the same state (`escrow_entries`, `escrow`):
/// a disagreement is a node bug neither a warning nor a claim may build on.
fn escrow_face_decode(v: &serde_json::Value) -> Result<EscrowFace, String> {
    let a = v["acct"]
        .as_object()
        .ok_or_else(|| "acct answer has no acct object".to_string())?;
    let entries = a
        .get("escrow_entries")
        .and_then(|x| x.as_u64())
        .ok_or_else(|| "acct answer has no escrow_entries".to_string())?;
    let list = match a.get("escrow_list") {
        None | Some(serde_json::Value::Null) => None,
        Some(raw) => {
            let arr = raw
                .as_array()
                .ok_or_else(|| "\"escrow_list\" must be an array of [height, amount] pairs")?;
            let mut out = Vec::with_capacity(arr.len());
            for (i, e) in arr.iter().enumerate() {
                let pair = e
                    .as_array()
                    .ok_or_else(|| format!("escrow entry {i} must be a [height, amount] pair"))?;
                if pair.len() != 2 {
                    return Err(format!(
                        "escrow entry {i} must be exactly [height, amount], got {} fields",
                        pair.len()
                    ));
                }
                let h = pair[0]
                    .as_u64()
                    .ok_or_else(|| format!("escrow entry {i} height is not a u64"))?;
                let amt = pair[1]
                    .as_u64()
                    .ok_or_else(|| format!("escrow entry {i} amount is not a u64"))?;
                out.push((h, amt));
            }
            if entries != out.len() as u64 {
                return Err(format!(
                    "node faces disagree: acct escrow_entries {entries} != escrow_list length {}",
                    out.len()
                ));
            }
            if let Some(sum) = a.get("escrow").and_then(|x| x.as_u64()) {
                let total = out
                    .iter()
                    .try_fold(0u64, |acc, (_, amt)| acc.checked_add(*amt))
                    .ok_or_else(|| "escrow amounts overflow u64".to_string())?;
                if sum != total {
                    return Err(format!(
                        "node faces disagree: acct escrow sum {sum} != escrow_list total {total}"
                    ));
                }
            }
            Some(out)
        }
    };
    Ok(EscrowFace { entries, list })
}

/// One acct-face probe over a fresh link (same timeout shape as the mine
/// face): the escrow projection for this miner, or the typed reason it
/// could not be read.
fn escrow_face(node_rpc: &str, miner_addr: &[u8; 33]) -> Result<EscrowFace, String> {
    use std::io::Write as _;
    let mut link = dial_node(node_rpc, Some(std::time::Duration::from_secs(3)))
        .map_err(|e| format!("connect: {e}"))?;
    link.set_read_timeout(Some(std::time::Duration::from_secs(5)))
        .map_err(|e| format!("set_read_timeout: {e}"))?;
    let req = serde_json::json!({"acct": {"a": hexs(miner_addr)}});
    link.write_all(format!("{req}\n").as_bytes())
        .map_err(|e| format!("send: {e}"))?;
    let mut r = std::io::BufReader::new(link);
    let mut line = String::new();
    read_line_capped(&mut r, &mut line).map_err(|e| format!("read: {e}"))?;
    let v: serde_json::Value =
        serde_json::from_str(line.trim()).map_err(|e| format!("decode: {e}"))?;
    escrow_face_decode(&v)
}

/// The claim-by deadline for an entry credited at `h`: the burn sweep
/// removes an entry when `tip - credited_height > ESCROW_WINDOW`, so the
/// last height the entry is still claimable at is `h + ESCROW_WINDOW` —
/// from `h + ESCROW_WINDOW + 1` on it is burned.
fn claim_by_height(h: u64) -> u64 {
    h.saturating_add(tnet_core::v03::ESCROW_WINDOW)
}

/// The per-accept claim-by warning line (the documented face). The window
/// figure interpolates the core constant so the line follows the protocol
/// value if it ever moves.
fn claim_by_line(h: u64) -> String {
    format!(
        "M8NET claim-by: this block's escrow entry expires at block height {} (ESCROW_WINDOW={}); run vidi-wallet claim if TN_SEAL_TRIGGER hasn't sealed it yet",
        claim_by_height(h),
        tnet_core::v03::ESCROW_WINDOW
    )
}

/// Whether the just-accepted entry at `h` is already covered by the
/// miner's own auto-sealing — an in-flight queued seal whose range
/// contains `h`, or (queue empty) a workset that already meets the
/// TN_SEAL_TRIGGER, because the trigger block fires later in this same
/// loop pass and seals the whole workset. The claim-by warning stays
/// silent when this answers true: the entry is sealing itself and the
/// "run vidi-wallet claim" advice would be noise. WARN mode only — CLAIM
/// mode disarms the trigger, so nothing but the claim path covers the
/// entry, and suppressing the line would hide the one window (a miner
/// that stops winning) where the entry burns.
fn hit_entry_sealing_covered(
    h: u64,
    mode: u8,
    mined_len: usize,
    seal_trigger: usize,
    seal_queue: &[(Vec<String>, u64, u64)],
) -> bool {
    if mode >= 2 {
        return false;
    }
    match seal_queue.first() {
        Some((_, qf, ql)) => h >= *qf && h <= *ql,
        None => mined_len >= seal_trigger,
    }
}

/// The pending line for one acct-probe outcome: None when nothing is
/// pending; the oldest entry's burn deadline when the node carries
/// `escrow_list`; the typed unknown-face wording when it does not.
fn escrow_pending_line(esc: &EscrowFace) -> Option<String> {
    if esc.entries == 0 {
        return None;
    }
    match &esc.list {
        Some(list) if !list.is_empty() => {
            let oldest = list.iter().map(|(eh, _)| *eh).min()?;
            Some(format!(
                "M8NET AUTO_CLAIM: {} escrow entries pending; claim-by block {}; run vidi-wallet claim to seal",
                esc.entries,
                claim_by_height(oldest)
            ))
        }
        _ => Some(format!(
            "M8NET AUTO_CLAIM: {} escrow entries pending; claim-by block unknown (node carries no escrow_list face); run vidi-wallet claim to seal",
            esc.entries
        )),
    }
}

/// The accept-time decision, split from its execution so every face is
/// unit-testable without a node: what the hook would print and whether it
/// would claim. `esc` is the acct-probe outcome (None = the probe failed —
/// the hook degrades to silence).
#[derive(Debug, PartialEq, Eq)]
struct AutoClaimPlan {
    claim_by: Option<String>,
    pending: Option<String>,
    claim: bool,
}

fn auto_claim_accept_plan(
    h: u64,
    mode: u8,
    mined_len: usize,
    seal_trigger: usize,
    seal_queue: &[(Vec<String>, u64, u64)],
    esc: Option<&EscrowFace>,
) -> AutoClaimPlan {
    if mode == 0 {
        return AutoClaimPlan {
            claim_by: None,
            pending: None,
            claim: false,
        };
    }
    let claim_by = if hit_entry_sealing_covered(h, mode, mined_len, seal_trigger, seal_queue) {
        None
    } else {
        Some(claim_by_line(h))
    };
    let pending = esc.and_then(escrow_pending_line);
    let claimable = esc
        .map(|e| {
            e.entries > 0
                && e.list.as_ref().map(|l| !l.is_empty()).unwrap_or(false)
        })
        .unwrap_or(false);
    AutoClaimPlan {
        claim_by,
        pending,
        claim: mode >= 2 && claimable,
    }
}

/// The tip height probe the claim pass partitions against (the wallet's
/// `tip_height_for_claim`, mirrored): an unusable tip means no claim this
/// pass — never a claim planned against a guessed height.
fn tip_height_probe(node_rpc: &str) -> Result<u64, String> {
    use std::io::Write as _;
    let mut link = dial_node(node_rpc, Some(std::time::Duration::from_secs(3)))
        .map_err(|e| format!("connect: {e}"))?;
    link.set_read_timeout(Some(std::time::Duration::from_secs(5)))
        .map_err(|e| format!("set_read_timeout: {e}"))?;
    link.write_all(b"{\"tip\":null}\n")
        .map_err(|e| format!("send: {e}"))?;
    let mut r = std::io::BufReader::new(link);
    let mut line = String::new();
    read_line_capped(&mut r, &mut line).map_err(|e| format!("read: {e}"))?;
    let v: serde_json::Value =
        serde_json::from_str(line.trim()).map_err(|e| format!("decode: {e}"))?;
    v["tip"]["height"]
        .as_u64()
        .ok_or_else(|| "tip answer has no usable height".to_string())
}

/// One direct `{"seal"}` submit (the v0.4.0 claim transport): the wire
/// face is pooled node-side for a later template to carry — pooling is
/// transport-only, the authoritative seal validation stays at block
/// acceptance. The ack is `{"sealr":{"ok":…,"id":…,"err":…}}`; Ok carries
/// (ok, err text); a transport or decode miss is Err.
fn seal_submit_direct(node_rpc: &str, face_hex: &str) -> Result<(bool, Option<String>), String> {
    use std::io::Write as _;
    let mut link = dial_node(node_rpc, Some(std::time::Duration::from_secs(3)))
        .map_err(|e| format!("connect: {e}"))?;
    link.set_read_timeout(Some(std::time::Duration::from_secs(5)))
        .map_err(|e| format!("set_read_timeout: {e}"))?;
    let req = serde_json::json!({"seal": {"face": face_hex}});
    link.write_all(format!("{req}\n").as_bytes())
        .map_err(|e| format!("send: {e}"))?;
    let mut r = std::io::BufReader::new(link);
    let mut line = String::new();
    read_line_capped(&mut r, &mut line).map_err(|e| format!("read: {e}"))?;
    let v: serde_json::Value =
        serde_json::from_str(line.trim()).map_err(|e| format!("decode: {e}"))?;
    let sr = v.get("sealr").ok_or_else(|| {
        v["err"].as_str().map(|e| e.to_string())
            .unwrap_or_else(|| "no sealr answer".to_string())
    })?;
    let ok = sr["ok"].as_bool().unwrap_or(false);
    let err = sr["err"].as_str().map(|e| e.to_string());
    Ok((ok, err))
}

/// Greedy grouping of ascending unique claimable heights into seal ranges
/// the chain accepts: at most SEAL_RUN_MAX leaves per group (the count
/// gate), span at most ESCROW_WINDOW (the bounded-recount gate), and a
/// sealed height strictly inside the span closes the group before it (the
/// overlap gate — a seal over a covered range with a different root is
/// the DoubleSeal slash). Heights are pre-validated by the caller: an
/// entry height that is itself sealed is node-face corruption (the
/// release sweep removes sealed entries) and the caller refuses the whole
/// pass — the wallet's stance — instead of building on it.
fn group_claim_heights(heights: &[u64], sealed: &[u64]) -> Vec<Vec<u64>> {
    let mut groups: Vec<Vec<u64>> = Vec::new();
    let mut cur: Vec<u64> = Vec::new();
    for &h in heights {
        if let Some(&first) = cur.first() {
            let count_ok = cur.len() as u64 + 1 <= tnet_core::v03::SEAL_RUN_MAX;
            let span_ok = h
                .checked_sub(first)
                .and_then(|d| d.checked_add(1))
                .map(|s| s <= tnet_core::v03::ESCROW_WINDOW)
                .unwrap_or(false);
            let last = *cur.last().expect("group non-empty");
            let walled = sealed.iter().any(|&s| s > last && s < h);
            if !count_ok || !span_ok || walled {
                groups.push(std::mem::take(&mut cur));
            }
        }
        cur.push(h);
    }
    if !cur.is_empty() {
        groups.push(cur);
    }
    groups
}

/// One wallet-equivalent escrow claim pass (CLAIM mode): the outstanding
/// entries from the acct face, partitioned against the tip (strictly in
/// the past, inside the window), walled by the mine face's sealed list,
/// grouped under the count/span caps, built with the miner's own seal
/// builder and submitted through the node's {"seal"} verb. Returns the
/// number of seal submissions ATTEMPTED. `last_claim` carries the last
/// submitted group set (first, last, count per group): an unchanged set
/// is skipped — the identical seal is already pooled, and re-submitting
/// it is idempotent node-side anyway; the key only keeps the log quiet
/// (it is recorded after ANY attempt, so a refused face does not spin
/// against the same refusal every accept). Every face miss degrades to 0 —
/// the next accept retries, mining is never disturbed.
fn escrow_claim_pass(
    node_rpc: &str,
    miner_addr: &[u8; 33],
    miner_sk: &[u8],
    miner_pk: &[u8],
    esc: &EscrowFace,
    last_claim: &mut Option<Vec<(u64, u64, usize)>>,
) -> usize {
    // the transport faces are injected (the A3 liveness precedent) so the
    // decision path is drivable end-to-end without a live node: the bin's
    // test pass shares one process with the TLS-latch dial test, whose
    // process-global TN_NODE_TLS latch would flip every in-process dial,
    // so a true-socket stub here would race it either way. The dial+decode
    // wrappers below stay the production faces; the decode halves carry
    // their own typed tests.
    escrow_claim_pass_with(
        node_rpc,
        miner_addr,
        miner_sk,
        miner_pk,
        esc,
        last_claim,
        &mut tip_height_probe,
        &mut chain_own_mined_face,
        &mut seal_submit_direct,
    )
}

/// The claim pass core with the three transport faces injected, in call
/// order: tip probe -> mine face -> seal submit (each dial goes through
/// exactly one of them, once per use).
fn escrow_claim_pass_with(
    node_rpc: &str,
    miner_addr: &[u8; 33],
    miner_sk: &[u8],
    miner_pk: &[u8],
    esc: &EscrowFace,
    last_claim: &mut Option<Vec<(u64, u64, usize)>>,
    tip_probe: &mut dyn FnMut(&str) -> Result<u64, String>,
    mine_face: &mut dyn FnMut(&str, &[u8; 33], u64, u64) -> Result<MinedFace, String>,
    seal_submit: &mut dyn FnMut(&str, &str) -> Result<(bool, Option<String>), String>,
) -> usize {
    let Some(list) = &esc.list else {
        return 0; // face-less node: no claim (the pending line says unknown)
    };
    if list.is_empty() {
        return 0;
    }
    let tip = match tip_probe(node_rpc) {
        Ok(t) => t,
        Err(_) => return 0,
    };
    // the wallet's partition boundaries: strictly past and inside the
    // window (an older entry would burn at the next sweep — never claimed;
    // a not-yet-past entry fails the circularity guard — claimed at the
    // next accept once the tip advances)
    let mut claimable: Vec<u64> = list
        .iter()
        .filter(|(eh, _)| *eh < tip && tip.saturating_sub(*eh) <= tnet_core::v03::ESCROW_WINDOW)
        .map(|(eh, _)| *eh)
        .collect();
    if claimable.is_empty() {
        return 0;
    }
    claimable.sort_unstable();
    claimable.dedup();
    // the chain's sealed wall over the claimable window (the DoubleSeal
    // guard — the claim never builds without it; a pre-face node answers
    // None and the pass refuses, exactly like seal_precise)
    let qf = claimable[0];
    let ql = claimable[claimable.len() - 1];
    let (pairs, sealed) = match mine_face(node_rpc, miner_addr, qf, ql) {
        Ok(v) => v,
        Err(_) => return 0,
    };
    let Some(sealed) = sealed else {
        return 0; // no seal-state face: refuse (DoubleSeal unknown)
    };
    if claimable.iter().any(|h| sealed.contains(h)) {
        eprintln!(
            "M8NET auto-claim: node faces disagree (an escrow entry sits inside the sealed wall) — claim pass refused"
        );
        return 0;
    }
    let groups = group_claim_heights(&claimable, &sealed);
    let key: Vec<(u64, u64, usize)> = groups
        .iter()
        .map(|g| (g[0], g[g.len() - 1], g.len()))
        .collect();
    if *last_claim == Some(key.clone()) {
        return 0; // identical set already pooled this session
    }
    let mut attempted = 0usize;
    for g in &groups {
        let gfirst = g[0];
        let glast = g[g.len() - 1];
        // chain-authoritative hashes for the leaves; a height the mine face
        // did not answer is skipped this pass (under-claim, safe direction —
        // the wallet's per-block fallback face is not mirrored here)
        let mut gpairs: Vec<(u64, String)> = Vec::with_capacity(g.len());
        for &h in g {
            match pairs.iter().find(|(ph, _)| *ph == h) {
                Some((_, hs)) => gpairs.push((h, hs.clone())),
                None => eprintln!(
                    "M8NET auto-claim: h={h} has no mine-face hash — skipped this pass"
                ),
            }
        }
        if gpairs.is_empty() {
            continue;
        }
        let (hexes, actual_last) = match build_seal_hex_range(
            &gpairs,
            miner_addr,
            miner_sk,
            miner_pk,
            gfirst,
            glast,
        ) {
            Ok(v) => v,
            Err(e) => {
                eprintln!("M8NET auto-claim: seal build failed over [{gfirst}..={glast}]: {e}");
                continue;
            }
        };
        for face in &hexes {
            attempted += 1;
            match seal_submit(node_rpc, face) {
                Ok((true, _)) => println!(
                    "M8NET auto-claim: seal pooled over [{gfirst}..={actual_last}] ({} leaf(ves)) via the {{\"seal\"}} verb",
                    gpairs.len()
                ),
                Ok((false, err)) => eprintln!(
                    "M8NET auto-claim: seal refused over [{gfirst}..={actual_last}]: {}",
                    err.unwrap_or_else(|| "no err".to_string())
                ),
                Err(e) => eprintln!("M8NET auto-claim: seal submit failed: {e}"),
            }
        }
    }
    if attempted > 0 {
        *last_claim = Some(key);
    }
    attempted
}

/// The accept-time auto-claim hook (WARN/CLAIM modes): the claim-by line
/// (unless auto-sealing covers the entry), the pending line from the acct
/// probe, and — CLAIM mode — the claim pass. Probe misses degrade to
/// silence; nothing here can fail the accept bookkeeping it rides on.
#[allow(clippy::too_many_arguments)]
fn auto_claim_on_accept(
    h: u64,
    mode: u8,
    mined: &[(u64, String)],
    seal_trigger: usize,
    seal_queue: &[(Vec<String>, u64, u64)],
    node_rpc: &str,
    miner_addr: &[u8; 33],
    miner_sk: &[u8],
    miner_pk: &[u8],
    last_claim: &mut Option<Vec<(u64, u64, usize)>>,
) {
    if mode == 0 {
        return;
    }
    let esc = escrow_face(node_rpc, miner_addr).ok();
    let plan =
        auto_claim_accept_plan(h, mode, mined.len(), seal_trigger, seal_queue, esc.as_ref());
    if let Some(line) = plan.claim_by {
        println!("{line}");
    }
    if let Some(line) = plan.pending {
        println!("{line}");
    }
    if plan.claim {
        if let Some(esc) = &esc {
            escrow_claim_pass(node_rpc, miner_addr, miner_sk, miner_pk, esc, last_claim);
        }
    }
}

/// The startup auto-claim pass: a restart may hold unsealed entries from
/// the previous run and the accept-time hook only fires on the NEXT win,
/// so the restart case is covered once here (after the seal-memory
/// rebuild, before the loop). WARN mode prints the pending line; CLAIM
/// mode also runs the claim pass. Probe misses log once and degrade.
fn auto_claim_startup(
    node_rpc: &str,
    miner_addr: &[u8; 33],
    miner_sk: &[u8],
    miner_pk: &[u8],
    mode: u8,
    last_claim: &mut Option<Vec<(u64, u64, usize)>>,
) {
    if mode == 0 {
        return;
    }
    let esc = match escrow_face(node_rpc, miner_addr) {
        Ok(v) => v,
        Err(e) => {
            eprintln!("M8NET auto-claim: startup escrow probe skipped ({e})");
            return;
        }
    };
    if let Some(line) = escrow_pending_line(&esc) {
        println!("{line}");
    }
    if mode >= 2 && esc.entries > 0 {
        escrow_claim_pass(node_rpc, miner_addr, miner_sk, miner_pk, &esc, last_claim);
    }
}

/// Record a mined block in the seal workset: one entry per height. An ack
/// for a height already recorded (a double-hit relay race: two candidates,
/// one landed) must not duplicate the leaf — the seal count would claim two
/// blocks for one chain block. The first record stands; the chain face
/// corrects its hash at the next reconcile / seal_precise rebuild.
fn record_mined(mined: &mut Vec<(u64, String)>, h: u64, hash: &str) {
    if let Some(e) = mined.iter_mut().find(|(mh, _)| *mh == h) {
        if e.1 != hash {
            eprintln!(
                "M8NET seal memory: duplicate height h={h} (second candidate) not recorded — one entry per height"
            );
        } else {
            eprintln!(
                "M8NET seal memory: h={h} already recorded (repeat ack) — not recorded again"
            );
        }
        return;
    }
    mined.push((h, hash.to_string()));
}

/// Collapse duplicate heights in the seal workset to ONE entry per height.
/// A duplicate-height workset (two candidates recorded for the same height
/// during the 180s re-relay era; one landed) would put two leaves in one
/// seal — the node's count gate then sees claimed > chain (2026-12-14:
/// "claimed 10 but chain shows 5", the old bisect path dropped h=651..656).
/// The chain-confirmed hash wins where the map has the height; otherwise
/// the FIRST occurrence in file order is kept (`sort_by_key` is stable and
/// `mined` is already sorted by height when this runs). `mined` holds only
/// chain-confirmed heights (the prune pass runs before this). Returns the
/// number of entries collapsed.
fn dedupe_mined_heights(
    mined: &mut Vec<(u64, String)>,
    confirmed: &std::collections::HashMap<u64, String>,
) -> usize {
    let before = mined.len();
    let mut out: Vec<(u64, String)> = Vec::with_capacity(mined.len());
    for (h, hash) in mined.drain(..) {
        if out.last().map(|(lh, _)| *lh == h).unwrap_or(false) {
            continue;
        }
        let hash = confirmed.get(&h).cloned().unwrap_or(hash);
        out.push((h, hash));
    }
    *mined = out;
    before - mined.len()
}

fn hexb_v(s: &str) -> Result<Vec<u8>, String> {
    prev_hex_bytes(s)
}

/// True when the listen address part of "addr:port" is loopback-only.
/// IPv6 bracket forms ("[::1]:9121") are handled; bare addresses pass
/// through for callers that bind without a port.
fn bind_is_loopback(listen: &str) -> bool {
    let addr = match listen.rsplit_once(':') {
        Some((a, p)) => {
            if p.chars().all(|c| c.is_ascii_digit()) && !p.is_empty() {
                a
            } else {
                listen
            }
        }
        None => listen,
    };
    let addr = addr.trim_start_matches('[').trim_end_matches(']');
    addr == "localhost" || addr.starts_with("127.") || addr == "::1"
}

/// Constant-time byte equality: every byte of both inputs is consumed
/// regardless of where they differ (a length mismatch returns early — the
/// encoded token length is public on the wire anyway).
fn ct_eq(a: &[u8], b: &[u8]) -> bool {
    if a.len() != b.len() {
        return false;
    }
    let mut diff = 0u8;
    for i in 0..a.len() {
        diff |= a[i] ^ b[i];
    }
    diff == 0
}

/// Auth decision for one verify request: Ok(()) passes the gate; Err(text)
/// is the typed wire refusal the connection handler answers fail-closed.
/// `auth_field` is the request's top-level "auth" member (hex-encoded).
fn verify_auth_check(want: Option<&[u8]>, auth_field: Option<&str>) -> Result<(), &'static str> {
    let Some(want) = want else {
        return Ok(()); // no token configured - the historical open face
    };
    let Some(s) = auth_field else {
        return Err("verify auth: missing token");
    };
    match hexb_v(s) {
        Ok(got) if ct_eq(&got, want) => Ok(()),
        Ok(_) => Err("verify auth: token mismatch"),
        Err(_) => Err("verify auth: bad token hex"),
    }
}

/// The verdict-version golden tests: below the pin the helper IS the
/// shipped v1 call (byte-identity), at/after it the v2 preimage binds the
/// measured duration.
#[cfg(test)]
mod vr_sig_version_tests {
    use super::*;

    fn pin() -> u64 {
        tnet_core::v03::VERIFY_COMMITTEE_ACTIVATION_HEIGHT
            .expect("verify-committee pin must be pinned in this tree")
    }

    fn fields(height: u64) -> (Vec<u8>, Vec<u8>, tnet_core::keys::VrSignFields<'static>) {
        let (sk, pk) = tnet_core::keys::keypair_from_seed(&[0x5Eu8; 32]);
        let mut miner = [0u8; 33];
        miner.copy_from_slice(&tnet_core::v03::addr_bytes_of_pk(&pk));
        let mut seed = [0u8; 32];
        seed.copy_from_slice(&hexb_v(&"11".repeat(32)).expect("hex"));
        let f: tnet_core::keys::VrSignFields<'static> = tnet_core::keys::VrSignFields {
            seed: Box::leak(Box::new(seed)),
            nonce: 7,
            height,
            miner: Box::leak(Box::new(miner)),
            ok: true,
            toks: Box::leak(Box::new(vec![7i64, 100, 200, 151_935])),
            logits_digest_hex: Box::leak(Box::new("ab".repeat(32))),
            pow_digest_hex: Box::leak(Box::new("cd".repeat(32))),
            prompt_sha_hex: Box::leak(Box::new("ef".repeat(32))),
            extra: Box::leak(Box::new(Vec::new())),
        };
        (sk, pk, f)
    }

    /// The golden: below the pin the helper's bytes are EXACTLY the
    /// shipped v1 call — deterministic ML-DSA-87 under the same preimage.
    #[test]
    fn below_pin_signs_byte_identical_v1() {
        let (sk, _pk, f) = fields(pin() - 1);
        let golden = tnet_core::keys::vr_sig_sign(&sk, &f).expect("v1 sign");
        let got = vr_sig_sign_for_height(&sk, &f, pin() - 1, 123_456).expect("helper sign");
        assert_eq!(got, golden, "below-pin bytes must equal the shipped v1 call");
    }

    /// At/after the pin the v2 preimage ([0x02]-prefixed v1 sequence plus
    /// the u64-LE duration) is used — and it differs from v1 for the same
    /// fields.
    #[test]
    fn at_and_after_pin_signs_v2_with_duration() {
        let (sk, _pk, f) = fields(pin());
        let v2 = vr_sig_sign_for_height(&sk, &f, pin(), 123_456).expect("v2 sign");
        let v2_expected = tnet_core::keys::vr_sig_sign_v2(&sk, &f, 123_456).expect("core v2 sign");
        assert_eq!(v2, v2_expected, "at-pin bytes must be the core v2 signature");
        let after = vr_sig_sign_for_height(&sk, &f, pin() + 1, 9).expect("v2 sign");
        assert_eq!(after, tnet_core::keys::vr_sig_sign_v2(&sk, &f, 9).expect("core v2 sign"));
        let v1 = tnet_core::keys::vr_sig_sign(&sk, &f).expect("v1 sign");
        assert_ne!(v2, v1, "the v2 signature binds the duration — it must differ");
        // the node side must accept exactly this pair through the v2
        // verifier (duration binds — a different duration fails)
        assert!(tnet_core::keys::vr_sig_verify_v2(&_pk, &f, 123_456, &v2));
        assert!(!tnet_core::keys::vr_sig_verify_v2(&_pk, &f, 123_457, &v2));
    }

    /// The measured duration rides the JSON face only on the v2 face — a
    /// legacy (below-pin) answer keeps its byte-identical shape.
    #[test]
    fn duration_face_only_on_v2() {
        let mut r = serde_json::json!({"vr": {"ok": true}});
        attach_duration_face(false, &mut r, 42_000);
        assert!(r["vr"].get("duration_ms").is_none(), "no duration key below the pin");
        attach_duration_face(true, &mut r, 42_000);
        assert_eq!(r["vr"]["duration_ms"].as_u64(), Some(42_000));
    }
}

#[cfg(test)]
mod verify_auth_tests {
    use super::*;

    #[test]
    fn ct_eq_matches_only_equal_length_and_content() {
        assert!(ct_eq(b"abcd", b"abcd"));
        assert!(!ct_eq(b"abcd", b"abce"));
        assert!(!ct_eq(b"abcd", b"abc"));
        assert!(!ct_eq(b"", b"a"));
        assert!(ct_eq(b"", b""));
    }

    #[test]
    fn bind_loopback_covers_the_safe_forms_only() {
        assert!(bind_is_loopback("127.0.0.1:9121"));
        assert!(bind_is_loopback("127.9.9.9:9121"));
        assert!(bind_is_loopback("localhost:9121"));
        assert!(bind_is_loopback("[::1]:9121"));
        assert!(!bind_is_loopback("0.0.0.0:9121"));
        assert!(!bind_is_loopback("192.168.1.40:9121"));
        assert!(!bind_is_loopback("[fe80::1]:9121"));
    }

    #[test]
    fn auth_gate_typing_is_fail_closed() {
        let want = vec![1u8, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16];
        let hex = hexs(&want);
        // unconfigured face: everything passes, the historical behavior
        assert!(verify_auth_check(None, None).is_ok());
        assert!(verify_auth_check(None, Some("junk")).is_ok());
        // configured face: exact match passes
        assert!(verify_auth_check(Some(&want), Some(&hex)).is_ok());
        // everything else answers its typed refusal
        assert_eq!(
            verify_auth_check(Some(&want), None).unwrap_err(),
            "verify auth: missing token"
        );
        assert_eq!(
            verify_auth_check(Some(&want), Some("zz")).unwrap_err(),
            "verify auth: bad token hex"
        );
        assert_eq!(
            verify_auth_check(Some(&want), Some(&hexs(&[9u8; 16]))).unwrap_err(),
            "verify auth: token mismatch"
        );
    }
}

#[cfg(test)]
mod seal_memory_tests {
    // Probe for the 2026-11-18 DoubleSeal self-slash fix: chain-known mined
    // entries that the jsonl cache does not track must stay OUT of the seal
    // workset (the workset is exactly what build_seal_hex_range consumes,
    // oldest-first), while cache-tracked entries keep their candidate status.
    use super::*;

    fn hex64(b: u8) -> String {
        format!("{:02x}", b).repeat(32)
    }

    fn pair(h: u64, b: u8) -> serde_json::Value {
        serde_json::json!([h, hex64(b)])
    }

    #[test]
    fn chain_only_entries_are_excluded_from_the_workset() {
        // cache tracks 10 and 30 (entries this miner tracked while active);
        // the chain also knows 5 and 20 — sealed history from before the
        // miner's tracking (e.g. a restart after cache loss / prune).
        let mut mined = vec![(10u64, hex64(0xaa)), (30u64, hex64(0xbb))];
        let pairs = vec![pair(5, 0x01), pair(10, 0xaa), pair(20, 0x02), pair(30, 0xbb)];
        let mut corrected = 0usize;
        let mut excluded = 0usize;
        mined.sort_by_key(|(mh, _)| *mh);
        merge_chain_pairs(&mut mined, &pairs, &mut corrected, &mut excluded).unwrap();
        assert_eq!(
            mined,
            vec![(10u64, hex64(0xaa)), (30u64, hex64(0xbb))],
            "chain-only entries must NOT enter the seal workset (DoubleSeal fix)"
        );
        assert_eq!(excluded, 2, "both cache-missing chain entries counted as excluded");
        assert_eq!(corrected, 0);
    }

    #[test]
    fn cache_tracked_entries_keep_candidate_status_and_get_corrected() {
        let mut mined = vec![(10u64, hex64(0xaa)), (30u64, hex64(0xbb))];
        // 10 agrees, 30 disagrees (stale cache hash) -> corrected in place;
        // 40 is cache-missing -> excluded.
        let pairs = vec![pair(10, 0xaa), pair(30, 0xcc), pair(40, 0x04)];
        let mut corrected = 0usize;
        let mut excluded = 0usize;
        mined.sort_by_key(|(mh, _)| *mh);
        merge_chain_pairs(&mut mined, &pairs, &mut corrected, &mut excluded).unwrap();
        assert_eq!(mined, vec![(10u64, hex64(0xaa)), (30u64, hex64(0xcc))]);
        assert_eq!(corrected, 1);
        assert_eq!(excluded, 1);
    }

    #[test]
    fn oldest_unsealed_selection_only_sees_tracked_entries() {
        // Incident shape: history [5, 20] sealed on chain, active tracking
        // [10, 30]. The rebuild must leave the oldest workset entry at 10,
        // so a seal built oldest-first starts at 10 — never at 5.
        let mut mined = vec![(10u64, hex64(0xaa)), (30u64, hex64(0xbb))];
        let pairs = vec![pair(5, 0x01), pair(20, 0x02)];
        let mut corrected = 0usize;
        let mut excluded = 0usize;
        mined.sort_by_key(|(mh, _)| *mh);
        merge_chain_pairs(&mut mined, &pairs, &mut corrected, &mut excluded).unwrap();
        assert_eq!(mined.first().unwrap().0, 10, "oldest seal candidate must be a tracked entry");
        assert_eq!(excluded, 2);
    }

    /// 2026-12-14 regression (the 4090 h=651..656 escrow loss): a workset
    /// holding two candidates for one height (the double-hit era jsonl)
    /// collapses to ONE entry per height, carrying the hash the chain
    /// confirms. The already-clean workset is unchanged (zero collapsed).
    #[test]
    fn duplicate_heights_collapse_to_one_entry_with_the_chain_hash() {
        let mut mined = vec![
            (10u64, hex64(0xaa)),
            (10u64, hex64(0xbb)),
            (12u64, hex64(0xcc)),
            (13u64, hex64(0xdd)),
            (13u64, hex64(0xee)),
        ];
        let mut confirmed = std::collections::HashMap::new();
        confirmed.insert(10u64, hex64(0x0a));
        confirmed.insert(12u64, hex64(0xcc));
        confirmed.insert(13u64, hex64(0x0d));
        let collapsed = dedupe_mined_heights(&mut mined, &confirmed);
        assert_eq!(collapsed, 2, "two duplicate entries collapsed");
        assert_eq!(
            mined,
            vec![(10u64, hex64(0x0a)), (12u64, hex64(0xcc)), (13u64, hex64(0x0d))],
            "one entry per height; the chain-confirmed hash wins"
        );
        // the already-clean case is unchanged
        let mut clean = vec![
            (10u64, hex64(0x0a)),
            (12u64, hex64(0xcc)),
            (13u64, hex64(0x0d)),
        ];
        assert_eq!(dedupe_mined_heights(&mut clean, &confirmed), 0);
        assert_eq!(clean.len(), 3);
    }

    /// Without a chain-confirmed hash (a height the chain does not confirm
    /// is pruned before this runs, so this is the defensive spelling), the
    /// first occurrence in file order is the one kept.
    #[test]
    fn duplicate_height_without_chain_hash_keeps_the_first_file_order_entry() {
        let mut mined = vec![(10u64, hex64(0xaa)), (10u64, hex64(0xbb))];
        let confirmed = std::collections::HashMap::new();
        assert_eq!(dedupe_mined_heights(&mut mined, &confirmed), 1);
        assert_eq!(
            mined,
            vec![(10u64, hex64(0xaa))],
            "first occurrence in file order kept"
        );
    }

    /// The pre-build invariant: a duplicate height in the range fails the
    /// check (the seal would claim two blocks for one chain block), and the
    /// chain-confirmed count is enforced when given.
    #[test]
    fn seal_workset_invariant_refuses_a_duplicate_height_and_a_count_mismatch() {
        let dup = vec![(10u64, hex64(0xaa)), (10u64, hex64(0xbb))];
        let err = seal_workset_invariant(&dup, 10, 10, None).unwrap_err();
        assert!(err.contains("not strictly unique"), "{err}");
        let clean = vec![(10u64, hex64(0xaa)), (11u64, hex64(0xbb))];
        assert_eq!(seal_workset_invariant(&clean, 10, 11, None).unwrap(), 2);
        assert_eq!(seal_workset_invariant(&clean, 10, 11, Some(2)).unwrap(), 2);
        // leaves vs the chain's own count: 2 leaves, chain says 3 -> fail
        let err = seal_workset_invariant(&clean, 10, 11, Some(3)).unwrap_err();
        assert!(err.contains("chain-confirmed count 3"), "{err}");
    }

    /// The build itself refuses a duplicate-height workset loudly (the
    /// guard sits at the top of build_seal_hex_range, so every path that
    /// builds a seal — trigger, chain-face rebuild, bisect — is covered).
    #[test]
    fn build_seal_refuses_a_duplicate_height_workset() {
        let (sk, pk) = tnet_core::keys::keypair_from_seed(&[0x5Au8; 32]);
        let addr = tnet_core::v03::addr_bytes_of_pk(&pk);
        let dup = vec![(10u64, hex64(0xaa)), (10u64, hex64(0xbb))];
        let err = build_seal_hex_range(&dup, &addr, &sk, &pk, 10, 10).unwrap_err();
        assert!(err.contains("not strictly unique"), "{err}");
        let clean = vec![(10u64, hex64(0xaa))];
        let (hexes, last) = build_seal_hex_range(&clean, &addr, &sk, &pk, 10, 10).unwrap();
        assert_eq!(hexes.len(), 1);
        assert_eq!(last, 10);
    }

    /// merge_seal_candidates rebuilds from the chain pairs: a workset that
    /// carries duplicate heights collapses to the chain face, so the leaves
    /// the builder takes equal the chain's own count in the range.
    #[test]
    fn merged_chain_face_carries_the_chain_count_not_the_duplicate_workset_count() {
        let workset = vec![
            (10u64, hex64(0xaa)),
            (10u64, hex64(0xbb)),
            (11u64, hex64(0xcc)),
        ];
        let pairs = vec![(10u64, hex64(0xaa)), (11u64, hex64(0xcc))];
        match merge_seal_candidates(&workset, &pairs, &[], 10, 11) {
            SealMerge::Rebuilt(merged) => {
                assert_eq!(merged, pairs);
                assert_eq!(
                    seal_workset_invariant(&merged, 10, 11, Some(pairs.len())).unwrap(),
                    2,
                    "leaves == chain-confirmed count"
                );
            }
            other => panic!("expected Rebuilt, got {other:?}"),
        }
    }
}

/// the atomic rewrite must keep the line format
#[cfg(test)]
mod pool_ping_gate_tests {
    use super::PingGate;

    #[test]
    fn ping_gate_fires_marks_and_calls_zombie_deterministically() {
        let mut g = PingGate::default();
        // an idle session fires on the first check
        assert!(g.should_fire(1000, 60));
        g.mark(1000);
        // inside the interval and inside the deadline: quiet
        assert!(!g.should_fire(1030, 60));
        assert!(!g.is_dead(1060, 90));
        // exactly at the deadline it is still alive (strictly past = dead)
        assert!(!g.is_dead(1090, 90));
        assert!(g.is_dead(1091, 90));
        // an answer recovers the session; the next cycle waits for the interval
        g.on_answer();
        assert!(!g.is_dead(1100, 90));
        assert!(!g.should_fire(1059, 60));
        assert!(g.should_fire(1060, 60));
        // and the fire -> mark -> answer -> fire loop repeats
        g.mark(1060);
        // while outstanding, no re-fire: silence is the zombie path, not the
        // interval path
        assert!(!g.should_fire(1119, 60));
        g.on_answer();
        assert!(!g.should_fire(1119, 60));
        assert!(g.should_fire(1120, 60));
    }
}

#[cfg(test)]
mod seal_merge_tests {
    use super::{merge_seal_candidates, SealMerge};

    fn e(h: u64, b: u8) -> (u64, String) {
        (h, format!("{:02x}", b).repeat(32))
    }

    #[test]
    fn seal_merge_adds_chain_known_corrects_hashes_and_refuses_overlap() {
        let workset = vec![e(10, 0xaa), e(12, 0xcc)];
        let pairs = vec![e(10, 0xaa), e(11, 0xbb), e(12, 0xcc)];
        // a chain-known height the workset lost rejoins from the chain hash
        match merge_seal_candidates(&workset, &pairs, &[], 10, 12) {
            SealMerge::Rebuilt(merged) => assert_eq!(
                merged,
                vec![e(10, 0xaa), e(11, 0xbb), e(12, 0xcc)],
                "the missing height rejoins from the chain's own hash"
            ),
            other => panic!("expected Rebuilt, got {other:?}"),
        }
        // workset already equals the chain face: unchanged
        let full = vec![e(10, 0xaa), e(11, 0xbb), e(12, 0xcc)];
        assert!(matches!(
            merge_seal_candidates(&full, &pairs, &[], 10, 12),
            SealMerge::Unchanged
        ));
        // a stale workset hash loses to the chain's authoritative hash
        let stale = vec![e(10, 0xaa), e(11, 0x11), e(12, 0xcc)];
        match merge_seal_candidates(&stale, &pairs, &[], 10, 12) {
            SealMerge::Rebuilt(merged) => assert_eq!(merged, pairs),
            other => panic!("expected Rebuilt, got {other:?}"),
        }
        // a sealed height inside the range: refused loudly, never built
        assert!(matches!(
            merge_seal_candidates(&workset, &pairs, &[11], 10, 12),
            SealMerge::Overlap(ref v) if v == &vec![11u64]
        ));
        // sealed heights outside the range do not block the build
        assert!(matches!(
            merge_seal_candidates(&workset, &pairs, &[5], 10, 12),
            SealMerge::Rebuilt(_)
        ));
        // out-of-range entries on both sides are ignored
        let face = vec![e(10, 0xaa), e(12, 0xcc)];
        let wide_ws = vec![e(3, 0x03), e(10, 0xaa), e(12, 0xcc), e(20, 0x14)];
        assert!(matches!(
            merge_seal_candidates(&wide_ws, &face, &[], 10, 12),
            SealMerge::Unchanged
        ));
    }

    #[test]
    fn seal_merge_drops_ghosts_the_chain_no_longer_confirms() {
        // a reorged-away height the stale workset still holds leaves the
        // candidate set — the chain face is the authority, not a supplement;
        // the claim stays chain-counted so the node's count gate matches by
        // construction
        let ghosted = vec![e(10, 0xaa), e(11, 0x11), e(12, 0xcc)];
        let pairs = vec![e(10, 0xaa), e(12, 0xcc)];
        match merge_seal_candidates(&ghosted, &pairs, &[], 10, 12) {
            SealMerge::Rebuilt(merged) => assert_eq!(
                merged,
                vec![e(10, 0xaa), e(12, 0xcc)],
                "the ghost height is dropped, the claim stays chain-counted"
            ),
            other => panic!("expected Rebuilt, got {other:?}"),
        }
        // the extreme face: the chain confirms nothing in range — the empty
        // candidate set is the caller's refusal case, never a build input
        let wide = vec![e(10, 0xaa), e(12, 0xcc)];
        match merge_seal_candidates(&wide, &[], &[], 10, 12) {
            SealMerge::Rebuilt(merged) => assert!(
                merged.is_empty(),
                "an empty chain face yields an empty candidate set"
            ),
            other => panic!("expected Rebuilt(empty), got {other:?}"),
        }
    }
}

#[cfg(test)]
mod fwd_serialization_tests {
    use super::*;

    #[test]
    fn funding_payments_serialize_behind_the_in_flight_tx() {
        assert!(fwd_may_send(None), "an idle queue may pay the next round");
        assert!(
            !fwd_may_send(Some(199)),
            "a second payment waits for the first to confirm"
        );
    }

    #[test]
    fn ack_timeout_bounds_a_desynced_report() {
        let now = std::time::Instant::now();
        let fresh = now - std::time::Duration::from_secs(FWD_ACK_TIMEOUT_S - 1);
        let stale = now - std::time::Duration::from_secs(FWD_ACK_TIMEOUT_S + 1);
        assert!(!fwd_ack_overdue(fresh, now, FWD_ACK_TIMEOUT_S));
        assert!(fwd_ack_overdue(stale, now, FWD_ACK_TIMEOUT_S));
    }

    #[test]
    fn blocked_state_lines_change_immediately_and_steady_states_throttle() {
        let now = std::time::Instant::now();
        let last = (
            "in-flight-199".to_string(),
            now - std::time::Duration::from_secs(5),
        );
        // a state change must log at once
        assert!(fwd_blocked_note_due(
            Some(&last),
            "in-flight-200",
            now,
            FWD_STATE_NOTE_S
        ));
        // the same state inside the window stays quiet
        assert!(!fwd_blocked_note_due(
            Some(&last),
            "in-flight-199",
            now,
            FWD_STATE_NOTE_S
        ));
        // past the window it repeats
        assert!(fwd_blocked_note_due(
            Some(&last),
            "in-flight-199",
            now + std::time::Duration::from_secs(FWD_STATE_NOTE_S),
            FWD_STATE_NOTE_S
        ));
        // no prior state always logs
        assert!(fwd_blocked_note_due(None, "any", now, FWD_STATE_NOTE_S));
    }

    #[test]
    fn in_flight_refusals_never_arm_the_latch_but_real_faults_do() {
        // Escrow/seal lag can hold a legitimate payment unmined far past
        // any local give-up (the 900s escalation killed the forwarder on a
        // tx that mined minutes later). Only a named real fault may count
        // toward the five-strike latch; the pool's deadline answer arrives
        // as a terminal state and is discarded without a strike.
        assert!(!fwd_refusal_counts(true));
        assert!(fwd_refusal_counts(false));
    }

    /// The root cause of the phantom second payment: the same nonce and
    /// payload produce the same tx id (deterministic ML-DSA-87 signature),
    /// so a second round's payment before the first confirms is not a second
    /// funding at all.
    #[test]
    fn same_nonce_and_payload_is_the_same_transaction() {
        let (sk, pk) = tnet_core::keys::keypair_from_seed(&[0x42u8; 32]);
        let to = tnet_core::v03::addr_bytes_of_pk(&pk);
        let t1 = fwd_tx::batch_send(&sk, &pk, &to, 35, 7, 0, None).expect("tx");
        let t2 = fwd_tx::batch_send(&sk, &pk, &to, 35, 7, 0, None).expect("tx");
        assert_eq!(
            tnet_core::v03::tx_id_v03(&t1).unwrap(),
            tnet_core::v03::tx_id_v03(&t2).unwrap(),
            "same nonce + payload must be one tx id"
        );
    }

    /// The miner's self-contained builder must produce BYTE-IDENTICAL
    /// transactions to the sdk's builder face — two implementations of one
    /// recipe, or a forward built by one would price/encode differently
    /// than the other documents. Sampled across witness/no-witness, fee
    /// zero and nonzero.
    #[test]
    fn forward_builder_matches_sdk_bytes() {
        let (sk, pk) = tnet_core::keys::keypair_from_seed(&[0x5a; 32]);
        let to = tnet_core::v03::addr_bytes_of_pk(&pk);
        for &(amount, fee, nonce, with_witness) in &[
            (35u64, 7u64, 0u64, false),
            (100_000, 50_000, 1, false),
            (1, 0, 2, false),
            (35, 7, 3, true),
        ] {
            let witness = if with_witness { Some(pk.as_slice()) } else { None };
            let ops = [vidi_sdk::BatchOp::Send { to, amount }];
            let sdk_tx = vidi_sdk::TxBuilder::batch_v03_with_fee(
                &sk,
                &pk,
                &ops,
                fee,
                nonce,
                witness,
            )
            .expect("sdk tx");
            let miner_tx =
                fwd_tx::batch_send(&sk, &pk, &to, amount, fee, nonce, witness).expect("miner tx");
            assert_eq!(
                tnet_core::v03::encode_tx_v03(&sdk_tx).unwrap(),
                tnet_core::v03::encode_tx_v03(&miner_tx).unwrap(),
                "forward tx bytes diverge (amount={amount}, fee={fee}, nonce={nonce}, witness={with_witness})"
            );
        }
    }

    /// The pricing face too: same status body, same probe shape, the two
    /// implementations must quote the identical fee and stamp it into the
    /// tx identically.
    #[test]
    fn forward_pricing_matches_sdk() {
        let (sk, pk) = tnet_core::keys::keypair_from_seed(&[0x5b; 32]);
        let to = tnet_core::v03::addr_bytes_of_pk(&pk);
        let status: serde_json::Value = serde_json::json!({
            "status": { "base_fee": 12, "base_fee_next": 15 }
        });
        for &(amount, nonce, with_witness) in &[(35u64, 0u64, false), (1_000, 1, true)] {
            let witness = if with_witness { Some(pk.as_slice()) } else { None };
            let ops = [vidi_sdk::BatchOp::Send { to, amount }];
            let mut sdk_probe = vidi_sdk::TxBuilder::batch_v03(&sk, &pk, &ops, nonce, witness)
                .expect("sdk probe");
            let sdk_fee = vidi_sdk::TxBuilder::fee_from_status(&status, &mut sdk_probe, 2)
                .expect("sdk fee");
            let mut miner_probe = fwd_tx::batch_send(&sk, &pk, &to, amount, 0, nonce, witness)
                .expect("miner probe");
            let miner_fee = fwd_tx::fee_from_status(&status, &mut miner_probe, 2)
                .expect("miner fee");
            assert_eq!(sdk_fee, miner_fee, "fee quote diverged (amount={amount})");
            assert_eq!(sdk_probe.fee, miner_probe.fee, "probe fee field diverged");
            assert_eq!(
                tnet_core::v03::encode_tx_v03(&sdk_probe).unwrap(),
                tnet_core::v03::encode_tx_v03(&miner_probe).unwrap(),
                "priced probe bytes diverged (amount={amount})"
            );
        }
    }
}

/// the atomic rewrite must keep the line format
/// byte-identical (old readers / manual inspection) and leave no tmp residue.
#[cfg(test)]
mod mined_log_tests {
    use super::*;

    #[test]
    fn rewrite_mined_log_is_atomic_and_format_stable() {
        let dir = std::env::temp_dir().join(format!(
            "vidi_mined_rewrite_{}",
            std::process::id()
        ));
        std::fs::create_dir_all(&dir).expect("temp dir");
        let path = dir.join("mined_blocks.jsonl");
        let _ = std::fs::remove_file(&path);

        let mined = [
            (1u64, "aa".to_string()),
            (2u64, "bb".to_string()),
            (7u64, "cc".to_string()),
        ];
        rewrite_mined_log(&path, &mined);

        // byte-identical line format (the earlier truncate-rewrite wrote the same)
        let got = std::fs::read_to_string(&path).expect("read back");
        let expected = "{\"h\":1,\"hash\":\"aa\",\"sealed\":false}\n\
                        {\"h\":2,\"hash\":\"bb\",\"sealed\":false}\n\
                        {\"h\":7,\"hash\":\"cc\",\"sealed\":false}\n";
        assert_eq!(got, expected, "rewrite line format must stay byte-identical");

        // atomic replace: no tmp residue after a completed rewrite
        assert!(
            !path.with_extension("jsonl.tmp").exists(),
            "no tmp residue allowed after rewrite"
        );

        // the ONLINE path always renames OVER an existing file (Windows
        // MoveFileExW REPLACE_EXISTING, which fails if another handle holds
        // the target): rewrite again with different content and pin that the
        // replace fully succeeds and stays clean
        rewrite_mined_log(
            &path,
            &[(9u64, "dd".to_string()), (11u64, "ee".to_string())],
        );
        let got2 = std::fs::read_to_string(&path).expect("read back after overwrite");
        let expected2 = "{\"h\":9,\"hash\":\"dd\",\"sealed\":false}\n\
                         {\"h\":11,\"hash\":\"ee\",\"sealed\":false}\n";
        assert_eq!(
            got2, expected2,
            "second rewrite must fully replace the existing file's content"
        );
        assert!(
            !path.with_extension("jsonl.tmp").exists(),
            "no tmp residue after an overwrite rewrite"
        );

        // compaction-to-empty semantics kept (seal-refused drop path relies on it)
        rewrite_mined_log(&path, &[]);
        assert_eq!(
            std::fs::read_to_string(&path).unwrap(),
            "",
            "empty rewrite must produce an empty file"
        );

        let _ = std::fs::remove_dir_all(&dir);
    }
}

#[cfg(test)]
mod vouch_echo_tests {
    use super::*;

    /// the miner's vouches_echo parse at the SHIPPED gate — a real signed
    /// face round trips (decode + hex passthrough, exact FULL equality: the
    /// byte-identity pin — the fixed-4756 decode path is judgment-for-
    /// judgment the pre-batch miner's), a MISSING field is an empty body
    /// (byte-compatible with pre-vouch templates), and any malformed entry
    /// fails the round fail-closed.
    #[test]
    fn vouches_of_template_parses_defaults_and_refuses() {
        // a real signed vouch face (ML-DSA-87 keypair, DOMAIN_VOUCH message)
        let (sk, pk) = tnet_core::keys::keypair_from_seed(&[0x5Au8; 32]);
        let mut v = tnet_core::v03::VouchV03 {
            signer: tnet_core::v03::addr_bytes_of_pk(&pk),
            block_hash: [7; 32],
            // the work claim rides the signature, so the round-trip face
            // carries deterministic zero work fields (this fixture proves
            // the echo parse, not the work gate)
            work_nonce: [0u8; 32],
            work_logits: [0u8; 32],
            sig: vec![],
        };
        tnet_core::v03::sign_vouch(&sk, &pk, &mut v).expect("vouch sign");
        let face_hex = hexs(&tnet_core::v03::encode_vouch_v03(&v).expect("encode"));

        // one valid entry: decodes, hex passthrough intact
        let t = serde_json::json!({"vouches_echo": [face_hex.as_str()]});
        let (vouches, hex) = vouches_of_template(&t, 0).expect("parse");
        assert_eq!(vouches.len(), 1);
        assert_eq!(
            vouches[0],
            tnet_core::v03::VouchEntryV03::Full(v),
            "decoded entry matches the signed original, FULL form"
        );
        assert_eq!(hex, vec![face_hex.clone()]);

        // missing field (pre-vouch template): empty, no error
        let (vouches, hex) = vouches_of_template(&serde_json::json!({}), 0).expect("parse");
        assert!(vouches.is_empty() && hex.is_empty(), "missing field == empty body");

        // explicit empty array: same
        let (vouches, hex) =
            vouches_of_template(&serde_json::json!({"vouches_echo": []}), 0).expect("parse");
        assert!(vouches.is_empty() && hex.is_empty());

        // malformed entry (bad hex): fail-closed for the round
        assert!(vouches_of_template(&serde_json::json!({"vouches_echo": ["zz"]}), 0).is_err());
        // right length +1, wrong shape (length outside {97, 4756}): fail-closed
        let short = &face_hex[..face_hex.len() - 2];
        assert!(
            vouches_of_template(&serde_json::json!({"vouches_echo": [short]}), 0).is_err(),
            "a truncated face must fail the round"
        );
        // a non-string entry: fail-closed
        assert!(vouches_of_template(&serde_json::json!({"vouches_echo": [1]}), 0).is_err());
        // an echo beyond the body's physical ceiling: fail-closed (typed —
        // never the assembler's expect)
        let many = serde_json::json!({
            "vouches_echo": std::iter::repeat(face_hex.as_str())
                .take(tnet_core::v03::MAX_VOUCHES + 1)
                .collect::<Vec<_>>()
        });
        let err = vouches_of_template(&many, 0).unwrap_err();
        assert!(
            err.contains("exceeds MAX_VOUCHES"),
            "echo ceiling refusal: {err}"
        );
    }

    /// the DUAL-FORM echo (B5 FIX-B): at a batch-active height a template
    /// carrying mixed FULL/REF entries parses both forms (exact fields), a
    /// refs-only echo yields zero producer-visible FULL claims (the node is
    /// saying "already tabled" — the producer learns that from its own
    /// submit bookkeeping, never from the echo), and a REF at a batch-
    /// inactive height is a typed round skip — the same judgment the body
    /// encoder makes (so the shipped wrapper, gate None, refuses a REF at
    /// every height: pinned dormant).
    #[test]
    fn vouches_of_template_dual_form_ref_echo() {
        // a real signed FULL face + the 97B REF the node would echo for an
        // already-tabled claim (signer(33) || anchor_hash(32) || digest(32))
        let (sk, pk) = tnet_core::keys::keypair_from_seed(&[0x5Bu8; 32]);
        let mut v = tnet_core::v03::VouchV03 {
            signer: tnet_core::v03::addr_bytes_of_pk(&pk),
            block_hash: [9; 32],
            work_nonce: [0u8; 32],
            work_logits: [0u8; 32],
            sig: vec![],
        };
        tnet_core::v03::sign_vouch(&sk, &pk, &mut v).expect("vouch sign");
        let full_hex = hexs(&tnet_core::v03::encode_vouch_v03(&v).expect("encode"));
        let r = tnet_core::v03::VouchRefV03 {
            signer: v.signer,
            anchor_hash: v.block_hash,
            claim_digest: tnet_core::v03::claim_digest_of_full(&v),
        };
        let ref_hex = hexs(&tnet_core::v03::vouch_ref_face_bytes(&r));
        assert_eq!(ref_hex.len(), 97 * 2, "a REF echo face is exactly 97 bytes");

        // mixed Full/Ref at a batch-active height (injected seam): both forms
        let t = serde_json::json!({"vouches_echo": [full_hex.as_str(), ref_hex.as_str()]});
        let (entries, hex) = vouches_of_template_from(&t, 2500, Some(2500)).expect("parse");
        assert_eq!(
            entries,
            vec![
                tnet_core::v03::VouchEntryV03::Full(v.clone()),
                tnet_core::v03::VouchEntryV03::Ref(r.clone()),
            ],
            "mixed echo parses in body order, both forms exact"
        );
        assert_eq!(hex, vec![full_hex.clone(), ref_hex.clone()]);

        // refs-only echo: zero producer-visible FULL claims
        let t = serde_json::json!({"vouches_echo": [ref_hex.as_str()]});
        let (entries, hex) = vouches_of_template_from(&t, 2500, Some(2500)).expect("parse");
        assert_eq!(entries.len(), 1);
        assert_eq!(hex, vec![ref_hex.clone()]);
        assert!(
            entries
                .iter()
                .all(|e| matches!(e, tnet_core::v03::VouchEntryV03::Ref(_))),
            "a refs-only echo yields zero producer-visible FULL claims"
        );

        // a REF echo below the batch activation height: typed round skip —
        // the injected seam refuses at its own shut height, and the SHIPPED
        // wrapper (fired at 300) refuses below 300
        let t = serde_json::json!({"vouches_echo": [ref_hex.as_str()]});
        let err = vouches_of_template_from(&t, 2499, Some(2500)).unwrap_err();
        assert!(
            err.contains("ref-form vouch echo is fail-closed"),
            "inactive-height ref refusal: {err}"
        );
        for h in [0u64, 299] {
            assert!(
                vouches_of_template(&t, h).is_err(),
                "below the fired gate a REF echo is refused at h={h}"
            );
        }
        for h in [300u64, 2500, u64::MAX] {
            let (entries, hex) =
                vouches_of_template(&t, h).expect("the fired gate parses a REF echo");
            assert_eq!(entries.len(), 1);
            assert_eq!(hex, vec![ref_hex.clone()]);
        }
        // a REF inside a MIXED echo fails the round at an inactive height too
        let t = serde_json::json!({"vouches_echo": [full_hex.as_str(), ref_hex.as_str()]});
        assert!(
            vouches_of_template(&t, 0).is_err(),
            "a mixed echo with a REF is fail-closed below the batch gate"
        );
    }
}

#[cfg(test)]
mod bits_fix_tests {
    use super::{classify_attempt, interim_path_allowed, require_template_bits};

    // S2-a pin 1: the sentinel holds the protocol domain — and, regression
    // pin, deliberately NOT a fake ">= START_BITS" monotonicity: bits 1-3
    // are legitimate retargeted difficulty (lib.rs clamps at BITS_MIN=2 in
    // v1, at 1 in v2) and must mine, not panic. The frozen-constant asserts
    // anchor the domain arithmetic to genesis facts; if the protocol ever
    // re-bases them, this test is the tripwire.
    #[test]
    fn template_bits_sentinel_holds_the_protocol_domain_not_a_monotonicity_myth() {
        assert_eq!(tnet_core::START_BITS, 4);
        assert_eq!(tnet_core::BITS_MIN, 2);
        assert_eq!(tnet_core::BITS_MAX, 24);
        assert_eq!(tnet_core::EPOCH2_BLOCKS, 30);
        for b in [1u8, 2, 3, 4, 12, 24] {
            assert_eq!(require_template_bits(b), b, "bits {b} is protocol-legal");
        }
    }

    #[test]
    #[should_panic(expected = "outside the protocol domain")]
    fn template_bits_zero_is_refused() {
        require_template_bits(0);
    }

    #[test]
    #[should_panic(expected = "outside the protocol domain")]
    fn template_bits_above_the_ceiling_is_refused() {
        require_template_bits(25);
    }

    // S2-a pin 8: the interim window is tip < EPOCH2_BLOCKS minus the
    // state_root heights (h % 50 == 0); h=30 itself — the strict
    // bound — and every %50 height refuse.
    #[test]
    fn interim_window_is_epoch1_strict() {
        assert!(interim_path_allowed(1));
        assert!(interim_path_allowed(29));
        assert!(
            !interim_path_allowed(30),
            "h=30 is past the strict tip < EPOCH2_BLOCKS bound"
        );
        assert!(!interim_path_allowed(31));
        assert!(!interim_path_allowed(50), "state_root height needs a template");
        assert!(!interim_path_allowed(100));
    }

    // Discriminator (dual-pin skeleton): a share-level digest credits a share
    // and never a hit; a hit-level digest is both (the share rides the hit
    // — mined blocks still count as window work); the hostile clamp pins
    // the share test into [1, tbits]; solo (None) never produces a share.
    #[test]
    fn share_hit_discriminator_separates_the_two_targets() {
        // 0x1f… = 3 leading zero bits
        let three = "1fffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffff";
        // 0x0f… = 4 leading zero bits
        let four = "0fffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffff";
        // 0xff… = 0 leading zero bits
        let none = "ffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffff";

        // share-level (3 ≥ 2) but below the hit test (3 < 4): a share, and
        // the hit path must stay silent — no assemble, no submit
        assert_eq!(classify_attempt(three, 4, Some(2)), (false, true));
        // hit-level digest: both targets met
        assert_eq!(classify_attempt(four, 4, Some(4)), (true, true));
        // hostile pool pushes the share test above tbits (9 > 4): clamped
        // down — the share test follows the hit difficulty, not the pool's
        // number (hit-level work cannot be hidden inside mere shares)
        assert_eq!(classify_attempt(four, 4, Some(9)), (true, true));
        // hostile pool pushes the share test to 0: clamped to 1 — a digest
        // with no leading zeros is NOT a share (no flood valve)
        assert_eq!(classify_attempt(none, 4, Some(0)), (false, false));
        // solo: no share target exists; the hit test acts alone — exactly
        // the pre-pool loop
        assert_eq!(classify_attempt(four, 4, None), (true, false));
        assert_eq!(classify_attempt(three, 4, None), (false, false));
    }

    // Fix ① regression anchor, expressed on the pure face: the difficulty
    // argument flows from the assembled template (params.bits), so a
    // retargeted 12-bit template tests at 12 — the old START_BITS constant
    // would have passed this digest and the node would have rejected it.
    #[test]
    fn retargeted_template_tests_at_its_own_bits() {
        // 8 leading zero bits: passes bits<=8, fails bits=12
        let eight = "00ffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffff";
        assert!(!classify_attempt(eight, 12, None).0);
        assert!(classify_attempt(eight, 8, None).0);
        assert!(classify_attempt(eight, 4, None).0);
    }
}

// ---- S2-b pins (loop-side core faces; pin 10 = the live GPU smoke, its
// evidence archived in the tech-verification logs) ---------------------------
mod pool_client_pins {
    // the plain (non-test) build strips the #[test] bodies before
    // resolution, so this glob looks unused to the plain-face lint; the test
    // face resolves its super items through it (deleting it breaks the
    // cargo-test compile with E0425 on the pin helpers).
    #[allow(unused_imports)]
    use super::*;

    /// Pin 5 (miner side, dispatcher pin): the margin is frozen at the
    /// pool's POOL_FWD_FEE_ALLOWANCE default (the pool bin pins the same
    /// literal — one value on both sides), the amount identity is exact
    /// (the round's 70% coinbase minus the priced fee), and a fee reaching
    /// the margin refuses: forwarding below the pool floor is dead money.
    #[test]
    fn fwd_margin_matches_the_pool_allowance_and_the_amount_identity_holds() {
        assert_eq!(FWD_FEE_MARGIN, 2_000_000);
        assert_eq!(fwd_amount_for(1_000_000_000, 25_000), Some(999_975_000));
        assert_eq!(fwd_amount_for(1_000_000_000, FWD_FEE_MARGIN), None);
        assert_eq!(fwd_amount_for(1_000_000_000, FWD_FEE_MARGIN + 1), None);
        let expected = 50_000_000u64;
        let fee = 25_000u64;
        let amount = fwd_amount_for(expected, fee).unwrap();
        assert_eq!(amount + fee, expected);
        assert!(amount >= expected - FWD_FEE_MARGIN);
    }

    /// Pin 3: the spotcheck preimage byte order is the pool bin's
    /// route_spotcheck, verbatim (DOM ‖ id ‖ seed ‖ nonce_le ‖ height_le ‖
    /// toks ‖ logits) — a real signature binds exactly this byte string,
    /// and any single flipped byte breaks verification.
    #[test]
    fn spotcheck_preimage_is_the_pool_order_and_a_signature_binds_it() {
        let p = spotcheck_preimage("ab12cd34", "aa01", 7, 42, "[1,2,3]", "d4c0");
        let dom = b"vidi/pool/v0.4/spotcheck";
        assert_eq!(&p[..dom.len()], &dom[..]);
        let rest = &p[dom.len()..];
        let mut off = 0usize;
        assert_eq!(&rest[off..off + 8], &b"ab12cd34"[..]);
        off += 8;
        assert_eq!(&rest[off..off + 4], &b"aa01"[..]);
        off += 4;
        assert_eq!(&rest[off..off + 8], &7u64.to_le_bytes()[..]);
        off += 8;
        assert_eq!(&rest[off..off + 8], &42u64.to_le_bytes()[..]);
        off += 8;
        assert_eq!(&rest[off..], &b"[1,2,3]d4c0"[..]);
        let seed32 = [0x5au8; 32];
        let (sk, pk) = tnet_core::keys::keypair_from_seed(&seed32);
        let sig = tnet_core::keys::sign(&sk, &p).unwrap();
        assert!(tnet_core::keys::verify(&pk, &p, &sig));
        let mut bad = p.clone();
        let last = bad.len() - 1;
        bad[last] ^= 0x01;
        assert!(!tnet_core::keys::verify(&pk, &bad, &sig));
    }

    /// Pin 4: the busy answer is the exact shape the pool's route_spotcheck
    /// reads (`sc["err"] == "busy"` — counted, never punished).
    #[test]
    fn busy_answer_is_what_the_pool_route_reads() {
        let v: serde_json::Value = serde_json::from_str(&spotcheck_busy_answer("zz9")).unwrap();
        assert_eq!(v["spotcheck"]["err"].as_str(), Some("busy"));
        assert_eq!(v["spotcheck"]["id"].as_str(), Some("zz9"));
    }

    /// Pin 7: degradation arithmetic — three strikes degrade, the lockout
    /// re-rings on the long clock, sub-strike retries are immediate.
    #[test]
    fn pool_degrades_after_three_strikes_and_backs_off() {
        assert!(!pool_degrades(0));
        assert!(!pool_degrades(2));
        assert!(pool_degrades(3));
        assert!(pool_degrades(4));
        assert_eq!(pool_backoff_secs(0), 0);
        assert_eq!(pool_backoff_secs(2), 0);
        assert_eq!(pool_backoff_secs(3), POOL_LOCKOUT_RETRY_S);
    }

    /// Pins 2+6 on the pool feed itself: a share target above the hit band
    /// clamps DOWN to the hit difficulty (shares can never be easier to
    /// fake than the hit the block is judged by), zero clamps to 1 (no
    /// flood valve), and share-level work credits without a hit submit.
    #[test]
    fn pool_share_target_stays_inside_the_hit_band() {
        let three = "1fffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffff";
        // hostile pool says 9 > tbits 4: clamped INTO the hit band — the
        // share test follows the hit difficulty, so 3-zero work no longer
        // credits (it was never going to be judged a share there)
        assert_eq!(classify_attempt(three, 4, Some(9)), (false, false));
        // the pool's normal band (2): share-level work credits, no hit submit
        assert_eq!(classify_attempt(three, 4, Some(2)), (false, true));
        // hostile pool says 0: clamped to 1 — junk is not a share
        assert_eq!(
            classify_attempt(
                "ffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffff",
                4,
                Some(0)
            ),
            (false, false)
        );
    }

    /// wire freeze: the three pool domains + the margin are literals here
    /// and in the pool bin (vidi-mine does not dep vidi-pool) — any
    /// divergence trips here before a handshake can lie.
    #[test]
    fn pool_wire_domains_are_frozen_literals() {
        assert_eq!(DOM_POOL_HELLO, &b"vidi/pool/v0.3/hello"[..]);
        assert_eq!(DOM_POOL_FWD_COMMIT, &b"vidi/pool/v0.4/fwdcommit"[..]);
        assert_eq!(DOM_POOL_SPOTCHECK, &b"vidi/pool/v0.4/spotcheck"[..]);
        assert_eq!(FWD_FEE_MARGIN, 2_000_000u64);
    }
}

#[cfg(test)]
mod node_dial_tls_tests {
    use super::*;
    use std::io::Write as _;

    /// E6 RPC TLS (C4): the miner's node-RPC dial face proven
    /// end-to-end — a real rustls server (the transport module's own
    /// server_face, the same face the node runs) accepts, and dial_node
    /// connects, pins, and roundtrips a JSON line through the NodeLink
    /// (the Read/Write plumbing every dial site rides). The handshake and
    /// pin-refusal faces themselves are module-proven by tnet-node's
    /// rpc_tls_tests (the same client_handshake); this proves the miner's
    /// own plumbing with the same module on both ends. The process-global
    /// TLS face is latched ON for this binary's whole test pass; the
    /// plaintext dial face keeps its production proof (the historical
    /// TcpStream::connect path, unchanged).
    #[test]
    fn dial_node_tls_roundtrip_through_pinned_link() {
        let dir = std::env::temp_dir().join(format!(
            "m8net-tls-dial-{}-{}",
            std::process::id(),
            std::time::SystemTime::now()
                .duration_since(std::time::UNIX_EPOCH)
                .unwrap()
                .as_nanos()
        ));
        std::fs::create_dir_all(&dir).expect("tls dial test dir");
        let face = tls::server_face(&dir).expect("tls: server face");
        let listener = std::net::TcpListener::bind("127.0.0.1:0").expect("tls: bind");
        let addr = listener.local_addr().expect("tls: local addr").to_string();

        // the server side: accept one conn, read one request line, answer one
        let server_cfg = face.config.clone();
        let peer = std::thread::spawn(move || {
            let (sock, _) = listener.accept().expect("tls: accept");
            let mut s = tls::server_handshake(sock, &server_cfg).expect("tls: server handshake");
            let mut line = String::new();
            read_line_capped(&mut std::io::BufReader::new(&mut s), &mut line)
                .expect("tls: server read");
            assert!(
                line.contains("\"tip\""),
                "server must read the tip request: {line:?}"
            );
            let _ = s.write_all(b"{\"tip\":{\"height\":7,\"hash\":\"ab\"}}\n");
            let _ = s.flush();
        });

        // the miner side: env face on, pin = the server cert's fingerprint
        std::env::set_var("TN_NODE_TLS", "1");
        std::env::set_var("TN_NODE_PIN", face.fingerprint.clone());
        let mut link = dial_node(&addr, None).expect("tls: dial_node");
        link.write_all(b"{\"tip\":null}\n").expect("tls: send");
        let mut r = std::io::BufReader::new(link);
        let mut line = String::new();
        read_line_capped(&mut r, &mut line).expect("tls: read");
        assert!(
            line.contains("\"height\":7"),
            "tip answer must roundtrip through the pinned link: {line:?}"
        );
        peer.join().expect("tls: server thread");

        let _ = std::fs::remove_dir_all(&dir);
    }
}

#[cfg(test)]
mod hitr_gate_tests {
    use super::hitr_gate;

    #[test]
    fn hashless_forwarded_ack_takes_the_local_hash() {
        // a follower's forwarded ack (old node face): ok:true, no hash —
        // the hit records with the local hash and reconciles at the tip
        let (bh, ack) = hitr_gate("", true, "abcd1234").expect("forwarded ack must pass");
        assert_eq!(bh, "abcd1234");
        assert!(ack, "hashless forwarded ack is flagged for the log marker");
    }

    #[test]
    fn echoed_hash_must_match_the_local_hash() {
        let (bh, ack) = hitr_gate("abcd1234", false, "abcd1234").expect("matching echo passes");
        assert_eq!(bh, "abcd1234");
        assert!(!ack);
    }

    #[test]
    fn present_but_different_hash_is_fatal_on_any_face() {
        assert!(hitr_gate("deadbeef", false, "abcd1234").is_err());
        assert!(
            hitr_gate("deadbeef", true, "abcd1234").is_err(),
            "a wrong hash is corruption even on the forwarded face"
        );
    }

    #[test]
    fn hashless_without_forwarded_is_an_unknown_face_fatal() {
        assert!(hitr_gate("", false, "abcd1234").is_err());
    }
}

#[cfg(test)]
mod auto_claim_tests {
    // L-01 batch B: the opt-in escrow auto-claim faces. The decision faces
    // (mode parse, claim-by line, sealing-coverage suppression, accept plan,
    // acct decode, claim grouping) are pure and pinned exactly; the CLAIM
    // path is driven end-to-end against a stub node answering the four
    // faces the pass consumes (tip -> mine -> seal), and the pooled face is
    // decoded back and checked as the seal the miner intended.
    use super::{
        auto_claim_accept_plan, auto_claim_mode_parse, claim_by_height, claim_by_line,
        escrow_claim_pass_with, escrow_face_decode, group_claim_heights,
        hit_entry_sealing_covered, AutoClaimPlan, EscrowFace,
    };

    #[test]
    fn l01_default_off_when_env_unset_or_zero() {
        assert_eq!(auto_claim_mode_parse(None), Ok(0));
        assert_eq!(auto_claim_mode_parse(Some(String::new())), Ok(0));
        assert_eq!(auto_claim_mode_parse(Some("0".into())), Ok(0));
        // mode 0 prints nothing, claims nothing, probes nothing: the plan
        // is the all-silent face for every accept shape
        let queue = vec![(vec![String::new()], 10u64, 20u64)];
        let esc = EscrowFace {
            entries: 7,
            list: Some(vec![(10, 50)]),
        };
        for esc in [None, Some(&esc)] {
            let plan = auto_claim_accept_plan(30, 0, 3, 16, &queue, esc);
            assert_eq!(
                plan,
                AutoClaimPlan {
                    claim_by: None,
                    pending: None,
                    claim: false
                }
            );
        }
    }

    #[test]
    fn l01_junk_mode_fails_loud_typed() {
        assert!(auto_claim_mode_parse(Some("3".into())).is_err());
        assert!(auto_claim_mode_parse(Some("banana".into())).is_err());
        assert!(auto_claim_mode_parse(Some("-1".into())).is_err());
    }

    #[test]
    fn l01_claim_by_line_fires_with_the_exact_height() {
        // the documented face: credited at h -> expires at h + ESCROW_WINDOW
        assert_eq!(
            claim_by_line(1000),
            "M8NET claim-by: this block's escrow entry expires at block height 1064 (ESCROW_WINDOW=64); run vidi-wallet claim if TN_SEAL_TRIGGER hasn't sealed it yet"
        );
        assert_eq!(claim_by_height(0), 64);
        assert_eq!(claim_by_height(u64::MAX), u64::MAX, "saturating, never panics");
    }

    #[test]
    fn l01_claim_by_suppressed_when_auto_sealing_covers_the_entry() {
        // queue empty + workset at the trigger: the trigger block fires in
        // this same loop pass and seals the whole workset
        assert!(hit_entry_sealing_covered(30, 1, 16, 16, &[]));
        assert!(!hit_entry_sealing_covered(30, 1, 15, 16, &[]));
        // an in-flight queued seal covers exactly its own range: inside is
        // covered, above it (the fresh entry) is NOT — the trigger cannot
        // fire while the queue holds, so the entry may burn unclaimed and
        // the warning must say so
        let queue = vec![(Vec::<String>::new(), 10u64, 20u64)];
        assert!(hit_entry_sealing_covered(15, 1, 3, 16, &queue));
        assert!(!hit_entry_sealing_covered(25, 1, 40, 16, &queue));
        // CLAIM mode: the trigger is disarmed, nothing but the claim path
        // covers the entry — never suppressed
        assert!(!hit_entry_sealing_covered(30, 2, 16, 16, &[]));
        assert!(!hit_entry_sealing_covered(15, 2, 3, 16, &queue));
    }

    #[test]
    fn l01_warn_mode_plan_prints_claim_by_and_pending_lines() {
        let esc = EscrowFace {
            entries: 3,
            list: Some(vec![(900, 50), (1000, 50), (1005, 50)]),
        };
        let plan = auto_claim_accept_plan(1005, 1, 2, 16, &[], Some(&esc));
        assert_eq!(
            plan.claim_by.as_deref(),
            Some(
                "M8NET claim-by: this block's escrow entry expires at block height 1069 (ESCROW_WINDOW=64); run vidi-wallet claim if TN_SEAL_TRIGGER hasn't sealed it yet"
            )
        );
        // the pending line counts the chain's outstanding entries and the
        // deadline is the OLDEST entry's burn height
        assert_eq!(
            plan.pending.as_deref(),
            Some("M8NET AUTO_CLAIM: 3 escrow entries pending; claim-by block 964; run vidi-wallet claim to seal")
        );
        assert!(!plan.claim);
        // trigger-met workset: the claim-by line is suppressed, the pending
        // line still tells the chain truth
        let plan = auto_claim_accept_plan(1005, 1, 16, 16, &[], Some(&esc));
        assert_eq!(plan.claim_by, None);
        assert!(plan.pending.is_some());
    }

    #[test]
    fn l01_claim_mode_plan_submits_and_suppresses_nothing() {
        let esc = EscrowFace {
            entries: 2,
            list: Some(vec![(900, 50), (1005, 50)]),
        };
        let plan = auto_claim_accept_plan(1005, 2, 2, 16, &[], Some(&esc));
        assert!(plan.claim);
        assert!(plan.claim_by.is_some());
        assert!(plan.pending.is_some());
        // nothing pending: no pending line, no claim — the claim-by line
        // still fires (the just-credited entry is visible on the acct face
        // only after the node's own accounting catches up)
        let esc0 = EscrowFace {
            entries: 0,
            list: Some(vec![]),
        };
        let plan = auto_claim_accept_plan(1005, 2, 0, 16, &[], Some(&esc0));
        assert!(plan.claim_by.is_some());
        assert_eq!(plan.pending, None);
        assert!(!plan.claim);
    }

    #[test]
    fn l01_pending_line_wording_when_the_node_has_no_escrow_list() {
        let esc = EscrowFace {
            entries: 4,
            list: None,
        };
        let plan = auto_claim_accept_plan(100, 1, 0, 16, &[], Some(&esc));
        assert_eq!(
            plan.pending.as_deref(),
            Some("M8NET AUTO_CLAIM: 4 escrow entries pending; claim-by block unknown (node carries no escrow_list face); run vidi-wallet claim to seal")
        );
        assert!(!plan.claim);
    }

    #[test]
    fn l01_escrow_face_decode_accepts_the_documented_shape_and_refuses_drift() {
        // entries vs list length disagree -> typed refusal (node bug; the
        // wallet's stance)
        let v: serde_json::Value = serde_json::from_str(
            r#"{"acct":{"escrow":120,"escrow_entries":3,"escrow_list":[[900,50],[1000,70]]}}"#,
        )
        .unwrap();
        assert!(escrow_face_decode(&v).is_err());
        let v: serde_json::Value = serde_json::from_str(
            r#"{"acct":{"escrow":120,"escrow_entries":2,"escrow_list":[[900,50],[1000,70]]}}"#,
        )
        .unwrap();
        let esc = escrow_face_decode(&v).expect("documented shape decodes");
        assert_eq!(esc.entries, 2);
        assert_eq!(esc.list, Some(vec![(900, 50), (1000, 70)]));
        // aggregate sum disagreement -> typed refusal
        let v: serde_json::Value = serde_json::from_str(
            r#"{"acct":{"escrow":999,"escrow_entries":2,"escrow_list":[[900,50],[1000,70]]}}"#,
        )
        .unwrap();
        assert!(escrow_face_decode(&v).is_err());
        // a node without the projection answers err -> typed refusal
        let v: serde_json::Value = serde_json::from_str(r#"{"err":"unknown rpc"}"#).unwrap();
        assert!(escrow_face_decode(&v).is_err());
        // junk list shape -> typed refusal
        let v: serde_json::Value = serde_json::from_str(
            r#"{"acct":{"escrow":50,"escrow_entries":1,"escrow_list":[[900]]}}"#,
        )
        .unwrap();
        assert!(escrow_face_decode(&v).is_err());
    }

    #[test]
    fn l01_group_claim_heights_splits_at_the_count_span_and_wall_caps() {
        // count cap: 33 contiguous claimable heights -> 32 + 1
        let hs: Vec<u64> = (900..933).collect();
        let g = group_claim_heights(&hs, &[]);
        assert_eq!(g.len(), 2);
        assert_eq!(g[0].len(), 32);
        assert_eq!(g[1], vec![932]);
        // span cap: span 64 fits one group, span 65 splits
        assert_eq!(group_claim_heights(&[900, 963], &[]).len(), 1);
        assert_eq!(group_claim_heights(&[900, 964], &[]).len(), 2);
        // wall: a sealed height strictly inside the span closes the group
        // before it (overlap gate)
        let g = group_claim_heights(&[900, 901, 903, 904], &[902]);
        assert_eq!(g, vec![vec![900, 901], vec![903, 904]]);
        // sealed heights outside all spans change nothing
        let g = group_claim_heights(&[900, 901], &[899, 905]);
        assert_eq!(g, vec![vec![900, 901]]);
    }

    /// Scripted transport faces for one claim pass (the A3 liveness
    /// injection precedent): tip answers, mine answers and the captured
    /// seal-submit calls, consumed in call order.
    struct ScriptedFaces {
        tips: Vec<Result<u64, String>>,
        mines: Vec<Result<(Vec<(u64, String)>, Option<Vec<u64>>), String>>,
        submitted: Vec<String>,
    }

    impl ScriptedFaces {
        fn run(
            &mut self,
            miner_addr: &[u8; 33],
            sk: &[u8],
            pk: &[u8],
            esc: &EscrowFace,
            last_claim: &mut Option<Vec<(u64, u64, usize)>>,
        ) -> usize {
            // disjoint borrows: each closure owns one script list
            let tips = &mut self.tips;
            let mines = &mut self.mines;
            let submitted = &mut self.submitted;
            escrow_claim_pass_with(
                "stub-not-dialed",
                miner_addr,
                sk,
                pk,
                esc,
                last_claim,
                &mut |_: &str| tips.remove(0),
                &mut |_: &str, _: &[u8; 33], _: u64, _: u64| mines.remove(0),
                &mut |_: &str, face: &str| {
                    submitted.push(face.to_string());
                    Ok((true, None))
                },
            )
        }
    }

    #[test]
    fn l01_claim_pass_builds_a_wall_guarded_seal_end_to_end() {
        // deterministic TEST key (fixed seed, no real key material — the
        // spawn-pin fixture discipline)
        let seed = [0x5Au8; 32];
        let (sk, pk) = tnet_core::keys::keypair_from_seed(&seed);
        let miner_addr = tnet_core::v03::addr_bytes_of_pk(&pk);
        // the chain face: one own-mined unsealed block at h=900, tip 905 —
        // the entry is strictly past, inside the window, and the wall is
        // empty, so the pass builds and submits one 1-leaf seal
        let block_hash = "ab".repeat(32);
        let mut fx = ScriptedFaces {
            tips: vec![Ok(905)],
            mines: vec![Ok((vec![(900, block_hash.clone())], Some(vec![])))],
            submitted: Vec::new(),
        };
        let esc = EscrowFace {
            entries: 1,
            list: Some(vec![(900, 50)]),
        };
        let mut last_claim = None;
        let submitted = fx.run(&miner_addr, &sk, &pk, &esc, &mut last_claim);
        assert_eq!(submitted, 1, "one seal submitted");
        assert_eq!(last_claim, Some(vec![(900u64, 900u64, 1usize)]));
        assert_eq!(fx.submitted.len(), 1, "tip and mine were probed, then one submit");
        // the submitted face decodes back as the intended seal: our key,
        // one leaf over exactly [900..=900]
        let face_hex = &fx.submitted[0];
        let wire = (0..face_hex.len())
            .step_by(2)
            .map(|i| u8::from_str_radix(&face_hex[i..i + 2], 16).expect("seal hex byte"))
            .collect::<Vec<u8>>();
        let seal = tnet_core::v03::decode_seal_v03(&wire).expect("seal face decodes");
        assert_eq!(seal.miner, miner_addr, "seal binds the miner address");
        assert_eq!((seal.first_height, seal.last_height, seal.count), (900, 900, 1));
        assert!(seal.carries_pk && seal.pk.as_deref() == Some(pk.as_slice()));
        assert_eq!(seal.sig.len(), 4627, "the ML-DSA-87 signature rode along");
    }

    #[test]
    fn l01_claim_pass_degrades_on_a_sealed_wall_and_dedups_the_session() {
        let seed = [0xA7u8; 32];
        let (sk, pk) = tnet_core::keys::keypair_from_seed(&seed);
        let miner_addr = tnet_core::v03::addr_bytes_of_pk(&pk);
        let block_hash = "cd".repeat(32);
        let esc = EscrowFace {
            entries: 1,
            list: Some(vec![(900, 50)]),
        };
        // the wall covers h=900 already: the pass refuses (the escrow entry
        // inside the sealed wall is node-face corruption) and submits nothing
        let mut fx = ScriptedFaces {
            tips: vec![Ok(905)],
            mines: vec![Ok((vec![(900, block_hash.clone())], Some(vec![900])))],
            submitted: Vec::new(),
        };
        let mut last_claim = None;
        let submitted = fx.run(&miner_addr, &sk, &pk, &esc, &mut last_claim);
        assert_eq!(submitted, 0, "walled pass submits nothing");
        assert_eq!(last_claim, None);
        assert!(fx.submitted.is_empty());

        // a clean pass followed by an identical face set: the second pass
        // skips the submit (the identical seal is already pooled) — the
        // session dedup key fires after the mine face
        let mut fx = ScriptedFaces {
            tips: vec![Ok(905), Ok(905)],
            mines: vec![
                Ok((vec![(900, block_hash.clone())], Some(vec![]))),
                Ok((vec![(900, block_hash.clone())], Some(vec![]))),
            ],
            submitted: Vec::new(),
        };
        let mut last_claim = None;
        let submitted = fx.run(&miner_addr, &sk, &pk, &esc, &mut last_claim);
        assert_eq!(submitted, 1);
        let submitted = fx.run(&miner_addr, &sk, &pk, &esc, &mut last_claim);
        assert_eq!(submitted, 0, "identical face set is skipped, not re-submitted");
        assert_eq!(fx.submitted.len(), 1, "pass 1 submits, pass 2 touches nothing");
    }
}

/// A3 liveness pins for the vouch producer and the vouch-bearing verdict
/// job: the wedge watchdog is fed at every extra forward and at every
/// grind forward, the STOP sentinel breaks a long grind with the drain
/// loop's graceful-exit semantics (nothing submitted, tip unmarked), and
/// only a node-accepted submit marks a tip vouched.
#[cfg(test)]
mod vouch_producer_liveness_tests {
    use super::*;

    /// A deterministic never-hitting forward output: the fixture is
    /// verified at test time, so the pins cannot flake on a digest
    /// accident.
    fn miss_fixture() -> (Vec<i64>, String) {
        let toks = vec![1i64];
        let ld = "00".repeat(32);
        assert!(!tnet_core::validate::check_target_v2(
            &tnet_core::validate::pow_digest_of(&toks, &ld),
            tnet_core::v03::VOUCH_TARGET_BITS,
        ), "test fixture must be a miss");
        (toks, ld)
    }

    // (a) the verdict answer path: one beat per extra forward, strictly
    // after each forward completes, in request order.
    #[test]
    fn beat_fires_after_each_extra_forward_in_order() {
        let events = std::cell::RefCell::new(Vec::<&'static str>::new());
        let seeds: Vec<[u8; 32]> = vec![[1u8; 32], [2u8; 32], [3u8; 32]];
        let out = extra_forward_answers_with_beats(
            &seeds,
            |s| {
                events.borrow_mut().push("fwd");
                *s
            },
            || events.borrow_mut().push("beat"),
        );
        assert_eq!(out, seeds, "answers come back per seed, in request order");
        assert_eq!(
            events.into_inner(),
            vec!["fwd", "beat", "fwd", "beat", "fwd", "beat"],
            "one beat per extra forward, strictly after each forward completes"
        );
    }

    // (a) a legacy request (empty extra_seeds) runs no forward and stamps
    // nothing — the pre-activation byte path stays silent.
    #[test]
    fn no_extra_seeds_runs_no_forward_and_no_beat() {
        let events = std::cell::RefCell::new(Vec::<&'static str>::new());
        let out = extra_forward_answers_with_beats(
            &[],
            |_s| {
                events.borrow_mut().push("fwd");
                [0u8; 32]
            },
            || events.borrow_mut().push("beat"),
        );
        assert!(out.is_empty());
        assert!(
            events.into_inner().is_empty(),
            "a legacy request adds no forward and no stamp"
        );
    }

    // (b) the STOP sentinel breaks the grind at an iteration boundary, far
    // before the 4096 cap, with nothing to submit.
    #[test]
    fn stop_sentinel_breaks_the_grind_before_the_cap() {
        let (miss_toks, miss_ld) = miss_fixture();
        let forwards = std::cell::Cell::new(0u32);
        let stop_calls = std::cell::Cell::new(0u32);
        let (claim, next_nonce) = grind_vouch_work(
            &[7u8; 32],
            &[9u8; 33],
            100,
            b"",
            || {
                let c = stop_calls.get() + 1;
                stop_calls.set(c);
                c > 3 // the sentinel appears after three clean iterations
            },
            || false,
            |_ps, _dr, _prompt| {
                forwards.set(forwards.get() + 1);
                Ok((miss_toks.clone(), miss_ld.clone()))
            },
            || {},
        );
        assert_eq!(
            forwards.get(), 3,
            "the grind stops at the STOP boundary, far before the 4096 cap"
        );
        assert_eq!(
            stop_calls.get(), 4,
            "the sentinel is probed at every iteration boundary"
        );
        assert!(claim.is_none(), "an interrupted tick claims nothing to submit");
        assert_eq!(next_nonce, 103, "resume from the nonce after the completed misses");
    }

    // (b) every grind forward is followed by a wedge beat: a miss streak
    // chaining 4096 forwards cannot run silent past the watchdog.
    #[test]
    fn grind_feeds_the_wedge_beat_after_each_forward() {
        let (miss_toks, miss_ld) = miss_fixture();
        let events = std::cell::RefCell::new(Vec::<&'static str>::new());
        let (claim, next_nonce) = grind_vouch_work(
            &[7u8; 32],
            &[9u8; 33],
            0,
            b"",
            || false,
            || false,
            |_ps, _dr, _prompt| {
                events.borrow_mut().push("fwd");
                Ok((miss_toks.clone(), miss_ld.clone()))
            },
            || events.borrow_mut().push("beat"),
        );
        let log = events.into_inner();
        assert_eq!(log.len(), 8192, "one forward and one beat per iteration to the cap");
        for (i, e) in log.iter().enumerate() {
            let want = if i % 2 == 0 { "fwd" } else { "beat" };
            assert_eq!(e, &want, "strict forward-then-beat alternation at {i}");
        }
        assert!(claim.is_none(), "a full miss sweep claims nothing");
        assert_eq!(next_nonce, 4096, "every miss advances the monotonic nonce");
    }

    // the derived watchdog budget (watchdog repair, design 39 Option C): the
    // shipped M8NET_WATCHDOG_SECS window IS the per-unit bound — at in-flight
    // 0 or 1 the budget is byte-identical to the shipped 660s (wedge
    // detection latency does not move), a stamp-less 1+17 verdict burst
    // scales the window with the real workload instead of false-killing
    // healthy committee legs, the env floor holds at every depth, and the
    // multiply saturates rather than panicking the supervisor thread.
    #[test]
    fn watchdog_budget_is_the_unit_bound_scaled_by_in_flight() {
        assert_eq!(watchdog_budget_secs(660, 0), 660, "idle: the shipped window");
        assert_eq!(
            watchdog_budget_secs(660, 1),
            660,
            "one live forward: identical to the shipped budget"
        );
        assert_eq!(watchdog_budget_secs(60, 1), 60, "the env floor holds at unit depth");
        assert_eq!(watchdog_budget_secs(60, 0), 60, "the env floor holds when idle");
        assert_eq!(
            watchdog_budget_secs(660, 18),
            11_880,
            "a 1+17 stamp-less burst rides the real workload, not a false kill"
        );
        assert_eq!(
            watchdog_budget_secs(u64::MAX, 2),
            u64::MAX,
            "the multiply saturates instead of panicking the supervisor"
        );
    }

    // the in-flight seat is RAII: one seat per live forward, released on
    // every exit path, never negative (the release saturates at zero so an
    // unbalanced future edit degrades the budget to the base window — never
    // wider than the truth, never a panic).
    #[test]
    fn forward_guard_takes_and_releases_its_seat() {
        assert_eq!(
            FORWARDS_IN_FLIGHT.load(std::sync::atomic::Ordering::Relaxed),
            0,
            "tests enter with no forward seated"
        );
        let a = ForwardInFlightGuard::take();
        let b = ForwardInFlightGuard::take();
        assert_eq!(
            FORWARDS_IN_FLIGHT.load(std::sync::atomic::Ordering::Relaxed),
            2,
            "two live forwards hold two seats"
        );
        drop(b);
        assert_eq!(
            FORWARDS_IN_FLIGHT.load(std::sync::atomic::Ordering::Relaxed),
            1,
            "one completion releases exactly one seat"
        );
        drop(a);
        assert_eq!(
            FORWARDS_IN_FLIGHT.load(std::sync::atomic::Ordering::Relaxed),
            0,
            "the last completion clears the counter"
        );
    }

    // the hit face (kept byte-identical): the claim carries the hit
    // iteration's nonce and the forward's own logits digest, and the nonce
    // advances past the hit.
    #[test]
    fn a_hit_claims_and_advances_past_its_nonce() {
        let hit_ld = (0u64..1_000_000)
            .map(|n| format!("{n:064x}"))
            .find(|ld| tnet_core::validate::check_target_v2(
                &tnet_core::validate::pow_digest_of(&[], ld),
                tnet_core::v03::VOUCH_TARGET_BITS,
            ))
            .expect("a hitting fixture exists within the sweep");
        let (claim, next_nonce) = grind_vouch_work(
            &[7u8; 32],
            &[9u8; 33],
            5,
            b"",
            || false,
            || false,
            |_ps, _dr, _prompt| Ok((Vec::new(), hit_ld.clone())),
            || {},
        );
        let (nonce_bytes, ldb) = claim.expect("a cleared target claims the unit");
        assert_eq!(
            &nonce_bytes[16..], &5u128.to_be_bytes(),
            "the claim carries the hit iteration's nonce"
        );
        assert_eq!(next_nonce, 6, "the hit consumes its own nonce");
        assert_eq!(
            &ldb[..],
            hexb_v(&hit_ld).unwrap().as_slice(),
            "the claim's logits digest is the forward's own"
        );
    }

    // the verdict-first face (kept byte-identical): a queued verdict job
    // outranks the grind before any forward.
    #[test]
    fn the_committee_queue_outranks_the_grind() {
        let (claim, next_nonce) = grind_vouch_work(
            &[7u8; 32],
            &[9u8; 33],
            41,
            b"",
            || false,
            || true, // a verdict job sits in the queue
            |_ps, _dr, _prompt| panic!("the grind must not forward under a queued verdict"),
            || {},
        );
        assert!(claim.is_none());
        assert_eq!(next_nonce, 41, "the yield leaves the nonce untouched");
    }

    // (c) only the node's ok:true answer counts as a submitted vouch.
    #[test]
    fn only_an_ok_vouch_answer_counts_as_submitted() {
        assert!(vouch_submit_accepted(r#"{"vouch":{"ok":true,"buffered":3}}"#));
        // typed refusals from the node's vouch receive route
        assert!(!vouch_submit_accepted(
            r#"{"vouch":{"ok":false,"err":"vouches are not active at this height"}}"#
        ));
        assert!(!vouch_submit_accepted(
            r#"{"vouch":{"ok":false,"err":"bad vouch face: bad hex: zz"}}"#
        ));
        // transport junk: empty body, undecodable body, wrong verb shape
        assert!(!vouch_submit_accepted(""), "an empty body is not a submit");
        assert!(!vouch_submit_accepted("not json"), "an undecodable body is not a submit");
        assert!(!vouch_submit_accepted(r#"{"err":"unknown verb"}"#), "a missing vouch key is not a submit");
    }
}

/// B5 producer state-machine pins (Phase 3b): the lane predicate, the
/// anchor-relative window arithmetic, the transition table's poison and
/// re-point rulings, the slice continuation, and the claim journal.
#[cfg(test)]
mod vouch_batch_producer_tests {
    use super::*;
    use std::cell::RefCell;

    fn fresh_producer() -> VouchProducer {
        VouchProducer {
            journal_path: std::env::temp_dir().join(format!(
                "m8net-vouch-machine-{}-{:?}",
                std::process::id(),
                std::time::SystemTime::now()
                    .duration_since(std::time::UNIX_EPOCH)
                    .map(|d| d.as_nanos())
                    .unwrap_or(0)
            )),
            ..Default::default()
        }
    }

    fn ground(face: &str, anchor_hash: [u8; 32], anchor_h: u64) -> VouchGroundClaim {
        VouchGroundClaim {
            face_hex: face.to_string(),
            anchor_hash,
            anchor_h,
        }
    }

    fn live(face: &str, anchor_hash: [u8; 32], anchor_h: u64) -> VouchLiveClaim {
        VouchLiveClaim {
            face_hex: face.to_string(),
            anchor_hash,
            anchor_h,
            last_submit_tip: anchor_h,
            reasserts: 0,
        }
    }

    /// The tick's injected faces, behavior-configurable per test.
    struct Io {
        submit_outcome: VouchSubmitOutcome,
        submits: RefCell<Vec<String>>,
        alive_answer: Result<bool, ()>,
        grinds: RefCell<Vec<(u128, usize, u32)>>,
        /// the grind stub hits on this call index (0-based); misses otherwise
        hit_on_call: Option<usize>,
    }

    impl Io {
        fn inert() -> Self {
            Io {
                submit_outcome: VouchSubmitOutcome::Accepted,
                submits: RefCell::new(Vec::new()),
                alive_answer: Ok(true),
                grinds: RefCell::new(Vec::new()),
                hit_on_call: None,
            }
        }
    }

    fn tick(p: &mut VouchProducer, tip_h: u64, tip_hash: [u8; 32], io: &Io) {
        let submit = |face: &str| -> VouchSubmitOutcome {
            io.submits.borrow_mut().push(face.to_string());
            io.submit_outcome
        };
        let alive = |_hash: &str| -> Result<bool, ()> { io.alive_answer };
        let grind = |anchor: &[u8; 32],
                     start_nonce: u128,
                     bits: usize,
                     max_forwards: u32|
         -> (Option<VouchClaim>, u128) {
            let call = io.grinds.borrow().len() as usize;
            io.grinds
                .borrow_mut()
                .push((start_nonce, bits, max_forwards));
            let _ = anchor;
            if Some(call) == io.hit_on_call {
                let mut nonce_bytes = [0u8; 32];
                nonce_bytes[16..].copy_from_slice(&start_nonce.to_be_bytes());
                (Some((nonce_bytes, [0x11u8; 32])), start_nonce + 1)
            } else {
                (None, start_nonce + u128::from(max_forwards))
            }
        };
        let sign_encode = |claim: VouchClaim, anchor: [u8; 32]| -> Result<String, String> {
            Ok(format!("face{}-{}", claim.0[16], hexs(&anchor[..4])))
        };
        p.tick(tip_h, tip_hash, 2, grind, submit, alive, sign_encode);
    }

    // the shipped gates fired at 300: below it every height is the Inert
    // lane even with TN_VOUCH_DISABLE unset, from 300 the batch lane is
    // live, and the batch lane outranks the legacy lane when both gates
    // light.
    #[test]
    fn lane_pins_gates_shut_inert_and_batch_outranks_legacy() {
        for h in [0u64, 1, 249, 250, 299] {
            assert_eq!(
                vouch_producer_lane(h),
                VouchLane::Inert,
                "below the fired gate the lane must be inert at h={h}"
            );
        }
        for h in [300u64, 2500, u64::MAX - 1] {
            assert_eq!(
                vouch_producer_lane(h),
                VouchLane::BatchPipeline,
                "the fired batch lane must be live at h={h}"
            );
        }
        // batch beats legacy at the same height (the fire-time flip lights
        // both; a vouch-only window keeps the legacy per-tip face)
        assert_eq!(
            vouch_producer_lane_from(Some(2500), Some(2500), 2500),
            VouchLane::BatchPipeline
        );
        assert_eq!(
            vouch_producer_lane_from(Some(250), None, 300),
            VouchLane::LegacyPerTip,
            "vouch-gate-only heights keep the per-tip lane (the B5 deadlock-window shape)"
        );
        assert_eq!(
            vouch_producer_lane_from(Some(2500), Some(2500), 2499),
            VouchLane::Inert,
            "both gates shut below the activation height"
        );
    }

    // anchor-relative off-by-one (S3 §1.2/§1.3): carriers [anchor+1,
    // anchor+K]; tip == anchor+K-1 still submits and still lives; tip ==
    // anchor+K retires; the guard fails at K.
    #[test]
    fn window_off_by_one_pins() {
        // shipped window (2) face
        assert!(!vouch_claim_expired_at(10, 10));
        assert!(!vouch_claim_expired_at(10, 11), "the last carrier is still live");
        assert!(vouch_claim_expired_at(10, 12), "tip reaching anchor+K retires");
        assert!(vouch_submit_in_guard(10, 11), "d=1 < K submits");
        assert!(!vouch_submit_in_guard(10, 12), "d=K cannot cover the next body");
        assert!(
            !vouch_submit_in_guard(11, 10),
            "tip behind the anchor is fail-closed, never submittable"
        );
        // batch window (K=8) face through the injectable seams
        assert!(!vouch_claim_expired_from(100, 107, 8));
        assert!(vouch_claim_expired_from(100, 108, 8));
        assert!(vouch_submit_in_guard_from(100, 107, 8));
        assert!(!vouch_submit_in_guard_from(100, 108, 8));
    }

    // A3 carried into the machine: a refused submit must NEVER mark the
    // claim live; a transport failure never poisons the held face.
    #[test]
    fn refused_promotion_never_marks_live_and_transport_keeps_the_face() {
        let mut p = fresh_producer();
        p.ground = Some(ground("g1", [1u8; 32], 100));
        let io = Io {
            submit_outcome: VouchSubmitOutcome::Refused,
            ..Io::inert()
        };
        tick(&mut p, 101, [9u8; 32], &io);
        assert!(p.live.is_none(), "a refused promotion must not mark live");
        assert!(p.ground.is_none(), "a typed refusal poisons the claim");
        assert_eq!(*io.submits.borrow(), vec!["g1".to_string()]);

        let mut p = fresh_producer();
        p.ground = Some(ground("g2", [1u8; 32], 100));
        let io = Io {
            submit_outcome: VouchSubmitOutcome::Transport,
            ..Io::inert()
        };
        tick(&mut p, 101, [9u8; 32], &io);
        assert!(p.live.is_none(), "a transport failure never marks live");
        assert!(
            p.ground.is_some(),
            "a transport failure keeps the signed face for the next tick"
        );
    }

    // the same tick retires an expired live claim and promotes the ground
    // claim through the guard (S3 §5.3: the promotion rides the death tick).
    #[test]
    fn expired_live_promotes_ground_on_the_same_tick() {
        let mut p = fresh_producer();
        p.live = Some(live("old", [1u8; 32], 100));
        p.ground = Some(ground("new", [2u8; 32], 106));
        let io = Io::inert();
        // shipped window 2: live expired at tip 102; ground guard: 102-106
        // is BEHIND its anchor — fail-closed, dropped without a submit
        tick(&mut p, 102, [9u8; 32], &io);
        assert!(p.live.is_none(), "the expired live retired");
        assert!(
            p.ground.is_none(),
            "a ground anchored ahead of the tip is fail-closed (never submitted)"
        );
        assert_eq!(
            *io.submits.borrow(),
            Vec::<String>::new(),
            "no submit may fire for a claim whose tip is behind its anchor"
        );

        // the healthy shape: ground anchored BEHIND the tip, inside the guard
        let mut p = fresh_producer();
        p.live = Some(live("old", [1u8; 32], 90));
        p.ground = Some(ground("new", [2u8; 32], 101));
        let io = Io::inert();
        tick(&mut p, 102, [9u8; 32], &io);
        let l = p.live.as_ref().expect("the ground promoted to live");
        assert_eq!(l.face_hex, "new");
        assert_eq!(l.last_submit_tip, 102, "the promotion records its submit tip");
        assert!(p.ground.is_none());
    }

    // ruled seam #9 (the S3 blocker): a live death with a FOR{GROUND} grind
    // in flight and no free slot re-points the grind — its product SUBMITS
    // immediately instead of stalling.
    #[test]
    fn live_death_repoints_the_inflight_ground_grind() {
        let mut p = fresh_producer();
        p.live = Some(live("old", [1u8; 32], 90));
        p.grinding = Some(VouchGrindAttempt {
            anchor: [3u8; 32],
            anchor_h: 101,
            purpose: VouchGrindFor::Ground,
        });
        let io = Io {
            hit_on_call: Some(0),
            ..Io::inert()
        };
        // tip 102: the live claim expires (102-90 >= 2); no ground exists, so
        // the in-flight grind re-points to FOR{LIVE}; the slice hits and the
        // product submits straight to live
        tick(&mut p, 102, [3u8; 32], &io);
        assert!(p.live.is_some(), "the re-pointed grind's product went live");
        assert_eq!(io.submits.borrow().len(), 1, "exactly one submit fired");
        assert!(p.grinding.is_none(), "the attempt completed with its hit");
        assert_eq!(
            p.next_nonce,
            2,
            "the hit consumed its own nonce and the post-claim skip"
        );
    }

    // re-assert cadence: due at ceil(K/2) heights past the last submit,
    // capped at VOUCH_MAX_REASSERTS; a typed refusal poisons the live claim.
    #[test]
    fn reassert_fires_on_cadence_and_refusal_poisons() {
        let mut p = fresh_producer();
        p.live = Some(live("l1", [1u8; 32], 100));
        let io = Io::inert();
        // shipped window 2: reassert every = 1 — due immediately (submit tip
        // 100, tip 101); the accepted answer advances the cadence marker
        tick(&mut p, 101, [9u8; 32], &io);
        assert_eq!(*io.submits.borrow(), vec!["l1".to_string()]);
        assert_eq!(p.live.as_ref().expect("live held").reasserts, 1);

        // typed refusal at re-assert = a deterministic semantic failure:
        // the claim dies (poison), nothing stays marked live
        let mut p = fresh_producer();
        p.live = Some(live("l2", [1u8; 32], 100));
        let io = Io {
            submit_outcome: VouchSubmitOutcome::Refused,
            ..Io::inert()
        };
        tick(&mut p, 101, [9u8; 32], &io);
        assert!(p.live.is_none(), "a refused re-assert poisons the claim");

        // transport at re-assert keeps the claim and does not poison
        let mut p = fresh_producer();
        p.live = Some(live("l3", [1u8; 32], 100));
        let io = Io {
            submit_outcome: VouchSubmitOutcome::Transport,
            ..Io::inert()
        };
        tick(&mut p, 101, [9u8; 32], &io);
        assert!(p.live.is_some(), "a transport failure never poisons");
    }

    // the reorg probe: a definitive "not held" drops the live claim; a
    // failed probe (transport) keeps it (fail-safe).
    #[test]
    fn reorg_probe_faces() {
        let mut p = fresh_producer();
        p.live = Some(live("l1", [1u8; 32], 100));
        let io = Io {
            alive_answer: Ok(false),
            ..Io::inert()
        };
        tick(&mut p, 101, [9u8; 32], &io);
        assert!(p.live.is_none(), "an orphaned anchor drops the claim");

        let mut p = fresh_producer();
        p.live = Some(live("l2", [1u8; 32], 100));
        let io = Io {
            alive_answer: Err(()),
            ..Io::inert()
        };
        tick(&mut p, 101, [9u8; 32], &io);
        assert!(p.live.is_some(), "a failed probe never kills the claim");
    }

    // an in-flight grind whose anchor aged past the guard aborts without
    // burning a slice on the DEAD anchor, and the same tick rebuilds the
    // attempt re-anchored at the CURRENT tip (S3 §2.2 step 2: abort, then
    // rebuild per purpose).
    #[test]
    fn grind_expiry_aborts_without_a_forward() {
        let mut p = fresh_producer();
        p.grinding = Some(VouchGrindAttempt {
            anchor: [1u8; 32],
            anchor_h: 100,
            purpose: VouchGrindFor::Live,
        });
        let grinds = RefCell::new(Vec::<(u128, usize, u32)>::new());
        let submit = |_f: &str| VouchSubmitOutcome::Accepted;
        let alive = |_h: &str| Ok(true);
        let grind = |anchor: &[u8; 32], start: u128, bits: usize, max: u32| {
            grinds
                .borrow_mut()
                .push((start, bits, max));
            let _ = anchor;
            (None, start + u128::from(max))
        };
        let sign = |_c: VouchClaim, _a: [u8; 32]| Ok("face".to_string());
        p.tick(102, [9u8; 32], 2, grind, submit, alive, sign); // 102-100 >= shipped window 2
        let calls = grinds.borrow();
        assert_eq!(calls.len(), 1, "one slice this tick: the REBUILT attempt's");
        assert_eq!(
            p.grinding.as_ref().map(|g| (g.anchor, g.anchor_h)),
            Some(([9u8; 32], 102)),
            "the fresh attempt re-anchored at the current tip"
        );
        assert_eq!(calls[0].0, p.next_nonce - 2, "the rebuilt slice resumed the monotonic nonce");
    }

    // slice continuation: a miss stores the attempt; the next tick resumes
    // from the monotonic nonce with the SAME anchor (the anchor never
    // re-takes the tip mid-attempt — re-anchoring changes the grind target
    // and every forward already spent is wasted).
    #[test]
    fn slice_continuation_keeps_anchor_and_monotonic_nonce() {
        let mut p = fresh_producer();
        let anchor = [5u8; 32];
        tick(&mut p, 200, anchor, &Io::inert()); // opens attempt, misses
        assert_eq!(p.next_nonce, 2, "the miss slice advanced the monotonic nonce");
        assert!(
            p.grinding.is_some(),
            "the attempt continues across ticks"
        );
        let g = p.grinding.clone().expect("attempt held");
        assert_eq!(g.anchor, anchor, "the anchor never re-takes the tip mid-attempt");
        assert_eq!(g.anchor_h, 200);
    }

    // the grind bits ride the single height-derived source at the claim's
    // FIRST carrying height (anchor+1); the slice budget rides the tick.
    #[test]
    fn grind_slice_feeds_height_bits_and_slice_budget() {
        let mut p = fresh_producer();
        let grinds = RefCell::new(Vec::<(u128, usize, u32)>::new());
        let submit = |_f: &str| VouchSubmitOutcome::Accepted;
        let alive = |_h: &str| Ok(true);
        let grind = |_a: &[u8; 32], start: u128, bits: usize, max: u32| {
            grinds.borrow_mut().push((start, bits, max));
            (None, start + u128::from(max))
        };
        let sign = |_c: VouchClaim, _a: [u8; 32]| Ok("face".to_string());
        p.tick(300, [6u8; 32], 2, grind, submit, alive, sign);
        let calls = grinds.borrow();
        assert_eq!(calls.len(), 1, "one slice per tick");
        assert_eq!(calls[0], (0, tnet_core::v03::vouch_target_bits_at(301), 2));
    }

    // journal round-trip: a live+ground state persists and restores with the
    // anchor hashes re-derived from the faces; a foreign-signer line drops.
    #[test]
    fn journal_round_trip_restores_live_and_ground() {
        let path = std::env::temp_dir().join(format!(
            "m8net-vouch-journal-{}-{:?}",
            std::process::id(),
            std::time::SystemTime::now()
                .duration_since(std::time::UNIX_EPOCH)
                .map(|d| d.as_nanos())
                .unwrap_or(0)
        ));
        // build two real signed faces with a throwaway keypair
        let (sk, pk) = tnet_core::keys::keypair_from_seed(&[0x5Au8; 32]);
        let signer = tnet_core::v03::addr_bytes_of_pk(&pk);
        let face = |anchor: [u8; 32]| -> String {
            let mut v = tnet_core::v03::VouchV03 {
                signer,
                block_hash: anchor,
                work_nonce: [7u8; 32],
                work_logits: [8u8; 32],
                sig: Vec::new(),
            };
            tnet_core::v03::sign_vouch(&sk, &pk, &mut v).expect("sign");
            hexs(&tnet_core::v03::encode_vouch_v03(&v).expect("encode"))
        };
        let lh = face([1u8; 32]);
        let gh = face([2u8; 32]);
        let mut p = VouchProducer {
            journal_path: path.clone(),
            ..Default::default()
        };
        p.live = Some(live(&lh, [1u8; 32], 400));
        p.ground = Some(ground(&gh, [2u8; 32], 401));
        p.journal();
        // a second write with identical state must not rewrite (no-op gate)
        let before = std::fs::read_to_string(&path).expect("journal exists");
        p.journal();
        let after = std::fs::read_to_string(&path).expect("journal exists");
        assert_eq!(before, after, "an unchanged state rewrites nothing");

        let r = VouchProducer::restore(path.clone(), &signer);
        let l = r.live.as_ref().expect("live restored");
        assert_eq!(l.face_hex, lh);
        assert_eq!(l.anchor_hash, [1u8; 32], "the anchor hash rides the face");
        assert_eq!(l.anchor_h, 400);
        assert_eq!(l.reasserts, 0, "a restored claim starts its cadence fresh");
        let g = r.ground.as_ref().expect("ground restored");
        assert_eq!(g.face_hex, gh);
        assert_eq!(g.anchor_h, 401);

        // a foreign-signer journal restores nothing (fail-closed)
        let (sk2, pk2) = tnet_core::keys::keypair_from_seed(&[0xA5u8; 32]);
        let foreign = tnet_core::v03::addr_bytes_of_pk(&pk2);
        let fh = {
            let mut v = tnet_core::v03::VouchV03 {
                signer: foreign,
                block_hash: [3u8; 32],
                work_nonce: [7u8; 32],
                work_logits: [8u8; 32],
                sig: Vec::new(),
            };
            tnet_core::v03::sign_vouch(&sk2, &pk2, &mut v).expect("sign");
            hexs(&tnet_core::v03::encode_vouch_v03(&v).expect("encode"))
        };
        std::fs::write(&path, format!("L {fh} 500\n")).expect("write journal");
        let r = VouchProducer::restore(path, &signer);
        assert!(
            r.live.is_none() && r.ground.is_none(),
            "a foreign identity's claim must not resurrect"
        );
    }
}

#[cfg(test)]
mod verify_rpc_cache_cancel_fastpath_tests {
    use super::*;

    fn mk_seed(n: u32) -> [u8; 32] {
        let mut s = [0u8; 32];
        s[..4].copy_from_slice(&n.to_le_bytes());
        s
    }

    fn mk_entry(n: u32) -> SeedCacheEntry {
        SeedCacheEntry {
            toks: vec![n, n + 1, n + 2, n + 3],
            logits_digest: mk_seed(n.wrapping_mul(17).wrapping_add(1)),
            pow_digest: mk_seed(n.wrapping_mul(31).wrapping_add(2)),
        }
    }

    #[test]
    fn seed_lru_cache_hits_evicts_lru_and_enforces_256_cap() {
        let mut cache = SeedLruCache::new(SEED_CACHE_CAP);
        assert_eq!(SEED_CACHE_CAP, 256);

        // Fill to exact capacity 256.
        for i in 0..256u32 {
            cache.insert(mk_seed(i), mk_entry(i));
        }
        assert_eq!(cache.len(), 256);

        // Touch seed 0 so it becomes MRU (seed 1 is now the LRU entry).
        assert_eq!(cache.get(&mk_seed(0)), Some(mk_entry(0)));

        // Insert 256 -> must evict seed 1 (LRU), keeping seed 0 (promoted MRU).
        cache.insert(mk_seed(256), mk_entry(256));
        assert_eq!(cache.len(), 256);
        assert!(cache.contains_key(&mk_seed(0)), "MRU-promoted seed 0 must survive");
        assert!(!cache.contains_key(&mk_seed(1)), "LRU seed 1 must be evicted");
        assert!(cache.contains_key(&mk_seed(256)));

        // Overwriting an existing key updates its value and promotes it without
        // growing past capacity.
        let updated = mk_entry(9999);
        cache.insert(mk_seed(2), updated.clone());
        assert_eq!(cache.len(), 256);
        assert_eq!(cache.get(&mk_seed(2)), Some(updated));

        // Flood 44 more unique seeds (total 300 inserted); cap stays 256.
        for i in 257..301u32 {
            cache.insert(mk_seed(i), mk_entry(i));
        }
        assert_eq!(cache.len(), 256);
        assert!(cache.contains_key(&mk_seed(0)), "seed 0 still within 256 MRU window");
        assert!(cache.contains_key(&mk_seed(2)), "seed 2 still within 256 MRU window");
        assert!(!cache.contains_key(&mk_seed(3)), "untouched early seed 3 evicted");
        assert!(cache.contains_key(&mk_seed(300)));

        // Round-trip make_seed_cache_entry matches compute_pow_digest_hex.
        let toks = vec![42i64, 151_935, 0, 777];
        let ld = "ab".repeat(32);
        let pd = compute_pow_digest_hex(&toks, &ld);
        assert_eq!(pd, tnet_core::validate::pow_digest_of(&toks, &ld));
        let entry = make_seed_cache_entry(&toks, &ld, &pd).expect("valid cache entry");
        assert_eq!(
            entry.toks.iter().map(|&t| t as i64).collect::<Vec<i64>>(),
            toks
        );
        assert_eq!(hexs(&entry.logits_digest), ld);
        assert_eq!(hexs(&entry.pow_digest), pd);
    }

    #[test]
    fn cancel_guard_and_extra_forward_answers_abort_immediately_on_disconnect() {
        let cancelled = std::sync::Arc::new(std::sync::atomic::AtomicBool::new(false));
        {
            let _guard = CancelGuard(std::sync::Arc::clone(&cancelled));
            assert!(!cancelled.load(std::sync::atomic::Ordering::Acquire));
        }
        assert!(
            cancelled.load(std::sync::atomic::Ordering::Acquire),
            "RAII CancelGuard must mark cancelled on drop"
        );

        // Pre-cancelled job runs zero extra forwards and zero beats.
        let seeds: Vec<[u8; 32]> = (0..5u32).map(mk_seed).collect();
        let mut ran = 0usize;
        let mut beats = 0usize;
        let out = extra_forward_answers_cancellable(
            &seeds,
            &cancelled,
            |_| {
                ran += 1;
                Some(1u8)
            },
            || beats += 1,
        );
        assert!(out.is_none());
        assert_eq!(ran, 0);
        assert_eq!(beats, 0);

        // Mid-flight cancellation after seed #1 aborts before seeds #2..#4 run.
        let live_cancel = std::sync::atomic::AtomicBool::new(false);
        let mut visited: Vec<[u8; 32]> = Vec::new();
        let mut live_beats = 0usize;
        let aborted = extra_forward_answers_cancellable(
            &seeds,
            &live_cancel,
            |s| {
                visited.push(*s);
                if visited.len() == 2 {
                    live_cancel.store(true, std::sync::atomic::Ordering::Release);
                }
                Some(*s)
            },
            || live_beats += 1,
        );
        assert!(aborted.is_none(), "aborted job must return None");
        assert_eq!(
            visited,
            vec![seeds[0], seeds[1]],
            "remaining seeds #2..#4 must never execute after disconnect"
        );
        assert_eq!(live_beats, 2);

        // Uncancelled path runs all seeds in exact order with one beat each.
        let ok_cancel = std::sync::atomic::AtomicBool::new(false);
        let mut ok_beats = 0usize;
        let ok_out = extra_forward_answers_cancellable(
            &seeds,
            &ok_cancel,
            |s| Some(*s),
            || ok_beats += 1,
        );
        assert_eq!(ok_out, Some(seeds));
        assert_eq!(ok_beats, 5);
    }

    #[test]
    fn verify_job_timeout_scales_with_extra_seeds_and_caps_safely() {
        assert_eq!(verify_job_timeout_secs(0, None), 590);
        assert_eq!(verify_job_timeout_secs(1, None), 1180);
        assert_eq!(verify_job_timeout_secs(8, None), 5310);
        assert_eq!(verify_job_timeout_secs(16, None), 10_030);
        assert_eq!(
            verify_job_timeout_secs(100, None),
            MAX_VERIFY_JOB_TIMEOUT_SECS,
            "large extra_seeds count must be capped safely"
        );
        assert_eq!(verify_job_timeout_secs(3, Some("120")), 480);
        assert_eq!(
            verify_job_timeout_secs(2, Some("invalid")),
            590 * 3,
            "invalid env override falls back to default base"
        );
        assert_eq!(
            verify_job_timeout_secs(0, Some("3")),
            590,
            "sub-minimum env override falls back to default base"
        );
    }

    #[test]
    fn top_k_desc_tie_matches_full_sort_byte_for_byte() {
        // Deterministic xorshift64 PRNG (zero extra dependencies).
        let mut state: u64 = 0x9E37_79B9_7F4A_7C15;
        let mut next_u64 = || -> u64 {
            state ^= state << 13;
            state ^= state >> 7;
            state ^= state << 17;
            state
        };

        // 1. Random vectors across multiple sizes and k values.
        for &(len, k) in &[
            (1usize, 1usize),
            (16, 1),
            (16, 5),
            (16, 15),
            (16, 16),
            (16, 32),
            (1_024, 50),
            (4_096, 64),
        ] {
            let v: Vec<i64> = (0..len).map(|_| next_u64() as i64).collect();
            let full = order_desc_tie(&v);
            let fast = top_k_desc_tie(&v, k);
            assert_eq!(
                fast,
                full[..k.min(len)],
                "random vector mismatch for len={len}, k={k}"
            );
        }

        // 2. Heavy tie-breaking: 10,000 elements taking only 5 distinct values,
        //    plus i64::MIN / i64::MAX boundary values.
        let palette = [i64::MIN, -7i64, 0, 7, i64::MAX];
        let heavy_ties: Vec<i64> = (0..10_000)
            .map(|_| palette[(next_u64() as usize) % palette.len()])
            .collect();
        for &k in &[1usize, 10, 50, 200, 5_000] {
            assert_eq!(
                top_k_desc_tie(&heavy_ties, k),
                order_desc_tie(&heavy_ties)[..k],
                "heavy tie-breaking mismatch for k={k}"
            );
        }

        // 3. All-equal vector (pure index tie-break -> 0..k).
        let all_eq = vec![42i64; 512];
        assert_eq!(top_k_desc_tie(&all_eq, 50), (0..50).collect::<Vec<usize>>());

        // 4. Full Qwen3 vocab size (V = 151,936, k = 50) with mixed ties.
        let full_vocab: Vec<i64> = (0..151_936)
            .map(|i| ((next_u64() % 2048) as i64) - 1024 + ((i & 7) as i64))
            .collect();
        assert_eq!(
            top_k_desc_tie(&full_vocab, 50),
            order_desc_tie(&full_vocab)[..50],
            "full vocab (151,936) top-50 mismatch"
        );

        // 5. End-to-end sampler() bit-exactness against reference full-sort
        //    implementation on heavy-tie logits across multiple draws.
        let chain = sqrt_chain_host();
        let log2e = vidi_kernels_ref::tables::LOG2E;
        let q = 12;
        let big_q = 30;
        let mu = 5120i64;
        let sh = 12i32;
        let ref_sampler = |logits: &[i64], draw: u64, k: usize| -> usize {
            let mut v: Vec<i64> = logits.iter().map(|&x| smp1_rne_shift(x * mu, sh)).collect();
            let order = order_desc_tie(&v);
            let keep = &order[..k];
            v = keep.iter().map(|&i| v[i]).collect();
            let p = softmax_fx(&v, q, big_q, log2e, &chain);
            consume(&p, keep, draw, q)
        };
        let logits: Vec<i64> = (0..4_096)
            .map(|_| ((next_u64() % 64) as i64 - 32) * 1024)
            .collect();
        for draw in [0u64, 1, 2047, 2048, 4095, 0xDEAD_BEEF_CAFE_BABE] {
            for k in [1usize, 16, 50, 256] {
                let got = sampler(
                    &logits,
                    draw,
                    Some(mu),
                    Some(sh),
                    Some(k),
                    None,
                    q,
                    big_q,
                    log2e,
                    &chain,
                );
                let want = ref_sampler(&logits, draw, k);
                assert_eq!(got, want, "sampler mismatch for draw={draw:#x}, k={k}");
            }
        }
    }

    #[test]
    fn verify_only_wait_wakes_immediately_on_queued_job() {
        let (tx, rx) = std::sync::mpsc::sync_channel::<u64>(16);
        let tx_send = tx.clone();
        let producer = std::thread::spawn(move || {
            std::thread::sleep(std::time::Duration::from_millis(15));
            tx_send.send(0xCAFE).expect("send verify job");
        });
        let t0 = std::time::Instant::now();
        let got = verify_only_wait_job(&rx, VERIFY_ONLY_POLL_INTERVAL);
        let elapsed = t0.elapsed();
        producer.join().expect("join producer");
        assert_eq!(got, Some(0xCAFE));
        assert!(
            elapsed < std::time::Duration::from_millis(100),
            "verify-only idle wait must wake immediately on queued job (<100ms), took {elapsed:?}"
        );

        // Empty open queue blocks for the bounded poll interval and returns None.
        let t1 = std::time::Instant::now();
        let empty = verify_only_wait_job(&rx, std::time::Duration::from_millis(25));
        assert!(empty.is_none());
        assert!(
            t1.elapsed() >= std::time::Duration::from_millis(20),
            "open idle queue should wait for poll interval before returning None"
        );
        drop(tx);
        assert!(verify_only_wait_job(&rx, VERIFY_ONLY_POLL_INTERVAL).is_none());
    }
}

#[cfg(test)]
mod tpl_cache_matrix {
    // doc-89 §3.1 acceptance: the cache hit/miss matrix — tip same/changed,
    // seals same/changed, err invalidation, tip=None forced refresh.
    use super::*;

    fn offer(h: u64, prev: &str) -> TemplateOffer {
        (
            h,
            prev.to_string(),
            4u8,
            None,
            Vec::new(),
            Vec::new(),
            Vec::new(),
            Vec::new(),
            Vec::new(),
            Some(0u64),
            Some(0u64),
        )
    }

    fn key(h: u64, prev: &str, seals: &[&str]) -> (u64, String, String) {
        let owned: Vec<String> = seals.iter().map(|s| s.to_string()).collect();
        tpl_cache_key(h, prev, &owned)
    }

    /// Same height + same tip hash + same requested seals -> the cache
    /// serves the offer and no request is implied.
    #[test]
    fn cache_hits_when_tip_and_seals_hold() {
        let mut cache: Option<TplCache> = None;
        let k = key(2211, "aa55", &[]);
        tpl_cache_apply_fetch(&mut cache, k.clone(), &Ok(offer(2211, "aa55")));
        assert!(tpl_cache_matches(&cache, &k));
        let c = cache.as_ref().expect("armed");
        assert_eq!(c.offer.0, 2211);
        assert_eq!(c.offer.1, "aa55");
        assert!(c.fetched_at.elapsed().as_secs() < 5);
    }

    /// Tip height moved (a block landed) -> miss, re-fetch.
    #[test]
    fn cache_misses_when_tip_height_changes() {
        let mut cache: Option<TplCache> = None;
        tpl_cache_apply_fetch(&mut cache, key(2211, "aa55", &[]), &Ok(offer(2211, "aa55")));
        assert!(tpl_cache_matches(&cache, &key(2211, "aa55", &[])));
        assert!(!tpl_cache_matches(&cache, &key(2212, "aa55", &[])));
    }

    /// Tip hash moved at the same height (reroll/reorg face) -> miss.
    #[test]
    fn cache_misses_when_tip_hash_changes() {
        let mut cache: Option<TplCache> = None;
        tpl_cache_apply_fetch(&mut cache, key(2211, "aa55", &[]), &Ok(offer(2211, "aa55")));
        assert!(!tpl_cache_matches(&cache, &key(2211, "bb66", &[])));
    }

    /// Requested seals changed (a seal candidate entered or the queue
    /// bisected) -> miss, even at the same height and tip.
    #[test]
    fn cache_misses_when_requested_seals_change() {
        let mut cache: Option<TplCache> = None;
        tpl_cache_apply_fetch(&mut cache, key(2211, "aa55", &[]), &Ok(offer(2211, "aa55")));
        assert!(!tpl_cache_matches(&cache, &key(2211, "aa55", &["cc77"])));
        assert!(!tpl_cache_matches(&cache, &key(2211, "aa55", &["cc77", "dd88"])));
    }

    /// The seals face is order-sensitive: the node folds seals into the
    /// state root in the given order, so a re-ordered list is a different
    /// request face and must not hit.
    #[test]
    fn seals_key_is_order_sensitive() {
        assert_ne!(
            tpl_cache_key(2211, "aa55", &["cc77".to_string(), "dd88".to_string()]),
            tpl_cache_key(2211, "aa55", &["dd88".to_string(), "cc77".to_string()])
        );
    }

    /// A fetch error (node-origin NODE_ERR included) drops the cache — a
    /// stale cache never outlives the error that says the world moved.
    #[test]
    fn fetch_error_invalidates_the_cache() {
        let mut cache: Option<TplCache> = None;
        tpl_cache_apply_fetch(&mut cache, key(2211, "aa55", &[]), &Ok(offer(2211, "aa55")));
        assert!(tpl_cache_matches(&cache, &key(2211, "aa55", &[])));
        tpl_cache_apply_fetch(
            &mut cache,
            key(2211, "aa55", &[]),
            &Err(format!("{NODE_ERR}seal refused")),
        );
        assert!(cache.is_none());
        assert!(!tpl_cache_matches(&cache, &key(2211, "aa55", &[])));
    }

    /// A local (transport/decode) fetch error invalidates the same way.
    #[test]
    fn transport_error_invalidates_the_cache() {
        let mut cache: Option<TplCache> = None;
        tpl_cache_apply_fetch(&mut cache, key(2211, "aa55", &[]), &Ok(offer(2211, "aa55")));
        tpl_cache_apply_fetch(
            &mut cache,
            key(2211, "aa55", &[]),
            &Err("read: timed out".to_string()),
        );
        assert!(cache.is_none());
    }

    /// `tip = None` (hit commit / any forced refresh) drops the cache: the
    /// next round re-fetches even though the key would still match.
    #[test]
    fn forced_refresh_drops_the_cache() {
        let mut cache: Option<TplCache> = None;
        tpl_cache_apply_fetch(&mut cache, key(2211, "aa55", &[]), &Ok(offer(2211, "aa55")));
        assert!(tpl_cache_matches(&cache, &key(2211, "aa55", &[])));
        // the loop's hit-commit face (`tip = None`) rides with the cache drop:
        tpl_cache_force_refresh(&mut cache);
        assert!(cache.is_none());
        assert!(!tpl_cache_matches(&cache, &key(2211, "aa55", &[])));
    }

    /// A cold cache never matches — the first round always fetches.
    #[test]
    fn cold_cache_never_matches() {
        let cache: Option<TplCache> = None;
        assert!(!tpl_cache_matches(&cache, &key(2211, "aa55", &[])));
    }

    /// A fresh fetch re-arms the cache after an invalidation (the 30s
    /// template-unavailable pause must not leave the cache dead forever).
    #[test]
    fn fetch_after_invalidation_rearms() {
        let mut cache: Option<TplCache> = None;
        tpl_cache_apply_fetch(&mut cache, key(2211, "aa55", &[]), &Ok(offer(2211, "aa55")));
        tpl_cache_force_refresh(&mut cache);
        assert!(cache.is_none());
        tpl_cache_apply_fetch(&mut cache, key(2212, "bb66", &[]), &Ok(offer(2212, "bb66")));
        assert!(tpl_cache_matches(&cache, &key(2212, "bb66", &[])));
        assert_eq!(cache.as_ref().expect("armed").offer.0, 2212);
    }

    /// The parse face a cache hit serves is the same face a fresh fetch
    /// returns: a full template reply decodes into the offer tuple with
    /// height/prev/bits carried through (doc-89 keeps the two faces
    /// indistinguishable downstream).
    #[test]
    fn parse_template_offer_carries_the_binding_face() {
        let v = serde_json::json!({
            "template": {
                "height": 2211u64,
                "prev": "aa55",
                "bits": 4u64,
                "state_root": "",
                "txs": [],
                "seals_echo": [],
                "vouches_echo": [],
                "miner": "aa",
                "base_fee": 0u64,
                "fee_burned": 0u64,
            }
        });
        let got = parse_template_offer(&v, "aa").expect("parses");
        assert_eq!(got.0, 2211);
        assert_eq!(got.1, "aa55");
        assert_eq!(got.2, 4);
        assert!(got.3.is_none());
        assert!(got.4.is_empty() && got.5.is_empty() && got.7.is_empty());
        assert_eq!(got.9, Some(0));
        assert_eq!(got.10, Some(0));
    }

    /// A node-origin error keeps the NODE_ERR prefix through the parse face
    /// (downstream seal-bisect classification depends on the split).
    #[test]
    fn parse_template_offer_prefixes_node_errors() {
        let v = serde_json::json!({"err": "seal check failed"});
        let got = parse_template_offer(&v, "aa").unwrap_err();
        assert!(got.starts_with(NODE_ERR));
        assert!(got.contains("seal"));
    }

    /// A foreign miner in the template is refused (the escrow leaf is keyed
    /// by (address, height) — a root computed for another miner is unusable).
    #[test]
    fn parse_template_offer_refuses_a_foreign_miner() {
        let v = serde_json::json!({
            "template": {
                "height": 2211u64,
                "prev": "aa55",
                "bits": 4u64,
                "txs": [],
                "seals_echo": [],
                "miner": "bb",
            }
        });
        let got = parse_template_offer(&v, "aa").unwrap_err();
        assert!(!got.starts_with(NODE_ERR));
        assert!(got.contains("not us"));
    }
}
