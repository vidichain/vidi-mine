// Copyright 2026 The VIDI Project Authors
// SPDX-License-Identifier: Apache-2.0
// Licensed under the Apache License, Version 2.0 — see the LICENSE file
// shipped alongside this crate. You may not use this file except in
// compliance with the License.
//!
//! doctor / init — the fresh-machine readiness face (miner-experience
//! batch C+D+I, 2026-12-25).
//!
//! Two operator faces, both judged in milliseconds (they run BEFORE any
//! pack/model/GPU-stack init — the generator injects the dispatch right
//! after the argument parse):
//!
//! - `mine_8b_net --doctor` — check-only readiness report over the six
//!   environment faces (`TN_PACK_DIR` / `TN_U4DIR` / `TN_NODE_RPC` /
//!   `TN_NODE_TLS` / `TN_NODE_PIN` / `TN_POOL_ADDR`) plus the pack, the
//!   u4 fixtures, the live node-RPC dial, the TLS pin pairing and the
//!   release currency. Nothing is written, nothing is downloaded.
//! - `mine_8b_net init` — the same checks, plus: fetch the pack's
//!   `SHA256SUMS` + `manifest.json` from the pack mirror, verify every
//!   pack file already on disk against them, and write a `miner.env`
//!   file in the working directory with the resolved environment (the
//!   operator sources it once; the file is documentation AND config).
//!   `init --download` pulls the checksum faces from the mirror first;
//!   `init --download-volumes` additionally downloads every missing
//!   file the `SHA256SUMS` lists (tens of gigabytes — explicit intent,
//!   resumable, fail-closed on any digest mismatch).
//!
//! Exit codes reuse the shipped table (docs/MINING.md §8) — no new
//! codes: `0` every face green, `1` typed local refusal (any FAIL row),
//! `2` bad usage. HTTP fetches (mirror + release API) ride `curl` —
//! the same tool MINING.md already teaches, present on Windows 10+ and
//! every mainstream Linux; a missing curl is a typed error naming the
//! manual URL, never a silent skip. Every downloaded byte is verified
//! against the `SHA256SUMS` entry it claims to be — the checksum list
//! is the trust anchor, the transport is not.
//!
//! This module is a fragment-module of the generated miner (it uses
//! `super::tls` / `super::parse_node_rpc_list` /
//! `super::S5_DEFAULT_NODE_RPC`): it never compiles standalone and is
//! included by the generator's `#[path]` injection.

use sha2::{Digest, Sha256};
use std::io::{BufRead, BufReader, Read, Write};
use std::path::{Path, PathBuf};
use std::time::Duration;

// Reuse the miner's own faces (single implementation, no second copy):
// the path-included node transport module, the endpoint-list parser and
// the shipped default endpoint — all declared in the crate root, which
// is this module's parent.
use super::{parse_node_rpc_list, tls, S5_DEFAULT_NODE_RPC};

/// The pack mirror base (overridable for tests and air-gapped mirrors).
const PACK_MIRROR_DEFAULT: &str = "https://vidilab.vidichain.com/packs";
/// The release API the startup hint consults (overridable for tests).
const RELEASE_API_DEFAULT: &str = "https://api.github.com/repos/vidichain/vidi-mine/releases/latest";
/// curl budgets: small faces answer in seconds; a volume download gets
/// an hour per file (the sha256 gate, not the clock, is the authority).
const FETCH_SMALL_TIMEOUT_SECS: u64 = 20;
const FETCH_VOLUME_TIMEOUT_SECS: u64 = 3600;

/// Doctor/init mode. `Doctor` = check-only; `Init` also writes
/// `miner.env` and (with the download flags) fetches from the mirror.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Mode {
    Doctor,
    Init { download: bool, volumes: bool },
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum State {
    Ok,
    Warn,
    Info,
    Fail,
}

impl State {
    fn tag(self) -> &'static str {
        match self {
            State::Ok => "ok  ",
            State::Warn => "WARN",
            State::Info => "info",
            State::Fail => "FAIL",
        }
    }
}

struct Row {
    face: &'static str,
    state: State,
    detail: String,
}

fn row(face: &'static str, state: State, detail: impl Into<String>) -> Row {
    Row {
        face,
        state,
        detail: detail.into(),
    }
}

/// The doctor entry: runs every check, prints the report, returns the
/// exit code (0 green, 1 any FAIL, per the shipped table).
pub fn run(mode: Mode) -> i32 {
    let (label, download, volumes) = match mode {
        Mode::Doctor => ("doctor", false, false),
        Mode::Init { download, volumes } => ("init", download || volumes, volumes),
    };
    let mut rows: Vec<Row> = Vec::new();
    let mirror = mirror_base();

    // ---- the pack dir + the model pack (with the optional mirror fetch) ----
    let (pack_rows, pack_dir, sums) = pack_face(download, &mirror);
    rows.extend(pack_rows);

    // ---- the volume pull (explicit intent; tens of gigabytes) ----
    if volumes {
        let pulled = match sums.as_deref() {
            Some(entries) => {
                let r = download_volumes(&pack_dir, entries, &mirror);
                // The verdict that matters is AFTER the pull: re-verify so
                // the report's last pack word is the final state.
                rows.push(verify_pack(&pack_dir, entries));
                r
            }
            None => row(
                "volume pull",
                State::Fail,
                "no SHA256SUMS on disk to pull against — the checksum faces above must succeed first",
            ),
        };
        rows.push(pulled);
    }

    // ---- the u4 fixtures ----
    rows.push(u4_face());

    // ---- the node RPC plane: endpoints, TLS, pin pairing ----
    let rpc_rows = rpc_face();
    rows.extend(rpc_rows);

    // ---- the pool face ----
    rows.push(pool_face());

    // ---- the key face (informational: the miner itself exits 4) ----
    rows.push(key_face());

    // ---- the release currency face (batch I) ----
    rows.push(release_face());

    // ---- init: persist the resolved environment ----
    if matches!(mode, Mode::Init { .. }) {
        match write_miner_env(&pack_dir) {
            Ok(p) => {
                let shown = p.display().to_string();
                rows.push(row(
                    "env file",
                    State::Ok,
                    format!(
                        "{shown} written — source it (`export $(grep -v '^#' {shown} | xargs)`, \
                         or set the six vars in your shell)"
                    ),
                ))
            }
            Err(e) => rows.push(row("env file", State::Fail, e)),
        }
    }

    // ---- the report ----
    println!("M8NET DOCTOR mode={label} mirror={mirror}");
    for r in &rows {
        println!("  {:<12} {} {}", r.face, r.state.tag(), r.detail);
    }
    let fails = rows.iter().filter(|r| r.state == State::Fail).count();
    let warns = rows.iter().filter(|r| r.state == State::Warn).count();
    let oks = rows.iter().filter(|r| r.state == State::Ok).count();
    if fails > 0 {
        println!("M8NET DOCTOR READY=NO ({oks} ok / {warns} warn / {fails} FAIL) — fix the FAIL rows above");
        1
    } else {
        println!("M8NET DOCTOR READY=YES ({oks} ok / {warns} warn / 0 fail)");
        0
    }
}

// ---------------------------------------------------------------- env faces

/// The pack dir exactly as the generated miner resolves it: `TN_PACK_DIR`
/// or the same compiled-in kernels-vectors fallback.
fn pack_dir_of() -> PathBuf {
    match std::env::var("TN_PACK_DIR") {
        Ok(v) if !v.trim().is_empty() => PathBuf::from(v),
        _ => PathBuf::from(format!(
            "{}/../../../vidi-kernels/vectors/p0-8b",
            env!("CARGO_MANIFEST_DIR")
        )),
    }
}

/// The u4 fixtures dir, same scheme.
fn u4_dir_of() -> PathBuf {
    match std::env::var("TN_U4DIR") {
        Ok(v) if !v.trim().is_empty() => PathBuf::from(v),
        _ => PathBuf::from(format!(
            "{}/../../../vidi-kernels/vectors/u4-mining",
            env!("CARGO_MANIFEST_DIR")
        )),
    }
}

fn mirror_base() -> String {
    let v = std::env::var("TN_PACK_MIRROR").unwrap_or_default();
    let v = v.trim().trim_end_matches('/').to_string();
    if v.is_empty() {
        PACK_MIRROR_DEFAULT.to_string()
    } else {
        v
    }
}

// ---------------------------------------------------------------- pack face

/// One `SHA256SUMS` entry: a sha256 hex digest and its pack-root-relative
/// path (`<digest> *<path>` — the sha256sum binary-mode spelling the
/// mirror ships).
struct SumsEntry {
    digest: String,
    path: String,
}

fn parse_sums(text: &str) -> Result<Vec<SumsEntry>, String> {
    let mut out = Vec::new();
    for (i, line) in text.lines().enumerate() {
        let line = line.trim();
        if line.is_empty() || line.starts_with('#') {
            continue;
        }
        let (digest, path) = line
            .split_once(char::is_whitespace)
            .ok_or_else(|| format!("SHA256SUMS line {}: not `<digest> *<path>`: {line:?}", i + 1))?;
        let path = path.trim_start_matches('*').trim();
        let digest = digest.trim();
        if digest.len() != 64 || !digest.bytes().all(|b| b.is_ascii_hexdigit()) {
            return Err(format!("SHA256SUMS line {}: digest is not 64 hex", i + 1));
        }
        if path.is_empty() || path.contains("..") || path.starts_with('/') {
            return Err(format!("SHA256SUMS line {}: unsafe path {path:?}", i + 1));
        }
        out.push(SumsEntry {
            digest: digest.to_ascii_lowercase(),
            path: path.to_string(),
        });
    }
    if out.is_empty() {
        return Err("SHA256SUMS lists no files".into());
    }
    Ok(out)
}

fn sha256_file(path: &Path) -> Result<String, String> {
    let mut f = std::fs::File::open(path).map_err(|e| format!("open {}: {e}", path.display()))?;
    let mut h = Sha256::new();
    let mut buf = [0u8; 256 * 1024];
    loop {
        let n = f.read(&mut buf).map_err(|e| format!("read {}: {e}", path.display()))?;
        if n == 0 {
            break;
        }
        h.update(&buf[..n]);
    }
    Ok(format!("{:x}", h.finalize()))
}

/// The pack + u4 + download face. Returns (rows, resolved pack dir, the
/// parsed SHA256SUMS when one is on disk).
fn pack_face(download: bool, mirror: &str) -> (Vec<Row>, PathBuf, Option<Vec<SumsEntry>>) {
    let mut rows = Vec::new();
    let dir = pack_dir_of();
    if !dir.is_dir() {
        rows.push(row(
            "pack dir",
            State::Fail,
            format!(
                "{} does not exist — set TN_PACK_DIR to the pack root, or run `mine_8b_net init --download` in an empty directory to fetch one from {mirror}",
                dir.display()
            ),
        ));
        return (rows, dir, None);
    }
    rows.push(row("pack dir", State::Ok, dir.display().to_string()));

    let sums_path = dir.join("SHA256SUMS");
    let manifest_path = dir.join("manifest.json");

    // init --download: pull the checksum faces first (fail-closed — a
    // partial mirror face must never silently pass as verified).
    if download {
        for name in ["SHA256SUMS", "manifest.json"] {
            let url = format!("{mirror}/{name}");
            match fetch_small(&url) {
                Ok(bytes) => {
                    let dest = dir.join(name);
                    if let Err(e) = std::fs::write(&dest, &bytes) {
                        rows.push(row(
                            "pack fetch",
                            State::Fail,
                            format!("write {}: {e}", dest.display()),
                        ));
                    } else {
                        let digest = format!("{:x}", Sha256::digest(&bytes));
                        rows.push(row(
                            "pack fetch",
                            State::Ok,
                            format!("{name} fetched from the mirror ({:>10} bytes, sha256 {digest})", bytes.len()),
                        ));
                    }
                }
                Err(e) => rows.push(row(
                    "pack fetch",
                    State::Fail,
                    format!("{name}: {e} — fix connectivity/mirror (TN_PACK_MIRROR) and rerun; nothing was marked verified"),
                )),
            }
        }
    }

    if !manifest_path.is_file() {
        rows.push(row(
            "pack manifest",
            State::Fail,
            format!(
                "manifest.json missing in {} — the miner exits 1 on it (`mine_8b: input read: ... manifest.json`)",
                dir.display()
            ),
        ));
    } else {
        rows.push(row("pack manifest", State::Ok, "manifest.json present"));
    }

    // The SHA256SUMS verify: every listed file is hashed; present+matching
    // is OK, present+mismatching is a FAIL (fail-closed), missing is a
    // PENDING warning (the volume pull is an explicit data operation).
    let mut sums = None;
    if sums_path.is_file() {
        let text = match std::fs::read_to_string(&sums_path) {
            Ok(t) => t,
            Err(e) => {
                rows.push(row("pack verify", State::Fail, format!("read SHA256SUMS: {e}")));
                return (rows, dir, None);
            }
        };
        let entries = match parse_sums(&text) {
            Ok(e) => e,
            Err(e) => {
                rows.push(row("pack verify", State::Fail, e));
                return (rows, dir, None);
            }
        };
        rows.push(verify_pack(&dir, &entries));
        sums = Some(entries);
    } else {
        rows.push(row(
            "pack verify",
            State::Warn,
            "no SHA256SUMS in the pack dir — nothing is verified; run `init --download` to fetch the mirror's checksum face (compare its digest against the on-chain anchor in the launch announcement before trusting it)",
        ));
    }
    (rows, dir, sums)
}

/// The digest verdict over one `SHA256SUMS`: present+matching = OK,
/// present+mismatching = FAIL (fail-closed), missing = PENDING warning.
fn verify_pack(dir: &Path, entries: &[SumsEntry]) -> Row {
    let mut ok = 0usize;
    let mut corrupt: Vec<String> = Vec::new();
    let mut missing = 0usize;
    for e in entries {
        let p = dir.join(&e.path);
        if !p.is_file() {
            missing += 1;
            continue;
        }
        match sha256_file(&p) {
            Ok(got) if got == e.digest => ok += 1,
            Ok(got) => corrupt.push(format!("{} (sha256 {got} != {})", e.path, e.digest)),
            Err(ex) => corrupt.push(format!("{} ({ex})", e.path)),
        }
    }
    if !corrupt.is_empty() {
        row(
            "pack verify",
            State::Fail,
            format!(
                "{} of {} listed files FAIL the digest check (fail-closed; a corrupt pack must be refetched): {}",
                corrupt.len(),
                entries.len(),
                corrupt.iter().take(3).cloned().collect::<Vec<_>>().join("; ")
            ),
        )
    } else if missing > 0 {
        row(
            "pack verify",
            State::Warn,
            format!(
                "{ok} listed files verified OK, {missing} pending download (`init --download-volumes` pulls them; the miner needs the full set)"
            ),
        )
    } else {
        row(
            "pack verify",
            State::Ok,
            format!("all {ok} listed files verified OK (digest-exact)"),
        )
    }
}

// ---------------------------------------------------------------- u4 face

fn u4_face() -> Row {
    let dir = u4_dir_of();
    let fx = dir.join("fixtures.json");
    if !fx.is_file() {
        return row(
            "u4 fixtures",
            State::Fail,
            format!(
                "fixtures.json missing under {} — set TN_U4DIR (the miner exits 1: `mine_8b: u4 fixtures: ...`)",
                dir.display()
            ),
        );
    }
    let parsed = std::fs::read_to_string(&fx)
        .map_err(|e| format!("read: {e}"))
        .and_then(|t| serde_json::from_str::<serde_json::Value>(&t).map_err(|e| format!("json: {e}")));
    match parsed {
        Ok(v) => {
            let seq = v["global"]["seq"].as_u64();
            match seq {
                Some(s) => row(
                    "u4 fixtures",
                    State::Ok,
                    format!("{} (seq={s}, n_new={:?})", dir.display(), v["global"]["n_new"].as_u64()),
                ),
                None => row(
                    "u4 fixtures",
                    State::Fail,
                    format!("fixtures.json has no global.seq — not a mining u4 fixture set ({})", dir.display()),
                ),
            }
        }
        Err(e) => row("u4 fixtures", State::Fail, format!("{}: {e}", dir.display())),
    }
}

// ---------------------------------------------------------------- rpc face

/// One tip poll over one endpoint: plaintext or pinned TLS per the env,
/// `{"tip":null}`, one reply line, 3s budget. This is the health face —
/// the mining loop keeps its own failover dial.
fn tip_probe(addr: &str, tls_cfg: Option<&std::sync::Arc<rustls::ClientConfig>>) -> Result<u64, String> {
    let sock = std::net::TcpStream::connect(addr)
        .map_err(|e| format!("connect: {e}"))?;
    sock.set_read_timeout(Some(Duration::from_secs(3))).ok();
    sock.set_write_timeout(Some(Duration::from_secs(3))).ok();
    let mut line = String::new();
    match tls_cfg {
        None => {
            let mut s = sock;
            s.write_all(br#"{"tip":null}"#).map_err(|e| format!("write: {e}"))?;
            s.write_all(b"\n").map_err(|e| format!("write: {e}"))?;
            BufReader::new(s).read_line(&mut line).map_err(|e| format!("read: {e}"))?;
        }
        Some(cfg) => {
            let name = rustls::pki_types::ServerName::try_from("vidi-node".to_string())
                .map_err(|e| format!("tls name: {e}"))?;
            let conn = rustls::ClientConnection::new(std::sync::Arc::clone(cfg), name)
                .map_err(|e| format!("tls conn: {e}"))?;
            let mut stream = rustls::StreamOwned::new(conn, sock);
            let started = std::time::Instant::now();
            while stream.conn.is_handshaking() {
                if started.elapsed() > Duration::from_secs(5) {
                    return Err("tls handshake exceeded 5s".into());
                }
                let (rd, wr) = stream
                    .conn
                    .complete_io(&mut stream.sock)
                    .map_err(|e| format!("tls handshake: {e}"))?;
                if rd == 0 && wr == 0 {
                    return Err("tls handshake stalled".into());
                }
            }
            stream
                .write_all(br#"{"tip":null}"#)
                .and_then(|_| stream.write_all(b"\n"))
                .map_err(|e| format!("write: {e}"))?;
            stream.conn.send_close_notify();
            stream.flush().map_err(|e| format!("flush: {e}"))?;
            BufReader::new(stream)
                .read_line(&mut line)
                .map_err(|e| format!("read: {e}"))?;
        }
    }
    let v: serde_json::Value = serde_json::from_str(line.trim())
        .map_err(|e| format!("bad json {line:?}: {e}"))?;
    v["tip"]["height"]
        .as_u64()
        .ok_or_else(|| format!("no tip height in {line:?}"))
}

/// The node-RPC + TLS/pin-pairing face (two report rows): endpoint
/// reachability with a live tip poll, then the TLS config pairing.
fn rpc_face() -> Vec<Row> {
    let mut rows = Vec::new();
    // The TLS client face WITHOUT the miner's exit-on-misconfig wrapper:
    // the doctor reports the refusal instead of dying (same Q1 policy,
    // same transport module — the miner reuses it verbatim at boot).
    let raw_tls = std::env::var("TN_NODE_TLS").unwrap_or_default();
    let tls_on = matches!(raw_tls.as_str(), "1" | "true");
    if !raw_tls.is_empty() && !tls_on {
        rows.push(row(
            "pin pairing",
            State::Fail,
            format!("TN_NODE_TLS expects unset|1|true, got {raw_tls:?} — the miner exits 2 on this at boot"),
        ));
        return rows;
    }
    let pins: Vec<String> = std::env::var("TN_NODE_PIN")
        .unwrap_or_default()
        .split(',')
        .map(|p| p.trim().to_string())
        .filter(|p| !p.is_empty())
        .collect();
    let cfg = if tls_on {
        match tls::client_face(&pins, tnet_core::keys::NETWORK) {
            Ok(f) => Some(f.config),
            Err(e) => {
                rows.push(row(
                    "pin pairing",
                    State::Fail,
                    format!("TLS face refused: {e} — on {NETWORK_HINT} a pinned TN_NODE_PIN is required with TN_NODE_TLS=1 (public pin values on vidichain.com/mine)"),
                ));
                return rows;
            }
        }
    } else {
        None
    };

    let list = match std::env::var("TN_NODE_RPC") {
        Ok(v) if !v.trim().is_empty() => parse_node_rpc_list(&v),
        _ => vec![S5_DEFAULT_NODE_RPC.to_string()],
    };
    let mut reached: Vec<String> = Vec::new();
    let mut down: Vec<String> = Vec::new();
    for ep in &list {
        match tip_probe(ep, cfg.as_ref()) {
            Ok(h) => reached.push(format!("{ep} (tip {h})")),
            Err(e) => down.push(format!("{ep}: {e}")),
        }
    }
    let transport = if tls_on { "TLS 1.3" } else { "plaintext" };
    if reached.is_empty() {
        let hint = if !tls_on {
            " — a TLS-only node refuses plaintext: set TN_NODE_TLS=1 + TN_NODE_PIN (public values on vidichain.com/mine)"
        } else {
            " — check the endpoint address and that the node is up"
        };
        rows.push(row(
            "node rpc",
            State::Fail,
            format!(
                "no endpoint answered over {transport}: {}{hint}",
                down.join("; ")
            ),
        ));
    } else {
        rows.push(row(
            "node rpc",
            State::Ok,
            format!(
                "{transport}: {} answered{}",
                reached.join(", "),
                if down.is_empty() {
                    String::new()
                } else {
                    format!(" (down: {})", down.join("; "))
                }
            ),
        ));
    }

    // Pin pairing: TLS on + live dial already proved the cert matched a
    // pin (the handshake IS the pairing check — a wrong pin refuses the
    // handshake before any JSON).
    if tls_on {
        if pins.is_empty() {
            rows.push(row(
                "pin pairing",
                State::Warn,
                "TN_NODE_TLS=1 with empty TN_NODE_PIN — dialing unpinned (testnet warn-allow; the miner prints the same warning)",
            ));
        } else if reached.is_empty() {
            rows.push(row(
                "pin pairing",
                State::Warn,
                format!("{} pin(s) configured but no live dial to verify the pairing against", pins.len()),
            ));
        } else {
            rows.push(row(
                "pin pairing",
                State::Ok,
                format!("{} pin(s) — live dial verified the pairing (the TLS handshake refuses a cert outside the pin list)", pins.len()),
            ));
        }
    } else {
        rows.push(row(
            "pin pairing",
            State::Info,
            "TN_NODE_TLS unset — plaintext dial face (transition window; a TLS-only node answers nothing to this client)",
        ));
    }
    rows
}

const NETWORK_HINT: &str = "the mainnet identity";

// ---------------------------------------------------------------- pool/key

fn pool_face() -> Row {
    match std::env::var("TN_POOL_ADDR") {
        Ok(v) if !v.trim().is_empty() => row("pool", State::Ok, format!("pool mode: {v}")),
        _ => row("pool", State::Ok, "solo mode (TN_POOL_ADDR unset — every pool face dormant)"),
    }
}

fn key_face() -> Row {
    let p = std::env::var("TN_KEY").unwrap_or_else(|_| "miner.key".into());
    let p = PathBuf::from(&p);
    if p.is_file() {
        row("key", State::Ok, format!("{} present", p.display()))
    } else {
        row(
            "key",
            State::Warn,
            format!("{} not found — the miner exits 4 until the key exists (it is born at the first full boot; never copy a key across users)", p.display()),
        )
    }
}

// ---------------------------------------------------------------- release (I)

/// One read-only GET through curl. Small faces only (checksums, the
/// release tag) — the volume pull has its own call with resume.
fn curl_get(url: &str, timeout_secs: u64) -> Result<Vec<u8>, String> {
    let out = std::process::Command::new("curl")
        .args([
            "-fsSL",
            "--max-time",
            &timeout_secs.to_string(),
            "-A",
            concat!("vidi-mine-doctor/", env!("CARGO_PKG_VERSION")),
            url,
        ])
        .output()
        .map_err(|e| {
            format!("curl unavailable ({e}) — install curl, or fetch {url} manually with a browser")
        })?;
    if !out.status.success() {
        return Err(format!(
            "curl exit {:?} for {url}: {}",
            out.status.code(),
            String::from_utf8_lossy(&out.stderr).trim()
        ));
    }
    Ok(out.stdout)
}

fn fetch_small(url: &str) -> Result<Vec<u8>, String> {
    curl_get(url, FETCH_SMALL_TIMEOUT_SECS)
}

/// The batch-I release currency check, in a form both the `--doctor`
/// report row and the mining-startup hint share: Ok(Some(latest)) when a
/// decision is possible, Ok(None) when the check is unavailable (offline
/// — degrade silently), Err never escapes to startup.
fn latest_release() -> Option<String> {
    let raw = fetch_small(&release_api()).ok()?;
    let v: serde_json::Value = serde_json::from_slice(&raw).ok()?;
    v["tag_name"].as_str().map(|s| s.trim().to_string())
}

fn release_api() -> String {
    let v = std::env::var("TN_RELEASE_API").unwrap_or_default();
    if v.trim().is_empty() {
        RELEASE_API_DEFAULT.to_string()
    } else {
        v.trim().to_string()
    }
}

/// Numeric triple compare on the leading `v`-stripped versions
/// (`v0.3.10` > `v0.3.9` numerically, never lexically); a tag that does
/// not parse as a triple is treated as unknown (no hint, no noise).
fn version_triple(s: &str) -> Option<(u64, u64, u64)> {
    let s = s.trim().trim_start_matches('v');
    let mut it = s.split(|c| c == '.' || c == '-');
    let a = it.next()?.parse().ok()?;
    let b = it.next()?.parse().ok()?;
    let c = it.next()?.parse().ok()?;
    Some((a, b, c))
}

fn latest_is_newer(latest: &str, current: &str) -> bool {
    match (version_triple(latest), version_triple(current)) {
        (Some(l), Some(c)) => l > c,
        _ => false,
    }
}

/// The release face as a doctor row.
fn release_face() -> Row {
    let current = env!("CARGO_PKG_VERSION");
    match latest_release() {
        None => row(
            "release",
            State::Info,
            format!("release check unavailable (offline or rate-limited) — continuing; current miner {current}"),
        ),
        Some(tag) if latest_is_newer(&tag, current) => row(
            "release",
            State::Warn,
            format!(
                "a newer miner release is available: {tag} (you run {current}) — see https://github.com/vidichain/vidi-mine/releases"
            ),
        ),
        Some(tag) => row(
            "release",
            State::Ok,
            format!("miner {current} is current (latest release {tag})"),
        ),
    }
}

/// The mining-startup hint (batch I): a best-effort background check —
/// one stderr line when a newer release exists, SILENT degradation on any
/// failure, never joined, never blocks or delays startup (the 20s curl
/// budget lives entirely on this thread).
pub fn spawn_release_hint() {
    std::thread::Builder::new()
        .name("release-hint".into())
        .spawn(|| {
            let current = env!("CARGO_PKG_VERSION");
            if let Some(tag) = latest_release() {
                if latest_is_newer(&tag, current) {
                    eprintln!(
                        "M8NET note: a newer miner release is available: {tag} (you run {current}) — see https://github.com/vidichain/vidi-mine/releases"
                    );
                }
            }
        })
        .ok(); // a failed spawn must never take startup down — the hint is optional
}

// ---------------------------------------------------------------- miner.env

fn write_miner_env(pack_dir: &Path) -> Result<PathBuf, String> {
    let u4 = u4_dir_of();
    let node = std::env::var("TN_NODE_RPC").unwrap_or_else(|_| S5_DEFAULT_NODE_RPC.to_string());
    let tls = std::env::var("TN_NODE_TLS").unwrap_or_default();
    let pin = std::env::var("TN_NODE_PIN").unwrap_or_default();
    let pool = std::env::var("TN_POOL_ADDR").unwrap_or_default();
    let path = std::env::current_dir()
        .map_err(|e| format!("cwd: {e}"))?
        .join("miner.env");
    let mut body = String::new();
    body.push_str("# vidi-mine miner environment — written by `mine_8b_net init`.\n");
    body.push_str("# Source it before mining:  export $(grep -v '^#' miner.env | xargs)   (bash)\n");
    body.push_str("# or per line:              $env:TN_PACK_DIR = \"...\"                 (PowerShell)\n");
    body.push_str(&format!("TN_PACK_DIR={}\n", pack_dir.display()));
    body.push_str(&format!("TN_U4DIR={}\n", u4.display()));
    body.push_str(&format!("TN_NODE_RPC={node}\n"));
    body.push_str(&format!("TN_NODE_TLS={}\n", if tls.is_empty() { "0" } else { &tls }));
    body.push_str(&format!("TN_NODE_PIN={pin}\n"));
    if pool.trim().is_empty() {
        body.push_str("# TN_POOL_ADDR=host:port   (unset = solo mining)\n");
    } else {
        body.push_str(&format!("TN_POOL_ADDR={pool}\n"));
    }
    std::fs::write(&path, body).map_err(|e| format!("write {}: {e}", path.display()))?;
    Ok(path)
}

// ---------------------------------------------------------------- volume pull

/// `init --download-volumes`: every listed file missing on disk is
/// fetched from the mirror into the pack dir (resumable), then digest-
/// checked; a mismatch deletes the partial and fails closed.
fn download_volumes(dir: &Path, entries: &[SumsEntry], mirror: &str) -> Row {
    let mut fetched = 0usize;
    let mut failed: Vec<String> = Vec::new();
    for e in entries {
        let p = dir.join(&e.path);
        if p.is_file() {
            if let Ok(got) = sha256_file(&p) {
                if got == e.digest {
                    continue; // already on disk and exact
                }
            }
        }
        if let Some(parent) = p.parent() {
            if std::fs::create_dir_all(parent).is_err() {
                failed.push(format!("{}: mkdir failed", e.path));
                continue;
            }
        }
        let url = format!("{mirror}/{}", e.path);
        let tmp = p.with_extension("part");
        // Resume (-C -) only when a previous partial exists — a fresh
        // download must NOT send a Range header (a mirror without range
        // support would fail the whole pull with curl's exit 33).
        let resume = tmp.is_file();
        let mut cmd = std::process::Command::new("curl");
        cmd.arg("-fSL");
        if resume {
            cmd.arg("-C").arg("-");
        }
        cmd.args([
            "--max-time",
            &FETCH_VOLUME_TIMEOUT_SECS.to_string(),
            "-A",
            concat!("vidi-mine-doctor/", env!("CARGO_PKG_VERSION")),
            "-o",
        ])
        .arg(&tmp)
        .arg(&url);
        let dl = cmd.output();
        match dl {
            Ok(o) if o.status.success() => {}
            Ok(o) => {
                failed.push(format!(
                    "{}: curl exit {:?} ({})",
                    e.path,
                    o.status.code(),
                    String::from_utf8_lossy(&o.stderr).trim()
                ));
                continue;
            }
            Err(cx) => {
                failed.push(format!("{}: curl spawn {cx}", e.path));
                continue;
            }
        }
        match sha256_file(&tmp) {
            Ok(got) if got == e.digest => {
                if std::fs::rename(&tmp, &p).is_err() {
                    failed.push(format!("{}: rename failed", e.path));
                    continue;
                }
                fetched += 1;
            }
            Ok(got) => {
                let _ = std::fs::remove_file(&tmp);
                failed.push(format!(
                    "{}: digest mismatch after download ({got} != {}) — partial deleted",
                    e.path, e.digest
                ));
            }
            Err(ex) => {
                let _ = std::fs::remove_file(&tmp);
                failed.push(format!("{}: {ex}", e.path));
            }
        }
    }
    if failed.is_empty() {
        row(
            "volume pull",
            State::Ok,
            format!("{fetched} file(s) fetched and digest-verified"),
        )
    } else {
        row(
            "volume pull",
            State::Fail,
            format!(
                "{fetched} fetched, {} failed (fail-closed): {}",
                failed.len(),
                failed.iter().take(3).cloned().collect::<Vec<_>>().join("; ")
            ),
        )
    }
}

// ---------------------------------------------------------------- tests

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn sums_parser_accepts_the_mirror_spelling_and_refuses_garbage() {
        let ok = parse_sums(
            "563d4572d510771f2fa27fe1625f8d0238f3acf5eb431841637eccd882ea4b3c *expected/gains/a.bin\n\
             d3238e24068bf148abf86ec2a36c5e8c09fa9cb402eda06cfb1860b872071aa2  manifest.json\n",
        )
        .expect("the `*`-marked and plain spellings both parse");
        assert_eq!(ok.len(), 2);
        assert_eq!(ok[0].path, "expected/gains/a.bin");
        assert!(parse_sums("nothex * file").is_err(), "short digest refuses");
        assert!(parse_sums(&format!("{} * ../escape", "a".repeat(64))).is_err(), "path traversal refuses");
        assert!(parse_sums("").is_err(), "empty list refuses");
    }

    #[test]
    fn version_compare_is_numeric_not_lexical() {
        assert!(latest_is_newer("v0.3.10", "0.3.9"));
        assert!(!latest_is_newer("v0.3.9", "0.3.10"));
        assert!(!latest_is_newer("v0.3.4", "0.3.4"));
        assert!(latest_is_newer("v0.4.0", "0.3.99"));
        // An unparseable tag never claims to be newer.
        assert!(!latest_is_newer("pack-qwen3-8b-n388-v1", "0.3.4"));
    }

    #[test]
    fn mirror_and_release_overrides_are_honored() {
        std::env::remove_var("TN_PACK_MIRROR");
        assert_eq!(mirror_base(), PACK_MIRROR_DEFAULT);
        std::env::set_var("TN_PACK_MIRROR", "http://127.0.0.1:1/packs/");
        assert_eq!(mirror_base(), "http://127.0.0.1:1/packs");
        std::env::remove_var("TN_PACK_MIRROR");
        std::env::remove_var("TN_RELEASE_API");
        assert_eq!(release_api(), RELEASE_API_DEFAULT);
        std::env::set_var("TN_RELEASE_API", "http://127.0.0.1:1/api");
        assert_eq!(release_api(), "http://127.0.0.1:1/api");
        std::env::remove_var("TN_RELEASE_API");
    }
}
