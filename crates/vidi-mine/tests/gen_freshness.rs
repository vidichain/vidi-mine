// Freshness gate: the committed miner artifact must be EXACTLY what the
// generator produces from the current frozen base + tail. Every other test
// in this crate pins FACES (argument handling, log lines, exit codes) and
// stays green on a stale artifact — this test is the one that makes
// staleness red, so a drift between `tools/mine_8b_net_tail.rs` / the
// kernels base / `tools/gen_mine_8b_net.py` and
// `src/bin/mine_8b_net.rs` can never ship silently.
//
// It needs python on PATH (the generator's own runtime). Absence is a loud
// FAILURE, not a skip — a skip would be exactly the false green this gate
// exists to prevent.

use std::path::PathBuf;
use std::process::Command;

fn which_python() -> String {
    for cand in ["python", "python3", "py"] {
        if Command::new(cand)
            .arg("--version")
            .output()
            .map(|o| o.status.success())
            .unwrap_or(false)
        {
            return cand.to_string();
        }
    }
    panic!(
        "no python on PATH — the freshness gate runs the generator, and its \
         runtime is required (fail-closed, never a skip)"
    );
}

#[test]
fn committed_artifact_is_exactly_what_the_generator_produces() {
    // CARGO_MANIFEST_DIR = <monorepo>/vidi-mine/crates/vidi-mine
    let manifest = PathBuf::from(env!("CARGO_MANIFEST_DIR"));
    let mine_root = manifest.parent().unwrap().parent().unwrap().to_path_buf();
    let monorepo = mine_root.parent().unwrap().to_path_buf();
    let gen_src = mine_root.join("tools").join("gen_mine_8b_net.py");
    let artifact = manifest.join("src").join("bin").join("mine_8b_net.rs");

    // copy the generator into a scratch dir and patch ONLY its three path
    // constants: HERE (tools dir, locates the tail), ROOT (monorepo root,
    // locates the frozen base), OUT (the scratch copy). The real artifact on
    // disk is never written — the generator's verify-then-write discipline
    // lands the product in the scratch dir instead.
    let tmp = std::env::temp_dir().join(format!(
        "m8net-freshness-{}-{}",
        std::process::id(),
        std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .unwrap()
            .as_nanos()
    ));
    std::fs::create_dir_all(&tmp).unwrap();
    let gen_copy = tmp.join("gen_mine_8b_net.py");
    let original = std::fs::read_to_string(&gen_src).unwrap();
    let patched = original
        .replace(
            "HERE = Path(__file__).resolve().parent          # vidi-mine/tools",
            &format!("HERE = Path({:?})", gen_src.parent().unwrap()),
        )
        .replace(
            "ROOT = HERE.parents[1]                          # monorepo root",
            &format!("ROOT = Path({:?})", monorepo),
        )
        .replace(
            "OUT = ROOT / \"vidi-mine\" / \"crates\" / \"vidi-mine\" / \"src\" / \"bin\" / \"mine_8b_net.rs\"",
            &format!("OUT = Path({:?})", tmp.join("mine_8b_net.rs")),
        );
    assert_ne!(
        original, patched,
        "freshness gate: generator patch anchors missed — the generator's path \
         constants were reworded; update this test's three replace targets"
    );
    std::fs::write(&gen_copy, patched).unwrap();

    let out = Command::new(which_python())
        .arg("-I")
        .arg(&gen_copy)
        .output()
        .expect("failed to spawn python for the freshness gate");
    assert!(
        out.status.success(),
        "generator failed under the freshness gate:\n{}",
        String::from_utf8_lossy(&out.stderr)
    );

    let produced = std::fs::read(tmp.join("mine_8b_net.rs")).unwrap();
    let committed = std::fs::read(&artifact).unwrap();
    let _ = std::fs::remove_dir_all(&tmp);
    assert_eq!(
        produced, committed,
        "mine_8b_net.rs is STALE: the generator's current output differs from the \
         committed artifact — run `python tools/gen_mine_8b_net.py` and commit the \
         regenerated file (staleness must never ride in git)"
    );
}
