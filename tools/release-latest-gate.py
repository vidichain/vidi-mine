#!/usr/bin/env python3
"""release-latest-gate.py - the release-pipeline tail gate for vidi-mine.

Runs three faces against a GitHub release and exits 0 (PASS) / 1 (FAIL);
a FAIL aborts the pipeline tail:

  face 1  the release carries the full asset set: SHA256SUMS.txt +
          SHA256SUMS.txt.asc + at least one prebuilt MSI and one prebuilt deb
  face 2  bidirectional SHA256SUMS consistency: every file listed in
          SHA256SUMS.txt exists as an uploaded asset, and every uploaded
          binary asset (anything that is not the sums file or its detached
          signature) is listed in SHA256SUMS.txt
  face 3  every asset name the canonical docs/MINING.md points at exists in
          the release (permalink/placeholder references are matched by shape)

Token handling: pass --token-file PATH, a text file whose 7th line is the
token (the release pipeline's convention). The value never appears in
argv, output or logs.

Usage:
  python tools/release-latest-gate.py [--repo OWNER/REPO] [--release-tag TAG]
                                      [--doc PATH] [--token-file PATH]

--release-tag pins a specific release; without it the LATEST release is
checked. --doc overrides the canonical MINING.md path.
"""

import argparse
import json
import re
import sys
import urllib.request

API = "https://api.github.com"

REQUIRED = ("SHA256SUMS.txt", "SHA256SUMS.txt.asc")
# asset-name shapes the canonical doc references (placeholder-free forms;
# <version> placeholders in the doc map onto these)
DOC_SHAPES = [
    (re.compile(r"^vidi-mine-\d+\.\d+\.\d+-x64\.msi$"), "windows MSI"),
    (re.compile(r"^vidi-mine_\d+\.\d+\.\d+-1_amd64\.deb$"), "debian package"),
    (re.compile(r"^SHA256SUMS\.txt\.asc$"), "detached signature"),
    (re.compile(r"^SHA256SUMS\.txt$"), "checksum list"),
]

failures = []


def fail(msg):
    failures.append(msg)
    print(f"FAIL: {msg}")


def read_token(path):
    # the release PAT file keeps the token on line 7 (lines 1-6 are notes);
    # same convention the release pipeline uses (`sed -n '7p'`)
    with open(path, encoding="utf-8") as fh:
        lines = fh.readlines()
    tok = lines[6].strip() if len(lines) >= 7 else ""
    if not tok:
        raise SystemExit("token file line 7 is empty")
    return tok


def api(url, token):
    req = urllib.request.Request(url, headers={
        "Authorization": f"token {token}",
        "Accept": "application/vnd.github+json",
        "User-Agent": "vidi-release-gate",
    })
    with urllib.request.urlopen(req, timeout=60) as resp:
        return json.load(resp)


def fetch_asset(url, token):
    req = urllib.request.Request(url, headers={
        "Authorization": f"token {token}",
        "Accept": "application/octet-stream",
        "User-Agent": "vidi-release-gate",
    })
    with urllib.request.urlopen(req, timeout=120) as resp:
        return resp.read().decode("utf-8", "replace")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--repo", default="vidichain/vidi-mine")
    ap.add_argument("--release-tag", default=None,
                    help="pin a release; default = latest release")
    ap.add_argument("--doc", default="docs/MINING.md")
    ap.add_argument("--token-file", required=True)
    args = ap.parse_args()
    token = read_token(args.token_file)

    rel = (api(f"{API}/repos/{args.repo}/releases/tags/{args.release_tag}", token)
           if args.release_tag
           else api(f"{API}/repos/{args.repo}/releases/latest", token))
    tag = rel["tag_name"]
    assets = rel.get("assets", [])
    names = {a["name"] for a in assets}
    print(f"gate target: {args.repo} release {tag} ({len(assets)} assets)")

    # ---- face 1: full asset set ----
    for req_name in REQUIRED:
        if req_name not in names:
            fail(f"face1: required asset missing from release {tag}: {req_name}")
    if not any(n.endswith(".msi") for n in names):
        fail(f"face1: no prebuilt Windows MSI in release {tag}")
    if not any(n.endswith(".deb") for n in names):
        fail(f"face1: no prebuilt Debian package in release {tag}")

    # ---- face 2: bidirectional SHA256SUMS consistency ----
    sums_name = "SHA256SUMS.txt"
    listed = set()
    if sums_name in names:
        url = next(a["url"] for a in assets if a["name"] == sums_name)
        body = fetch_asset(url, token)
        for line in body.splitlines():
            line = line.strip()
            if not line:
                continue
            parts = line.split(None, 1)
            if len(parts) != 2:
                fail(f"face2: malformed SHA256SUMS line: {line!r}")
                continue
            listed.add(parts[1].lstrip("*"))
        for n in sorted(listed - names):
            fail(f"face2: listed in {sums_name} but not uploaded: {n}")
        binaries = {n for n in names if not n.startswith("SHA256SUMS")}
        for n in sorted(binaries - listed):
            fail(f"face2: uploaded asset not listed in {sums_name}: {n}")
    else:
        fail(f"face2: cannot verify, {sums_name} absent from release {tag}")

    # ---- face 3: canonical doc references resolve in this release ----
    try:
        doc = open(args.doc, encoding="utf-8").read()
    except OSError as why:
        fail(f"face3: cannot read canonical doc {args.doc}: {why}")
        doc = ""
    refs = set(re.findall(r"SHA256SUMS\.txt(?:\.asc)?", doc))
    refs |= set(re.findall(r"vidi-mine-\d+\.\d+\.\d+-x64\.msi", doc))
    refs |= set(re.findall(r"vidi-mine_\d+\.\d+\.\d+-1_amd64\.deb", doc))
    if not refs:
        fail(f"face3: canonical doc {args.doc} references no asset names at all")
    for r in sorted(refs):
        shape_ok = any(rx.match(r) for rx, _ in DOC_SHAPES)
        present = r in names
        if shape_ok and not present:
            fail(f"face3: doc references {r} but release {tag} has no such asset")
        if not shape_ok:
            fail(f"face3: doc references asset name outside the release shape: {r}")

    if failures:
        print(f"GATE FAIL on {tag}: {len(failures)} break(s)")
        return 1
    print(f"GATE PASS on {tag}: assets={len(assets)} "
          f"(sums-consistent, doc references resolve)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
