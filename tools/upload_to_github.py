#!/usr/bin/env python3
"""Upload this folder to GitHub through the Git Data API (no git required).

Usage:
    set GITHUB_TOKEN to a token that can write repository contents, then
    python tools/upload_to_github.py
Options:
    --dry-run   list the files that would be uploaded and exit
    --owner / --repo / --branch / --message
The token is read from the environment only. Nothing is written to disk.
"""
import argparse
import base64
import json
import os
import sys
import time
import urllib.error
import urllib.parse
import urllib.request
from pathlib import Path

API = "https://api.github.com"
ROOT = Path(__file__).resolve().parents[1]
SKIP_DIRS = {".git", "__pycache__", ".venv", "venv"}


def api(method, path, token, body=None, retries=4):
    url = API + path
    data = None if body is None else json.dumps(body).encode("utf-8")
    req = urllib.request.Request(url, data=data, method=method)
    req.add_header("Authorization", "Bearer " + token)
    req.add_header("Accept", "application/vnd.github+json")
    req.add_header("X-GitHub-Api-Version", "2022-11-28")
    req.add_header("User-Agent", "lvc-upload-script")
    if data is not None:
        req.add_header("Content-Type", "application/json; charset=utf-8")
    for attempt in range(retries + 1):
        try:
            with urllib.request.urlopen(req, timeout=120) as r:
                raw = r.read().decode("utf-8")
                return json.loads(raw) if raw else {}
        except urllib.error.HTTPError as e:
            detail = e.read().decode("utf-8", "replace")
            # Secondary rate limits / server errors: wait and retry.
            if e.code in (429, 500, 502, 503, 504) and attempt < retries:
                time.sleep(3 * (attempt + 1))
                continue
            raise SystemExit(f"GitHub API error {e.code} on {method} {path}: {detail[:800]}")
        except urllib.error.URLError as e:
            if attempt < retries:
                time.sleep(3 * (attempt + 1))
                continue
            raise SystemExit(f"Network error on {method} {path}: {e}")
    raise SystemExit("unreachable")


def collect_files():
    out = []
    for dirpath, dirnames, filenames in os.walk(ROOT):
        dirnames[:] = sorted(d for d in dirnames if d not in SKIP_DIRS)
        for fn in sorted(filenames):
            if fn.endswith((".pyc", ".pyo")):
                continue
            p = Path(dirpath) / fn
            out.append((p.relative_to(ROOT).as_posix(), p))
    return out


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--owner", default=os.environ.get("GITHUB_OWNER", "yanghuahui"))
    ap.add_argument("--repo", default=os.environ.get("GITHUB_REPO", "lvc-trust-scheduling"))
    ap.add_argument("--branch", default=os.environ.get("GITHUB_BRANCH", "main"))
    ap.add_argument("--message", default="Add simulation code and reprocessed results for the local-state disagreement trust study")
    ap.add_argument("--dry-run", action="store_true")
    args = ap.parse_args()

    files = collect_files()
    total = sum(p.stat().st_size for _, p in files)
    print(f"Root    : {ROOT}")
    print(f"Target  : {args.owner}/{args.repo} @ {args.branch}")
    print(f"Files   : {len(files)} ({total:,} bytes)")
    if args.dry_run:
        for rel, p in files:
            print(f"  {rel}")
        print("Dry run only; nothing sent to GitHub.")
        return

    token = os.environ.get("GITHUB_TOKEN")
    if not token:
        raise SystemExit("ERROR: GITHUB_TOKEN is not set. Create a token with repository contents read/write and set the variable first.")

    repo = api("GET", f"/repos/{args.owner}/{args.repo}", token)
    print(f"Remote size before push: {repo.get('size')} KB; default branch: {repo.get('default_branch')}")

    parent_sha = None
    base_tree = None
    try:
        ref = api("GET", f"/repos/{args.owner}/{args.repo}/git/ref/heads/{args.branch}", token)
        parent_sha = ref["object"]["sha"]
        parent = api("GET", f"/repos/{args.owner}/{args.repo}/git/commits/{parent_sha}", token)
        base_tree = parent["tree"]["sha"]
        print(f"Existing branch tip: {parent_sha} (adding on top of this tree)")
    except SystemExit as e:
        print("Branch does not exist yet; a new root commit will be created.")

    entries = []
    for i, (rel, p) in enumerate(files, 1):
        b64 = base64.b64encode(p.read_bytes()).decode("ascii")
        blob = api("POST", f"/repos/{args.owner}/{args.repo}/git/blobs", token, {"content": b64, "encoding": "base64"})
        entries.append({"path": rel, "mode": "100644", "type": "blob", "sha": blob["sha"]})
        if i % 25 == 0 or i == len(files):
            print(f"  uploaded blob {i} / {len(files)}")

    tree_body = {"tree": entries}
    if base_tree:
        tree_body["base_tree"] = base_tree
    tree = api("POST", f"/repos/{args.owner}/{args.repo}/git/trees", token, tree_body)
    commit_body = {"message": args.message, "tree": tree["sha"], "parents": [parent_sha] if parent_sha else []}
    commit = api("POST", f"/repos/{args.owner}/{args.repo}/git/commits", token, commit_body)
    if parent_sha:
        api("PATCH", f"/repos/{args.owner}/{args.repo}/git/refs/heads/{args.branch}", token, {"sha": commit["sha"], "force": False})
    else:
        api("POST", f"/repos/{args.owner}/{args.repo}/git/refs", token, {"ref": f"refs/heads/{args.branch}", "sha": commit["sha"]})
    print("Upload complete.")
    print(f"Commit : {commit['sha']}")
    print(f"Tree   : {tree['sha']}")
    print(f"Repo   : https://github.com/{args.owner}/{args.repo}")


if __name__ == "__main__":
    main()
