#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
verify_repo_integrity.py
Offline integrity, SHA-256, markdown-link, dash-purity, and trace-row verifier
for Nondual-Observer/cuckoo-v1.
"""
from __future__ import annotations

import hashlib
import json
import py_compile
import re
import sys
import tempfile
from pathlib import Path

REPO = Path(__file__).resolve().parent.parent
MANIFEST = REPO / "verification" / "SHA256_MANIFEST.json"
CERT = REPO / "verification" / "METRICS_CERTIFICATE.json"


def sha256_file(p: Path) -> str:
    h = hashlib.sha256()
    with p.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def main() -> None:
    man = json.loads(MANIFEST.read_text(encoding="utf-8"))
    cert = json.loads(CERT.read_text(encoding="utf-8"))

    # 1. Verify all SHA-256 entries
    checked = 0
    for rel, expected in sorted(man["files_sha256"].items()):
        p = REPO / rel
        assert p.exists(), f"Missing file: {rel}"
        got = sha256_file(p)
        assert got == expected, f"SHA-256 mismatch for {rel}: expected {expected}, got {got}"
        checked += 1

    # 2. Verify row counts of all JSONL traces
    for rel, exp_rows in sorted(cert["trace_row_counts"].items()):
        p = REPO / rel
        assert p.exists(), f"Missing trace: {rel}"
        n = sum(1 for l in p.open(encoding="utf-8") if l.strip())
        assert n == exp_rows, f"Row count mismatch for {rel}: expected {exp_rows}, got {n}"

    # 3. Verify zero em/en-dashes, zero host path leaks, zero broken relative links
    md_files = list(REPO.rglob("*.md"))
    link_re = re.compile(r"!?\[[^\]]*\]\(([^)]+)\)")
    for md in md_files:
        txt = md.read_text(encoding="utf-8")
        assert "\u2014" not in txt and "\u2013" not in txt, f"Em/en-dash found in {md.relative_to(REPO)}"
        host_prefix = "/" + "Users/"
        assert host_prefix not in txt, f"Host path leak in {md.relative_to(REPO)}"
        assert "@gmail.com" not in txt and "@yandex." not in txt, f"Email leak in {md.relative_to(REPO)}"
        if md.name.endswith("_EN.md") or md.name == "README.md":
            assert "ТНР" not in txt, f"Cyrillic TNR leak in EN file {md.relative_to(REPO)}"
        for m in link_re.finditer(txt):
            target = m.group(1).strip()
            if target.startswith(("http://", "https://", "#", "mailto:")):
                continue
            target_path = target.split("#", 1)[0]
            if not target_path:
                continue
            resolved = (md.parent / target_path).resolve()
            assert resolved.exists(), f"Broken relative link in {md.relative_to(REPO)}: {target}"

    # 4. Syntax-check all Python files in an isolated temp dir (zero __pycache__ pollution)
    assert not list(REPO.rglob("__pycache__")), "Found __pycache__ inside repository!"
    forbidden_internal = ("SPH_ROT", "angle_deg", "step2_edit", "v31_staging", "37_sph15", "TNRSPH02")
    with tempfile.TemporaryDirectory() as tmpdir:
        for i, pyf in enumerate(sorted(REPO.rglob("*.py"))):
            py_txt = pyf.read_text(encoding="utf-8")
            if pyf.name != "verify_repo_integrity.py":
                for tok in forbidden_internal:
                    assert tok not in py_txt, f"Internal marker '{tok}' found in {pyf.relative_to(REPO)}"
            py_compile.compile(str(pyf), cfile=str(Path(tmpdir) / f"check_{i}.pyc"), doraise=True)
    for jf in sorted((REPO / "specs").glob("*.json")):
        jtxt = jf.read_text(encoding="utf-8")
        for tok in forbidden_internal:
            assert tok not in jtxt, f"Internal marker '{tok}' found in {jf.relative_to(REPO)}"

    print(f"[PASS] Verified {checked} SHA-256 checksums, {len(cert['trace_row_counts'])} trace files, {len(md_files)} markdown docs (0 broken links, 0 em/en dashes, 0 leaks), and all Python engines (0 __pycache__)!")


if __name__ == "__main__":
    main()
