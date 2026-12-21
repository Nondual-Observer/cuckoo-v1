#!/usr/bin/env python3
"""Offline repository integrity verifier for Cuckoo v1 (Qwen/Qwen3.5-9B).

Works identically under `python3` and `python3 -O` (zero `assert` statements).
Verifies:
  1. Two-way SHA-256 manifest match against root `SHA256SUMS.txt` (plus zero junk
     files such as `__pycache__`, `.DS_Store`, `._*`, and <100 MB per tracked file).
  2. `benchmarks/self_reported_metrics.json` schema and exact row counts for all
     20 published trace files in `traces/`.
  3. License & upstream Apache-2.0 Section 4 attribution (`LICENSE`, `NOTICE`,
     `THIRD_PARTY_LICENSES/APACHE-2.0-UPSTREAM.txt`).
  4. Zero host path leaks, email leaks, or internal workspace markers across text
     files, plus dash purity in Markdown/CFF docs (en-dash permitted strictly
     inside spaced numeric ranges such as `28 \u2013 31`).
  5. Zero broken relative Markdown links, valid JSON across `*.json` and `*.ipynb`,
     and isolated `py_compile` checks across all Python files (zero `__pycache__`).
"""

from __future__ import annotations

import hashlib
import json
import pathlib
import py_compile
import re
import sys
import tempfile

REPO = pathlib.Path(__file__).resolve().parents[1]
SHA256SUMS = REPO / "SHA256SUMS.txt"
METRICS_JSON = REPO / "benchmarks" / "self_reported_metrics.json"
PATENT_LOCK = "No patent license is granted for commercial use."

LEAK_PATTERNS = [
    re.compile(r"/Users/"),
    re.compile(r"/Volumes/"),
    re.compile(r"C:\\Users\\"),
    re.compile(r"[A-Za-z0-9._%+-]+@(?:gmail|yandex|mail|outlook|icloud|proton)\.[a-z]+", re.I),
    re.compile(r"\[METH-\d+\]"),
    re.compile(r"\bSPH_ROT\b|\bangle_deg\b|\bstep2_edit\b|\bv31_staging\b|\b37_sph15\b|\bTNRSPH02\b"),
    re.compile(r"\bAntigravity\b|\bDOT\.[A-Za-z0-9_]+\b"),
]
EN_DOC_BAD_CYRILLIC = re.compile(r"\bТНР\b")
EN_DASH_BAD_RE = re.compile(r"(?<!\d )\u2013|\u2013(?! \d)")
MD_LINK_RE = re.compile(r"!?\[[^\]]*\]\(([^)]+)\)")
SKIP_DIRS = {".git"}
TEXT_EXTS = {".md", ".py", ".h", ".hpp", ".c", ".cpp", ".json", ".jsonl", ".txt", ".cff", ".ipynb"}
MAX_FILE_BYTES = 100 * 1024 * 1024


def _require(cond: bool, msg: str) -> None:
    if not cond:
        raise RuntimeError(msg)


def sha256_file(path: pathlib.Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def iter_repo_files() -> list[pathlib.Path]:
    files: list[pathlib.Path] = []
    for p in sorted(REPO.rglob("*")):
        rel_parts = p.relative_to(REPO).parts
        if any(part in SKIP_DIRS for part in rel_parts):
            continue
        if p.is_file():
            files.append(p)
    return files


def check_manifest_and_hygiene(all_files: list[pathlib.Path]) -> int:
    _require(SHA256SUMS.is_file(), f"Missing root manifest: {SHA256SUMS}")

    junk: list[str] = []
    oversized: list[str] = []
    actual_rel: dict[str, pathlib.Path] = {}
    for p in all_files:
        rel = p.relative_to(REPO).as_posix()
        parts = p.relative_to(REPO).parts
        if "__pycache__" in parts or p.name == ".DS_Store" or p.name.startswith("._") or p.suffix == ".pyc":
            junk.append(rel)
        if p.stat().st_size >= MAX_FILE_BYTES:
            oversized.append(f"{rel} ({p.stat().st_size} B)")
        if rel != "SHA256SUMS.txt":
            actual_rel[rel] = p

    _require(not junk, f"Forbidden junk files present: {junk[:10]}")
    _require(not oversized, f"Files >= 100 MB in Git repo: {oversized}")

    listed: dict[str, str] = {}
    for lineno, raw in enumerate(SHA256SUMS.read_text(encoding="utf-8").splitlines(), 1):
        line = raw.strip()
        if not line:
            continue
        parts = raw.split("  ", 1)
        _require(len(parts) == 2 and len(parts[0]) == 64, f"Malformed SHA256SUMS.txt line {lineno}: {raw!r}")
        digest, rel = parts[0], parts[1]
        _require(rel not in listed, f"Duplicate entry in SHA256SUMS.txt: {rel}")
        listed[rel] = digest

    missing_on_disk = sorted(set(listed) - set(actual_rel))
    unlisted_on_disk = sorted(set(actual_rel) - set(listed))
    _require(not missing_on_disk, f"Listed in SHA256SUMS.txt but missing on disk: {missing_on_disk[:10]}")
    _require(not unlisted_on_disk, f"Present on disk but missing from SHA256SUMS.txt: {unlisted_on_disk[:10]}")

    for rel, expected in sorted(listed.items()):
        got = sha256_file(actual_rel[rel])
        _require(got == expected, f"SHA-256 mismatch for {rel}: got {got}, expected {expected}")

    return len(listed)


def check_metrics_and_traces() -> int:
    _require(METRICS_JSON.is_file(), f"Missing metrics file: {METRICS_JSON}")
    legacy_cert = REPO / "verification" / "METRICS_CERTIFICATE.json"
    _require(not legacy_cert.exists(), "Legacy verification/METRICS_CERTIFICATE.json must not exist")

    data = json.loads(METRICS_JSON.read_text(encoding="utf-8"))
    counts = data.get("trace_row_counts")
    _require(isinstance(counts, dict) and len(counts) >= 20, "Invalid or incomplete trace_row_counts in self_reported_metrics.json")

    for rel, expected_n in counts.items():
        p = REPO / rel
        _require(p.is_file(), f"Missing trace file: {rel}")
        actual_n = sum(1 for ln in p.read_text(encoding="utf-8").splitlines() if ln.strip())
        _require(actual_n == expected_n, f"Trace row count mismatch in {rel}: got {actual_n}, expected {expected_n}")
    return len(counts)


def check_licenses() -> None:
    lic = REPO / "LICENSE"
    notice = REPO / "NOTICE"
    upstream = REPO / "THIRD_PARTY_LICENSES" / "APACHE-2.0-UPSTREAM.txt"
    _require(lic.is_file(), "Missing LICENSE")
    _require(notice.is_file(), "Missing NOTICE")
    _require(upstream.is_file(), "Missing THIRD_PARTY_LICENSES/APACHE-2.0-UPSTREAM.txt")
    lic_text = lic.read_text(encoding="utf-8")
    _require(PATENT_LOCK in lic_text, f"LICENSE missing required patent notice: {PATENT_LOCK!r}")
    _require("Apache License" in upstream.read_text(encoding="utf-8"), "Invalid upstream Apache-2.0 license text")


def check_docs_leaks_and_json(all_files: list[pathlib.Path]) -> tuple[int, int]:
    md_count = 0
    json_count = 0

    for p in all_files:
        rel = p.relative_to(REPO).as_posix()
        ext = p.suffix.lower()

        if ext in {".json", ".ipynb"}:
            json.loads(p.read_text(encoding="utf-8"))
            json_count += 1

        if ext in TEXT_EXTS and not rel.startswith("traces/") and not rel.startswith("datasets/"):
            txt = p.read_text(encoding="utf-8", errors="ignore")
            for pat in LEAK_PATTERNS:
                if rel == "verification/verify_repo_integrity.py":
                    continue
                m = pat.search(txt)
                _require(m is None, f"Leak pattern {pat.pattern!r} matched in {rel}: {m.group(0)!r}" if m else "")
            if ext == ".md" and ("_RU" not in p.name):
                _require(EN_DOC_BAD_CYRILLIC.search(txt) is None, f"Cyrillic TNR marker in EN doc: {rel}")

        if ext in {".md", ".cff"}:
            txt = p.read_text(encoding="utf-8")
            _require("\u2014" not in txt, f"Em-dash found in {rel}")
            _require(EN_DASH_BAD_RE.search(txt) is None, f"Non-range en-dash found in {rel}")
            if ext == ".md":
                md_count += 1
                for link in MD_LINK_RE.findall(txt):
                    target = link.split("#", 1)[0].strip()
                    if not target or target.startswith(("http://", "https://", "mailto:")):
                        continue
                    resolved = (p.parent / target).resolve()
                    _require(resolved.exists(), f"Broken relative link in {rel}: {link}")

    return md_count, json_count


def check_python_syntax(all_files: list[pathlib.Path]) -> int:
    py_files = [p for p in all_files if p.suffix == ".py"]
    _require(bool(py_files), "No Python files found")
    with tempfile.TemporaryDirectory() as tmpdir:
        tmp = pathlib.Path(tmpdir)
        for idx, p in enumerate(py_files):
            py_compile.compile(str(p), cfile=str(tmp / f"mod_{idx}.pyc"), doraise=True)
    return len(py_files)


def main() -> int:
    all_files = iter_repo_files()
    n_sha = check_manifest_and_hygiene(all_files)
    n_traces = check_metrics_and_traces()
    check_licenses()
    n_md, n_json = check_docs_leaks_and_json(all_files)
    n_py = check_python_syntax(all_files)
    print(
        f"[PASS] Verified {n_sha} SHA-256 checksums, {n_traces} trace files, "
        f"{n_md} markdown docs (0 broken links, 0 bad dashes, 0 leaks), "
        f"{n_json} JSON/notebook files, and {n_py} Python modules (0 __pycache__)!"
    )
    return 0


if __name__ == "__main__":
    sys.exit(main())
