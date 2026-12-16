#!/usr/bin/env python3
"""
test_pack_hygiene.py - Automated Public-Release Hygiene and Verification Suite
for vettech-bench-verify.

Scans every file in the repository to verify:
  1. Zero private RFC1918 LAN IPs (192.168.x.x, 10.x.x.x, 172.16-31.x.x).
  2. Zero local filesystem paths (Windows drive paths, /Users/, /home/, /srv/).
  3. Zero non-public email addresses (only ron@vettechhomefront.com is permitted).
  4. Zero Unicode em/en dashes or Unicode minus signs, zero "patent issued" or "real physics".
  5. Zero __pycache__ directories and zero NaN/Inf in any JSON file.
  6. Optional maintainer --extra-blocklist JSON/text regex file for local pre-release IP audits.
  7. 100% PASS on verify_bench_numbers.py, score_56fact_responses.py --self-test,
     and measure_nvml_power.py --self-test.

MIT License (applies strictly to this public verification script).
"""

from __future__ import annotations

import argparse
import json
import pathlib
import re
import subprocess
import sys

ROOT = pathlib.Path(__file__).resolve().parent.parent

GENERIC_FORBIDDEN: list[tuple[str, str]] = [
    ("rfc1918_192_168", r"\b192\.168\.\d{1,3}\.\d{1,3}\b"),
    ("rfc1918_10", r"\b10\.\d{1,3}\.\d{1,3}\.\d{1,3}\b"),
    ("rfc1918_172", r"\b172\.(?:1[6-9]|2\d|3[01])\.\d{1,3}\.\d{1,3}\b"),
    ("windows_abs_path", r"\b[A-Za-z]:\\(?:Users|AI_proj|research|Backups|Windows|Program Files)"),
    ("unix_home_or_srv_path", r"/(?:home|Users|srv)/[A-Za-z0-9._-]+"),
    ("unicode_dashes", r"[\u2012\u2013\u2014\u2015\u2212]"),
    ("claim_rails", r"patent\s+issued|real\s+physics"),
]

ALLOWED_EMAILS = {"ron@vettechhomefront.com"}
EMAIL_RE = re.compile(r"[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}")


def load_extra_patterns(path: pathlib.Path | None) -> list[tuple[str, str, int]]:
    if path is None:
        return []
    out: list[tuple[str, str, int]] = []
    for i, raw in enumerate(path.read_text(encoding="utf-8").splitlines(), 1):
        ln = raw.strip()
        if not ln or ln.startswith("#"):
            continue
        if ln.startswith("CS:"):
            out.append((f"extra_L{i}", ln[3:], 0))
        else:
            out.append((f"extra_L{i}", ln, re.IGNORECASE))
    return out


def scan_all_files(extra_patterns: list[tuple[str, str, int]]) -> list[str]:
    violations: list[str] = []
    self_path = pathlib.Path(__file__).resolve()

    for p in sorted(ROOT.rglob("*")):
        if ".git" in p.parts:
            continue
        if "__pycache__" in p.parts:
            violations.append(f"PYCACHE_FOUND: {p.relative_to(ROOT)}")
            continue
        if not p.is_file():
            continue

        rel = p.relative_to(ROOT).as_posix()
        txt = p.read_text(encoding="utf-8")
        is_self = p.resolve() == self_path

        if not is_self:
            for tag, pat in GENERIC_FORBIDDEN:
                # Synthetic 56-fact profile fixture includes synthetic /24 subnet strings (e.g. 10.40.151.0/24)
                if tag == "rfc1918_10" and rel == "harness/benchmark_56fact_prompts.json":
                    continue
                m = re.search(pat, txt, flags=re.IGNORECASE)
                if m:
                    snippet = txt[max(0, m.start() - 25) : m.end() + 25].replace("\n", " ")
                    violations.append(f"[{tag}] {rel}: matched {m.group(0)!r} in {snippet!r}")
        else:
            if re.search(r"[\u2012\u2013\u2014\u2015\u2212]", txt):
                violations.append(f"[unicode_dashes] {rel}")

        for tag, pat, flags in extra_patterns:
            m = re.search(pat, txt, flags=flags)
            if m:
                snippet = txt[max(0, m.start() - 25) : m.end() + 25].replace("\n", " ")
                violations.append(f"[{tag}] {rel}: matched {m.group(0)!r} in {snippet!r}")

        for m in EMAIL_RE.finditer(txt):
            em = m.group(0).lower()
            # Permit explicit public contact email and RFC 2606 reserved synthetic .invalid test addresses
            if em not in ALLOWED_EMAILS and not em.endswith(".invalid"):
                violations.append(f"[non_public_email] {rel}: {em!r}")

        if p.suffix.lower() == ".json":
            obj = json.loads(txt)
            json.dumps(obj, allow_nan=False)

    return violations


def run_subcheck(cmd: list[str], label: str) -> None:
    res = subprocess.run(cmd, cwd=str(ROOT), capture_output=True, text=True, check=False)
    if res.returncode != 0:
        print(f"FAIL [{label}] rc={res.returncode}\nSTDOUT:\n{res.stdout}\nSTDERR:\n{res.stderr}")
        sys.exit(1)
    print(f"PASS [{label}]")


def main() -> None:
    ap = argparse.ArgumentParser(description="Verify public pack hygiene, checksums, and benchmark math.")
    ap.add_argument("--extra-blocklist", type=pathlib.Path, default=None, help="Optional local regex blocklist file.")
    args = ap.parse_args()

    extra = load_extra_patterns(args.extra_blocklist)
    violations = scan_all_files(extra)
    if violations:
        print(f"HYGIENE_SCAN_FAIL ({len(violations)} violations):")
        for v in violations:
            print(" ", v)
        sys.exit(1)
    print(f"PASS [pack_hygiene_scan: 0 violations, extra_rules={len(extra)}]")

    py = sys.executable
    run_subcheck([py, "-I", "-B", str(ROOT / "verify_bench_numbers.py")], "verify_bench_numbers.py")
    run_subcheck([py, "-I", "-B", str(ROOT / "harness" / "score_56fact_responses.py"), "--self-test"], "score_56fact_responses.py --self-test")
    run_subcheck([py, "-I", "-B", str(ROOT / "harness" / "measure_nvml_power.py"), "--self-test"], "measure_nvml_power.py --self-test")
    run_subcheck([py, "-I", "-B", str(ROOT / "harness" / "run_stock_baselines.py"), "--self-test"], "run_stock_baselines.py --self-test")
    run_subcheck([py, "-I", "-B", str(ROOT / "harness" / "run_stock_baselines.py"), "--help"], "run_stock_baselines.py --help (isolated)")
    print("ALL_PACK_HYGIENE_AND_VERIFICATION_CHECKS_PASSED=TRUE")


if __name__ == "__main__":
    main()
