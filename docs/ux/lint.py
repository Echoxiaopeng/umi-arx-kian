#!/usr/bin/env python3
"""Minimal drift check for collect-web UX docs (seeded lean; not full super-ux)."""
from __future__ import annotations

import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent
REQUIRED = ["README.md", "flows.md", "screens.md"]
COVERAGE_HINT = "web/collect_zmq/index.html"


def main() -> int:
    errors: list[str] = []
    for name in REQUIRED:
        p = ROOT / name
        if not p.is_file():
            errors.append(f"missing {name}")
            continue
        text = p.read_text(encoding="utf-8")
        if name == "flows.md" and "FLW-01" not in text:
            errors.append("flows.md missing FLW-01")
        if name == "screens.md":
            if "SCR-01" not in text:
                errors.append("screens.md missing SCR-01")
            if COVERAGE_HINT not in text:
                errors.append(f"screens.md should cite {COVERAGE_HINT}")
            for m in re.finditer(r"SCR-(\d+)", text):
                pass  # presence only

    plans = ROOT / "plans"
    if plans.is_dir():
        if not any(plans.glob("*.md")):
            errors.append("plans/ is empty")
    else:
        errors.append("missing plans/")

    index = ROOT.parent.parent / COVERAGE_HINT
    if not index.is_file():
        errors.append(f"coverage target missing: {COVERAGE_HINT}")
    else:
        html = index.read_text(encoding="utf-8")
        for needle in ("#collectBtns", "action-group", "library-sync-section", "实时预览"):
            if needle not in html and needle.lstrip("#") not in html:
                # id selectors appear without # in HTML
                alt = needle.lstrip("#")
                if alt not in html:
                    errors.append(f"UI drift: expected `{alt}` in {COVERAGE_HINT}")

    if errors:
        print("ux-lint FAIL")
        for e in errors:
            print(f"  - {e}")
        return 1
    print("ux-lint OK (lean collect-web checks)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
