"""Export the GPR risk keyword dictionary with English translations to docs/risk_keywords.csv.

Columns: category, pattern (regex used for matching), english. Meant for English-speaking researchers.

Usage: uv run python scripts/export_risk_keywords.py
"""

import argparse
import csv
from pathlib import Path

from gpr_common import RISK_KEYWORDS


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--out", type=Path, default=Path("docs/risk_keywords.csv"))
    args = parser.parse_args()

    args.out.parent.mkdir(parents=True, exist_ok=True)
    with args.out.open("w", newline="", encoding="utf-8-sig") as f:
        writer = csv.writer(f)
        writer.writerow(["category", "pattern", "english"])
        for category, keywords in RISK_KEYWORDS.items():
            for pattern, english in keywords:
                writer.writerow([category, pattern, english])
    print(f"Wrote {sum(map(len, RISK_KEYWORDS.values()))} risk keywords to {args.out}")


if __name__ == "__main__":
    main()
