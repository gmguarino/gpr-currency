"""Export the GPR risk keyword dictionary with English translations to docs/risk_keywords.csv.

Columns: category, pattern (regex used for matching), english. Meant for English-speaking researchers.

Also writes docs/sanction_risk_keywords.csv (kind, group, pattern, english): the sanctioner aliases (EU, the West)
and the sanction keywords of the R^US stage 1 (sanction_risk_candidates.py).

Usage: uv run python scripts/export_risk_keywords.py
"""

import argparse
import csv
from pathlib import Path

from gpr_common import RISK_KEYWORDS
from sanction_risk_common import SANCTIONER_ALIASES, sanction_keywords


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--out", type=Path, default=Path("docs/risk_keywords.csv"))
    parser.add_argument("--sanction-out", type=Path, default=Path("docs/sanction_risk_keywords.csv"))
    args = parser.parse_args()

    args.out.parent.mkdir(parents=True, exist_ok=True)
    with args.out.open("w", newline="", encoding="utf-8-sig") as f:
        writer = csv.writer(f)
        writer.writerow(["category", "pattern", "english"])
        for category, keywords in RISK_KEYWORDS.items():
            for pattern, english in keywords:
                writer.writerow([category, pattern, english])
    print(f"Wrote {sum(map(len, RISK_KEYWORDS.values()))} risk keywords to {args.out}")

    with args.sanction_out.open("w", newline="", encoding="utf-8-sig") as f:
        writer = csv.writer(f)
        writer.writerow(["kind", "group", "pattern", "english"])
        for group, aliases in SANCTIONER_ALIASES.items():
            for pattern, english in aliases:
                writer.writerow(["sanctioner_alias", group, pattern, english])
        for pattern, english in sanction_keywords():
            writer.writerow(["sanction_keyword", "", pattern, english])
    print(f"Wrote the R^US stage-1 aliases and sanction keywords to {args.sanction_out}")


if __name__ == "__main__":
    main()
