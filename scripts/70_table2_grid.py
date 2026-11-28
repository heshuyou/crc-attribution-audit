"""Step 70: assemble the family x backbone grid from the frozen summary.

Reads only source_data/figures/fig3_family_grid.json, the same file used to draw
Fig. 3, so the manuscript row values cannot drift from the experiment outputs.
Emits markdown for the Table 2 rows and for the grid table, plus the patch
bootstrap and t intervals that accompany each row.

Outputs: results/manuscript_checks/table2_grid.json and table2_grid.md
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

from common import ROOT  # noqa: E402
OUT = ROOT / "results" / "manuscript_checks"
GRID = ROOT / "source_data" / "figures" / "fig3_family_grid.json"


def r(x: float, n: int = 3) -> str:
    return f"{x:.{n}f}"


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    if not GRID.exists():
        raise SystemExit(f"missing frozen grid: {GRID}")

    frozen = json.loads(GRID.read_text(encoding="utf-8"))
    rows = frozen["rows"]
    extra = frozen.get("extra", {})
    by_project = frozen.get("by_project", {})

    lines = [
        "| Backbone | Family | Internal acc. | External acc. | P internal | P external | Ext. - int. | 95% CI | Folds positive |",
        "|---|---|---|---|---|---|---|---|---|",
    ]
    for row in rows:
        ci = "[" + ", ".join(f"{x:+.3f}" for x in row["ci"]) + "]" if row.get("ci") else "-"
        fp = f"{row['folds_positive']}/5 folds" if row.get("folds_positive") is not None else "single fold"
        lines.append(
            f"| {row['backbone']} | {row['family']} | {r(row['acc_internal'], 4)} | "
            f"{r(row['acc_external'], 4)} | {r(row['p_internal'])} | {r(row['p_external'])} | "
            f"{row['diff']:+.3f} | {ci} | {fp} |"
        )

    (OUT / "table2_grid.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    payload = {"rows": rows, "extra": extra, "by_project": by_project}
    (OUT / "table2_grid.json").write_text(json.dumps(payload, indent=2), encoding="utf-8")
    print("\n".join(lines))
    print(json.dumps(extra, indent=2))


if __name__ == "__main__":
    main()
