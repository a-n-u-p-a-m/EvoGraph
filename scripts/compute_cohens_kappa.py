"""Compute Cohen's kappa agreement between LLM-as-a-Judge and human labels on the 100-row CSV."""

from __future__ import annotations

import csv
import sys
from pathlib import Path


def cohens_kappa(y1: list[int], y2: list[int]) -> float:
    assert len(y1) == len(y2) and len(y1) > 0
    n = len(y1)
    agree = sum(1 for a, b in zip(y1, y2, strict=True) if a == b)
    p_o = agree / n
    p1_yes = sum(1 for a in y1 if a == 1) / n
    p2_yes = sum(1 for b in y2 if b == 1) / n
    p_e = p1_yes * p2_yes + (1.0 - p1_yes) * (1.0 - p2_yes)
    if abs(1.0 - p_e) < 1e-12:
        return 1.0
    return (p_o - p_e) / (1.0 - p_e)


def main() -> None:
    default_csv = "data/experiments/human_eval_labeling_sheet.csv"
    path = Path(sys.argv[1] if len(sys.argv) > 1 else default_csv)
    llm_labels: list[int] = []
    human_labels: list[int] = []
    with path.open("r", encoding="utf-8") as fh:
        for row in csv.DictReader(fh):
            h = row.get("human_label_0_or_1", "").strip()
            l_val = row.get("llm_judge_label", "").strip()
            if h in ("0", "1") and l_val in ("0", "1"):
                human_labels.append(int(h))
                llm_labels.append(int(l_val))
    if not human_labels:
        print(f"No filled `human_label_0_or_1` rows found in {path} yet.")
        return
    k = cohens_kappa(llm_labels, human_labels)
    matches = sum(1 for a, b in zip(llm_labels, human_labels, strict=True) if a == b)
    raw_acc = matches / len(human_labels)
    print(f"Labeled: {len(human_labels)} | Raw agree: {raw_acc:.4f} | Cohen's kappa: {k:.4f}")


if __name__ == "__main__":
    main()
