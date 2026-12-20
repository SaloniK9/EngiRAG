"""Reproduce the model-free reference table without launching the UI."""

import csv
from pathlib import Path
from statistics import mean

from app.study_engine import Arm, Study, execute
from app.study_pipelines import PIPELINES


def main():
    arms = [
        Arm(strategy="recursive", size=1000, overlap=150, index=method)
        for method, info in PIPELINES.items()
        if info["need"] == "none"
    ]
    config = Study(name="Engineering pilot", arms=arms, k=5)
    data = execute(config, None, None, lambda *args: None)
    path = Path(__file__).resolve().parents[1] / "experiments" / "pilot-results.csv"
    with path.open("w", encoding="utf8", newline="") as file:
        out = csv.writer(file)
        out.writerow(
            [
                "method",
                "queries",
                "scored",
                "recall_at_5",
                "mrr",
                "ndcg_at_5",
                "mean_context_chars",
            ]
        )
        for arm, result in zip(arms, data["arms"]):
            rows = result["rows"]
            if any("error" in row for row in rows):
                raise RuntimeError(f"Incomplete pilot for {arm.index}")
            metrics = [row["metrics"] for row in rows if row["metrics"]]
            scores = [
                round(mean(m[key] for m in metrics), 5)
                for key in ("recall", "mrr", "ndcg")
            ]
            out.writerow(
                [
                    arm.index,
                    len(rows),
                    len(metrics),
                    *scores,
                    round(mean(row["context_chars"] for row in rows)),
                ]
            )
    print(path)


if __name__ == "__main__":
    main()
