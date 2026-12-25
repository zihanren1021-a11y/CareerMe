"""Select weights on seven resume profiles, evaluate on the held-out profile."""

from pathlib import Path
import csv
import numpy as np
from sklearn.metrics import ndcg_score

base = Path(__file__).resolve().parent.parent / "results"
with (base / "scores.csv").open(encoding="utf-8-sig") as f:
    data = list(csv.reader(f))[1:]
names = np.array([r[0] for r in data])[::8]
z = np.array([r[4:] for r in data], float).reshape(-1, 8, 5)
y = z[:, :, 0]
grid = [(2, 4, 4)] + [
    (a, b, 10 - a - b) for a in range(11) for b in range(11 - a) if (a, b) != (2, 4)
]


def quality(values):
    return np.array(
        [ndcg_score([label], [pred], k=5) for label, pred in zip(y, values)]
    )


scores = np.stack([quality(z[:, :, 1:4].dot(w).round(1) / 10) for w in grid])
scores[0] = quality(z[:, :, 4])
rows = [
    [
        "held_out",
        "text_pct",
        "semantic_pct",
        "skill_pct",
        "default_ndcg5",
        "selected_ndcg5",
    ]
]
for name in dict.fromkeys(names):
    test = names == name
    idx = scores[:, ~test].mean(1).argmax()
    rows.append(
        [
            name,
            *[v * 10 for v in grid[idx]],
            scores[0, test].mean(),
            scores[idx, test].mean(),
        ]
    )
with (base / "weights.csv").open("w", encoding="utf-8-sig", newline="") as f:
    csv.writer(f).writerows(rows)
print(np.mean([r[-2:] for r in rows[1:]], axis=0))
