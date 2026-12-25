"""Offline evaluation using the matching functions from the bundled Streamlit app."""

from pathlib import Path
import ast, os, csv, re
import numpy as np
from scipy.stats import spearmanr
from sklearn.metrics import ndcg_score
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity
from sentence_transformers import SentenceTransformer

root = Path(__file__).resolve().parent.parent
source = ast.parse((root / "app.py").read_text(encoding="utf8"))
# Load only the matching functions, without launching Streamlit.
for node in source.body:
    if (
        isinstance(node, ast.FunctionDef)
        and node.name
        in {
            "normalize",
            "terms",
            "extract_skills",
            "analyze_skill_gap",
            "calculate_match",
            "calculate_semantic_match",
            "calculate_hybrid_match",
            "split_text",
        }
        or isinstance(node, ast.Assign)
        and getattr(node.targets[0], "id", "") in {"SKILLS", "ALIASES"}
    ):
        exec(compile(ast.Module([node], []), "app.py", "exec"))
lines = (root / "data" / "cases.txt").read_text(encoding="utf8").splitlines()
roles, grades, resumes, jobs = [], [], [], []
for i in range(0, len(lines), 4):
    role, levels = lines[i].split("|")
    roles.append(role)
    grades.append(list(map(int, levels.split())))
    texts = [line.split("|") for line in lines[i + 1 : i + 4]]
    resumes.append([r for r, j in texts])
    jobs.append([j for r, j in texts])
assert np.shape(grades) == (8, 8)
model = SentenceTransformer(
    os.getenv(
        "CM_MODEL", "sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2"
    ),
    device="cpu",
)
chunks = sorted(
    {chunk for row in resumes + jobs for t in row for chunk in split_text(t, model)}
)
vectors = dict(zip(chunks, model.encode(chunks, normalize_embeddings=True)))


class Cached:
    tokenizer = model.tokenizer
    max_seq_length = model.max_seq_length

    def encode(self, items, normalize_embeddings):
        return np.stack([vectors[x] for x in items])


def load_embedding_model():
    return Cached()


def write(name, rows):
    with (root / "results" / name).open("w", encoding="utf-8-sig", newline="") as f:
        csv.writer(f).writerows(rows)


langs = ["EN", "ZH", "ES"]
methods = ["TF-IDF", "Embedding", "Skill", "Hybrid"]
pairs = [["resume", "job", "resume_lang", "job_lang", "grade", *methods]]
groups = {}
for a, la in enumerate(langs):
    for b, lb in enumerate(langs):
        for i, role in enumerate(roles):
            r = resumes[i][a]
            scores = []
            for j, target in enumerate(roles):
                jd = jobs[j][b]
                t = calculate_match(r, jd)
                e = calculate_semantic_match(r, jd)
                c = analyze_skill_gap(r, jd)[3]
                assert c is not None
                row = [t, e, c, calculate_hybrid_match(t, e, c)]
                scores.append(row)
                pairs.append([role, target, la, lb, grades[i][j], *row])
            y = np.array(grades[i])
            for method, v in zip(methods, np.array(scores).T):
                rho = spearmanr(y, v).statistic if np.ptp(v) else np.nan
                values = [
                    rho,
                    ndcg_score(y[None, :], v[None, :], k=5),
                    np.abs(v - y * 100 / 3).mean(),
                    (y[v == v.max()] == 3).mean(),
                ]
                for name in ["all", "same" if a == b else "cross", la + "-" + lb]:
                    groups.setdefault((name, method), []).append(values)
rows = [
    [
        "group",
        "method",
        "queries",
        "defined_rho",
        "spearman",
        "ndcg5",
        "mae_points",
        "top1_tie_adjusted",
    ]
]
for (name, method), vals in groups.items():
    rows.append(
        [
            name,
            method,
            len(vals),
            int(np.isfinite(np.array(vals)[:, 0]).sum()),
            *np.nanmean(vals, axis=0).round(4),
        ]
    )
assert len(pairs) == 577
write("scores.csv", pairs)
write("metrics.csv", rows)
for r in rows[:13]:
    print(*r)
