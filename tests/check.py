import ast, re, json, types
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

tree = ast.parse(open("app.py", encoding="utf8").read())
for n in tree.body:
    if (
        isinstance(n, ast.FunctionDef)
        and not n.decorator_list
        or isinstance(n, ast.Assign)
        and getattr(n.targets[0], "id", "")
        in ("SKILLS", "ALIASES", "SPANISH", "TRANSLATIONS", "OLLAMA_URL", "MODEL_NAME")
    ):
        exec(compile(ast.Module([n], []), "app", "exec"))
st = types.SimpleNamespace(session_state=types.SimpleNamespace(ai_debug=[]))
for language, r, j, answer in [
    (
        "English",
        "Python Data Analysis",
        "SQL Data Analysis",
        "Describe how you used Python for analytics.",
    ),
    (
        "中文",
        "Python数据分析",
        "SQL数据分析",
        "请说明使用 Python 进行数据分析的具体过程。",
    ),
    (
        "Español",
        "Python análisis de datos",
        "SQL análisis de datos",
        "Describe cómo usaste Python para el análisis.",
    ),
]:
    print(tr("Your Resume"), calculate_match(r, j), analyze_skill_gap(r, j))

    def post(url, json, timeout):
        assert {
            "中文": "Simplified Chinese",
            "Español": "Spanish",
            "English": "English",
        }[language] in json["messages"][0]["content"]
        return types.SimpleNamespace(
            raise_for_status=lambda: None,
            json=lambda: dict(
                message=dict(
                    content=__import__("json").dumps(
                        {k: [answer] for k in json["format"]["required"]}
                    )
                )
            ),
        )

    requests = types.SimpleNamespace(post=post)
    assert len(generate_resume_advice(r, j, set(), set(), 50, language)) == 4
    assert analyze_skill_gap(r, "SQL Data Analysis")[3] == 50
assert calculate_hybrid_match(40, 80, 90) == 76
print("OK")
assert calculate_hybrid_match(None, 80, None) == 80
assert calculate_hybrid_match(None, None, None) is None
assert analyze_skill_gap("SQL", "hello")[3] is None
assert "Java" not in extract_skills("JavaScript")
for bad in ["Evidence-based candidate strength", "", "very short"]:
    try:
        validate_advice(
            {
                k: [bad]
                for k in ("strengths", "improvements", "optimization", "learning_plan")
            }
        )
        raise AssertionError("Invalid item accepted")
    except ValueError:
        pass
print("Validation and missing-score tests passed.")
