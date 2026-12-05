"""Static repository / notebook integrity checks (no GPU, no network)."""
import ast, json, re
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
FORBIDDEN = re.compile("ng" + "rok", re.I)


def test_notebook_valid_and_clean():
    nb = json.loads((ROOT / "notebooks" / "Basira_Updated.ipynb").read_text())
    assert nb["nbformat"] == 4 and len(nb["cells"]) > 20
    code = [("".join(c["source"])) for c in nb["cells"] if c["cell_type"] == "code"]
    for s in code:
        ast.parse(s)
    allsrc = "\n".join("".join(c["source"]) for c in nb["cells"])
    assert not FORBIDDEN.search(allsrc)
    # A-cells run in order A1..A17, original validation cells preserved after them
    heads = [s.splitlines()[0] for s in code]
    a = [h for h in heads if re.match(r"# A\d+ ", h)]
    nums = [int(re.match(r"# A(\d+) ", h).group(1)) for h in a]
    assert nums == sorted(nums) and nums[0] == 1 and nums[-1] == 17
    assert sum(1 for h in heads if h.startswith("# B") and "orig. Cell" in h) == 16


def test_notebook_references_existing_files():
    nb = "\n".join("".join(c["source"]) for c in json.loads((ROOT / "notebooks" / "Basira_Updated.ipynb").read_text())["cells"])
    for rel in re.findall(r'"((?:app|scripts|frontend|models)/[\w/.]+\.\w+)"', nb):
        assert (ROOT / rel).exists(), rel
    assert "python\", \"-m\", \"app.api\"" in nb.replace("'", '"') or "app.api" in nb


def test_no_forbidden_tunnel_anywhere_and_no_secrets():
    for p in ROOT.rglob("*"):
        if p.is_file() and p.suffix in {".py", ".md", ".txt", ".yml", ".yaml", ".js", ".html", ".json", ".ipynb"} and "__pycache__" not in p.parts:
            t = p.read_text(errors="ignore")
            assert not FORBIDDEN.search(t), p
            assert not re.search(r"ghp_[A-Za-z0-9]{20,}|github_pat_[A-Za-z0-9_]{20,}", t), p


def test_python_modules_import():
    import importlib
    for m in ("app.api.main", "app.api.security", "app.api.settings", "app.workers.job_manager", "app.services.api_pipeline"):
        importlib.import_module(m)


def test_requirements_declare_api_deps():
    req = (ROOT / "requirements.txt").read_text() + (ROOT / "requirements-api.txt").read_text()
    for pkg in ("fastapi", "uvicorn", "python-multipart"):
        assert pkg in req
