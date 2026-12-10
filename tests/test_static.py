"""Fast checks that need no heavy dependencies (run in CI on every push)."""
import ast
import pathlib
import sys
import warnings

ROOT = pathlib.Path(__file__).resolve().parent.parent
PY_FILES = sorted(p for d in ("src", "legacy", "tests") for p in (ROOT / d).rglob("*.py"))

# import name -> pip package name, when they differ
PIP_NAME = {
    "sklearn": "scikit-learn",
    "git": "GitPython",
    "rouge_score": "rouge-score",
    "bert_score": "bert-score",
    "yaml": "pyyaml",
    "sentence_splitter": "sentence-splitter",
}
# imported names that are not pip packages / not meant to be in requirements.txt
IGNORE = {
    "ru_core_news_lg",  # spaCy model, installed with `python -m spacy download`
    "eval_utils",       # optional Stanford-parser helper, not part of this repo
    "fairseq",          # optional: guarded by FAIRSEQ_AVAILABLE in utils.py
    "pytest", "huggingface_hub",  # dev-only (requirements-dev.txt)
}


def _local_modules():
    names = set()
    for p in (ROOT / "src").rglob("*"):
        if p.suffix == ".py":
            names.add(p.stem)
        elif p.is_dir():
            names.add(p.name)
    return names


def _requirement_names():
    out = set()
    for line in (ROOT / "requirements.txt").read_text(encoding="utf-8").splitlines():
        line = line.split("#")[0].strip()
        if line:
            name = line
            for sep in ("==", ">=", "<=", "~=", ">", "<", "["):
                name = name.split(sep)[0]
            out.add(name.strip().lower().replace("_", "-"))
    return out


def test_all_python_files_compile():
    """Every .py file parses, with SyntaxWarnings (e.g. bad escapes) treated as errors."""
    with warnings.catch_warnings():
        warnings.simplefilter("error", SyntaxWarning)
        for path in PY_FILES:
            compile(path.read_text(encoding="utf-8"), str(path), "exec")


def test_requirements_cover_all_third_party_imports():
    """Catches the 'it imports X but requirements.txt does not list it' class of bugs."""
    local = _local_modules()
    reqs = _requirement_names()
    missing = {}
    for path in (p for p in PY_FILES if "legacy" not in p.parts and "tests" not in p.parts):
        tree = ast.parse(path.read_text(encoding="utf-8"))
        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                tops = [a.name.split(".")[0] for a in node.names]
            elif isinstance(node, ast.ImportFrom) and node.level == 0 and node.module:
                tops = [node.module.split(".")[0]]
            else:
                continue
            for top in tops:
                if top in sys.stdlib_module_names or top in local or top in IGNORE:
                    continue
                pkg = PIP_NAME.get(top, top).lower().replace("_", "-")
                if pkg not in reqs:
                    missing.setdefault(pkg, str(path.relative_to(ROOT)))
    assert not missing, f"not in requirements.txt (first file using each): {missing}"


def test_no_references_to_missing_converter_dir():
    """The DS→PS converter lives in src/ds_to_ps; no code may add the old path to sys.path."""
    offenders = []
    for path in PY_FILES:
        if path.name == "test_static.py":
            continue
        for i, line in enumerate(path.read_text(encoding="utf-8").splitlines(), 1):
            if "sys.path" in line and "constituency-from-dependency" in line:
                offenders.append(f"{path.relative_to(ROOT)}:{i}")
    assert not offenders, offenders
