"""Import smoke test: every core module loads in a full environment.

Skipped automatically when the heavy dependencies (torch, stanza, spaCy model) are missing,
so it is not part of the fast CI job. Run it locally after `pip install -r requirements.txt`
and `python -m spacy download ru_core_news_lg`.
"""
import importlib

import pytest

pytest.importorskip("torch")
pytest.importorskip("stanza")
pytest.importorskip("spacy")
pytest.importorskip("ru_core_news_lg", reason="python -m spacy download ru_core_news_lg")

MODULES = [
    "morph_analyzer",
    "dependency_parsing",
    "constituency_tree_builder.creator",
    "constituency_tree_builder.utils",
    "helper.utils",
]


@pytest.mark.parametrize("name", MODULES)
def test_module_imports(name):
    importlib.import_module(name)
