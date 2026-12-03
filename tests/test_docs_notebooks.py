"""The tutorials' saved outputs, which the documentation build renders without running code.

Each notebook of `docs/source/vignettes/` records a fingerprint of the code it
ran. A notebook whose code changed afterwards, that holds a cell that did not
run, or that ends a cell with an error it was not meant to raise, would publish
outputs that its code no longer produces.
"""

import copy
import importlib.util
import json
from pathlib import Path

import pytest

DOCS = Path(__file__).resolve().parents[1] / "docs"
NOTEBOOKS = sorted((DOCS / "source" / "vignettes").glob("*.ipynb"))

_spec = importlib.util.spec_from_file_location(
    "notebook_execution", DOCS / "notebook_execution.py"
)
notebook_execution = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(notebook_execution)


def code_cell(source, *, count=1, outputs=(), tags=()):
    return {
        "cell_type": "code",
        "source": source,
        "execution_count": count,
        "outputs": list(outputs),
        "metadata": {"tags": list(tags)},
    }


ERROR_OUTPUT = {"output_type": "error", "ename": "ValueError", "evalue": "no"}


@pytest.fixture
def executed():
    """A small notebook that passes the check."""
    notebook = {
        "cells": [
            {"cell_type": "markdown", "source": "# Title", "metadata": {}},
            code_cell(["%load_ext autotime\n", "import scarf"]),
            code_cell("ds.insert('x', 1)  # twice", outputs=[ERROR_OUTPUT], tags=["raises-exception"]),
            code_cell("", count=None),
        ],
        "metadata": {"executed_at": "2026-12-03T00:00:00+00:00"},
    }
    notebook["metadata"]["executed_code_sha256"] = notebook_execution.code_fingerprint(
        notebook
    )
    return notebook


def test_tutorials_are_found():
    assert len(NOTEBOOKS) >= 11


@pytest.mark.parametrize("path", NOTEBOOKS, ids=lambda path: path.stem)
def test_tutorial_outputs_belong_to_its_code(path):
    notebook_execution.validate_execution(json.loads(path.read_text()), path.stem)


def test_complete_execution_passes(executed):
    notebook_execution.validate_execution(executed, "page")


def test_fingerprint_is_the_same_on_every_python_version(executed):
    # The numbers of Python's token types differ between versions, so the
    # fingerprint names each token. This value was computed on Python 3.12, and
    # CI runs the test on every supported version.
    assert (
        notebook_execution.code_fingerprint(executed)
        == "2f69da52e74c8fcf9fd4f287809124d7d356320328af8e7e978b184b8beb3c3d"
    )


def test_comments_and_blank_lines_do_not_change_the_fingerprint(executed):
    edited = copy.deepcopy(executed)
    edited["cells"][1]["source"] = "%load_ext autotime\n\n# a note\nimport scarf  # the package\n"
    edited["cells"][0]["source"] = "# Another title"
    assert notebook_execution.code_fingerprint(
        edited
    ) == notebook_execution.code_fingerprint(executed)
    notebook_execution.validate_execution(edited, "page")


@pytest.mark.parametrize(
    "source",
    ["%load_ext autotime\nimport scarf as sc", "%load_ext memory\nimport scarf", "import scarf"],
)
def test_changed_code_is_refused(executed, source):
    executed["cells"][1]["source"] = source
    with pytest.raises(ValueError, match="changed after it was executed"):
        notebook_execution.validate_execution(executed, "page")


def test_code_moved_between_cells_is_refused(executed):
    executed["cells"][1]["source"] = "%load_ext autotime"
    executed["cells"].insert(2, code_cell("import scarf"))
    with pytest.raises(ValueError, match="changed after it was executed"):
        notebook_execution.validate_execution(executed, "page")


@pytest.mark.parametrize("key", ["executed_at", "executed_code_sha256"])
def test_missing_execution_record_is_refused(executed, key):
    del executed["metadata"][key]
    with pytest.raises(ValueError, match='make -C docs execute PAGES="page"'):
        notebook_execution.validate_execution(executed, "page")


@pytest.mark.parametrize("count", [None, 0, "1"])
def test_unexecuted_cell_is_refused(executed, count):
    executed["cells"][1]["execution_count"] = count
    with pytest.raises(ValueError, match="Cell 2 of page was not executed"):
        notebook_execution.validate_execution(executed, "page")


def test_unexpected_error_is_refused(executed):
    executed["cells"][1]["outputs"] = [ERROR_OUTPUT]
    with pytest.raises(ValueError, match="Cell 2 of page ended with an error"):
        notebook_execution.validate_execution(executed, "page")


def test_expected_error_that_did_not_happen_is_refused(executed):
    executed["cells"][2]["outputs"] = []
    with pytest.raises(ValueError, match="raised nothing"):
        notebook_execution.validate_execution(executed, "page")


def test_code_that_is_not_python_cannot_be_fingerprinted(executed):
    executed["cells"][1]["source"] = "print('unterminated"
    with pytest.raises(ValueError, match="Cannot read code cell 2"):
        notebook_execution.code_fingerprint(executed)
