"""Check that a tutorial notebook's saved outputs belong to its code.

The documentation build renders the outputs saved in each notebook and runs no
code. `docs/modal_docs.py` executes a notebook and records, in the notebook's
metadata, when it ran, with which Scarf version, and a fingerprint of the code
it ran. `validate_execution` fails when the code has changed since, when a cell
did not run, or when a cell ended with an error it was not meant to raise.

The functions read notebooks as plain JSON, so the tests that use them need no
notebook library.
"""

import hashlib
import io
import json
import tokenize

RAISES_EXCEPTION_TAG = "raises-exception"

# Comments, the line breaks of blank and comment-only lines, and the encoding
# marker do not change what a code cell runs.
_UNEXECUTED_TOKENS = frozenset({tokenize.COMMENT, tokenize.NL, tokenize.ENCODING})
# These tokens end a statement, a block or the cell. Their text depends only on
# whether a line break or comment follows, so only their position counts.
_BOUNDARY_TOKENS = frozenset({tokenize.NEWLINE, tokenize.DEDENT, tokenize.ENDMARKER})


def cell_source(cell: dict) -> str:
    """Returns the text of a cell, which notebooks store as a string or a list of lines."""
    source = cell["source"]
    return source if isinstance(source, str) else "".join(source)


def executable_tokens(source: str) -> list[tuple[str, str]]:
    """Returns the tokens of a code cell that decide what it runs.

    An IPython magic such as `%load_ext autotime` is split into tokens like any
    other line, which is enough to notice that it changed. Each token is named,
    because the numbers of the token types differ between Python versions.
    """
    tokens = tokenize.generate_tokens(io.StringIO(source).readline)
    return [
        (
            tokenize.tok_name[token.type],
            "" if token.type in _BOUNDARY_TOKENS else token.string,
        )
        for token in tokens
        if token.type not in _UNEXECUTED_TOKENS
    ]


def code_fingerprint(notebook: dict) -> str:
    """Hashes the code a notebook runs, ignoring comments and blank lines."""
    cells = []
    for index, cell in enumerate(notebook["cells"], start=1):
        if cell["cell_type"] != "code":
            continue
        try:
            cells.append(executable_tokens(cell_source(cell)))
        except (SyntaxError, tokenize.TokenError) as error:
            raise ValueError(
                f"Cannot read code cell {index} as Python to fingerprint it: {error}"
            ) from error
    encoded = json.dumps(cells, ensure_ascii=False, separators=(",", ":"))
    return hashlib.sha256(encoded.encode("utf-8")).hexdigest()


def validate_execution(notebook: dict, name: str) -> None:
    """Raises ValueError unless the notebook's outputs come from a complete run of its code.

    Args:
        notebook: The notebook as parsed JSON.
        name: The notebook's name, for the error message and the command that
            executes it again.
    """
    rerun = f'Execute it again: make -C docs execute PAGES="{name}" MODAL_ENVIRONMENT=...'
    metadata = notebook.get("metadata", {})
    if not metadata.get("executed_at"):
        raise ValueError(f"{name} has no record of an execution. {rerun}")
    fingerprint = metadata.get("executed_code_sha256")
    if not fingerprint:
        raise ValueError(f"{name} has no fingerprint of the code it ran. {rerun}")
    if fingerprint != code_fingerprint(notebook):
        raise ValueError(f"The code of {name} changed after it was executed. {rerun}")
    for index, cell in enumerate(notebook["cells"], start=1):
        if cell["cell_type"] != "code" or not cell_source(cell).strip():
            continue
        count = cell.get("execution_count")
        if type(count) is not int or count < 1:
            raise ValueError(f"Cell {index} of {name} was not executed. {rerun}")
        failed = any(
            output.get("output_type") == "error" for output in cell.get("outputs", [])
        )
        expected = RAISES_EXCEPTION_TAG in cell.get("metadata", {}).get("tags", [])
        if failed and not expected:
            raise ValueError(f"Cell {index} of {name} ended with an error. {rerun}")
        if expected and not failed:
            raise ValueError(
                f"Cell {index} of {name} is tagged {RAISES_EXCEPTION_TAG} and raised nothing. {rerun}"
            )
