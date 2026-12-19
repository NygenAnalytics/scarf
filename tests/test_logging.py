"""Scarf's log records and those of another library that follows the same convention.

A library marks its records with the `emitting_library` extra, shows them with its own
handler, and filters marked records out of loguru's default handler. Each
record then prints once, whichever library is imported first, and each
library's `set_verbosity` changes its own records only. Most tests run in a new
interpreter, since loguru's handlers are global.
"""

import ast
import os
import re
import subprocess
import sys
import textwrap
from pathlib import Path

import pytest

import scarf
from scarf.utils import _LIBRARY_KEY as LIBRARY_KEY

# Another library that follows the convention, as CyteArc does. __KEY__ is
# replaced with the name of the extra that marks a library's records.
OTHER_LIBRARY = """
import sys

from loguru import logger as _loguru_logger

logger = _loguru_logger.bind(**{__KEY__: "other"})
_handler = None


def _own(record):
    return record["extra"].get(__KEY__) == "other"


_default = _loguru_logger._core.handlers.get(0)
if _default is not None:
    _earlier = _default._filter
    _default._filter = lambda record: __KEY__ not in record["extra"] and (
        _earlier is None or _earlier(record)
    )


def set_verbosity(level):
    global _handler
    if _handler is not None:
        _loguru_logger.remove(_handler)
    _handler = _loguru_logger.add(
        sys.stdout, format="other {level}: {message}", level=level, filter=_own
    )


set_verbosity("INFO")
"""


# The colors that Scarf's handler writes around the level
COLOR = re.compile(r"\x1b\[[0-9;]*m")


def run(tmp_path, code, env=None, closed=""):
    """Runs `code` in a new interpreter and returns the lines of its stdout and stderr.

    __KEY__ in `code` is replaced with the name of the extra that marks a
    library's records. `closed` holds the shell's redirections that close
    streams, such as `2>&-` for a program without a stderr.
    """
    (tmp_path / "other_library.py").write_text(
        OTHER_LIBRARY.replace("__KEY__", repr(LIBRARY_KEY))
    )
    environment = {k: v for k, v in os.environ.items() if not k.startswith("LOGURU_")}
    environment["PYTHONPATH"] = (
        f"{tmp_path}{os.pathsep}{Path(scarf.__file__).parents[1]}"
    )
    done = subprocess.run(
        [
            "sh",
            "-c",
            f'exec "$0" -c "$1" {closed}',
            sys.executable,
            textwrap.dedent(code).replace("__KEY__", repr(LIBRARY_KEY)),
        ],
        capture_output=True,
        text=True,
        check=False,
        cwd=tmp_path,
        env={**environment, **(env or {})},
    )
    assert done.returncode == 0, done.stderr
    return (
        COLOR.sub("", done.stdout).splitlines(),
        COLOR.sub("", done.stderr).splitlines(),
    )


@pytest.mark.parametrize("first", ["scarf", "other_library"])
def test_each_record_prints_once_whichever_library_is_imported_first(tmp_path, first):
    second = "other_library" if first == "scarf" else "scarf"
    stdout, stderr = run(
        tmp_path,
        f"""
        import {first}, {second}
        import other_library
        from loguru import logger
        from scarf.utils import logger as scarf_logger

        scarf_logger.info("scarf record")
        other_library.logger.info("other record")
        logger.info("plain record")
        # A keyword named library, as in sequencing work, is not the mark.
        logger.warning("plain record for {{library}}", library="RNA")
        """,
    )

    assert stdout == ["INFO: scarf record", "other INFO: other record"]
    assert sum("plain record" in line for line in stderr) == 2
    assert sum("plain record for RNA" in line for line in stderr) == 1
    assert not any("scarf record" in line or "other record" in line for line in stderr)


@pytest.mark.parametrize("first", ["scarf", "other_library"])
def test_set_verbosity_changes_the_records_of_its_own_library_only(tmp_path, first):
    second = "other_library" if first == "scarf" else "scarf"
    stdout, stderr = run(
        tmp_path,
        f"""
        import {first}, {second}
        import other_library
        from loguru import logger
        from scarf.utils import logger as scarf_logger, set_verbosity

        set_verbosity("WARNING")
        scarf_logger.info("scarf info")
        scarf_logger.warning("scarf warning")
        other_library.logger.info("other info")
        logger.info("plain info")
        other_library.set_verbosity("ERROR")
        scarf_logger.warning("scarf second warning")
        other_library.logger.warning("other warning")
        logger.info("plain second info")
        """,
    )

    assert stdout == [
        "WARNING: scarf warning",
        "other INFO: other info",
        "WARNING: scarf second warning",
    ]
    assert sum("plain info" in line for line in stderr) == 1
    assert sum("plain second info" in line for line in stderr) == 1


def test_log_level_and_progress_bars_follow_scarfs_level_only(tmp_path):
    stdout, _ = run(
        tmp_path,
        """
        import other_library
        from scarf.utils import get_log_level, set_verbosity, tqdmbar

        print(get_log_level(), tqdmbar(range(2)).disable)
        other_library.set_verbosity("ERROR")
        print(get_log_level(), tqdmbar(range(2)).disable)
        set_verbosity("WARNING")
        print(get_log_level(), tqdmbar(range(2)).disable)
        """,
    )

    assert stdout == ["20 False", "20 False", "30 True"]


@pytest.mark.parametrize(
    ("loguru_filter", "shown"), [("__main__", True), ("elsewhere", False)]
)
def test_the_default_handler_keeps_honoring_loguru_filter(
    tmp_path, loguru_filter, shown
):
    _, stderr = run(
        tmp_path,
        """
        import scarf
        from loguru import logger

        logger.info("plain record")
        """,
        env={"LOGURU_FILTER": loguru_filter},
    )

    assert sum("plain record" in line for line in stderr) == int(shown)


@pytest.mark.parametrize("first", ["scarf", "other_library"])
def test_the_default_handler_is_still_removed_by_its_number(tmp_path, first):
    second = "other_library" if first == "scarf" else "scarf"
    _, stderr = run(
        tmp_path,
        f"""
        import sys
        import {first}, {second}
        from loguru import logger

        # How loguru's documentation replaces the default handler
        logger.remove(0)
        logger.add(sys.stderr, format="app {{message}}", filter=lambda r: __KEY__ not in r["extra"])
        logger.info("plain record")
        """,
    )

    assert stderr == ["app plain record"]


def test_records_print_once_in_a_notebook(tmp_path):
    # The stream that Jupyter puts in place of stderr is named "stderr", where
    # that of a terminal is named "<stderr>".
    stdout, _ = run(
        tmp_path,
        """
        import io, sys

        class NotebookStream(io.StringIO):
            name = "stderr"

        sys.stderr = NotebookStream()
        from loguru import logger
        from scarf.utils import logger as scarf_logger

        scarf_logger.info("scarf record")
        logger.info("plain record")
        shown = sys.stderr.getvalue()
        print("scarf record" in shown, "plain record" in shown)
        """,
    )

    assert stdout == ["INFO: scarf record", "False True"]


FIRST_SINK_OF_THE_PROGRAM = """
import sys

from loguru import logger

sink = logger.add("app.log", format="{message}")
logger.info("before the import")
from scarf.utils import logger as scarf_logger

logger.info("after the import")
scarf_logger.info("scarf record")
logger.remove(sink)
logger.info("after the sink was removed")
"""


@pytest.mark.parametrize(
    ("env", "closed"),
    [({"LOGURU_AUTOINIT": "False"}, ""), ({}, "2>&-")],
    ids=["autoinit off", "no stderr"],
)
def test_the_first_sink_of_a_program_is_not_taken_for_the_default_handler(
    tmp_path, env, closed
):
    stdout, stderr = run(tmp_path, FIRST_SINK_OF_THE_PROGRAM, env, closed)

    assert (tmp_path / "app.log").read_text().splitlines() == [
        "before the import",
        "after the import",
        "scarf record",
    ]
    assert stdout == ["INFO: scarf record"]
    assert stderr == []


def test_messages_appear_after_an_import_whose_output_was_hidden(tmp_path):
    # As with %%capture on the import cell of a notebook
    stdout, stderr = run(
        tmp_path,
        """
        import contextlib, io

        from loguru import logger

        with contextlib.redirect_stdout(io.StringIO()) as hidden, contextlib.redirect_stderr(io.StringIO()):
            from scarf.utils import logger as scarf_logger, set_verbosity
            scarf_logger.info("hidden")
        scarf_logger.info("shown")
        with contextlib.redirect_stdout(io.StringIO()) as later:
            scarf_logger.info("redirected")
            set_verbosity("WARNING")
        scarf_logger.warning("shown at the new level")
        logger.info("plain record")
        print("hidden" in hidden.getvalue(), "redirected" in later.getvalue())
        """,
    )

    assert stdout == ["INFO: shown", "WARNING: shown at the new level", "True True"]
    assert len(stderr) == 1 and "plain record" in stderr[0]


def test_a_program_without_a_stdout_logs_nothing(tmp_path):
    _, stderr = run(
        tmp_path,
        """
        import sys

        assert sys.stdout is None
        from scarf.utils import logger as scarf_logger

        scarf_logger.warning("scarf record")
        """,
        closed=">&-",
    )

    assert stderr == []


def test_scarf_records_go_to_the_file_only(tmp_path):
    stdout, stderr = run(
        tmp_path,
        """
        from loguru import logger
        from scarf.utils import logger as scarf_logger, set_verbosity

        set_verbosity("WARNING", filepath="scarf.log")
        scarf_logger.info("scarf info")
        scarf_logger.warning("scarf warning")
        logger.warning("plain record")
        """,
    )

    written = COLOR.sub("", (tmp_path / "scarf.log").read_text()).splitlines()
    assert written == ["WARNING: scarf warning"]
    assert stdout == []
    assert len(stderr) == 1 and "plain record" in stderr[0]


def test_loguru_has_the_private_names_that_scarf_uses(tmp_path):
    stdout, stderr = run(
        tmp_path,
        """
        from loguru import _defaults, logger

        default = getattr(getattr(logger, "_core", None), "handlers", {}).get(0)
        print(getattr(_defaults, "LOGURU_AUTOINIT", "gone"), hasattr(default, "_filter"))
        default._filter = lambda record: "kept" in record["message"]
        logger.info("kept")
        logger.info("left out")
        """,
    )

    assert stdout == ["True True"] and len(stderr) == 1 and "kept" in stderr[0], (
        "This loguru release changed `_core.handlers`, `_filter` or `_defaults.LOGURU_AUTOINIT`, "
        "which scarf.utils._leave_library_records_out_of_loguru_default needs to keep Scarf's "
        "records out of loguru's default handler"
    )


def test_an_application_that_removed_the_default_handler_keeps_its_handlers(tmp_path):
    stdout, stderr = run(
        tmp_path,
        """
        import sys

        from loguru import logger

        logger.remove()
        logger.add(sys.stdout, format="app {message}", filter=lambda r: __KEY__ not in r["extra"])
        import scarf
        from scarf.utils import logger as scarf_logger, set_verbosity

        logger.info("plain record")
        scarf_logger.info("scarf record")
        logger.remove()
        set_verbosity("INFO")
        scarf_logger.info("scarf record after the application removed every handler")
        """,
    )

    assert stdout == [
        "app plain record",
        "INFO: scarf record",
        "INFO: scarf record after the application removed every handler",
    ]
    assert not any("record" in line for line in stderr)


def test_no_scarf_module_logs_through_loguru_directly():
    """Records of loguru's unbound logger carry no mark of a library, so Scarf's handler leaves them out."""
    package = Path(scarf.__file__).parent
    importers = []
    for path in sorted(package.rglob("*.py")):
        if "tests" in path.relative_to(package).parts:
            continue
        for node in ast.walk(ast.parse(path.read_text())):
            names = []
            if isinstance(node, ast.Import):
                names = [alias.name for alias in node.names]
            elif isinstance(node, ast.ImportFrom) and node.module:
                names = [node.module]
            if any(name.split(".")[0] == "loguru" for name in names):
                importers.append(str(path.relative_to(package)))

    # utils.py binds the logger that every other module imports from it.
    assert set(importers) == {"utils.py"}


def test_no_scarf_log_call_overwrites_the_mark_of_its_records():
    """Loguru stores the keywords of a call in the record's extra, where a keyword
    named like the mark replaces it, and Scarf's handler would leave the record out."""
    package = Path(scarf.__file__).parent
    levels = {
        "trace",
        "debug",
        "info",
        "success",
        "warning",
        "error",
        "critical",
        "exception",
        "log",
    }
    offending = []
    for path in sorted(package.rglob("*.py")):
        if "tests" in path.relative_to(package).parts:
            continue
        for node in ast.walk(ast.parse(path.read_text())):
            # A ** argument could hold the key; only literal keywords can be checked.
            if (
                isinstance(node, ast.Call)
                and isinstance(node.func, ast.Attribute)
                and node.func.attr in levels
                and isinstance(node.func.value, ast.Name)
                and node.func.value.id == "logger"
                and any(kw.arg in (LIBRARY_KEY, None) for kw in node.keywords)
            ):
                offending.append(f"{path.relative_to(package)}:{node.lineno}")

    assert offending == []


# The handlers in this process, without a new interpreter


def test_scarf_handler_shows_records_of_scarf_only():
    from scarf.utils import _scarf_record

    assert _scarf_record({"extra": {LIBRARY_KEY: "scarf"}})
    assert not _scarf_record({"extra": {LIBRARY_KEY: "other"}})
    assert not _scarf_record({"extra": {}})


def test_set_verbosity_installs_a_handler_when_its_old_one_is_gone(monkeypatch):
    from scarf import utils

    level = utils._log_level
    with monkeypatch.context() as patch:
        patch.setattr(utils, "_handler_id", 10**9)  # an id loguru does not know
        utils.set_verbosity(level)
        added = utils._handler_id
        assert added != 10**9
        utils.logger.remove(added)
    # The handler of before is known again, and replaced as usual
    utils.set_verbosity(level)
    scarfs = [
        x
        for x in utils.logger._core.handlers.values()
        if x._filter is utils._scarf_record
    ]
    assert len(scarfs) == 1


def test_a_stdout_that_can_only_write_gets_the_messages(monkeypatch, capsys):
    from scarf import utils

    class Output:
        written: list[str] = []

        def write(self, text):
            self.written.append(text)

    level = utils._log_level
    utils.set_verbosity("INFO")
    try:
        with monkeypatch.context() as patch:
            patch.setattr("sys.stdout", Output())
            utils.logger.warning("a message for a stream without flush")
    finally:
        utils.set_verbosity(level)

    assert sum("without flush" in x for x in Output.written) == 1
    # Loguru reports there when a handler fails
    assert capsys.readouterr().err == ""
