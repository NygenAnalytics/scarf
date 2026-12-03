"""Skip, and name at the end of a run, the tests that need a host the network cannot reach.

A few tests download the datasets that Scarf publishes on OSF. When OSF cannot
be reached they skip with a reason that starts with `NETWORK_SKIP`, and the run
ends with a warning that names each of them, so a run without a network is not
mistaken for a run of the whole suite.

The pytest options in `pyproject.toml` load this module as a plugin.
"""

import pytest

#: The start of the reason of every skip for the network, which the summary at
#: the end of a run looks for.
NETWORK_SKIP = "The network could not serve a Scarf dataset:"


def skip_for_network(error: Exception) -> None:
    """Skips the running test because a download failed with `error`."""
    pytest.skip(f"{NETWORK_SKIP} {type(error).__name__}: {error}")


def pytest_terminal_summary(terminalreporter: pytest.TerminalReporter) -> None:
    skipped = [
        report.nodeid
        for report in terminalreporter.stats.get("skipped", [])
        if NETWORK_SKIP in str(report.longrepr)
    ]
    if not skipped:
        return
    terminalreporter.section("tests skipped for the network", yellow=True, bold=True)
    terminalreporter.write_line(
        f"WARNING: {len(skipped)} tests did not run because the network could not "
        "serve their data:",
        yellow=True,
    )
    for nodeid in skipped:
        terminalreporter.write_line(f"  {nodeid}")
