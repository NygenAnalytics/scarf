"""The version Scarf reports.

setuptools-scm derives the version from the git tags when the package is
built, records it in the distribution metadata and writes it to
`scarf/_version.py`. `scarf.__version__` reads the metadata, and falls back to
that file for a source tree that is imported without being installed.
"""

import importlib.metadata
import sys

import pytest
from packaging.version import Version

import scarf


def test_version_is_that_of_the_installed_distribution():
    assert scarf.__version__ == importlib.metadata.version("scarf")
    # Raises InvalidVersion for anything that is not a PEP 440 version.
    Version(scarf.__version__)


def test_scarf_does_not_require_the_importlib_metadata_backport():
    # The standard library has provided importlib.metadata since Python 3.8.
    requirements = importlib.metadata.requires("scarf")
    assert not any(line.startswith("importlib_metadata") for line in requirements)


@pytest.fixture
def without_distribution(monkeypatch):
    def not_installed(name):
        raise importlib.metadata.PackageNotFoundError(name)

    monkeypatch.setattr(scarf, "_distribution_version", not_installed)


def test_uninstalled_source_tree_reports_the_version_of_its_last_build(
    without_distribution, monkeypatch
):
    class BuiltVersion:
        version = "1.2.3.dev4+gabc1234"

    monkeypatch.setitem(sys.modules, "scarf._version", BuiltVersion)
    assert scarf._resolve_version() == "1.2.3.dev4+gabc1234"


def test_uninstalled_source_tree_that_was_never_built_has_no_version(
    without_distribution, monkeypatch
):
    # A None entry makes the import raise ImportError, as a missing file does.
    monkeypatch.setitem(sys.modules, "scarf._version", None)
    assert scarf._resolve_version() == "unavailable"
