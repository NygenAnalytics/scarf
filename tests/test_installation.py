"""What the installed Scarf distribution requires."""

from importlib import metadata

import pytest
from packaging.requirements import Requirement
from packaging.utils import canonicalize_name

# GPL-licensed packages that Scarf can call, and the extra that installs each
EXTRA_OF_GPL_PACKAGE = {
    "harmonypy": "harmony",
    "leidenalg": "leiden",
    "sgtsnepi": "tsne",
}


@pytest.mark.parametrize("package, extra", EXTRA_OF_GPL_PACKAGE.items())
def test_gpl_package_is_required_only_by_its_extra(package, extra):
    requirements = [Requirement(line) for line in metadata.requires("scarf")]
    (requirement,) = [r for r in requirements if canonicalize_name(r.name) == package]

    assert requirement.marker is not None
    assert requirement.marker.evaluate({"extra": extra})
    # A plain installation and the other extras leave the package out
    other_extras = set(metadata.metadata("scarf").get_all("Provides-Extra")) - {extra}
    assert other_extras >= {"extra"}
    for other in ["", *other_extras]:
        assert not requirement.marker.evaluate({"extra": other})
