"""The default continuous colormaps of the plots, which Scarf carries itself.

Scarf used to take the `deep` and `matter` colormaps from cmocean. cmocean 4.0.3 builds its colormaps with an argument that Matplotlib 3.13 removes, so `scarf.plots` could no longer be imported there. The reference values below were computed with cmocean 4.0.3.
"""

import hashlib
import subprocess
import sys

import numpy as np
import pytest

from scarf import _colormaps

# SHA-256 of the 256 colours of each cmocean colormap as 8-bit RGBA values,
# `cmap(np.arange(256), bytes=True)`
CMOCEAN_COLOURS_SHA256 = {
    "deep": "7fad9744445e34913204553183eb72ccf2f584d172aa9538584f9190facea3dc",
    "matter_r": "8cc8c3df7dc124c01e0255429e30ad4104132418731974efa53e3c65dbf7d631",
}
# The RGBA values that each cmocean colormap returns at 0, 0.2, 0.4, 0.6, 0.8 and 1
CMOCEAN_VALUES = {
    "deep": [
        [0.992837, 0.994373, 0.800136, 1.0],
        [0.571112, 0.847911, 0.642217, 1.0],
        [0.321445, 0.659662, 0.638287, 1.0],
        [0.252835, 0.459257, 0.596747, 1.0],
        [0.256288, 0.252794, 0.483409, 1.0],
        [0.156102, 0.102608, 0.172722, 1.0],
    ],
    "matter_r": [
        [0.185172, 0.059133, 0.243043, 1.0],
        [0.448056, 0.100449, 0.375897, 1.0],
        [0.70359, 0.180574, 0.370817, 1.0],
        [0.887416, 0.382944, 0.324881, 1.0],
        [0.961842, 0.653692, 0.449939, 1.0],
        [0.994294, 0.930328, 0.691097, 1.0],
    ],
}

IMPORT_PLOTS = """
import sys
import warnings

import matplotlib
import scarf

# Importing Scarf adds a filter that ignores deprecation warnings, so this one is added after it
warnings.simplefilter("error", matplotlib.MatplotlibDeprecationWarning)
import scarf.plots

assert "cmocean" not in sys.modules
print("imported")
"""


@pytest.mark.parametrize("name", ["deep", "matter_r"])
def test_colours_are_those_of_cmocean(name):
    colormap = getattr(_colormaps, name)

    colours = colormap(np.arange(256), bytes=True)

    assert colormap.name == name
    assert colormap.N == 256
    assert colours.shape == (256, 4) and colours.dtype == np.uint8
    digest = hashlib.sha256(np.ascontiguousarray(colours).tobytes()).hexdigest()
    assert digest == CMOCEAN_COLOURS_SHA256[name]


@pytest.mark.parametrize("name", ["deep", "matter_r"])
def test_values_between_zero_and_one_are_those_of_cmocean(name):
    colormap = getattr(_colormaps, name)

    values = colormap(np.linspace(0, 1, 6))

    np.testing.assert_allclose(values, CMOCEAN_VALUES[name], atol=1e-6)


@pytest.mark.parametrize("name", ["deep", "matter_r"])
def test_values_outside_the_range_take_the_end_colours(name):
    colormap = getattr(_colormaps, name)
    first, last = CMOCEAN_VALUES[name][0], CMOCEAN_VALUES[name][-1]

    np.testing.assert_allclose(colormap(-0.5), first, atol=1e-6)
    np.testing.assert_allclose(colormap(1.5), last, atol=1e-6)
    # A missing value is drawn transparent
    assert colormap(np.nan) == (0.0, 0.0, 0.0, 0.0)


def test_plots_import_without_cmocean_and_without_a_matplotlib_deprecation():
    done = subprocess.run(
        [sys.executable, "-c", IMPORT_PLOTS],
        check=False,
        capture_output=True,
        text=True,
        timeout=300,
    )

    assert done.returncode == 0, done.stderr
    assert done.stdout.strip() == "imported"
