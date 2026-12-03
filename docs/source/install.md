(installation)=
# Installation

Scarf needs Python 3.12 or newer. Install Scarf from PyPI with `pip`:

```bash
pip install "scarf[extra,leiden,harmony,tsne]"
```

This command installs Scarf with all four extras. A plain `pip install scarf` installs the core: data import, the cell neighbourhood graph, UMAP, Paris clustering, marker search and mapping between datasets.

The installation needs a C++ compiler, such as `g++` or `clang++`. Scarf depends on [hnswlib](https://github.com/nmslib/hnswlib), which has no prebuilt packages (wheels), so `pip` compiles hnswlib on every platform.

## Extras

Each extra adds the packages that one group of methods needs.

| Extra | Packages | Needed for |
|---|---|---|
| `extra` | matplotlib, seaborn, cmocean, datashader, kneed, requests, ipywidgets, ipython-autotime | the plotting methods, `fetch_dataset` and `show_available_datasets`, and the tutorial notebooks |
| `leiden` | [leidenalg](https://github.com/vtraag/leidenalg) (GPL-3.0-or-later) and [igraph](https://github.com/igraph/python-igraph) (GPL-2.0-or-later) | `run_leiden_clustering` |
| `harmony` | [harmonypy](https://github.com/slowkow/harmonypy) (GPL-3.0-or-later) | Harmony batch correction (`make_graph` with `harmonize=True`) and `metric_lisi` |
| `tsne` | [sgtsnepi](https://github.com/alex-unofficial/sgtsnepi-python) (GPL-3.0) | `run_tsne` and `run_unified_tsne` |

Scarf is licensed under the BSD 3-Clause License. The packages of the `leiden`, `harmony` and `tsne` extras are licensed under the GPL, so a plain `pip install scarf` leaves them out. Without one of these packages, the methods in its row raise an `ImportError` that names the extra to install, and everything else works. The [License](license.md) page holds Scarf's license and the third-party notices.

## Platforms

Scarf is tested on Linux (Ubuntu 24.04) with Python 3.12, 3.13 and 3.14. macOS and Windows are not tested.

Scarf itself is pure Python. `pip` compiles hnswlib on every platform, and compiles sgtsnepi, which the `tsne` extra installs, where sgtsnepi has no wheel. sgtsnepi has wheels for Linux on x86_64 and for macOS 26 or newer on Apple silicon. On other systems the build of sgtsnepi needs FFTW beside the C++ compiler. sgtsnepi does not support Windows, so leave `tsne` out of the command there: `pip install "scarf[extra,leiden,harmony]"`.

(topacedo_installation)=
## Cell subsampling with TopACeDo

`run_topacedo_sampler` needs the separate [topacedo](https://github.com/parashardhapola/topacedo) package:

```bash
pip install topacedo
```

topacedo selects cells with pcst-fast. The wheels of pcst-fast were compiled against NumPy 1 and return wrong results under NumPy 2. Scarf checks pcst-fast before it samples, and raises an error when pcst-fast returns a wrong result. The fix is to compile pcst-fast from source:

```bash
pip install --force-reinstall --no-deps --no-binary pcst-fast pcst-fast
```

## Next steps

Follow the {ref}`workflow for scRNA-Seq data <scrna_seq_workflow>` to analyse a first dataset. To install Scarf from a clone of the repository instead, see {ref}`development_setup`.
