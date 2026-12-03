# How to contribute

Scarf is in maintenance mode. Report a bug on the [issue tracker]. Before you start on a new feature, describe it on the [discussion page].

## Pull requests

To fix a bug or improve Scarf, fork the repository, commit to a branch and open a pull request against `master`. This [guideline] walks through those steps on GitHub.

(development_setup)=
## Development setup

Scarf manages its environment with [uv]. Clone the repository, then install Scarf with its extras, the test tools and the documentation tools:

```bash
git clone https://github.com/NygenAnalytics/scarf.git
cd scarf
uv sync --locked --group test --group docs --extra extra --extra harmony --extra leiden --extra tsne
```

`uv sync --locked` installs the exact versions in `uv.lock`, which are the versions that the tests run with. The version ranges that the published package declares are in `pyproject.toml`: `dependencies` for the default installation and `optional-dependencies` for each extra. The setup compiles hnswlib and pcst-fast, so the machine needs a C++ compiler.

## Run the tests

Run the tests in `scarf/tests` and `tests` with [pytest]:

```bash
uv run pytest
```

Tests that download a dataset from OSF skip when the network is unreachable, and the run then ends with a warning that names them.

The tests run on Python 3.12, 3.13 and 3.14 for each pull request, in three shards for each version. A shard is a third of the test files, balanced by the duration recorded for each file in `tests/shard_durations.json`. To run one shard:

```bash
uv run pytest --shard 1/3
```

After a change that makes test files much slower or faster, record the durations again with a full run:

```bash
uv run pytest --store-shard-durations
```

## Build the documentation

The pages are Markdown files in `docs/source/`, which [Sphinx] builds with the [MyST] parser. The tutorials are Jupyter notebooks in `docs/source/vignettes/`, and `docs/source/toctree.yml` lists the pages of the site. Build the site with:

```bash
make -C docs html
```

The build writes the site to `docs/build/html/`. The build renders the outputs saved in each notebook and runs no code, and any warning makes the build fail.

## Execute a tutorial

The outputs of a tutorial change only when its notebook is executed again. The `execute` target runs the notebooks on [Modal], each in its own container, and needs a Modal account:

```bash
make -C docs execute PAGES="cell_cycle mnist" MODAL_ENVIRONMENT=<environment>
```

`PAGES` names the notebooks, such as `cell_cycle` for `cell_cycle.ipynb`, and `MODAL_ENVIRONMENT` names the Modal environment to run in. A notebook that ran without an error replaces the file in `docs/source/vignettes/` and records a fingerprint of its code. `tests/test_docs_notebooks.py` fails when the code of a notebook changed after its execution, so execute a notebook again whenever you edit its code cells.

## Releases

Scarf reads its version from git tags with setuptools-scm, so the repository has no file with a version number to edit. To release, publish a GitHub release whose tag is the plain version, such as `0.34.0`, without a leading `v`. Publishing the release runs the tests, builds the package and uploads the package to PyPI.

## Acknowledgements

### Contributors
Contributors to the Scarf repository. Thank you everyone!

```{eval-rst}
.. include:: contributors.rst
```

### Open-source stack
Scarf is built on many open-source packages of the scientific Python stack. These are some of them:

```{eval-rst}
.. include:: logos.rst
```

[issue tracker]: https://github.com/NygenAnalytics/scarf/issues
[discussion page]: https://github.com/NygenAnalytics/scarf/discussions
[guideline]: https://www.dataschool.io/how-to-contribute-on-github
[uv]: https://docs.astral.sh/uv/
[pytest]: https://docs.pytest.org
[Sphinx]: https://www.sphinx-doc.org
[MyST]: https://myst-parser.readthedocs.io/en/latest/index.html
[Modal]: https://modal.com
