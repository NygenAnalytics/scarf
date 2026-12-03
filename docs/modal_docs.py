"""Execute tutorial notebooks on Modal, each in its own container.

Run from the repository root, or through `make -C docs execute`:

    uvx modal run --env <environment> -m docs.modal_docs --pages "cell_cycle mnist"

Every selected notebook of `docs/source/vignettes/` is submitted at once. A
notebook that ran without errors replaces its source file, with its outputs,
the time of the run, the commit of the code and a fingerprint of the cells
that ran in its metadata. A notebook that failed is left as it was.
"""

import json
import subprocess
from datetime import UTC, datetime
from pathlib import Path
from tempfile import TemporaryDirectory

import modal

from docs.notebook_execution import code_fingerprint, validate_execution

DOCS_ROOT = Path(__file__).resolve().parent
NOTEBOOK_DIR = DOCS_ROOT / "source" / "vignettes"
TIMEOUT_SECONDS = 3_600

app = modal.App("scarf-docs")
image = (
    modal.Image.debian_slim(python_version="3.12")
    # hnswlib has no wheels and compiles when the environment is built.
    .apt_install("build-essential")
    .uv_sync(groups=["docs"], extras=["extra", "leiden", "harmony", "tsne"])
    .env(
        {
            "MPLBACKEND": "module://matplotlib_inline.backend_inline",
            # A kernel that crashes prints its Python stack to the logs, where
            # nbclient reports only that it died.
            "PYTHONFAULTHANDLER": "1",
            "PYTHONPATH": "/root",
        }
    )
    .add_local_python_source("scarf", copy=True)
    # The container imports this module to find the function it runs.
    .add_local_file(str(DOCS_ROOT / "modal_docs.py"), "/root/docs/modal_docs.py", copy=True)
    .add_local_file(
        str(DOCS_ROOT / "notebook_execution.py"),
        "/root/docs/notebook_execution.py",
        copy=True,
    )
)


def notebook_path(name: str) -> Path:
    """Returns the tutorial notebook that `name` selects, with or without `.ipynb`."""
    path = (NOTEBOOK_DIR / name).with_suffix(".ipynb")
    if path.parent != NOTEBOOK_DIR or not path.is_file():
        known = " ".join(sorted(p.stem for p in NOTEBOOK_DIR.glob("*.ipynb")))
        raise ValueError(f"Unknown tutorial {name!r}. The tutorials are: {known}")
    return path


@app.function(
    image=image,
    cpu=4,
    memory=8_192,
    timeout=TIMEOUT_SECONDS,
    retries=0,
    single_use_containers=True,
    include_source=False,
)
def execute_notebook(source: str) -> str:
    """Runs a notebook in an empty working directory and returns it with its outputs."""
    import nbformat
    from nbclient import NotebookClient

    notebook = nbformat.reads(source, as_version=4)
    for key in ("executed_at", "executed_code_sha256", "scarf_commit"):
        notebook.metadata.pop(key, None)
    for cell in notebook.cells:
        if cell.cell_type == "code":
            cell.outputs = []
            cell.execution_count = None
    with TemporaryDirectory(prefix="scarf-docs-") as working_directory:
        NotebookClient(
            notebook,
            timeout=TIMEOUT_SECONDS,
            kernel_name="python3",
            allow_errors=False,
            resources={"metadata": {"path": working_directory}},
        ).execute()
    notebook.metadata["executed_at"] = datetime.now(UTC).isoformat(timespec="seconds")
    return nbformat.writes(notebook)


@app.local_entrypoint()
def main(pages: str) -> None:
    paths = list(dict.fromkeys(notebook_path(name) for name in pages.split()))
    if not paths:
        raise ValueError("Name the tutorials to execute, for example --pages 'mnist'")
    # The containers run the scarf package of this working tree. Its commit,
    # marked dirty when the tree has uncommitted changes, goes into each notebook.
    commit = subprocess.run(
        ["git", "describe", "--tags", "--always", "--dirty"],
        cwd=DOCS_ROOT,
        capture_output=True,
        text=True,
        check=True,
    ).stdout.strip()
    submitted = []
    for path in paths:
        source = path.read_text()
        fingerprint = code_fingerprint(json.loads(source))
        call = execute_notebook.spawn(source)
        print(f"Submitted {path.stem}: {call.object_id}", flush=True)
        submitted.append((path, source, fingerprint, call))

    failures = []
    for path, source, fingerprint, call in submitted:
        try:
            executed = call.get(timeout=TIMEOUT_SECONDS + 300)
            notebook = json.loads(executed)
            if code_fingerprint(notebook) != fingerprint:
                raise ValueError("The executed code differs from the submitted code")
            notebook["metadata"]["executed_code_sha256"] = fingerprint
            notebook["metadata"]["scarf_commit"] = commit
            validate_execution(notebook, path.stem)
            if path.read_text() != source:
                raise ValueError(
                    "The notebook changed while it was executed; its edits are kept"
                )
            # Write beside the notebook, then replace it in one step, so an
            # interrupted run never leaves half a file.
            temporary = path.with_suffix(".ipynb.tmp")
            temporary.write_text(json.dumps(notebook, indent=1, ensure_ascii=False) + "\n")
            temporary.replace(path)
            print(f"Saved {path.stem}, executed at {notebook['metadata']['executed_at']}", flush=True)
        except Exception as error:
            failures.append(f"{path.stem}: {error}")
            print(f"FAILED {path.stem}: {error}", flush=True)
    if failures:
        raise RuntimeError("Tutorials failed:\n" + "\n".join(failures))
