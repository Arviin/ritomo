"""Execute a Jupyter notebook headlessly; exit with an error if any cell fails.

Usage: python tests/execute_notebook.py notebooks/introduction.ipynb [--inplace]

With ``--inplace`` the executed notebook (with outputs) is written back.
"""

import sys
from pathlib import Path

import nbformat
from nbclient import NotebookClient


def main(path: str, inplace: bool = False) -> None:
    nb = nbformat.read(path, as_version=4)
    NotebookClient(nb, timeout=900, kernel_name="python3",
                   resources={"metadata": {"path": str(Path(path).parent)}}).execute()
    if inplace:
        nbformat.write(nb, path)
    print(f"{path}: all {len(nb.cells)} cells executed successfully")


if __name__ == "__main__":
    main(sys.argv[1], inplace="--inplace" in sys.argv[2:])
