"""Run every chapter notebook again and compare each lab's printed output
with the output saved in the notebook, which is the output printed in the
book. Practice notebooks are run by pytest --nbmake but not compared here,
because readers change them. Exits with an error on any difference."""
import copy
import sys
from pathlib import Path

import nbformat
from nbclient import NotebookClient


def text(cell):
    return "".join(
        o.get("text", "")
        for o in cell.get("outputs", [])
        if o.get("output_type") == "stream" and o.get("name") == "stdout"
    )


bad = 0
books = sorted(p for p in Path(".").iterdir() if p.is_dir() and not p.name.startswith("."))
for book in books:
    for path in sorted(book.glob("ch*.ipynb")):
        if "practice" in path.name:
            continue
        saved = nbformat.read(path, as_version=4)
        fresh = copy.deepcopy(saved)
        NotebookClient(
            fresh, timeout=600, kernel_name="python3",
            resources={"metadata": {"path": str(book)}},
        ).execute()
        for i, (a, b) in enumerate(zip(saved.cells, fresh.cells)):
            if a.cell_type != "code" or a.source.startswith("%%writefile"):
                continue
            if text(a) != text(b):
                bad += 1
                print(f"MISMATCH {path} cell {i}:\n  book: {text(a)!r}\n  now:  {text(b)!r}")
        print(f"checked {path}")
if bad:
    sys.exit(f"{bad} output(s) differ from the book")
print("every output matches the book")
