"""Build the same source bundle locally and on Overleaf. Keep TeX scratch files out of report/."""
import os
from pathlib import Path
import shutil
import subprocess
from tempfile import TemporaryDirectory
from zipfile import ZIP_DEFLATED, ZipFile

from tables import OUT, ROOT, tables

REPORT = ROOT / "report"


def compile_pdf(stage):
    env = os.environ.copy()
    local = ROOT / ".build/tectonic"
    if shutil.which("tectonic"):
        cmd = ["tectonic", "N12.tex"]
    elif local.is_file():
        env["TECTONIC_CACHE_DIR"] = str(local.parent / "tex-cache")
        cmd = [str(local), "--only-cached", "N12.tex"]
    elif shutil.which("latexmk"):
        cmd = ["latexmk", "-xelatex", "-halt-on-error", "-interaction=nonstopmode", "N12.tex"]
    else:
        raise SystemExit("Install Tectonic or latexmk with XeLaTeX, or upload N12-Overleaf.zip to Overleaf.")
    subprocess.run(cmd, cwd=stage, env=env, check=True)


def main():
    with TemporaryDirectory(dir=REPORT) as tmp:
        stage = Path(tmp)
        archive = stage / "N12-Overleaf.zip"
        derived = dict(tables())
        sources = [REPORT / "N12.tex", *sorted((REPORT / "sections").glob("*.tex")),
                   *sorted((REPORT / "figures").glob("*.pdf"))]
        with ZipFile(archive, "w", ZIP_DEFLATED) as bundle:
            for path in sources:
                bundle.write(path, path.relative_to(REPORT))
            for path, body in derived.items():
                bundle.writestr(str(path.relative_to(REPORT)), body)
        with ZipFile(archive) as bundle:
            bundle.extractall(stage)
        compile_pdf(stage)
        OUT.mkdir(exist_ok=True)
        for path in [*derived, REPORT / "N12.pdf", REPORT / archive.name]:
            (stage / path.relative_to(REPORT)).replace(path)
        print("Ready: report/N12.pdf  |  report/N12-Overleaf.zip")


if __name__ == "__main__":
    main()
