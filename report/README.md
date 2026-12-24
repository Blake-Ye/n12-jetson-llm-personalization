# Paper

[PDF](paper/N12_paper.pdf) · [LaTeX](paper/N12_paper.tex) · [Results](../results/closure/README.md)

`./n12 paper` runs from the repository root. It checks the archived results, rebuilds the figures, and compiles `N12_paper.pdf`. The local build uses `.build/tectonic`, its cached TeX files, and an offline Matplotlib environment.

## Files

### `report/paper/scripts/`

| File | Description |
|---|---|
| [make_figures.py](paper/scripts/make_figures.py) | Plot the measured results and check label overlaps. |
| [make_diagrams.py](paper/scripts/make_diagrams.py) | Render system and hardware diagrams as PDF. |
