# Paper / 论文

[PDF](paper/N12_paper.pdf) · [LaTeX](paper/N12_paper.tex) · [Overleaf ZIP](paper/N12_paper-Overleaf.zip) · [Results / 数据](../results/closure/README.md)

`./n12 paper` runs from the repository root. It checks the archived results, rebuilds the figures, compiles the paper and packages the source. The local build uses `.build/tectonic`, its cached TeX files and an offline Matplotlib environment.

在仓库根目录运行 `./n12 paper`。命令依次核验归档结果、重绘图表、编译论文并打包源码。本地构建依赖 `.build/tectonic`、TeX 缓存及离线 Matplotlib 环境。

For Overleaf, import the ZIP and select `N12_paper.tex` as the main file with XeLaTeX. / 在 Overleaf 导入 ZIP，主文件选择 `N12_paper.tex`，编译器选择 XeLaTeX。

## Files / 文件索引

### `report/paper/scripts/`

| File / 文件 | English | 中文 |
|---|---|---|
| [make_figures.py](paper/scripts/make_figures.py) | Plot the measured results and check label overlaps. | 从实验表和原始记录绘制数据图，检查图内元素是否重叠。 |
| [make_diagrams.py](paper/scripts/make_diagrams.py) | Render system and hardware diagrams as SVG and PDF. | 生成架构与机制示意图的 SVG 和 PDF。 |
