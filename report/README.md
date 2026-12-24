# N12 · 论文工程

[成品 PDF](paper/N12_paper.pdf) · [LaTeX 源码](paper/N12_paper.tex) · [Overleaf 源码包](paper/N12_paper-Overleaf.zip) · [4-bit 与 8-bit 全量对照](../results/closure/8bit.md) · [项目首页](../README.md)

本目录保存完整的 15 页双栏英文学术论文（含 3 张 FigGenie 架构/机制矢量图、5 张数据实验图、11 张表格），覆盖 30 组 Jetson 主测试（3 尺寸 × 5 方法 × 4-bit/8-bit，共 12,000 次）、14 组条件确认（2,800 次）、14 组工作站 Prompt 消融（5,600 次）、前缀缓存对照、短时重复性测量与 180 次真机故障注入实验。

直接阅读 [N12_paper.pdf](paper/N12_paper.pdf)，或将 [N12_paper-Overleaf.zip](paper/N12_paper-Overleaf.zip) 作为新项目上传 Overleaf，以 `N12_paper.tex` 为主文件、使用 XeLaTeX 编译。

## 重绘图表与本地编译

数据实验图由 [make_figures.py](paper/scripts/make_figures.py) 直接从 [results/closure](../results/closure/README.md) 与原始日志生成（内置边界框重叠自动检查）；系统架构与硬件机制矢量图由 [make_diagrams.py](paper/scripts/make_diagrams.py) 生成 SVG 并导出为 print-pt 矢量 PDF。在仓库根目录运行：

~~~bash
./n12 paper
~~~

或在 `report/paper/` 下手动执行：

~~~bash
uv run --no-project --with matplotlib python report/paper/scripts/make_figures.py
(cd report/paper && TECTONIC_CACHE_DIR=../../.build/tex-cache ../../.build/tectonic --only-cached N12_paper.tex)
~~~

## 文件速查

### `report/paper/scripts/`

| 文件 | 用途 |
|---|---|
| [make_figures.py](paper/scripts/make_figures.py) | 从实验表和原始记录绘制数据图，检查图内元素是否重叠。 |
| [make_diagrams.py](paper/scripts/make_diagrams.py) | 生成架构与机制示意图的 SVG 和 PDF。 |
