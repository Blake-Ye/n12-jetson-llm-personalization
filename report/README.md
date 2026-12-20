# N12 · 报告工程

[成品 PDF](N12.pdf) · [Overleaf 源码包](N12-Overleaf.zip) · [实验总览](../results/closure/overview.md) · [项目首页](../README.md)

直接阅读 N12.pdf，或将 ZIP 作为新项目上传 Overleaf，选择 N12.tex 为主文件，使用 XeLaTeX 编译。ZIP 只包含排版需要的源码、数据行和矢量图。编译无需原始日志、Python 或模型。

## 修改和编译

[N12.tex](N12.tex) 规定格式与章节顺序。[sections](sections/) 按主题拆分正文。[generated](generated/) 存放拆分比例、示例、题型和匹配轨迹的自动生成表格行。修改来源请编辑 [tables.py](scripts/tables.py)。其他表格及正文中的数字由作者维护，核对时参阅[统计表](../results/README.md)。

在仓库根目录配置本地 Python 环境并安装 Tectonic，或安装含 XeLaTeX 的 latexmk。运行以下命令即可从数据核验到生成交付文件。

~~~bash
./n12 paper
~~~

此命令在临时目录编译新 ZIP 内的内容，成功后才替换 PDF 和 ZIP。引用的两张图已存放在 [figures](figures/) 中。修改实验数据后，先执行 ./n12 report，再使用以下命令重绘两张图并重新编译。

~~~bash
uv run --no-project --with matplotlib python report/scripts/figures.py
./n12 paper
~~~

提交前检查 PDF 的十页限制、页眉、表格、公式和结论。不要把工作站 GPU 能耗抄入 Jetson 模组结果。
