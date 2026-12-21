# 实验记录导航

先看 **[完整 4-bit 与 8-bit 配对](closure/8bit.md)**、**[4-bit 主对照与回本估算](closure/4bit.md)** 或 **[Jetson 部署概览与精度覆盖](closure/overview.md)**，再查[实验总表](closure/README.md)。表中的模型名可打开原始统计，CSV 的 `source` 或 `predictions` 列给出逐题记录在仓库里的路径。这里仅指路，不再手抄数字。

|想查什么|打开哪里|
|---|---|
|全量精度对照|[30 组指标](closure/precision.csv) · [14 组条件确认](closure/precision_condition.csv) · [8-bit 原始记录](jetson-q8/)|
|原批次模型效果、耗时、功率和能耗|[主表](closure/metrics.csv) · [同平台配对区间](closure/paired.csv)|
|分题型能耗与量化对照|[各配置 × 4 类](closure/by_task.csv) · [相同轨迹的 4/8 位对照](closure/matched_precision.csv)|
|条件调用、泛化和失败原因|[按测试集区分的成绩](closure/generalization.csv) · [条件集配对区间](closure/conditional_paired.csv) · [错误分类](closure/errors.csv) · [1.7B E3 Q8 错题](closure/failures.csv)|
|板端重复性和现场故障|[逐轮](closure/rounds.csv) · [波动](closure/spread.csv) · [现场](closure/live.csv)|
|缓存节省的 token、时间和电量|[缓存对照](closure/cache.csv) · [板端温度和内存](closure/thermal.csv)|
|训练时间和 GPU 耗电|[训练清单](closure/training.csv)|

## 原始记录

|阶段|路径与用途|
|---|---|
|多尺寸追加|[设计](sizes-v1/design.md) · [冻结配置](sizes-v1/freeze.json) · [训练](sizes-v1/training/) · [主测](sizes-v1/test/) · [条件确认](sizes-v1/confirmation/) · [复测](sizes-v1/repeat/) · [现场](sizes-v1/live/) · [缓存](sizes-v1/cache/) · [温度和内存](sizes-v1/thermal/) · [模型哈希](sizes-v1/checksums/)|
|1.7B E4 与早期盲测|[E4 专项](e4/README.md) · [首次盲测和现场记录](closure/supplement.md)|
|条件训练|[0.6B 消融](conditional-F95MKzQx/) · [E3 和量化](follow-80G4wjLA/) · [校准](frigg-imatrix-06/) · [外部对照](flash-conditional/)|
|基础对照|[Jetson](orin-weighted-v6/) · Frigg [0.6B](n12-v7-06bmlHU0hrz/) / [1.7B](n12-weighted-17b8nkWam7F/) / [4B](n12-weighted-4bB6mqWuig/)|
|早期实验|[提示词](../docs/reports/PROMPT_RESEARCH.md) · [缓存](../docs/reports/PROMPT_CACHE.md) · [早期指标](../docs/reports/MAIN_METRICS.md)|

原实验目录名保留运行编号，方便核对日志。板端的 `outputs/sizes-v1/` 和 `outputs/06-q4-control/` 采用平铺文件名，本地按上表分类，测试目录保留每组的元数据、逐题日志和汇总。Frigg 训练记录保留输入哈希和功率采样，模型权重不随仓库分发。

在仓库根目录运行 `./n12 report` 重新生成总表，再运行 `./n12 verify-report` 核验。两条命令均使用本地记录。需要重新跑模型时参阅[复现说明](../docs/reproduction.md)。
