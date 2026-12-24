# 离线复算

从[主项目](../README.md)根目录运行 ./n12 verify-report 只读检查。需要刷新文件时使用 ./n12 report，再运行核验。两者使用同一套计算函数。

## 文件速查

### `analysis/`

| 文件 | 用途 |
|---|---|
| [experiment_index.py](experiment_index.py) | 对齐逐题记录、配对重采样，生成或只读核验统计表。 |
| [precision_study.py](precision_study.py) | 汇总 30 组量化主测、14 组条件确认与硬件遥测。 |
| [energy_analysis.py](energy_analysis.py) | 按题型计算能耗，对比相同轨迹下的精度差异，生成部署概览。 |
| [experiment_details.py](experiment_details.py) | 分析训练、泛化、现场有效次数及失败原因。 |
| [size_metrics.py](size_metrics.py) | 核验追加尺寸、重复实验、温控与缓存记录。 |
| [weighted_report.py](weighted_report.py) | 回放历史基线的模型输出，复算板端能耗和回本次数。 |
| [conditional_and_live_report.py](conditional_and_live_report.py) | 汇总条件分支错误与现场实验结果。 |
| [balanced_lora_report.py](balanced_lora_report.py) | 检查 Branch 和 Balanced 的训练条件并比较独立确认结果。 |

### `analysis/frigg/`

| 文件 | 用途 |
|---|---|
| [audit.py](frigg/audit.py) | 重放工作站保存的回答并复核 GPU 功率积分。 |
| [analyze_ablation.py](frigg/analyze_ablation.py) | 汇总各提示变体在验证集上的表现。 |
| [compare_staged.py](frigg/compare_staged.py) | 比较分阶段路由和直接诊断的输出。 |
| [conditional_report.py](frigg/conditional_report.py) | 定位条件分支错误与量化退化。 |
| [main_metrics.py](frigg/main_metrics.py) | 计算早期工作站基线指标。 |
| [weighted_metrics.py](frigg/weighted_metrics.py) | 比较标准加权 LoRA 与提示基线。 |
| [metrics_notes.md](frigg/metrics_notes.md) | 解释历史指标的定义和统计范围。 |

主表每行对应一个平台上的一种配置。by_task.csv 将板端每组拆成四行，每行 100 题。matched_precision.csv 在同一尺寸、同一微调版本内，按题目对齐，保留每轮文本与工具观测均相同的请求。该子集属于事后分析，不能据此推断全部题目的量化因果效应。

闭环评分和温控校验分别复用工作站评分器与 Jetson 检查代码。其余专题脚本保留已有实验的统计口径。所有历史输出都能从[结果索引](../results/README.md)追溯。
