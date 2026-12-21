# 离线复算

从[主项目](../README.md)根目录运行 ./n12 verify-report 只读检查。需要刷新文件时使用 ./n12 report，再运行核验。两者使用同一套计算函数。

| 模块 | 职责 |
|---|---|
| [experiment_index.py](experiment_index.py) | 校验逐题 ID、提示词和功耗，按场景组配对重采样，组织输出 |
| [precision_study.py](precision_study.py) | 汇总 30 组 4-bit/8-bit 主测、14 组条件确认与硬件安全遥测 |
| [energy_analysis.py](energy_analysis.py) | 生成人类可读的[部署概览](../results/closure/overview.md)、各题型能耗、相同轨迹下的精度比较 |
| [experiment_details.py](experiment_details.py) | 区分训练、泛化、现场实验协议和失败原因 |
| [size_metrics.py](size_metrics.py) | 复核追加模型、复测、温控与缓存记录 |
| [weighted_report.py](weighted_report.py) | 读取历史基线，复算逐题能耗和工作站对照 |
| [closure_report.py](closure_report.py) / [e4_report.py](e4_report.py) | 生成归档核对表与 Balanced LoRA 专项指标 |

## Frigg 离线分析

| 任务 | 入口 |
|---|---|
| 重放已保存的模型回答，核对功率积分 | [audit.py](frigg/audit.py) |
| 查看提示消融与分阶段输出差异 | [analyze_ablation.py](frigg/analyze_ablation.py) · [compare_staged.py](frigg/compare_staged.py) |
| 复算早期指标和标准加权 LoRA | [main_metrics.py](frigg/main_metrics.py) · [weighted_metrics.py](frigg/weighted_metrics.py) |
| 定位条件分支错误和量化退化 | [conditional_report.py](frigg/conditional_report.py) |

主表每行对应一个平台上的一种配置。by_task.csv 将板端每组拆成四行，每行 100 题。matched_precision.csv 在同一尺寸、同一微调版本内，按题目对齐，保留每轮文本与工具观测均相同的请求。该子集属于事后分析，不能据此推断全部题目的量化因果效应。

闭环评分和温控校验分别复用工作站评分器与 Jetson 检查代码。其余专题脚本保留已有实验的统计口径。所有历史输出都能从[结果索引](../results/README.md)追溯。
