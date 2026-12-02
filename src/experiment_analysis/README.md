# 冻结实验的离线分析

此包只读取已经保存的 B/C/D 结果、调用和事件，不调用模型，不修改冻结结果，也不参与答题运行时指纹。

核心统计入口（需要 NumPy）：

```powershell
python -m experiment_analysis.bcd_run --run runs/bcd100_nov09_school_ordinary --output runs/bcd100_nov22_analysis
```

统计包括五条件的逐题配对比较、精确 McNemar 检验、四比较 Holm 修正、以题目为单位的 20,000 次 bootstrap、成功 attempt 的专家轨迹、注入位置和调用成本。保留原始概率数值；完整向量平方误差不擅自解释为经过归一化的概率评分。输出目录必须在原始运行目录之外。

`analysis.json` 为结构统计，`selected_turns.json` 为成功 attempt 的精简判断轨迹。引用 ID 的字符串核对只是离线追溯候选，不是运行时可见清单，也不能替代命题与证据的语义审查。日志里的失败事件与失败 API 调用是不同层级，不能相加。

本次 100 题的中文报告和科学图表（另外需要 Matplotlib）：

```powershell
python -m experiment_analysis.report_bcd --analysis runs/bcd100_nov22_analysis
```

`report_bcd` 是 **2026 年 11 月这批历史结果的专用报告模板**，包含人工复核的解释和案例，不能直接用于新批次。它还读取本次保存的 `supplementary.json`，其中的原始数据集交叉核对、字段恢复计数和材料个案审阅并非由上述核心统计命令自动重新生成。报告输出为可离线打开的 `report.html`（内嵌图像），并另存 `overview.png`、`confidence_cost.png`。

本批只有普通 MDT，100 个题目各五条件且每条件运行一次。后续教材和 StatPearls 索引未用于这些旧结果；案例、分组和多项机制指标属于探索性分析。
