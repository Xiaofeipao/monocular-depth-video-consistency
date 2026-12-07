# Part 1 配置

| 配置 | 用途与正式产物 |
|---|---|
| [middlebury_sgbm.yaml](middlebury_sgbm.yaml) | BM/SGBM两组fixed、quarter标定、LR=1px与全GT评价；`outputs/part1/part1A/middlebury/fixed_v1/` |
| [middlebury_coverage.yaml](middlebury_coverage.yaml) | 共用开发网格，冻结matched_coverage/matched_error后评价10场景；`coverage_study_v1/` |
| [dav2_video.yaml](dav2_video.yaml) | 指定片段DA-V2-S逐帧relative/FP16、连续原始帧与整段固定色标；`outputs/part1/part1B/dav2_video/rollercoaster_v1/` |
| [dav2_nyuv2.yaml](dav2_nyuv2.yaml) | 保留的654图GT辅助aligned_relative扩展；`outputs/part1/part1B/dav2_nyuv2/frozen_v1/` |

`middlebury_sgbm.yaml`的`development_search`是误差—覆盖率研究共用的网格定义，不另设独立选参任务。fixed的30份与研究的60份预测均已重算，完整协议/指令/取舍见[Step 1](../../docs/step1.md)。

1B指定素材已有70帧运行与核验，课程100帧素材问题保留。NYUv2对齐只用于诊断，不作为原生米制结果；完整命令和分析见[Step 2](../../docs/step2.md)。

已有默认正式目录不覆盖，独立复现使用新的输出目录；不改动绑定科学来源的配置来追逐测试数字。
