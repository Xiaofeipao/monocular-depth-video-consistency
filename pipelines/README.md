# 流水线职责

本目录提供稳定的命令入口。Part 1/2的具体任务编排位于`src/part1_a/part1_b/part2_a/part2_b`，这里通过轻量入口转发；Part 3按方向编排。模型与指标由`src/common/`复用，Conda入口位于`scripts/`，完整命令见[文档索引](../docs/README.md)。

| 入口 | 职责 |
|---|---|
| `part3_b/analyze.py` | B冻结尺度的逐图/场景/偏差分组与分布分析 |
| `part3_c_v2/analyze.py` | C v2候选/剖面覆盖/消融关联和小规模案例图 |
| `part1/run_middlebury.py` | 两组fixed双目、15场景保存与原始核验 |
| `part1/study_middlebury_coverage.py` | 两种开发选择冻结、10场景评价与历史重放 |
| `part1/dav2_video.py` | 指定片段DA-V2-S逐帧运行、分析与核验 |
| `part1/dav2_nyuv2.py` | DA-V2-NYUv2的GT辅助相对深度对齐扩展 |
| `part2/run_depth_pro_nyuv2.py`、`part2/run_unidepth_v2_nyuv2.py` | 两模型原生米制基线 |
| `part2/run_key_analysis.py`、`part2/analyze_scale_boundary.py` | 静态尺度/边界分析与重放 |
| `part2/vda_video.py` | VDA独立实验与另存的DA/VDA比较 |
| `part3_b/development.py` | 795图开发推理、中位log参考尺度及核验 |
| `part3_c/predict.py` | 固定C与两个消融预测、CPU同公式重算 |
| `part3_b/direction_b.py` | 三种开发尺度规则冻结、统一测试及核验 |
| `part3_c/direction_c.py` | 经典对照和六方法定位/宽度/纹理评价及核验 |
| `part3_c_v2/direction_c.py` | v2检查/准备、六候选开发/固定后验证/冻结、独立六法评价与重放 |
| `background_blur/run.py` | 独立背景虚化render/verify、输入身份/SHA、同焦点RAW/C静态对照与封存；不推理模型 |
| `video/cli.py` | 保留的公共视频组件入口；当前课程使用上述独立1B/2B入口 |

Part 3按方向组织，B的development/direction_b和C的predict/direction_c分别按阶段衔接。B/C共享协议与统计在src/common/provenance/refinement_protocol.py和refinement_comparison.py，历史来源与已登记路径改名校验在refinement_history.py；v2各自的common.py负责scene划分、开发选参和来源绑定。没有B+C自动组合或测试集选参。

v2只读引用既有B原生开发预测、独立原生RAW，新增结果写在direction_c_v2。两模型均用主环境作CPU后处理；相同CPU后端的对照计时和门控覆盖等机制诊断单列，正式长运行见[Step C v2](../docs/stepC_v2.md)。

1B/2B分开运行和存储，只读核对共同RGB/PTS与原生结果后另存比较。

输出分别归入`outputs/part1/part1A`、`outputs/part1/part1B`、`outputs/part2/part2A`、`outputs/part2/part2B`。现有入口文件名保持不变，不需要改用直接运行src文件的方式。

C v2正式实验完整输出和六份核验已具备，prepare/develop/freeze/evaluate/verify从RAW独立衔接。两个经典对照也在该实验评价中生成，不要求先运行C v1，不存在版本间比较。
