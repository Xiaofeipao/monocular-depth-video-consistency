# Part 2 配置

| 配置 | 用途与运行说明 |
|---|---|
| `depth_pro_nyuv2.yaml` | Depth Pro原生米制基线，`outputs/part2/part2A/depth_pro_nyuv2/frozen_v1/` |
| `unidepth_v2_nyuv2.yaml` | UniDepthV2-S原生米制基线，`outputs/part2/part2A/unidepth_v2_nyuv2/frozen_v1/` |
| `key_analysis.yaml` | 绑定两条native基线的尺度/边界分析；现有结果为`outputs/part2/part2A/key_analysis_v1/` |
| `scale_boundary.yaml` | 完整raw/clipped尺度、物体边缘、共同剖面与scene统计，`outputs/part2/part2A/scale_boundary_v1/` |
| `vda_video.yaml` | 指定片段VDA-Small relative/offline/FP16及另存的DA/VDA比较 |

两条米制轨道使用相同654张test、480×640、课程crop/有效范围、逐图等权与`alignment:none`，RGB-only，不接收NYUv2 GT内参。UniDepth预测内参原样保存，推理使用`aiaa3201-unidepth`；不把额外K输入混入原生主表。

两个静态分析配置读取已有预测，不加载基础模型；使用`aiaa3201-unidepth`、CPU。key_analysis保留原执行记录，scale_boundary另存完整分析及数值重放，不互相覆盖。oracle使用测试GT，只作诊断。完整运行、指标与重放见[Step 3](../../docs/step3.md)。

VDA独立输出为`outputs/part2/part2B/vda_video/rollercoaster_v1/`，比较另存`outputs/part2/part2B/video_comparison/rollercoaster_v1/`。run不要求DA预测；compare读取双方已有结果，核对同一RGB/PTS/尺寸/精度和显示规则。当前70帧独立与配对比较均已完成，100帧素材门禁保留。完整两阶段命令见[Step 4](../../docs/step4.md)。

现有目录拒绝覆盖；复现选择新目录，原生数组和自动元数据保持真实。关键完整精度与来源见[当前结果](../../docs/current_results.md)。
