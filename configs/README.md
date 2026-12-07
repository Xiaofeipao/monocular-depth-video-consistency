# 配置索引

配置中的路径以项目根目录为准。此处声明资源、科学协议和参数，完整运行顺序与结果见[各Step](../docs/README.md)。科学设置不变；原执行YAML与来源指纹保留在对应provenance，现行配置仅更新目录引用。

| 配置 | 职责 |
|---|---|
| `versions.yaml` | 固定上游版本与资源来源 |
| `paths.example.yaml` | 项目相对路径示例 |
| `evaluation_protocol.yaml`、`output_schema.yaml` | 公共评价与输出约定 |
| [part1/](part1/README.md) | 双目fixed/开发研究、指定片段DA-V2与NYUv2对齐扩展 |
| [part2/](part2/README.md) | 两条原生米制基线、尺度/边界分析与独立VDA |
| [part3_b/](part3_b/README.md) | B开发推理/参考校准与三规则统一评价 |
| [part3_c/](part3_c/README.md) | C固定滤波/消融、经典对照与六法诊断 |
| [part3_c_v2/](part3_c_v2/README.md) | v2局部压缩/RGB定位的固定设置、六候选、开发选择和七法只读比较 |
| `background_blur/static.yaml` | 完整654图配置生成依赖的基础渲染器与四个预设控制点；已绑定完整运行来源，见[背景虚化](../docs/background_blur.md) |
| [video/](video/README.md) | 保留的公共视频组件回归配置，非当前课程入口 |

Part 2A原生米制保持`alignment:none`。B使用开发GT校准，DA-V2-NYUv2使用测试GT作对齐诊断，两者均不能改写原生基线身份。C v1固定参数，v2仅在开发集内选参、验证后冻结；v2使用独立配置，不改旧候选或旧冻结参数。

`provenance/part3_frozen_sources.json`登记重组前的真实来源集合和允许的路径改名；只用于核验，不替换原执行元数据。

`provenance/project_layout.json`登记Part 1/2输出搬迁、源码归类、原来源组和当前绑定。`src/common/provenance/layout.py`据此只读解析旧路径；数据/预测/元数据仍核对真实文件SHA，配置的科学参数必须一致。各Part的当前输出路径已写入现行YAML，不建立旧目录别名。
