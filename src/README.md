# 源码职责

本目录放项目自有实现。命令入口位于`scripts/`，运行编排位于`pipelines/`；完整操作见[文档索引](../docs/README.md)。

每个源码文件的用途、公共视频组件的保留原因和B/C调用关系见[项目文件架构](../docs/project_structure.md)。

| 目录 | 职责 |
|---|---|
| `common/data/` | NYUv2 HDF5/split读取、稳定样本身份与输出schema |
| `common/models/` | 四个官方模型的适配器，保持原生输出 |
| `common/metrics/` | 深度、边缘、剖面、尺度与时序指标 |
| `common/video/` | 抽帧、光流、JSON/SHA、通用运行与报告组件 |
| `common/visualization/` | 双目、米制图像、尺度/边界与视频展示 |
| `common/provenance/` | 路径解析、历史来源核验、B/C共同协议与配对统计 |
| `part1_a/` | Step 1：Middlebury读取、几何、BM/SGBM、固定基线、覆盖率研究与历史重放 |
| `part1_b/` | Step 2：DA-V2逐帧任务，以及独立的NYUv2对齐扩展 |
| `part2_a/` | Step 3：两模型原生米制推理/评价、关键分析与尺度/边界分析 |
| `part2_b/` | Step 4：VDA独立任务与单独启动的DA/VDA同帧比较 |
| `part3_b/` | B全局尺度应用、中位log参考与三种尺度估计 |
| `part3_c/` | C固定联合滤波、两个消融、经典对照和定位/宽度/纹理诊断 |
| `part3_c_v2/` | C v2从RAW作双侧平台检验、过渡压缩、RGB定位、平坦区去噪和局部限幅 |
| `background_blur/` | 独立静态应用：同焦点的深度控制虚化、背景归一化卷积和线性RGB合成；只读RAW/C预测 |

Step 0是环境和资源准备，对应根目录环境文件及`scripts/`，无需单独建立源码包。按任务开发时先找相应Part目录；多个任务共用的数据、模型和评分代码集中在common，保持同一评价定义。

`part3_b/global_scale.py`仅从开发集拟合全局尺度，测试图不单独对齐。C算子不接收GT或B输出，不训练。v2开发选参由各自流水线组织，测试时只应用冻结参数；完整v2不调用v1算子生成输出。共享协议、配对统计和历史快照核验在`common/provenance/refinement_*.py`。

借用实现的commit与源码SHA见[ORIGIN.json](part3_c/ORIGIN.json)，MIT许可见[MAIN_LICENSE.txt](part3_c/MAIN_LICENSE.txt)。原执行时的来源和许可保持真实；现有运行核验当时源码快照，不将旧元数据改写为当前路径。

`part1_a/history.py`仅在临时隔离目录中重放既有研究的源码快照。`common/provenance/layout.py`按固定清单解析搬迁后的输出及历史来源，不改写旧元数据，不伪造旧SHA。具体核验范围与方法限制见[Step 1](../docs/step1.md)、[Step B](../docs/stepB.md)、[Step C](../docs/stepC.md)、[Step C v2](../docs/stepC_v2.md)、[Step C v2](../docs/stepC_v2.md)。

C v2的controls/diagnostics/reporting/refine均在part3_c_v2内，公共NYUv2指标由common复用；不导入C v1任务模块，不读取或比较C v1产物。
