# 项目文件架构与逐文件用途

本页说明项目自有源码、入口、配置、测试和文档。原始数据、第三方模型及大量运行文件按目录和类型说明，不逐个展开图片或数组。完整操作见[各Step](README.md)，指标来源见[当前结果](current_results.md)。

## 按任务找源码与结果

| 任务 | 主要实现 | 运行说明 | 产物根目录 |
|---|---|---|---|
| Step 0：环境/资源 | 根目录环境文件、scripts资源脚本 | [Step 0](step0.md) | `outputs/step0/` |
| Part 1A：经典双目 | `src/part1_a/` | [Step 1](step1.md) | `outputs/part1/part1A/` |
| Part 1B：逐帧relative/对齐扩展 | `src/part1_b/` | [Step 2](step2.md) | `outputs/part1/part1B/` |
| Part 2A：单图米制/尺度与边界 | `src/part2_a/` | [Step 3](step3.md) | `outputs/part2/part2A/` |
| Part 2B：VDA/同帧比较 | `src/part2_b/` | [Step 4](step4.md) | `outputs/part2/part2B/` |
| B：全局尺度 | `src/part3_b/` | [Step B](stepB.md) | `outputs/part3/direction_b/` |
| C v1：固定细化 | `src/part3_c/` | [Step C](stepC.md) | `outputs/part3/direction_c/` |
| C v2：局部过渡压缩/RGB定位 | `src/part3_c_v2/` | [Step C v2](stepC_v2.md) | `outputs/part3/direction_c_v2/` |
| 静态背景虚化应用 | `src/background_blur/` | [背景虚化](background_blur.md) | `outputs/background_blur/` |

Step 0准备环境和资源，不单独建立src/step0。任务目录用Python常用的part1_a等名字；输出目录按Part编号区分大小写，例如part1A。两种命名各有固定用途，配置与命令已统一对应。

```text
3201_Project/
├── src/
│   ├── common/
│   │   ├── data/、models/、metrics/
│   │   └── video/、visualization/、provenance/
│   ├── part1_a/、part1_b/、part2_a/、part2_b/
│   ├── part3_b/、part3_c/、part3_c_v2/
│   └── background_blur/       独立静态应用
├── scripts/、pipelines/、configs/
│   ├── part1/、part2/         保留稳定命令入口与配置
│   ├── part3_b/、part3_c/、part3_c_v2/
│   └── background_blur/       应用入口/编排/配置
├── tests/、docs/
├── outputs/
│   ├── part1/
│   │   ├── part1A/middlebury/
│   │   └── part1B/dav2_video/、dav2_nyuv2/
│   ├── part2/
│   │   ├── part2A/depth_pro_nyuv2/、unidepth_v2_nyuv2/
│   │   │          key_analysis_v1/、scale_boundary_v1/
│   │   └── part2B/vda_video/、video_comparison/
│   ├── part3/direction_b/、direction_c/、direction_c_v2/
│   ├── background_blur/       静态应用，不放入C v2
│   └── step0/、maintenance/、presentation/
├── data/、checkpoints/
├── Depth-Anything-V2/、Video-Depth-Anything/、ml-depth-pro/、UniDepth/
```

## 入口、任务与公共组件

`scripts`选择环境、进入项目根目录并传参；`pipelines`提供Python命令入口；对应src任务目录完成具体工作，调用common共享组件。现有shell文件名保留，可继续按各Step运行。

```text
1A：scripts/part1/run_middlebury.sh
    → pipelines/part1/run_middlebury.py → src/part1_a/baseline.py
1B：scripts/part1/run_dav2_video.sh
    → pipelines/part1/dav2_video.py → src/part1_b/framewise_clip.py
2A：scripts/part2/run_depth_pro_nyuv2.sh
    → pipelines/part2/run_depth_pro_nyuv2.py → src/part2_a/depth_pro.py
2B：scripts/part2/run_vda_video.sh
    → pipelines/part2/vda_video.py → src/part2_b/temporal_clip.py
```

common/data统一样本与split，common/models包装四个官方模型，common/metrics统一评分，common/video处理共享RGB/PTS和诊断工具，common/visualization负责展示，common/provenance负责来源和路径核验。同一个数据集或指标不在各Part复制实现。1B/2B仍分开运行和保存，比较只读双方产物，不自动重跑1B。

B的development.sh生成795图原生开发预测，direction_b.sh拟合/冻结三规则并统一测试。C的predict.sh生成固定滤波/两个消融，direction_c.sh加入两个经典对照并统一六法诊断。v2各自的direction_c.sh组织prepare、develop、freeze、evaluate与verify；复用B的未校准原生开发预测及公共课程指标，不把B校准深度送入C。四层目录均按part3_b、part3_c、part3_c_v2组织。

C v2从RAW作双侧平台检验与过渡压缩，RGB只辅助定位。它有自己的controls、diagnostics、reporting和refine模块，不导入C v1任务模块或读取C v1产物。独立六方法为RAW、两个经典对照、完整法及两个消融；每个非RAW方法均在本任务生成并保存。该实验两模型完整开发、冻结、六方法评价与六份核验已完成，完整复现命令见Step C v2。

背景虚化应用在src/pipelines/configs/scripts各自的background_blur目录，与C v2及其输出分开。原应用使用RAW/细化数组；现有PNG保留，新的深度来源为该实验v2结果，用相同焦点和渲染器生成静态对照，不调用C算子重新预测；方法、结果和命令集中在background_blur.md。

common/provenance/refinement_protocol.py统一NYUv2协议与身份，refinement_comparison.py统一宏平均和scene配对统计；refinement_history.py与layout.py共同核验真实历史来源。借用实现的来源与MIT许可保存在src/part3_c/ORIGIN.json与MAIN_LICENSE.txt。

## 运行记录与来源验证

各实验目录使用`run_metadata.json`记录命令、配置、环境、输入与源码摘要，`status.json`绑定运行状态；`provenance/source/`保存执行源码，预测与指标表由产物SHA绑定。数据、权重、预测和自动记录按真实文件字节核验。

`configs/provenance/`登记来源快照、路径映射及当前代码绑定。读取历史运行时只在内存解析已登记路径，不改写原命令或摘要；验证范围明确区分文件身份核验与从预测重新计算指标。新运行使用新输出目录，避免覆盖已有结果。

## 根目录文件

| 文件 | 功能与用途 |
|---|---|
| [README.md](../README.md) | 项目入口：当前状态、环境、协议、目录和主要限制。 |
| [environment.yml](../environment.yml) | 主环境aiaa3201；引用requirements-core并安装本地Depth Pro。 |
| [environment-unidepth.yml](../environment-unidepth.yml) | UniDepth独立环境aiaa3201-unidepth。 |
| [requirements-core.txt](../requirements-core.txt) | 主环境直接依赖及固定版本。 |
| [requirements-unidepth.txt](../requirements-unidepth.txt) | UniDepth环境直接依赖及固定版本。 |
| [requirements-lock.txt](../requirements-lock.txt) | 早期完整包清单；不是当前两环境的统一新锁定文件，现有真实环境导出在outputs/step0。 |
| [pytest.ini](../pytest.ini) | 限定pytest收集项目tests目录，避免收集第三方测试。 |
| [.gitignore](../.gitignore) | 排除数据、权重、输出、第三方仓库、缓存及本地敏感文件。 |

## src：逐文件用途

| 文件 | 功能与用途 |
|---|---|
| [README.md](../src/README.md) | 源码按任务/功能分工与架构导航。 |
| [__init__.py](../src/__init__.py) | src顶层Python包标记。 |

## src/common：逐文件用途

| 文件 | 功能与用途 |
|---|---|
| [__init__.py](../src/common/__init__.py) | 共享组件包标记；任务通过common复用数据、模型、指标与展示。 |

## src/common/data：逐文件用途

| 文件 | 功能与用途 |
|---|---|
| [__init__.py](../src/common/data/__init__.py) | Python包标记；本文件不执行实验。 |
| [nyuv2.py](../src/common/data/nyuv2.py) | 按官方split流式读取MAT，恢复RGB/depth方向并保留MATLAB样本身份；不一次载入整个数据集。 |
| [output_schema.py](../src/common/data/output_schema.py) | 核对深度数组dtype、尺寸、有效值，以及relative/aligned_relative/native metric身份。 |

## src/common/metrics：逐文件用途

| 文件 | 功能与用途 |
|---|---|
| [__init__.py](../src/common/metrics/__init__.py) | Python包标记，并集中导出常用深度/边缘/时序指标。 |
| [boundary.py](../src/common/metrics/boundary.py) | 深度边缘、容差P/R/F1和Depth Pro官方SI Boundary F1。 |
| [depth.py](../src/common/metrics/depth.py) | 有效深度域与AbsRel、SqRel、RMSE、RMSE-log、δ1/2/3七指标。 |
| [relative_alignment.py](../src/common/metrics/relative_alignment.py) | GT辅助逆深度scale/shift拟合，服务NYUv2扩展诊断。 |
| [scale_boundary.py](../src/common/metrics/scale_boundary.py) | raw尺度/长尾、物体标注边缘、区域贡献、GT固定剖面的选择及位置/宽度测量。 |
| [temporal.py](../src/common/metrics/temporal.py) | 光流重映射、双向一致性掩码、时间误差与中位数尺度变化工具。 |
| [video_diagnostics.py](../src/common/metrics/video_diagnostics.py) | 当前课程视频的全段参考尺度、同坐标/光流变化、边缘变化和案例候选。 |

## src/common/models：逐文件用途

| 文件 | 功能与用途 |
|---|---|
| [__init__.py](../src/common/models/__init__.py) | Python包标记；本文件不执行实验。 |
| [depth_anything_v2_adapter.py](../src/common/models/depth_anything_v2_adapter.py) | 本地DA-V2-S加载、官方预处理、逐帧预测、尺寸/精度/来源记录。 |
| [depth_pro_adapter.py](../src/common/models/depth_pro_adapter.py) | Depth Pro官方RGB-only推理，保存原生米制输出与可用模型信息。 |
| [unidepth_v2_adapter.py](../src/common/models/unidepth_v2_adapter.py) | UniDepthV2官方RGB-only推理和预测内参；不注入GT相机参数。 |
| [video_depth_anything_adapter.py](../src/common/models/video_depth_anything_adapter.py) | VDA-S离线relative加载及官方窗口衔接；保留真实帧数和输出合同。 |

## src/common/provenance：逐文件用途

| 文件 | 功能与用途 |
|---|---|
| [__init__.py](../src/common/provenance/__init__.py) | 来源、协议和历史路径解析包标记。 |
| [c_revision.py](../src/common/provenance/c_revision.py) | C版本整理的显式路径、原来源快照/当前绑定、已删依赖收据与保留项审计；历史记录只读。 |
| [layout.py](../src/common/provenance/layout.py) | 按固定清单解析搬迁后的输出/源码，核验原快照与当前绑定；摘要始终取真实字节，旧JSON只读。 |
| [refinement_comparison.py](../src/common/provenance/refinement_comparison.py) | B/C比较配置、逐图宏平均、scene配对统计、来源与表格核验。 |
| [refinement_history.py](../src/common/provenance/refinement_history.py) | 严格识别原执行源码快照与允许的路径改名，拒绝未知来源、篡改及参数变化；不改旧记录。 |
| [refinement_protocol.py](../src/common/provenance/refinement_protocol.py) | B/C公共课程协议、资源/样本身份、指标、当前源码清单、状态及输入/产物核验。 |

## src/common/video：逐文件用途

| 文件 | 功能与用途 |
|---|---|
| [__init__.py](../src/common/video/__init__.py) | Python包标记；本文件不执行实验。 |
| [collection.py](../src/common/video/collection.py) | 汇总多个独立视频评价，保留来源/划分/缺失值；当前指定单片主线无需该汇总。 |
| [common.py](../src/common/video/common.py) | JSON、SHA、环境、时间、目录保护与来源指纹等小工具；当前主线直接使用。 |
| [course_inputs.py](../src/common/video/course_inputs.py) | 按解码顺序抽取指定片段连续原帧，保存真实PTS与共享RGB，不按近似FPS重新采样。 |
| [evaluation.py](../src/common/video/evaluation.py) | 通用relative成对评价及重算；当前主线复用一致性比较、CSV等工具。 |
| [flow.py](../src/common/video/flow.py) | 可选Farneback/RAFT光流后端，供公共工具和回归测试；光流只用于诊断，不修改预测深度。 |
| [frames.py](../src/common/video/frames.py) | 视频探测、通用帧缓存、manifest和RGB校验；当前主线复用探测/校验，连续抽帧由course_video_inputs负责。 |
| [framewise.py](../src/common/video/framewise.py) | 通用单模型relative视频诊断、重算和汇总；保留公共工具及回归用途。 |
| [framewise_report.py](../src/common/video/framewise_report.py) | 上述通用单模型分析的图/视频报告。 |
| [framewise_roi.py](../src/common/video/framewise_roi.py) | 从已有共享帧派生固定背景ROI缓存；当前指定rollercoaster主线不要求划ROI。 |
| [report.py](../src/common/video/report.py) | 通用固定色标、拼图、视频和曲线；当前visualization复用其中小工具。 |
| [runner.py](../src/common/video/runner.py) | 通用协议冻结、模型推理、光流缓存和来源核验；不是当前课程1B/2B主入口。 |

## src/common/visualization：逐文件用途

| 文件 | 功能与用途 |
|---|---|
| [__init__.py](../src/common/visualization/__init__.py) | Python包标记；本文件不执行实验。 |
| [framewise_clip.py](../src/common/visualization/framewise_clip.py) | 当前1B的固定色标、红色边缘、连续案例和诊断图。 |
| [nyuv2.py](../src/common/visualization/nyuv2.py) | NYUv2原生米制结果面板与联系表。 |
| [scale_boundary.py](../src/common/visualization/scale_boundary.py) | 尺度总览、物体轮廓、边缘/剖面/局部案例和中文分析报告。 |
| [stereo.py](../src/common/visualization/stereo.py) | 双目多联图、敏感性/距离误差图、联系表和困难区域放大图。 |
| [temporal_clip.py](../src/common/visualization/temporal_clip.py) | 当前2B独立展示及DA/VDA同帧/同窗口对照。 |

## src/part1_a：逐文件用途

| 文件 | 功能与用途 |
|---|---|
| [__init__.py](../src/part1_a/__init__.py) | Python包标记；本文件不执行实验。 |
| [baseline.py](../src/part1_a/baseline.py) | Part 1A固定BM/SGBM运行、预测保存、指标/图表与原始数组重算。 |
| [coverage.py](../src/part1_a/coverage.py) | 双目matched_coverage/matched_error选择、Pareto前沿和分区域统计。 |
| [coverage_study.py](../src/part1_a/coverage_study.py) | Part 1A完整开发搜索、两种约束选参冻结、独立场景比较及历史重放入口。 |
| [development.py](../src/part1_a/development.py) | 统一计算候选参数的开发分数；具体选择规则由覆盖率研究决定。 |
| [geometry.py](../src/part1_a/geometry.py) | 视差转米制深度，处理焦距、基线、doffs与深度敏感性公式。 |
| [history.py](../src/part1_a/history.py) | 隔离重放既有覆盖率研究的源码快照；保护历史结果，不恢复过时入口。 |
| [io.py](../src/part1_a/io.py) | 读取Middlebury场景、PFM及quarter标定。 |
| [matching.py](../src/part1_a/matching.py) | OpenCV BM/SGBM、定点视差解码、左右一致性与无效掩码。 |
| [metrics.py](../src/part1_a/metrics.py) | GT域的视差MAE/有效比例/Bad与深度指标。 |
| [protocol.py](../src/part1_a/protocol.py) | 固定基线配置、输入/源码SHA、运行环境及协议归档。 |
| [sensitivity.py](../src/part1_a/sensitivity.py) | 理论误差放大、数值敏感性和按距离统计的深度误差。 |

## src/part1_b：逐文件用途

| 文件 | 功能与用途 |
|---|---|
| [__init__.py](../src/part1_b/__init__.py) | Part 1B包标记，包含指定视频和NYUv2对齐扩展。 |
| [framewise_clip.py](../src/part1_b/framewise_clip.py) | 当前1B检查/预测/分析/原始重算、来源记录和2B交接；不调用VDA。 |
| [relative_nyuv2.py](../src/part1_b/relative_nyuv2.py) | DA-V2-NYUv2原生relative预测、GT辅助对齐评价及独立核验。 |

## src/part2_a：逐文件用途

| 文件 | 功能与用途 |
|---|---|
| [__init__.py](../src/part2_a/__init__.py) | Part 2A包标记，两模型任务与静态分析集中于此。 |
| [depth_pro.py](../src/part2_a/depth_pro.py) | Depth Pro基线任务与共享米制评价：资源检查、推理、保存、指标、计时和失败展示。 |
| [key_analysis.py](../src/part2_a/key_analysis.py) | 两模型相机信息、绝对尺度、边界和场景分析；外部K/oracle轨道明确为诊断。 |
| [scale_boundary.py](../src/part2_a/scale_boundary.py) | Part 2A完整尺度/物体边界分析编排：来源绑定、数值表、scene统计、剖面/案例和重放核验。 |
| [unidepth_v2.py](../src/part2_a/unidepth_v2.py) | UniDepthV2-S基线任务，使用独立环境和官方原生米制输出，并复用统一评价。 |

## src/part2_b：逐文件用途

| 文件 | 功能与用途 |
|---|---|
| [__init__.py](../src/part2_b/__init__.py) | Part 2B包标记，独立VDA与同帧比较集中于此。 |
| [temporal_clip.py](../src/part2_b/temporal_clip.py) | 当前2B独立VDA任务，另行核对DA/VDA共同输入、比较与完整重算。 |

## src/part3_b：逐文件用途

| 文件 | 功能与用途 |
|---|---|
| [__init__.py](../src/part3_b/__init__.py) | Direction B的Python包标记。 |
| [estimators.py](../src/part3_b/estimators.py) | 两层中位log、图像等权平均log、AbsRel加权中位最优尺度三规则。 |
| [global_scale.py](../src/part3_b/global_scale.py) | 开发图log比例、两层中位数尺度拟合和统一尺度应用。 |

## src/part3_c：逐文件用途

| 文件 | 功能与用途 |
|---|---|
| [MAIN_LICENSE.txt](../src/part3_c/MAIN_LICENSE.txt) | 借用实现的MIT许可，不能随整理移除。 |
| [ORIGIN.json](../src/part3_c/ORIGIN.json) | 借用实现来源commit、原始/LF源码SHA等身份记录。 |
| [__init__.py](../src/part3_c/__init__.py) | Direction C v1的Python包标记。 |
| [ablation.py](../src/part3_c/ablation.py) | 同参数去RGB、去深度门控的C消融，及后端选择。 |
| [classical.py](../src/part3_c/classical.py) | 固定log-depth Gaussian与彩色RGB Guided Filter两个经典C对照。 |
| [diagnostics.py](../src/part3_c/diagnostics.py) | 相同GT支持下的边缘定位、过渡宽度、物体边缘和纹理伪边代理。 |
| [edge_aware.py](../src/part3_c/edge_aware.py) | 固定5×5 RGB/log-depth联合引导逆深度滤波，含CPU及CUDA实现。 |

## src/part3_c_v2：逐文件用途

| 文件 | 功能与用途 |
|---|---|
| [__init__.py](../src/part3_c_v2/__init__.py) | C v2的Python包标记。 |
| [controls.py](../src/part3_c_v2/controls.py) | 本任务独立计算的Gaussian_log与RGB_guided_log，固定设置，不读取其他C结果。 |
| [diagnostics.py](../src/part3_c_v2/diagnostics.py) | 本任务GT固定边缘/定位/剖面/纹理诊断，复用公共指标。 |
| [reporting.py](../src/part3_c_v2/reporting.py) | 独立六方法宏平均、scene配对统计、同位置图，不作版本间比较。 |
| [refine.py](../src/part3_c_v2/refine.py) | RAW局部两平台结构、过渡压缩、RGB位置修正、平坦区去噪、局部限幅和诊断映射；不接收GT。 |

## src/background_blur：逐文件用途

| 文件 | 功能与用途 |
|---|---|
| [__init__.py](../src/background_blur/__init__.py) | 独立背景虚化应用包标记。 |
| [render.py](../src/background_blur/render.py) | RAW参考ROI焦点、深度控制alpha、多级高斯、背景归一化卷积、线性RGB合成；不使用GT或C算法。 |

## pipelines：逐文件用途

| 文件 | 功能与用途 |
|---|---|
| [README.md](../pipelines/README.md) | 流水线入口与职责索引。 |
| [analyze.py](../pipelines/part3_b/analyze.py) | B逐图/场景/尺度分组与泛化诊断的命令入口。 |
| [analysis.py](../src/part3_b/analysis.py) | B的尺度收益/退化、偏差分组和开发/测试所需log修正分布。 |
| [analyze.py](../pipelines/part3_c_v2/analyze.py) | C v2候选/剖面表分析及案例图的独立命令入口。 |
| [analysis.py](../src/part3_c_v2/analysis.py) | C v2共同剖面宽度、状态转移、消融关联和局部案例分析。 |
| [__init__.py](../src/common/analysis/__init__.py) | 公共只读分析包标记。 |
| [runtime.py](../src/common/analysis/runtime.py) | 输入/产物追踪、配对统计、分析封存与SHA核验；不包含B/C算法。 |

## pipelines/part1：逐文件用途

| 文件 | 功能与用途 |
|---|---|
| [dav2_nyuv2.py](../pipelines/part1/dav2_nyuv2.py) | NYUv2相对深度扩展的命令解析，调用src/part1_b/relative_nyuv2.py。 |
| [dav2_video.py](../pipelines/part1/dav2_video.py) | 1B命令解析，调用src/part1_b/framewise_clip.py。 |
| [run_middlebury.py](../pipelines/part1/run_middlebury.py) | 轻量命令适配：调用`src/part1_a/baseline.py`的main，保持现有shell入口稳定。 |
| [study_middlebury_coverage.py](../pipelines/part1/study_middlebury_coverage.py) | 轻量命令适配：调用`src/part1_a/coverage_study.py`的main，保持现有shell入口稳定。 |

## pipelines/part2：逐文件用途

| 文件 | 功能与用途 |
|---|---|
| [analyze_scale_boundary.py](../pipelines/part2/analyze_scale_boundary.py) | 轻量命令适配：调用`src/part2_a/scale_boundary.py`的main，保持现有shell入口稳定。 |
| [run_depth_pro_nyuv2.py](../pipelines/part2/run_depth_pro_nyuv2.py) | 轻量命令适配：调用`src/part2_a/depth_pro.py`的main，保持现有shell入口稳定。 |
| [run_key_analysis.py](../pipelines/part2/run_key_analysis.py) | 轻量命令适配：调用`src/part2_a/key_analysis.py`的main，保持现有shell入口稳定。 |
| [run_unidepth_v2_nyuv2.py](../pipelines/part2/run_unidepth_v2_nyuv2.py) | 轻量命令适配：调用`src/part2_a/unidepth_v2.py`的main，保持现有shell入口稳定。 |
| [vda_video.py](../pipelines/part2/vda_video.py) | 2B命令解析，独立VDA和另行比较均调用src/part2_b/temporal_clip.py。 |

## pipelines/part3_b：逐文件用途

| 文件 | 功能与用途 |
|---|---|
| [__init__.py](../pipelines/part3_b/__init__.py) | B开发/三规则流水线的Python包标记。 |
| [development.py](../pipelines/part3_b/development.py) | 开发原生推理→中位log参考冻结→单规则参考评价及核验。 |
| [direction_b.py](../pipelines/part3_b/direction_b.py) | 三规则分别拟合/冻结，四方法测试与保存数组/指标重算。 |

## pipelines/part3_c：逐文件用途

| 文件 | 功能与用途 |
|---|---|
| [__init__.py](../pipelines/part3_c/__init__.py) | C预测/六法评价流水线的Python包标记。 |
| [direction_c.py](../pipelines/part3_c/direction_c.py) | 读取C/消融，生成经典对照，做六法指标、共同诊断、场景统计与核验。 |
| [predict.py](../pipelines/part3_c/predict.py) | 生成固定C/两个消融、案例与统计；CPU同公式重放单独核验。 |

## pipelines/part3_c_v2：逐文件用途

| 文件 | 功能与用途 |
|---|---|
| [__init__.py](../pipelines/part3_c_v2/__init__.py) | C v2流水线Python包标记。 |
| [common.py](../pipelines/part3_c_v2/common.py) | 固定scene划分、六候选双目标/名次选择、共同剖面统计、独立来源快照、阶段封存与核验。 |
| [direction_c.py](../pipelines/part3_c_v2/direction_c.py) | check/prepare/develop/verify/freeze/evaluate和两图smoke；独立六法同协议、机制统计与同CPU成本。 |

## pipelines/background_blur：逐文件用途

| 文件 | 功能与用途 |
|---|---|
| [run.py](../pipelines/background_blur/run.py) | 静态render/verify、RGB/原深度身份与SHA、共享焦点、图表/权重、真实运行封存与应用重放。 |
| [prepare_all.py](../pipelines/background_blur/prepare_all.py) | 生成654张官方测试图的应用配置/来源；四个预设控制点，其他图按统一RAW近景ROI规则选焦点，不读取GT或开始渲染。 |

## pipelines/video：逐文件用途

| 文件 | 功能与用途 |
|---|---|
| [cli.py](../pipelines/video/cli.py) | 通用视频组件的命令解析；当前课程使用独立1B/2B入口。 |

## scripts：逐文件用途

| 文件 | 功能与用途 |
|---|---|
| [download_checkpoints.sh](../scripts/download_checkpoints.sh) | 准备四个模型及可选metric VDA/RAFT权重，记录checksum；当前视频主线不使用metric VDA。 |
| [prepare_data.sh](../scripts/prepare_data.sh) | 缺少资源时下载/解压Middlebury与NYUv2，生成下载checksum；已有资源不重复下载。 |
| [smoke_models.py](../scripts/smoke_models.py) | 短模型工程检查：DA-V2、Depth Pro、VDA及可选RAFT；不等于正式全量实验。 |
| [validate_data.py](../scripts/validate_data.py) | 检查数据结构、标定、MAT字段/划分与资源SHA，保存数据校验记录。 |

## scripts/part1：逐文件用途

| 文件 | 功能与用途 |
|---|---|
| [run_dav2_nyuv2.sh](../scripts/part1/run_dav2_nyuv2.sh) | DA-V2-NYUv2对齐扩展：检查、预测、评价和核验入口。 |
| [run_dav2_video.sh](../scripts/part1/run_dav2_video.sh) | Part 1B指定片段DA-V2逐帧检查、运行、分析和核验入口。 |
| [run_middlebury.sh](../scripts/part1/run_middlebury.sh) | Part 1A两组fixed基线的运行/原始重算入口。 |
| [study_middlebury_coverage.sh](../scripts/part1/study_middlebury_coverage.sh) | Part 1A误差—覆盖率研究运行/核验入口。 |

## scripts/part2：逐文件用途

| 文件 | 功能与用途 |
|---|---|
| [analyze_scale_boundary.sh](../scripts/part2/analyze_scale_boundary.sh) | 完整尺度/物体边界分析与数值重放入口。 |
| [run_depth_pro_nyuv2.sh](../scripts/part2/run_depth_pro_nyuv2.sh) | Depth Pro原生米制基线入口。 |
| [run_key_analysis.sh](../scripts/part2/run_key_analysis.sh) | 两模型既有尺度/边界联合分析入口。 |
| [run_unidepth_v2_nyuv2.sh](../scripts/part2/run_unidepth_v2_nyuv2.sh) | UniDepthV2-S原生米制入口，选择独立环境。 |
| [run_vda_video.sh](../scripts/part2/run_vda_video.sh) | Part 2B独立VDA、分析/核验，以及单独启动的DA/VDA配对比较入口。 |

## scripts/part3_b：逐文件用途

| 文件 | 功能与用途 |
|---|---|
| [development.sh](../scripts/part3_b/development.sh) | B共同开发推理和参考校准；UniDepth开发推理切换独立环境，其余用主环境。 |
| [direction_b.sh](../scripts/part3_b/direction_b.sh) | B三尺度规则拟合、评价和核验，使用主环境。 |

## scripts/part3_c：逐文件用途

| 文件 | 功能与用途 |
|---|---|
| [direction_c.sh](../scripts/part3_c/direction_c.sh) | C经典对照与六法统一诊断、核验，使用主环境。 |
| [predict.sh](../scripts/part3_c/predict.sh) | C固定联合滤波/消融运行与CPU同公式重放。 |

## scripts/part3_c_v2：逐文件用途

| 文件 | 功能与用途 |
|---|---|
| [direction_c.sh](../scripts/part3_c_v2/direction_c.sh) | 主环境CPU启动C v2各阶段，透传模型与独立运行目录；正式长运行按需启动。 |

## scripts/background_blur：逐文件用途

| 文件 | 功能与用途 |
|---|---|
| [run.sh](../scripts/background_blur/run.sh) | aiaa3201主环境CPU启动独立静态背景虚化，参数透传；不启动模型或制作视频。 |

## scripts/video：逐文件用途

| 文件 | 功能与用途 |
|---|---|
| [run.sh](../scripts/video/run.sh) | 保留的通用视频工具入口；当前1B/2B使用各自独立入口，不需要先运行它。 |

## configs：逐文件用途

| 文件 | 功能与用途 |
|---|---|
| [README.md](../configs/README.md) | 配置目录职责与各Part导航。 |
| [evaluation_protocol.yaml](../configs/evaluation_protocol.yaml) | 公共科学协议约定。 |
| [output_schema.yaml](../configs/output_schema.yaml) | 输出类型、单位、对齐及必需元信息约定。 |
| [paths.example.yaml](../configs/paths.example.yaml) | 相对路径示例，当前流水线不自动加载此模板；其中metric VDA路径是可选能力。 |
| [versions.yaml](../configs/versions.yaml) | 固定四个上游模型仓库commit与环境名称；未登记SAM2。 |

## configs/part1：逐文件用途

| 文件 | 功能与用途 |
|---|---|
| [README.md](../configs/part1/README.md) | Part 1配置与正式产物索引。 |
| [dav2_nyuv2.yaml](../configs/part1/dav2_nyuv2.yaml) | 654张DA-V2对齐扩展，严格区分relative与GT辅助aligned_relative。 |
| [dav2_video.yaml](../configs/part1/dav2_video.yaml) | 当前指定片段DA-V2-S、连续原帧、尺寸/精度/显示/诊断和案例设置。 |
| [middlebury_coverage.yaml](../configs/part1/middlebury_coverage.yaml) | 开发/保留划分、matched_coverage和matched_error及区域/Pareto设置。 |
| [middlebury_sgbm.yaml](../configs/part1/middlebury_sgbm.yaml) | 两组fixed参数、quarter几何/评价及覆盖率研究共用候选网格。 |

## configs/part2：逐文件用途

| 文件 | 功能与用途 |
|---|---|
| [README.md](../configs/part2/README.md) | 两模型、静态分析与VDA配置导航。 |
| [depth_pro_nyuv2.yaml](../configs/part2/depth_pro_nyuv2.yaml) | Depth Pro原生米制资源、split/crop/范围、评分和输出设置。 |
| [key_analysis.yaml](../configs/part2/key_analysis.yaml) | 既有native尺度/边界分析的输入与诊断设置。 |
| [scale_boundary.yaml](../configs/part2/scale_boundary.yaml) | 完整raw尺度/边缘/物体/区域/剖面和scene统计定义，Part 3诊断只读复用。 |
| [unidepth_v2_nyuv2.yaml](../configs/part2/unidepth_v2_nyuv2.yaml) | UniDepthV2-S同协议、RGB-only资源和独立环境设置。 |
| [vda_video.yaml](../configs/part2/vda_video.yaml) | 指定片段VDA-S offline relative及同帧比较协议；不启用streaming/metric视频。 |

## configs/part3_b：逐文件用途

| 文件 | 功能与用途 |
|---|---|
| [README.md](../configs/part3_b/README.md) | B开发资源/参考配置与三规则统一配置的关系。 |
| [development.yaml](../configs/part3_b/development.yaml) | 795图开发模型资源、原生预测目录、中位log参考公式和654图测试。 |
| [direction_b.yaml](../configs/part3_b/direction_b.yaml) | RAW/三规则、共同开发/参考冻结父运行及统一评价设置。 |

## configs/part3_c：逐文件用途

| 文件 | 功能与用途 |
|---|---|
| [README.md](../configs/part3_c/README.md) | C固定滤波配置与六法统一评价配置的关系。 |
| [direction_c.yaml](../configs/part3_c/direction_c.yaml) | 六法集合、经典参数、固定纹理区/剖面诊断和案例设置。 |
| [refinement.yaml](../configs/part3_c/refinement.yaml) | 固定5×5联合滤波参数、两个消融、原生基线与输出。 |

## configs/part3_c_v2：逐文件用途

| 文件 | 功能与用途 |
|---|---|
| [README.md](../configs/part3_c_v2/README.md) | v2配置入口、开发选择和运行说明。 |
| [direction_c.yaml](../configs/part3_c_v2/direction_c.yaml) | RAW局部压缩的固定设置、相同六候选、scene划分、双目标选择、八方法与旧版本只读引用。 |

## configs/background_blur：逐文件用途

| 文件 | 功能与用途 |
|---|---|
| [static.yaml](../configs/background_blur/static.yaml) | 完整配置生成依赖的基础渲染设置、四个固定控制点与路径；绑定完整运行来源，保留以便复现。 |

## configs/provenance：逐文件用途

| 文件 | 功能与用途 |
|---|---|
| [part3_frozen_sources.json](../configs/provenance/part3_frozen_sources.json) | 重组前22/36/43份真实科学来源清单和登记路径映射，专用于历史身份校验。 |
| [project_layout.json](../configs/provenance/project_layout.json) | 登记任务目录搬迁、完整历史来源组、原源码摘要和当前源码/配置绑定；用于严格核验。 |

## configs/video：逐文件用途

| 文件 | 功能与用途 |
|---|---|
| [README.md](../configs/video/README.md) | 公共视频配置与当前课程配置的关系。 |
| [public_clips.yaml](../configs/video/public_clips.yaml) | 上游Tokyo/DAVIS示例来源与SHA，供公共组件/回归；不要求重做两段公开视频实验。 |
| [relative_video.yaml](../configs/video/relative_video.yaml) | 通用视频组件/回归用冻结协议模板，不作为当前课程任务入口。 |

## tests：逐文件用途

| 文件 | 功能与用途 |
|---|---|
| [README.md](../tests/README.md) | 测试范围、运行方法及实际核验结果。 |
| [test_boundary_metrics.py](../tests/test_boundary_metrics.py) | 已知阶跃、匹配容差、空边缘和官方SI公式。 |
| [test_configs.py](../tests/test_configs.py) | 项目YAML、固定NYUv2协议、模型身份和视频轨道的一致性。 |
| [test_course_part1b.py](../tests/test_course_part1b.py) | 当前1B连续PTS、相对尺度约定、生命周期、原始重算和篡改拒绝。 |
| [test_course_part2b.py](../tests/test_course_part2b.py) | 当前2B独立NPZ/NPY、四诊断、只读同帧比较、N/A与篡改拒绝。 |
| [test_data_validation.py](../tests/test_data_validation.py) | PFM头与Middlebury标定解析。 |
| [test_dav2_nyuv2.py](../tests/test_dav2_nyuv2.py) | 合成数据的预测/对齐/评价/核验、续跑、协议和损坏检测。 |
| [test_depth_metrics.py](../tests/test_depth_metrics.py) | 深度指标与手算、掩码、无效值和空有效域。 |
| [test_framewise_video.py](../tests/test_framewise_video.py) | 通用单模型诊断、平移/闪烁、静态背景和ROI等保留能力。 |
| [test_geometry.py](../tests/test_geometry.py) | 视差/基线/毫米转米、doffs和误差放大。 |
| [test_middlebury_pipeline.py](../tests/test_middlebury_pipeline.py) | 两组fixed完整保存/原始核验、失败、全图掩码及受控展示刷新。 |
| [test_nyuv2_data.py](../tests/test_nyuv2_data.py) | MATLAB索引、RGB/depth方向与读取。 |
| [test_output_schema.py](../tests/test_output_schema.py) | native/relative/aligned身份、dtype、正值及几何无效掩码。 |
| [test_part2_failure_selection.py](../tests/test_part2_failure_selection.py) | 静态失败案例按真实阈值选择，不人为固定数量。 |
| [test_part2_key_analysis.py](../tests/test_part2_key_analysis.py) | native与oracle分离、来源篡改、无推理生命周期和RGB-only适配器。 |
| [test_part3_bc.py](../tests/test_part3_bc.py) | B开发/测试隔离、尺度冻结、C同公式/消融、CPU/CUDA及来源/数组重算。 |
| [test_part3_c_v2.py](../tests/test_part3_c_v2.py) | C v2模糊/弱台阶、斜坡/尺度/RGB消融/纹理/限幅、同scene划分、开发排名、冻结绑定和独立六法完整合成重放/篡改拒绝。 |
| [test_background_blur.py](../tests/test_background_blur.py) | 前景保持/颜色外溢、背景模糊、相同输入一致、ROI焦点、静态两模型完整合成重放与篡改/覆盖拒绝。 |
| [test_background_blur_batch.py](../tests/test_background_blur_batch.py) | 自动焦点确定性/近景规则、放大区边界、生成路径保护及不改变原静态来源集合。 |
| [test_part3_c_v2_analysis.py](../tests/test_part3_c_v2_analysis.py) | C v2共同支持宏平均、剖面状态/消融关联及方向实现独立性。 |
| [test_readonly_analysis.py](../tests/test_readonly_analysis.py) | 公共分析配对身份、覆盖、差值符号与来源/产物篡改拒绝。 |
| [test_part3_layout.py](../tests/test_part3_layout.py) | 当前/历史来源、快照篡改/未知阶段/符号链接拒绝，及仅路径改名的严格配置比较。 |
| [test_part3_studies.py](../tests/test_part3_studies.py) | B三尺度目标、C经典对照/诊断/覆盖及历史快照身份回归。 |
| [test_project_layout.py](../tests/test_project_layout.py) | 检查输出搬迁、只读历史记录、原快照/当前源码绑定，以及未知来源和错误预测SHA的拒绝。 |
| [test_relative_alignment.py](../tests/test_relative_alignment.py) | GT辅助逆深度仿射拟合、范围约束、常量/负尺度等边界情况。 |
| [test_scale_boundary_analysis.py](../tests/test_scale_boundary_analysis.py) | 尺度恒等式、物体标注、区域分母、剖面和完整分析生命周期。 |
| [test_stereo_coverage_study.py](../tests/test_stereo_coverage_study.py) | 两选择规则、开发/保留隔离、区域分母、完整合成研究与来源保护。 |
| [test_stereo_io.py](../tests/test_stereo_io.py) | PFM字节序/翻转和Middlebury标定单位。 |
| [test_stereo_matching.py](../tests/test_stereo_matching.py) | 视差搜索范围、定点解码、无效规则和左右一致性坐标。 |
| [test_stereo_metrics.py](../tests/test_stereo_metrics.py) | 全GT条件MAE/有效比例/Bad、深度分桶和N/A。 |
| [test_stereo_sensitivity.py](../tests/test_stereo_sensitivity.py) | 距离误差统计与覆盖披露。 |
| [test_temporal_metrics.py](../tests/test_temporal_metrics.py) | 光流方向、重映射、双向一致性、掩码和中位数尺度变化公式。 |
| [test_video_adapters.py](../tests/test_video_adapters.py) | 官方变换/窗口、精度/尺寸、有效relative值和来源身份；使用合成模型。 |
| [test_video_cli.py](../tests/test_video_cli.py) | 通用视频命令、项目根定位、Conda环境和早期错误。 |
| [test_video_collection.py](../tests/test_video_collection.py) | 按视频等权汇总、来源/划分隔离、缺失值和重复录制识别。 |
| [test_video_evaluation.py](../tests/test_video_evaluation.py) | 通用成对relative评价、已知运动/闪烁、共同掩码和原始重算。 |
| [test_video_flow.py](../tests/test_video_flow.py) | 显式Farneback/RAFT后端、坐标尺度、padding和失败处理。 |
| [test_video_frames.py](../tests/test_video_frames.py) | 帧号/PTS、时间区间、通用ROI、失败记录及缓存不可覆盖。 |
| [test_video_report.py](../tests/test_video_report.py) | 固定色标、零/负relative值、显示范围、PNG/视频来源绑定。 |
| [test_video_runner.py](../tests/test_video_runner.py) | 通用协议冻结、配置/源码/权重身份、推理记录和光流缓存保护。 |

## docs：逐文件用途

| 文件 | 功能与用途 |
|---|---|
| [README.md](../docs/README.md) | 按任务查阅Step、结果、架构和历史的入口。 |
| [current_results.md](../docs/current_results.md) | 关键完整精度与实际JSON/CSV来源，不替代各Step详细分析。 |
| [project_structure.md](../docs/project_structure.md) | 本页：目录、调用关系及项目自有文件职责。 |
| [step0.md](../docs/step0.md) | 复现准备：固定上游、两套环境、数据/权重、输出协议与基础验证。 |
| [step1.md](../docs/step1.md) | 1A fixed与覆盖率研究的完整协议/命令/结果/解释。 |
| [step2.md](../docs/step2.md) | 1B指定片段逐帧relative及诊断；另保留NYUv2对齐扩展。 |
| [step3.md](../docs/step3.md) | 2A两条原生米制基线和完整尺度/物体边界分析。 |
| [step4.md](../docs/step4.md) | 2B独立VDA与第二部分DA/VDA正式同帧比较。 |
| [demo.md](../docs/demo.md) | Demo素材、时间线、画面/字幕/讲解、导出检查、报告与提交门禁。 |
| [stepB.md](../docs/stepB.md) | B三规则全局尺度的完整流程、结果、局限与核验。 |
| [stepC.md](../docs/stepC.md) | C v1六法、消融、经典对照及定位/宽度/纹理分析。 |
| [stepC_v2.md](../docs/stepC_v2.md) | C v2局部压缩/RGB定位、完整七步命令、独立六法结果与分析、机制/成本、消融/失败与核验范围。 |
| [background_blur.md](../docs/background_blur.md) | 独立静态背景虚化：算法/焦点/公平设置、完整命令、654图真实结果、图片链接和局限。 |

## data与checkpoints：输入资源

以下路径用于理解输入，不应整体上传GitHub。

| 路径/文件 | 用途 |
|---|---|
| data/README.md（`../data/README.md`，需另行准备或运行生成） | 数据布局、指定视频和当前素材约定 |
| `data/middlebury/MiddEval3/trainingQ/<scene>/im0.png、im1.png` | 15场景quarter左右图 |
| 同场景`calib.txt、disp0GT.pfm、mask0nocc.png` | 标定、左GT视差、可选非遮挡诊断掩码；主评分仍用全有限正GT域 |
| `data/nyuv2/nyu_depth_v2_labeled.mat` | 1449组RGB/filled depth及标注；按split读取 |
| `data/nyuv2/splits.mat` | 官方795开发/654测试索引 |
| `data/davis_rollercoaster.mp4` | 当前1B/2B共同指定素材，70个真实帧、24 FPS |
| `data/video_frames/part1b_davis_v1/manifest.json`及RGB | 共同连续帧号/PTS、画布与逐帧SHA；两模型复用相同输入 |
| `data/downloads/MiddEval3-data-Q.zip、MiddEval3-GT0-Q.zip、nyu-depth-v2-labeled-mat.zip` | 保留的资源下载包，与已解压数据/来源一起核验 |
| data/manifests/README.md（`../data/manifests/README.md`，需另行准备或运行生成） | 来源清单说明 |
| `data/manifests/sources.yaml` | 实际资源获取来源与校验信息 |
| `data/manifests/downloads.sha256` | 下载资源SHA256 |
| `data/manifests/validated_datasets.json` | 已执行的数据检查记录，不是每次打开都会重新验证 |
| `data/manifests/.gitkeep` | 空目录占位标记，无算法功能 |
| checkpoints/README.md（`../checkpoints/README.md`，需另行准备或运行生成） | 权重布局说明 |
| `checkpoints/checksums.sha256` | 权重及UniDepth配置的SHA256 |
| `checkpoints/depth_anything_v2/depth_anything_v2_vits.pth` | DA-V2-S逐帧relative权重 |
| `checkpoints/video_depth_anything/video_depth_anything_vits.pth` | VDA-S relative权重，当前2B使用 |
| 同目录`metric_video_depth_anything_vits.pth` | 已有可选metric视频权重，当前任务未使用 |
| `checkpoints/depth_pro/depth_pro.pt` | Depth Pro权重 |
| `checkpoints/unidepth_v2_vits14/config.json、model.safetensors` | UniDepthV2-S模型结构/权重 |
| `checkpoints/torchvision/hub/checkpoints/raft_small_C_T_V2-01064c6d.pth` | 公共工具可选RAFT-S光流权重，当前课程主线不要求 |

## outputs：每类实验存在哪里

`<model>`通常为`depth_pro`或`unidepth_v2`。这里的名称是当前真实目录；已有默认目录不覆盖，重新运行应另选输出目录。

| 目录 | 内容 |
|---|---|
| `outputs/part1/part1A/middlebury/fixed_v1/` | 两组fixed共30份预测、指标、可视化和重算 |
| `outputs/part1/part1A/middlebury/coverage_study_v1/` | 开发候选、六套冻结参数、60份保留场景预测、区域/Pareto和重算 |
| `outputs/part1/part1B/dav2_nyuv2/frozen_v1/` | relative原生预测、GT辅助对齐评价及独立重算 |
| `outputs/part1/part1B/dav2_nyuv2/analysis_v1/` | 对齐扩展的结果分析、来源/清理记录 |
| `outputs/part1/part1B/dav2_video/rollercoaster_v1/` | 当前逐帧DA-V2的raw、协议、分析、交接与核验 |
| `outputs/part2/part2A/depth_pro_nyuv2/frozen_v1/` | Depth Pro原生米制预测、七指标/SI和真实运行信息 |
| `outputs/part2/part2A/unidepth_v2_nyuv2/frozen_v1/` | UniDepth同协议原生米制预测、指标及预测内参 |
| `outputs/part2/part2A/key_analysis_v1/` | 原有两模型尺度/边界分析 |
| `outputs/part2/part2A/scale_boundary_v1/` | 完整尺度/物体边界、数值表、scene统计和局部案例 |
| `outputs/part2/part2B/vda_video/rollercoaster_v1/` | VDA独立raw、完整depths.npz、协议、分析与核验 |
| `outputs/part2/part2B/video_comparison/rollercoaster_v1/` | 独立保存的同帧DA/VDA表、视频、局部窗口与分析 |
| `outputs/part3/direction_b/<model>/development_v1/` | 795张原生开发预测，两方向都可只读复用 |
| 同模型`frozen_scale_v1/、evaluation_v1/` | 中位log参考冻结与单规则参考评价；不是另一种B算法 |
| 同模型`estimators_fit_v1/、estimators_evaluation_v1/` | 三规则冻结及最终RAW/三规则统一测试 |
| `outputs/part3/direction_c/<model>/evaluation_v1/` | C v1完整法/两个消融数组及原阶段记录 |
| 同模型`diagnostics_v1/` | 经典对照数组和六方法统一主表、定位/宽度/纹理及案例 |
| `outputs/part3/direction_b/<model>/analysis_v1/` | 已完成的B三规则逐图/场景/原始尺度分组与开发泛化分析 |
| `outputs/part3/direction_c_v2/` | prepared/development/frozen/evaluation、六方法预测/诊断及六份核验报告 |
| `outputs/step0/` | 环境/包清单、GPU信息和基础模型短检查记录 |
| `outputs/presentation/` | 报告/PPT/图片/视频展示材料，不当作预测来源或自动删除 |
| `outputs/background_blur/nyuv2_test654_v1/`与同名reports JSON | 完整654图/1308组应用、9810张PNG/1308份权重及2616图重放报告；不修改C预测 |
| `outputs/background_blur/review_test654_v1/` | 该实验后验Demo初选总览与相同坐标的显示裁剪、来源SHA；不写入封存原运行 |

同类产物可按下表理解；不同流水线字段和文件名可能略有差异，以该Step和真实目录为准。

| 文件或类型 | 表示什么 |
|---|---|
| `raw/*.npy`、其他预测子目录的`.npy/.npz` | 可重新评分的浮点预测；不是只有颜色的图片 |
| `depths.npz` | 当前VDA整段浮点序列，同时核对逐帧NPY |
| `protocol.json、config_resolved.yaml`或`provenance/config.json` | 当次实际解析和冻结的设置 |
| `run.json、run_metadata.json、invocation_metadata.json` | 实际命令、环境、计时、输入/源码/产物身份；不因整理改写 |
| `status.json` | 相应流水线阶段的running/complete/smoke_complete/failed等实际状态 |
| `provenance/source/`或源码归档 | 当次科学来源快照，用于复现与历史重放 |
| `metrics_per_image.csv、metrics_summary.json`或`summary.json` | 逐图/汇总指标；部分summary还包含诊断、覆盖、区间或选择记录 |
| `tables/*.csv、frame_diagnostics.csv、pair_diagnostics.csv` | 细粒度评价、剖面/纹理、逐帧/帧对诊断，便于追溯均值 |
| `analysis/handoff_2b.json` | 1B交给2B的输入/输出/分析身份，不是另一份预测 |
| `verification.json`或单独核验报告 | 实际核验范围与通过状态；必须区分小样本、完整重算和不同算子范围 |
| `visualization/*.png/.mp4、analysis.md` | 固定规则生成的展示和文字分析，不能替代原始数组 |
| `review/` | 对当前结果的只读检查、案例说明及来源记录；具体内容见各目录 |

运行元数据记录输入来源、父运行及产物身份。身份核验用于确认文件对应关系，不能替代从预测数组重新计算指标。

## 第三方源码

| 目录/文件 | 当前用途 |
|---|---|
| `Depth-Anything-V2/` | DA-V2-S官方代码，1B及NYUv2扩展使用 |
| `Video-Depth-Anything/` | VDA-S官方离线相对深度和示例素材 |
| `ml-depth-pro/` | Depth Pro官方实现，主环境以本地可编辑包方式安装 |
| `UniDepth/` | UniDepthV2-S官方实现，由隔离环境/项目适配器调用 |

上游仓库内部文件由上游README解释，当前固定版本见`configs/versions.yaml`。只运行本项目入口时，重点阅读适配器和对应Step，不需要遍历上游训练、demo界面或每个网络层文件。

## 日常查找与修改顺序

1. 运行或读结果：先看对应Step，再定位相应Part源码与输出目录。
2. 改模型、指标或展示：查看common/models、common/metrics、common/visualization，避免在多个任务复制同一公式。
3. 改任务流程：看src对应Part与Python入口；B/C各版还应看各自pipelines与configs。
4. 查完成状态：看对应Step的验证要求与各实验运行记录；单元测试通过不等于正式实验或最终提交完成。

## 来源认证文件

| 文件 | 用途 |
|---|---|
| [c_revision.json](../configs/provenance/c_revision.json) | 源码路径映射、已删除依赖摘要、封存来源组与当前代码绑定；不包含预测数组 |
| [test_c_revision.py](../tests/test_c_revision.py) | 历史源码/现存字节区分、已删旧输入不遮蔽新同名文件、方法映射与快照篡改拒绝 |

`configs/provenance/c_revision_sources/`为按真实SHA命名的不可执行历史文本，供旧运行来源认证，不作为活动算法导入。历史来源清单用于身份认证；每项正式实验的输入、源码与产物仍由各自运行记录独立绑定。
