# 单目度量深度与视频一致性

项目比较经典双目、单帧相对深度、原生米制深度与视频深度，并研究全局尺度校准和边缘感知细化。代码按任务组织，评价协议、运行命令和结果分析见下列说明。

## 任务与运行入口

| 任务 | 内容 | 说明 |
|---|---|---|
| 环境与资源 | 固定上游版本、两个隔离环境、数据与权重 | [Step 0](docs/step0.md) |
| Part 1A | Middlebury BM/SGBM、误差与有效覆盖率 | [Step 1](docs/step1.md) |
| Part 1B | DA-V2-S逐帧相对深度、视频诊断、NYUv2尺度对齐 | [Step 2](docs/step2.md) |
| Part 2A | Depth Pro/UniDepthV2-S米制深度及尺度/边界分析 | [Step 3](docs/step3.md) |
| Part 2B | VDA离线相对深度及与逐帧模型的同帧比较 | [Step 4](docs/step4.md) |
| Direction B | 开发集拟合三种全局尺度规则，冻结后测试 | [Step B](docs/stepB.md) |
| Direction C | 固定联合滤波、经典对照与组件消融 | [Step C](docs/stepC.md) |
| Direction C v2 | 局部过渡压缩、RGB定位、开发选参与消融 | [Step C v2](docs/stepC_v2.md) |
| 背景虚化 | 同焦点、同渲染器的RAW/细化深度应用对照 | [应用说明](docs/background_blur.md) |
| 展示素材 | 对比布局、字幕、视频导出与报告素材 | [Demo说明](docs/demo.md) |

## 快速开始

所有命令从仓库根目录执行。先按[Step 0](docs/step0.md)取得`configs/versions.yaml`指定的四个上游仓库，再创建环境：

```bash
conda env create -f environment.yml
conda env create -f environment-unidepth.yml
./scripts/prepare_data.sh
./scripts/download_checkpoints.sh
conda run -n aiaa3201 python -m pytest -q -p no:cacheprovider
```

主环境为`aiaa3201`；UniDepth推理使用`aiaa3201-unidepth`。数据、权重、视频、第三方仓库和运行输出不随源码发布，须按各任务说明准备。完整测试依赖上游源码；已有正式输出时，核验入口可检查其身份、数值和覆盖。运行禁止覆盖，重复实验应指定新输出目录。

指定视频为`data/davis_rollercoaster.mp4`，处理全部70个真实帧、24 FPS。视频输出为relative depth，不以颜色表示共享米制距离。

## 评价协议与结果

NYUv2使用官方795张开发/654张测试，预测480×640，crop为`[45:471,41:601]`，有效GT范围`0.001 < GT < 10 m`，逐图等权。原生米制主表保持`alignment:none`；GT辅助对齐、oracle和外部标定仅作为诊断。

| 原生米制模型 | AbsRel↓ | RMSE(m)↓ | δ1↑ |
|---|---:|---:|---:|
| Depth Pro | 0.10047157 | 0.39221681 | 0.91517394 |
| UniDepthV2-S | 0.11454373 | 0.39884996 | 0.89217973 |

B只用开发GT拟合每模型每规则一个全局尺度。C与C v2分别运行；C v2只在636张tune选择参数，在159张validation和654张test固定评价。已查看测试划分，方法结论保留探索性范围，不宣称新的独立盲测。

C v2两模型的官方SI F1增加0.02313144/0.01661394，共同可测宽度减少20.10%/15.22%；同时米制误差、纹理伪边及不可测剖面增加。完整结果与限制见各Step和[结果汇总](docs/current_results.md)。耗时是原实验参考，不代表其他设备上的性能。

## 目录与来源

`src/`放任务实现与公共组件，`pipelines/`放编排入口，`scripts/`提供Shell入口，`configs/`保存固定协议和版本，`tests/`提供单元与集成检查，`docs/`提供操作和结果说明，`reports/`保存报告材料。完整职责见[项目架构](docs/project_structure.md)。

B与C v2的只读分析分别由`pipelines/part3_b/analyze.py`和`pipelines/part3_c_v2/analyze.py`进入，公共封存工具位于`src/common/analysis/`。

第三方来源见`configs/versions.yaml`，借用实现的来源和许可见`src/part3_c/ORIGIN.json`及`MAIN_LICENSE.txt`。保持相应许可，不对其他代码额外授予统一授权。
