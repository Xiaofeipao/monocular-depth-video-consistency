# Step 0：环境与资源

## 准备顺序

所有命令从仓库根目录执行：固定上游代码 → 创建环境 → 准备数据和权重 → 检查资源与测试 → 按任务运行。仓库仅包含项目自有代码、配置、测试和说明；数据、模型权重、视频及运行输出需另外准备。

## 固定上游版本

上游提交由`configs/versions.yaml`固定。创建环境前先准备以下四个仓库，因为主环境会安装本地Depth Pro包。目录已存在时，先确认提交和本地修改，不直接覆盖。

```bash
git clone https://github.com/apple/ml-depth-pro.git ml-depth-pro
git -C ml-depth-pro checkout --detach 9e65e4dbe9568d23c546fcec53302b10445e109e

git clone https://github.com/DepthAnything/Depth-Anything-V2.git Depth-Anything-V2
git -C Depth-Anything-V2 checkout --detach a561b849ebae10a6f5ef49e26c83cbbcd36c71bf

git clone https://github.com/DepthAnything/Video-Depth-Anything.git Video-Depth-Anything
git -C Video-Depth-Anything checkout --detach 4f5ae23172ba60fd7bc11ef671cca678842c7072

git clone https://github.com/lpiccinelli-eth/UniDepth.git UniDepth
git -C UniDepth checkout --detach 8d8cfe4c7ee15297099983607febf0d4f32eb3d6

```

## Conda环境

Depth Pro、DA-V2、VDA和公共评价使用`aiaa3201`；UniDepth推理使用隔离环境`aiaa3201-unidepth`，避免PyTorch/NumPy依赖冲突。

```bash
conda env create -f environment.yml
conda env create -f environment-unidepth.yml
```

依赖分别由`requirements-core.txt`和`requirements-unidepth.txt`指定。`requirements-lock.txt`是参考包清单，不是两套环境的统一锁文件。安装前确认驱动与所选PyTorch CUDA运行库兼容，不向base环境安装项目依赖。

```bash
conda run -n aiaa3201 python -c 'import torch, numpy; print(torch.__version__, numpy.__version__, torch.cuda.is_available())'
conda run -n aiaa3201-unidepth python -c 'import torch, numpy; print(torch.__version__, numpy.__version__, torch.cuda.is_available())'
```

`nvidia-smi`显示驱动支持的CUDA上限，PyTorch使用其配套运行库。标准推理与二维评价不要求编译UniDepth KNN扩展。

## 数据、权重与视频

```bash
./scripts/prepare_data.sh
./scripts/download_checkpoints.sh
conda run -n aiaa3201 python scripts/validate_data.py
```

- Middlebury Stereo v3：15对quarter分辨率左右图、GT视差、非遮挡掩码及标定文件。
- NYUv2 labeled：1449组RGB/深度，官方795开发/654测试划分。
- 模型权重：Depth Pro、DA-V2-S、VDA-S relative和UniDepthV2-S；具体下载与身份检查由脚本负责。

视频任务使用固定上游中的rollercoaster片段，全部70个真实帧、24 FPS：

```bash
mkdir -p data
cp Video-Depth-Anything/assets/example_videos/davis_rollercoaster.mp4 data/davis_rollercoaster.mp4
```

资源位于`data/`和`checkpoints/`，来源、大小与校验信息由资源清单记录。已有资源先检查，不重复下载，不通过改写预期值来绕过校验。

## 测试与模型预检

四个上游源码准备完成后执行：

```bash
conda run -n aiaa3201 python -m pytest -q -p no:cacheprovider
```

缺少上游源码会导致官方预处理和指标测试报错；缺少正式实验输出时，相应资源检查可能跳过。单元测试不代替完整模型推理与评价。预训练模型预检入口为`scripts/smoke_models.py`，使用前查看其`--help`选择模型；不会训练或更新权重。

## 公共评价协议

NYUv2使用官方795开发/654测试，输出480×640，crop `[45:471,41:601]`，有效GT为`0.001 < GT < 10 m`，评分时按协议裁剪预测并逐图等权。Part 2A为RGB-only原生米制、`alignment:none`；oracle、外部标定K和DA-V2尺度对齐仅作诊断。

Middlebury按每场景quarter标定计算深度，毫米转米；同时报告有效预测比例与有效域上的误差。视频为relative depth，无时序GT，整段固定显示范围，不逐帧归一化。

复现允许合理浮点差异，核验数据身份、协议、模型版本与逐图结果，不为追平分数修改预测或评价器。新实验使用新输出目录，保留真实参数、来源和运行环境记录。

## 任务索引

经典双目见[Step 1](step1.md)，逐帧相对深度见[Step 2](step2.md)，原生米制深度见[Step 3](step3.md)，视频深度及比较见[Step 4](step4.md)。全局尺度、固定边缘滤波、局部过渡压缩分别见[Step B](stepB.md)、[Step C](stepC.md)、[Step C v2](stepC_v2.md)。
