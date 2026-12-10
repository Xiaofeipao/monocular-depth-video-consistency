# 文档索引

环境、任务协议、运行命令、结果与限制分别在对应Step中说明。仓库不包含数据、权重和实验输出，先完成资源准备，再运行任务。

源码分工和文件职责见[项目架构](project_structure.md)。

## 操作与分析

| 文档 | 阅读内容 |
|---|---|
| [Step 0](step0.md) | 上游版本、两个Conda环境、数据/权重校验与公共协议 |
| [Step 1](step1.md) | Middlebury固定BM/SGBM、误差—覆盖率研究与重算 |
| [Step 2](step2.md) | 指定片段DA-V2-S逐帧relative、诊断，以及NYUv2对齐扩展 |
| [Step 3](step3.md) | Depth Pro/UniDepthV2-S原生米制及尺度/物体边界分析 |
| [Step 4](step4.md) | VDA独立实验，以及另存的DA/VDA同帧比较 |
| [Step B](stepB.md) | 795图开发预测、三规则全局尺度冻结与654图评价 |
| [Step C](stepC.md) | 固定联合滤波、两个消融、两个经典对照及六法诊断 |
| [Step C v2](stepC_v2.md) | RAW局部过渡压缩/RGB定位、独立六候选、六法正式结果、机制/成本、消融/覆盖损失与六份核验报告 |
| [背景虚化](background_blur.md) | 独立静态应用：654图两模型RAW/C v2、同设置对照、总体差异/Demo初选/失败及完整命令 |
| [Demo制作](demo.md) | Demo素材、详细编排/制作/导出说明、报告与最终交付清单 |

## 结果与组件

[结果汇总](current_results.md)集中列出各任务的实验结果及来源路径。组件说明见[源码](../src/README.md)、[流水线](../pipelines/README.md)、[配置](../configs/README.md)和[测试](../tests/README.md)。
