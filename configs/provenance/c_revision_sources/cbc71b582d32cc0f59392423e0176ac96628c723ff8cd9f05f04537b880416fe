# Direction C v1配置

- [refinement.yaml](refinement.yaml)：固定5×5联合滤波、两个消融、模型原生基线与输出。
- [direction_c.yaml](direction_c.yaml)：六方法集合、两个经典对照、固定定位/剖面/纹理诊断。

入口均在`scripts/part3_c/`：`predict.sh`生成C及两个消融，`direction_c.sh`生成经典对照并统一评价。实现为`src/part3_c/`，流程为`pipelines/part3_c/`，输出保持`outputs/part3/direction_c/`。完整命令见[Step C](../../docs/stepC.md)。

固定参数、六方法与评价定义不变，不使用B校准输出。已有正式结果无需重跑；旧元数据、预测和许可保持真实，来源按当时快照校验。新运行使用新的路径指纹。
