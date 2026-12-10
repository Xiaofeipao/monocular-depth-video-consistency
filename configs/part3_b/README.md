# Direction B配置

- [development.yaml](development.yaml)：795张开发原生推理、模型/基线资源、独立环境和中位log参考冻结。
- [direction_b.yaml](direction_b.yaml)：三尺度规则、共同开发/参考父运行、冻结与统一评价。

入口均在`scripts/part3_b/`：`development.sh`生成开发预测/参考尺度，`direction_b.sh`拟合全部规则并评价。实现为`src/part3_b/`，流程为`pipelines/part3_b/`，输出保持`outputs/part3/direction_b/`。完整命令见[Step B](../../docs/stepB.md)。

每模型每规则仅拟合一个开发尺度，795/654协议、公式和参数不变。已有结果无需重跑，原记录按当时源码快照核验；新输出记录当前路径，不覆盖现有目录。
