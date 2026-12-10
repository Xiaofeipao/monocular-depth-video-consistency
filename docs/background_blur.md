# 背景虚化：RAW与C v2静态应用对照

## 任务与状态

背景虚化是使用深度图的应用场景：较近的主体保持清晰，较远背景逐渐模糊。C v2负责细化深度边缘，虚化器把深度用于控制模糊范围，两者分别实现。Direction C最终采用v2，本应用只读已冻结的深度预测，不调整C参数。

**历史应用已完成官方654张测试图、两个模型共1308组对照，2616张渲染图及原核验报告保留。原应用使用的深度输出已删除，旧应用无法完整重放来源；已保存的C v2独立实验已完成，如需更新应用须在独立新目录生成并核验。** 不训练、不重新预测，不组合B，不读取GT深度或分割标注来生成应用；本步仅制作静态图片，没有生成视频。新的深度实验见[Step C v2](stepC_v2.md)。

实际观察是：背景虚化能够呈现，但RAW与C v2的应用差别大多较小，主要集中在局部轮廓；不能直接把NYUv2边界指标提高解释成肉眼明显的虚化画质提升。以下保留同设置结果和不明显的案例。

## 独立目录与文件用途

| 文件/目录 | 用途 |
|---|---|
| `src/background_blur/__init__.py` | 独立应用包标记 |
| `src/background_blur/render.py` | 虚化权重、线性RGB变换、多级高斯背景虚化和合成；不调用C算子 |
| `pipelines/background_blur/run.py` | 只读输入/身份/SHA核对、指定案例两模型渲染、图表、封存和重放 |
| `pipelines/background_blur/prepare_all.py` | 官方654图完整配置/来源生成，四个预设控制点，其余图统一RAW近景ROI规则 |
| `configs/background_blur/static.yaml` | 完整配置生成器依赖的基础设置、四个固定控制点；已绑定完整运行来源，须保留 |
| `scripts/background_blur/run.sh` | 主环境aiaa3201的CPU入口 |
| `tests/test_background_blur.py` | 前景保护、颜色外溢、纹理模糊、相同输入一致、共享焦点、完整合成重放及篡改拒绝 |
| `docs/background_blur.md` | 本页：完整操作、设置、产物和实际结果 |
| `outputs/background_blur/nyuv2_test654_v1/` | 完整654图静态应用，保留全部案例与真实来源 |
| `outputs/background_blur/review_test654_v1/` | 已保存的展示初选、相同坐标的裁剪与来源，独立于封存运行 |

应用不复制原始深度数组，不修改原模型或C v2的预测。完整运行读取每模型各654份RAW/C v2正式NPZ，以及源RGB、split和来源记录。渲染完整640×480图，不将NYUv2评分crop改成另一个协议；本应用不重新进行NYUv2评分。

## 方法与公平比较

### 1. 每张图只确定一次对焦设置

完整654图使用固定规则：位置0、21、302、545采用基础配置中的四个预设控制点；其余650张在距画面边缘64像素的32像素网格上计算11×11 Depth Pro RAW中位深度，选择最接近这些ROI深度第20百分位的区域。并列优先靠近图像中心，再按y/x排序。自动放大区为焦点附近180×180，边界裁回图内。

每张图只用Depth Pro RAW在11×11焦点ROI内的中位深度确定focus_m，随后同一数值用于RAW/C及两个模型。焦点是预测控制量，不是真实距离测量；规则不读取GT、不比较C效果，也不保证一定找到语义主体。

两模型米制误差不同，同一焦点下的虚化面积可能不同，不能据此给模型排名。完整配置中的四个预设控制点仍属于654图；保留基础配置是完整运行的实际依赖，不需要单独维护四图输出。

### 2. 用深度控制背景虚化

设每像素预测米制深度为z，清晰保护的远端为：

```text
z_far = focus_m + 0.15 m
u = clip((1/z_far - 1/z) / 0.12 m⁻¹, 0, 1)
alpha = u² × (3 - 2u)
```

`alpha=0`保持原像素清晰；越接近1，背景模糊越强。只虚化焦点后方，不把更近的前景一起模糊。近侧像素严格保留原RGB值。RAW/C分别从各自深度生成alpha，这正是本应用需要比较的输入差异；焦点、公式及其余设置一致。

RGB先从sRGB转到线性RGB。使用σ=0、2.5、5、7.5、10像素五级高斯，按alpha在相邻两级插值，再与清晰RGB合成，最后转回sRGB并导出uint8 PNG。0.5–5米的统一深度色标仅用于展示，超出范围显示饱和，不裁剪送入渲染器的真实预测。

### 3. 减少前景颜色向背景外溢

不能简单将整幅RGB高斯模糊后，直接贴回背景，因为主体颜色也会进入背景模糊核。本实现以背景alpha作为源权重，对各级进行归一化卷积：

```text
background_level = Gaussian(linear_RGB × alpha) / Gaussian(alpha)
```

清晰前景不作为背景模糊的颜色来源，分母不足时使用原图回退，避免黑色空洞。随后使用同一alpha合成。它能减少这类颜色外溢，但仍是轻量近似：没有恢复被遮挡背景，不是物理精确的镜头散焦，也不保证所有边缘没有光晕或错误。

### 4. 不预设C一定更好

渲染器相同，唯一方法差异是RAW或C v2深度。C是局部、小幅细化，而且许多前景位置alpha已经为0，因此深度边缘指标变好可能只对少量最终RGB像素有影响。背景虚化没有提供GT输出，本页不报告虚构的“虚化准确率”、PSNR或SSIM，也不使用输出改变更多来代表更好。

## 完整运行与核验命令

命令从项目根目录执行，使用主环境CPU，只读已有数组，不加载UniDepth网络。必须明确指定完整配置和输出目录；不使用渲染入口的无参默认案例。完整运行及报告已经存在，日常查看无需重跑。

下面处理官方全部654张测试图，两模型各比较RAW/C v2，共1308组对照、2616张应用渲染图。复用已经完成的预测，不训练、不下载、不制作视频。

四个预设控制点的焦点/放大区固定，其余650张自动设置焦点：在距画面边缘64像素的32像素网格上计算11×11 Depth Pro RAW深度中位数，选择最接近这些ROI深度第20百分位的区域；并列优先靠近图像中心，再按y/x排序。它偏向较近区域，但不保证一定是语义主体，也不保证所有图都有明显前后景。RAW/C及两模型继续共用该焦点，原渲染公式、强度和C参数均不变，不按输出好坏搜索设置。自动放大区为焦点附近180×180；四个预设控制点使用各自固定放大区。

首先生成完整配置与来源清单：

```bash
conda run --no-capture-output -n aiaa3201 python pipelines/background_blur/prepare_all.py \
  --output-config outputs/background_blur/configs/nyuv2_test654.yaml
```

生成器只读取官方test索引、场景身份和Depth Pro RAW，不读取GT或比较C效果，逐份核对原预测SHA。旁边的`nyuv2_test654.provenance.json`记录选择规则、配置cases摘要、源码/输入SHA与实际命令；解析后的完整case与该来源摘要会写入应用运行元数据。准备过程不开始渲染。

然后生成全部静态图片：

```bash
./scripts/background_blur/run.sh render \
  --config outputs/background_blur/configs/nyuv2_test654.yaml \
  --output-dir outputs/background_blur/nyuv2_test654_v1
```

最后进行完整应用重放：

```bash
./scripts/background_blur/run.sh verify \
  --run outputs/background_blur/nyuv2_test654_v1 \
  --report outputs/background_blur/reports/nyuv2_test654_v1.json
```

生成配置、运行目录和报告都拒绝覆盖；独立复现需将三条命令中的配置、运行和报告路径一致改为尚不存在的新路径。该实验全量保存9810张PNG、1308份权重NPZ及设置/汇总等文件。渲染入口不逐图打印进度，可另开终端查看已生成多少组C v2成图（完成时应为1308）：

```bash
python -c "from pathlib import Path; print(sum(1 for p in Path('outputs/background_blur/nyuv2_test654_v1').rglob('C_v3_blur.png')))"
```

计数到1308仍应等待主进程封存完成，再运行verify。若长任务中断，不删除或覆盖旧记录，改用新的输出目录重跑。重放结束后查看`summary.json`及各图的comparison/zoom；大范围浏览用于选择展示案例，不将挑出的好看案例当作全测试集质量提升，也不为此重调C参数。

## 产物怎么读

完整运行在`outputs/background_blur/nyuv2_test654_v1/`，每张图为一个`<sample_id>/`，其下共享`rgb.png`，两个模型各有独立子目录。

| 文件 | 含义 |
|---|---|
| `comparison.png` | 焦点、两种深度、原RGB与RAW/C两种虚化的总览 |
| `RAW_blur.png`、`C_v3_blur.png` | 完整640×480、未经差异放大的应用图，适合剪辑 |
| `zoom.png` | 配置中固定位置的RGB/RAW/C同坐标放大 |
| `diagnostics.png` | alpha与绝对RGB差×8；用于定位变化，不代表改善 |
| `RAW_alpha.png`、`C_v3_alpha.png` | 8位查看图，越白虚化越强，黑色为清晰保护；不是分割GT |
| `blur_weights.npz` | 可数值重放的float32权重 |
| `settings.json` | 该图共享焦点、设置、统计与实际渲染耗时 |
| 根目录`summary.json` | 全部1308组的完整精度统计 |
| 根目录`run_metadata.json`、`status.json`、`provenance/source/` | 真实命令、环境、来源/产物SHA、完成状态及来源快照 |

完整配置及其准备来源在`outputs/background_blur/configs/`；核验报告在`outputs/background_blur/reports/nyuv2_test654_v1.json`，均与封存运行分开。展示候选的后验裁剪位于`review_test654_v1/`，不写入原运行。

## 全部654图的结果与Demo推荐

### 完整性与总体差异

全量运行`nyuv2_test654_v1`为complete，覆盖完整654个测试身份、两模型1308组对照、2616张RAW/C应用图。保存的核验报告passed:true，重放共享焦点、应用图、float32权重及统计均通过。

直接从全量summary.json逐图等权汇总如下。RGB变化仍为RAW虚化图与C虚化图之间的差，不是RGB原图与虚化图之间的差，也不代表质量提高：

| 统计（每模型654图） | Depth Pro | UniDepthV2-S |
|---|---:|---:|
| 平均RGB绝对变化：全图均值(0–255) | 0.03175854 | 0.03179105 |
| 改变像素比例：图像均值(%) | 3.03161484 | 3.06528584 |
| 平均绝对alpha变化：图像均值 | 0.00069025 | 0.00063166 |
| alpha>0.5像素比例：图像均值(%) | 43.25843069 | 55.29561323 |
| 平均RGB变化小于0.1的图数 | 643 | 646 |
| alpha>0.5区域占20%–80%的图数 | 582 | 579 |

Depth Pro/UniDepth的平均RGB差异中位数为0.02617/0.02638，最大也仅0.20487/0.15434。数值很小不保证每条边缘都不可见，但说明整幅应用变化普遍有限。另一方面，两模型分别有582/579张图具有20%–80%的强虚化权重区域，表明自动近景焦点能产生许多有清晰/模糊层次的候选；该比例只衡量权重分布，不等于这些图都有正确主体或自然散焦效果。

**全量结果支持“存在更多适合展示背景虚化的场景”，仍不支持“C v2普遍带来明显更好的虚化观感”。** 展示案例按效果可读性选取，不扩大C选参，不把高变化量当作高质量。

### 推荐先看的四个案例

先按输出差异及强虚化权重分布定位候选，实际查看24组RGB/RAW/C缩略对照，再检查代表性全图与局部。以下是该实验展示初选，不声称是654张中的客观最优，也没有逐张人工评价全部1308组。

| 用途 | 案例/模型 | 看到的内容 | 实际图片 |
|---|---|---|---|
| 首选应用展示 | test_0374_mat_0852 / Depth Pro，kitchen_0042 | 前景岛台与水果保持清晰，冰箱/橱柜背景显著模糊，层次清楚；RAW/C仍相近 | 全图（`../outputs/background_blur/nyuv2_test654_v1/test_0374_mat_0852/depth_pro/comparison.png`，需另行准备或运行生成） · 轮廓细节（`../outputs/background_blur/review_test654_v1/test_0374_mat_0852_depth_pro_detail.png`，需另行准备或运行生成） |
| 几何轮廓展示 | test_0362_mat_0837 / Depth Pro，kitchen_0039 | 岛台与后方橱柜有明显清晰/模糊分层，可观察台面边缘；并非证明整条轮廓都被C修正 | 全图（`../outputs/background_blur/nyuv2_test654_v1/test_0362_mat_0837/depth_pro/comparison.png`，需另行准备或运行生成） · 轮廓细节（`../outputs/background_blur/review_test654_v1/test_0362_mat_0837_depth_pro_detail.png`，需另行准备或运行生成） |
| 不同场景展示 | test_0466_mat_1104 / UniDepth，bedroom_0093 | 前景红色枕头与床面突出，后方家具明显模糊；复杂床面/枕头边界仍有处理不自然的风险 | 全图（`../outputs/background_blur/nyuv2_test654_v1/test_0466_mat_1104/unidepth_v2/comparison.png`，需另行准备或运行生成） · 轮廓细节（`../outputs/background_blur/review_test654_v1/test_0466_mat_1104_unidepth_v2_detail.png`，需另行准备或运行生成） |
| 保留失败与局限 | test_0232_mat_0567 / UniDepth，kitchen_0057 | 人物上身清晰但腿部被部分虚化，说明按深度对焦不是语义人物保护；它恰好是UniDepth的RAW/C变化量最大图，但不应因此称为最佳效果 | 全图（`../outputs/background_blur/nyuv2_test654_v1/test_0232_mat_0567/unidepth_v2/comparison.png`，需另行准备或运行生成） · 腿部细节（`../outputs/background_blur/review_test654_v1/test_0232_mat_0567_unidepth_v2_detail.png`，需另行准备或运行生成） |

四例RGB/RAW/C浏览总览（`../outputs/background_blur/review_test654_v1/demo_candidates.jpg`，需另行准备或运行生成）。建议Demo先用水果岛台或床面例展示“深度驱动应用”，再保留人物例说明局限。C的收益用正式边界指标/剖面说明；本应用的两列仍按原设置如实展示，不强行标记C必然更好。

细节图是已保存的分析后，从已完成的原PNG按相同坐标裁剪形成，存放于独立review_test654_v1，来源SHA和坐标在sources.json；不是原运行配置中的预设zoom，不改原图、对焦或渲染。选图本身也属于后验展示选择，不作为独立泛化验证。

### 成本与核验范围

原run_metadata中的elapsed_seconds为1156.15475秒，约19.27分钟，范围是渲染/绘图/写盘主循环，不含前置输入校验、末尾SHA封存或另一次verify。单图应用渲染平均耗时RAW/C分别为Depth Pro 56.21/57.53ms、UniDepth 55.72/57.03ms；未加载模型，也没有新增C算子或基础推理成本。累计产生9810张PNG、1308份权重NPZ。

该实验分析另核对12432份封存产物SHA、2787项直属输入SHA、配置准备的6份源码/658项输入SHA，以及cases摘要、状态与核验报告绑定。

## 验证范围与验证结果

完整应用报告`outputs/background_blur/reports/nyuv2_test654_v1.json`为passed:true，覆盖1308组、2616张渲染图，重放共享焦点、float32权重与汇总。应用核验不冒充重新评价NYUv2或重跑C算子。

完整运行绑定5份渲染来源，准备配置绑定6份来源，其中包含`configs/background_blur/static.yaml`。该文件既是生成器的实际输入，也在源码SHA中，因此保留它和原渲染入口；删除独立四图输出不影响完整运行。

每个实际输入绑定原文件SHA，C来源核对当前来源与相应快照；RAW须匹配原评价表的源SHA，C v2数组须匹配正式产物SHA。现有应用专项测试覆盖前景保护、颜色外溢、背景模糊、焦点共享、自动控制点、路径保护、禁止覆盖及篡改/错误重封装拒绝；测试执行历史见各实验目录的运行记录。

原654图静态应用、核验与分析的执行记录保持原样；当前可查看原图片，重新生成应用可使用已保存的新C v2结果并另建目录。制作选图是后验展示选择，不作为独立泛化证据。视频制作细节与最终交付见[Demo制作](demo.md)；本页维护应用本身的方法、命令与结果。

存储格式：应用使用局部过渡压缩细化；现有应用运行的C_v3_blur/C_v3_alpha及统计字段是原封存格式，仍对应同一数组。基础配置现用c_refined路径；读取旧配置/结果会显式解析原路径，不改写旧应用元数据。原应用数字重放报告保留，当前保留项可作SHA审计，源码路径解析不代表重新渲染。

新的独立C v2实验已完成，后续请按新配置/新应用输出目录生成和核验；暂不制作Demo。
