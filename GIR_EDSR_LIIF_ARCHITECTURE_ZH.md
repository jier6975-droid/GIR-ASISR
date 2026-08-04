# GIR-EDSR-LIIF 当前工作架构与测试报告

## 1. 项目目标与集成边界

本次工作在 `GIR-ASISR` 中新增一条独立的 GIR 任意尺度超分辨率路径：

```text
RGB 图像
  → 逐通道密度归一化
  → 共享且冻结的 FNO
  → 三路 OT 网格
  → 三路复数 Beltrami 系数 μ
  → 6 通道实部/虚部表示
  → EDSR + LIIF 任意尺度超分
  → 高分辨率 μ
  → |μ| 投影
  → Beltrami 稀疏求解
  → 三路高分辨率网格
  → RGB 图像恢复
```

集成遵循以下边界：

- 使用原项目的非 Rot-E 基线：`edsr-baseline + liif_old`。
- GIR 路径不调用 `*_eq.py`、`B_Conv.py`、`F_Conv.py` 等 Rot-E 模块。
- 原 `train.py`、`test.py` 和 RGB 三通道基线配置保持可用。
- GIR 使用独立模型注册、数据 wrapper、训练入口、测试入口和配置文件。
- `/root/gir` 仅作为算法来源和外部精确 OT 工具，不作为运行时 Python 依赖，也未被修改。
- OT 数据、模型权重和实验输出均保存在 Git 仓库之外。

## 2. 总体架构

```mermaid
flowchart LR
    rgbLR[低分辨率 RGB] --> splitLR[R/G/B 逐通道]
    splitLR --> measureLR[密度归一化]
    measureLR --> fnoLR[共享冻结 FNO]
    fnoLR --> meshLR[三路低分辨率 OT 网格]
    meshLR --> muLR[三路复数 μ]
    muLR --> mu6LR[6 通道实部/虚部]
    mu6LR --> edsr[6 通道 EDSR 编码器]
    edsr --> liif[LIIF 连续坐标查询]
    liif --> mu6HR[高分辨率 6 通道 μ]
    mu6HR --> projection[径向投影到绝对值小于 1]
    projection --> solver[CPU/SciPy Beltrami 求解器]
    solver --> meshHR[三路高分辨率网格]
    meshHR --> recovery[逐通道面积恢复]
    recovery --> rgbSR[超分辨率 RGB]

    rgbHR[训练期高分辨率 RGB] --> fnoHR[同一冻结 FNO]
    fnoHR --> targetMu[高分辨率目标 μ]
    targetMu --> muLoss[μ 域监督]
    mu6HR --> muLoss
```

## 3. GIR 表示与编解码

### 3.1 RGB 到目标测度

输入必须是 `(B, 3, H, W)`、取值位于 `[0, 1]` 的 RGB 张量。每个样本、每个颜色通道独立归一化：

```text
measure = (image + measure_eps) / mean(image + measure_eps)
```

归一化后每个通道的测度总和为 `H × W`。当前生产配置统一使用：

```text
measure_eps = 1e-6
```

每个通道的原始均值会保存在元数据中，供网格恢复 RGB 时使用。

### 3.2 共享 FNO 与 OT 网格

R、G、B 被重排为 `(B × 3, H, W, 1)`，使用同一个 FNO 预测三路 OT 网格。这样可以：

- 避免为三个颜色通道训练三个独立模型；
- 共享单通道密度到网格的几何规律；
- 保持三个通道的恢复质量信息相互独立。

FNO 支持多种 checkpoint 结构，包括原 GIR 格式、当前训练格式和裸 `state_dict`。

### 3.3 Beltrami 系数与 6 通道表示

根据标准矩形参考网格和 FNO 预测网格计算三角面 μ，再聚合到顶点。每个颜色通道得到一个复数场：

```text
μR、μG、μB ∈ Complex^(H×W)
```

网络输入和输出采用实部/虚部交错表示：

```text
[Re(μR), Im(μR), Re(μG), Im(μG), Re(μB), Im(μB)]
```

因此 EDSR 输入通道和 LIIF 输出通道均为 6。该表示避免了极坐标在 `|μ|≈0` 时角度不稳定的问题。

### 3.4 μ 投影与网格求解

推理时对预测 μ 做径向投影：

```text
|μ| ≤ 1 - eps
```

之后使用 `gir/solver.py` 中的 CPU/SciPy 稀疏最小二乘求解器恢复网格。默认 `square` 边界模式与原 GIR 矩形 QC 逻辑一致：

- 左右边界固定 x 坐标，允许 y 方向切向移动；
- 上下边界固定 y 坐标，允许 x 方向切向移动；
- 也保留完整固定边界的 `identity` 模式。

求解器当前不可微，因此训练在 μ 域进行，RGB 解码主要用于验证和推理。

### 3.5 网格到 RGB

每个颜色通道独立根据源网格和目标网格的 barycentric dual-area 比例恢复像素强度。恢复过程支持：

- 方形和矩形网格；
- 批量 RGB 网格；
- 真实 HR 通道均值；
- 使用 LR 通道均值估计 HR 质量；
- `[0, 1]` 输出裁剪。

## 4. EDSR + LIIF 集成

`models/gir_liif.py` 封装了冻结的 `GIRCodec` 和非 Rot-E `liif_old`：

- EDSR 使用 `n_colors=6`；
- EDSR 保持 `no_upsampling=true`；
- LIIF MLP 使用 `out_dim=6`；
- FNO 和 GIR codec 参数不会进入优化器；
- LIIF 查询代码已改为跟随特征张量设备，不依赖硬编码 `.cuda()`；
- 支持分块连续坐标查询。

训练主损失为：

```text
L = λ1 × L1(μpred, μgt)
  + λ2 × max(|μpred| - μmax, 0)
  + λ3 × μ 空间平滑损失
```

当前平滑损失仅在一个样本包含完整 HR 网格时启用。

## 5. 数据和训练流程

### 5.1 精确 OT 监督生成

`tools/gir/prepare_ot_dataset.py` 完成：

- 从 DIV2K 按固定随机种子提取 patch；
- patch 尺寸覆盖 `48、64、96、128、192`；
- R/G/B 分别作为单通道训练样本；
- 调用外部 C++ 精确 OT 可执行文件；
- 将网格统一归一化到 `[0, 1]`；
- 固定 image-level train/val 划分，避免同一图像泄漏；
- 生成 JSONL manifest；
- 支持缓存、覆盖、失败记录和默认两次失败重试。

### 5.2 共享 FNO 训练

`train_gir_fno.py` 支持：

- 不同空间尺寸的 shape-bucket batching；
- 网格 MSE；
- 三角形面积 MSE；
- `|μ|` barrier；
- Adam/AdamW；
- cosine/step scheduler；
- `last.pt`、`best.pt` 和断点恢复；
- 合成 identity smoke test。

### 5.3 GIR-LIIF 训练

`datasets/gir_wrappers.py` 会保留完整 HR RGB patch，同时返回：

- LR 输入；
- 完整 HR 图像；
- LIIF 查询坐标和 cell；
- 与查询坐标严格对应的 `sample_idx`；
- 实际高宽缩放倍率。

RGB 裁剪、翻转和转置均在 GIR 编码之前完成，确保 LR/HR μ 与坐标监督一致。

### 5.4 推理和评估

`test_gir.py` 执行完整链路，并报告：

- PSNR；
- SSIM；
- μ L1；
- FNO 图像往返 MSE；
- 未投影 μ 的无效比例；
- 解码网格翻折/退化比例；
- LR 均值估计误差；
- 使用真实 HR 质量时的 PSNR；
- 单图耗时；
- CUDA 峰值显存。

还可保存 RGB、μ 和网格中间结果。

## 6. 主要新增文件

- `gir/fno.py`：FNO2d、频域卷积和 checkpoint 加载。
- `gir/measure.py`：逐样本、逐通道目标测度归一化。
- `gir/beltrami.py`：参考网格、μ 计算、通道转换和径向投影。
- `gir/solver.py`：CPU/SciPy μ→网格求解。
- `gir/recovery.py`：灰度和 RGB 网格恢复。
- `gir/codec.py`：高层 RGB GIR 编解码 API。
- `models/gir_liif.py`：6 通道 GIR-EDSR-LIIF。
- `datasets/gir_wrappers.py`：保留 HR 图像和采样索引的数据 wrapper。
- `tools/gir/prepare_ot_dataset.py`：DIV2K 精确 OT 数据生成。
- `tools/gir/validate_fno.py`：FNO 独立验证。
- `train_gir_fno.py`：共享 FNO 训练入口。
- `train_gir.py`：GIR-LIIF 训练入口。
- `test_gir.py`：完整 GIR 超分推理和评估入口。
- `configs/gir/fno-div2k-rgb.yaml`：FNO 生产与 smoke 配置。
- `configs/train-div2k/train-edsr-baseline-liif-gir.yaml`：GIR-LIIF 训练配置。
- `configs/test/test-div2k-4-gir.yaml`：DIV2K ×4 测试配置。
- `tests/test_gir.py`：GIR 核心单元测试。
- `tests/test_gir_integration.py`：数据 wrapper 和 6 通道模型集成测试。

## 7. 已执行测试与结果

### 7.1 原始 RGB EDSR+LIIF 回归

使用单个 DIV2K patch 验证原非 GIR 基线：

```text
输入形状：       (1, 3, 12, 12)
查询输出形状：   (1, 64, 3)
随机权重 L1：    0.4593577
输出有限值：     是
```

说明新增注册和 GIR 文件未破坏原 RGB 三通道基线。

### 7.2 C++ 精确 OT 适配器

已使用真实 DIV2K 图像执行：

```text
单图 pilot：     3 个 RGB 通道样本全部成功
train/val pilot：2 张图像、6 个通道样本全部成功
失败重试版本：   3/3 样本成功
```

生成网格 shape 为 `(2, H, W)`，数值有限，manifest、路径和归一化信息均可被训练器读取。

### 7.3 FNO 训练和 checkpoint

合成 smoke test：

```text
训练样本：       2
验证样本：       1
执行 epoch：     1
训练总损失：     0.387857
验证总损失：     0.368765
forward/backward：通过
checkpoint 重载：通过
```

真实精确 OT pilot 已执行 2 个 optimizer step，并成功保存、重载和验证 checkpoint。其验证结果为：

```text
mesh MSE：       0.3489265
μ L1：           0.6083767
最大 |μ|：       6.5657148
恢复 MSE：       0.6020743
验证样本：       3
```

这些数值来自极小数据和极短训练，只证明工程链路可运行，不代表模型质量。尤其 `最大 |μ| > 1`，因此该 pilot checkpoint 未通过生产质量门槛，不能替代完整 DIV2K FNO 训练。

### 7.4 μ→网格真实 OT 逆解

在真实 DIV2K 精确 OT 网格上比较后，`square` 边界比完整 identity 边界更准确：

```text
square 边界 mesh MAE：  0.0051988
square 边界 μ MAE：     0.0030438
square 边界恢复 MSE：   0.0038030

identity 边界 mesh MAE：0.0152745
identity 边界 μ MAE：   0.0510975
```

恒等 μ 的 square 边界求解最大数值误差约为 `5.75e-10`；完整 identity 边界误差约为 `3.33e-16`。

### 7.5 GIR-LIIF 前向、反向与冻结检查

使用真实 FNO pilot checkpoint 和轻量 EDSR-LIIF：

```text
总损失：             0.4448954
可训练参数：         3,526
codec/FNO 产生梯度： 否
输出有限值：         是
```

单 patch 80 步过拟合结果：

```text
初始 μ L1： 0.4395731
最终 μ L1： 0.1573085
下降量：    0.2822647
```

证明 6 通道 EDSR-LIIF 可以在冻结 GIR/FNO 的条件下学习 HR μ。

### 7.6 完整 RGB→μ→SR μ→RGB smoke

使用轻量随机 LIIF 和 pilot FNO 在 16×16 输出上完成解码：

```text
μ shape：       (1, 6, 16, 16)
RGB shape：     (1, 3, 16, 16)
RGB 数值范围：  0.2195 到 0.4031
输出有限值：    是
```

增强评估器 smoke 结果：

```text
PSNR：                   17.4073
SSIM：                   0.031676
μ L1：                   0.407143
FNO round-trip MSE：     0.110599
无效 μ 比例：            0
无效网格比例：           0
LR/HR 均值估计 L1：      0.000296
真实质量 PSNR：          17.4061
单图耗时：               0.378 秒
CUDA 峰值显存：          12.24 MB
```

该结果只用于验证评估代码和端到端数据流，随机 LIIF 和短训 FNO 的 PSNR/SSIM 不具有算法对比意义。

### 7.7 自动化测试

当前自动化测试共 9 项，全部通过：

- 测度按样本/通道归一化；
- 复数 μ 与 6 通道互转；
- `|μ|` 径向投影；
- 恒等网格 `μ≈0`；
- 非零 μ→网格→μ；
- 矩形 RGB 网格恢复；
- RGB codec batch 编解码；
- 多格式 FNO checkpoint 加载；
- GIR wrapper 和 6 通道 EDSR-LIIF 前向/反向冻结检查。

最终结果：

```text
Ran 9 tests
OK
git diff --check：通过
IDE linter：无错误
```

## 8. 当前限制与生产训练门槛

当前代码集成和工程测试已完成，但还存在以下生产阶段事项：

1. 尚未完成完整 DIV2K 精确 OT 数据生成和 200 epoch FNO 训练。
2. pilot FNO 的 `|μ|` 超过 1，仅可用于工程 smoke。
3. 必须先让独立 FNO 验证达到可接受的 mesh、μ 和恢复误差，再开始完整 GIR-LIIF 训练。
4. SciPy Beltrami 求解器运行于 CPU 且不可微；大尺寸 DIV2K 全图推理会较慢并占用较多内存。
5. RGB 恢复依赖三通道质量信息；测试器会同时报告 LR 均值估计与真实 HR 均值的差异。
6. 当前没有可用于正式指标对比的完整 FNO 或 GIR-LIIF 权重。

## 9. 推荐执行顺序

```bash
# 1. 生成完整 DIV2K RGB 精确 OT 监督
python tools/gir/prepare_ot_dataset.py \
  --image-dir /root/Data/DIV2K_train_HR \
  --output-dir /root/Data/GIR_DIV2K_OT \
  --backend external \
  --ot-root /tmp/gir-ot-build \
  --ot-executable bin/OT \
  --sizes 48,64,96,128,192 \
  --patches-per-image 5 \
  --skip-existing

# 2. 训练共享 FNO
python train_gir_fno.py --config configs/gir/fno-div2k-rgb.yaml

# 3. 独立验证 FNO
python tools/gir/validate_fno.py \
  --checkpoint /root/checkpoints/gir_fno_div2k_rgb/best.pt \
  --split val

# 4. FNO 通过质量门槛后训练 GIR-LIIF
python train_gir.py \
  --config configs/train-div2k/train-edsr-baseline-liif-gir.yaml \
  --fno-checkpoint /root/checkpoints/gir_fno_div2k_rgb/best.pt

# 5. 完整测试
python test_gir.py \
  --config configs/test/test-div2k-4-gir.yaml \
  --model ./save/_train-edsr-baseline-liif-gir/epoch-best.pth

# 6. 自动化回归
python -m unittest discover -s tests -v
```

## 10. Git 状态

本报告生成时，所有 GIR 集成代码位于 `/root/GIR-ASISR` 的 `dev` 分支。数据集、精确 OT 网格、pilot checkpoint 和训练输出均位于仓库外或已被 `.gitignore` 排除。
