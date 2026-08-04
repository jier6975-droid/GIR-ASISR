# GIR-EDSR-LIIF 集成计划

## 现状与关键结论
- baseline 入口是 `configs/train-div2k/train-edsr-baseline-liif.yaml`：`liif_old + edsr-baseline + mlp`，当前固定为 RGB 3 通道；训练在 `train.py` 中对采样像素做 L1，数据由 `datasets/wrappers.py` 动态裁剪、缩放和采样。
- 非 Rot-E 路径继续使用 `models/liif_old.py` 和 `edsr-baseline`，不引用 `*_eq.py`、`B_Conv.py`、`F_Conv.py`、`e_*` 等 Rot-E 模块。
- `/root/gir` 当前实际链路是“单通道图像/密度 → FNO → OT 网格 → μ”；`/root/gir/OT-Refine-SR/src/recovery.py` 做的是“OT 网格 → 灰度图”，并非直接“μ → 图像”。同时 `/root/gir` 内没有 FNO/RefineNet `.pth` 权重。因此真正的 μ 域方案必须先训练 FNO，并增加 μ→网格的 Beltrami 求解步骤。
- RGB 逐通道处理；复数 μ 采用连续性更好的 `(real, imag)`，合计 6 通道，不采用在 `|μ|≈0` 处角度不稳定的极坐标三通道。

## 目标数据流
```mermaid
flowchart LR
    rgbLR[RGB_LR] --> splitLR[RGB逐通道]
    splitLR --> measureLR[密度归一化]
    measureLR --> frozenFNO[冻结的共享FNO]
    frozenFNO --> meshLR[三路OT网格]
    meshLR --> muLR[三路复数mu]
    muLR --> pack6[实虚部6通道]
    pack6 --> edsrLiif[EDSR加LIIF]
    edsrLiif --> muHR[高分辨率mu]
    muHR --> qcProject[约束mu模长小于1]
    qcProject --> solver[Beltrami求解器]
    solver --> meshHR[三路高分辨率网格]
    meshHR --> recovery[网格恢复与通道合并]
    recovery --> rgbSR[RGB_SR]
    rgbHR[训练期RGB_HR] --> targetFNO[同一冻结FNO]
    targetFNO --> targetMu[高分辨率mu监督]
```

## 实施步骤
1. **保留基线与建立回归基准**
   - 原有 `train.py`、`test.py`、baseline YAML 保持可运行；新增 GIR 专用入口与配置，避免影响 RGB baseline。
   - 用一个小批次记录原 baseline 的张量形状、loss 和验证输出，作为后续回归检查。

2. **在仓库内封装可复用 GIR 包**
   - 新增 `gir/`，从 `/root/gir/FNO` 与 `/root/gir/OT-Refine-SR` 提取并整理：`fno.py`、`measure.py`、`beltrami.py`、`recovery.py`、`codec.py`。
   - `GIRCodec.encode_rgb()` 接收 `(B,3,H,W)`，重排为 `(B*3,H,W,1)`，用同一个 FNO 处理三通道，输出 `(B,6,H,W)` 的 μ 实/虚部及每通道均值等恢复元数据。
   - `GIRCodec` 固定 FNO 参数、统一 `measure_eps`/网格范围/坐标方向，并提供有限值、shape、`|μ|` 检查；代码不再依赖 `/root/gir` 的绝对路径。

3. **为 DIV2K RGB 生成 FNO 监督并训练 FNO**
   - 新增 `tools/gir/prepare_ot_dataset.py`：从 DIV2K 随机提取覆盖 LIIF 训练尺度的方形 patch，将 R/G/B 当作独立单通道样本，生成密度输入。
   - 只读复用 `/root/gir/OT-Semi-SR` 的 C++ 精确 OT 程序生成目标网格；适配器负责文件格式、失败重试、清单、train/val 固定划分和缓存，不修改 `/root/gir`。
   - 新增 `train_gir_fno.py` 与 `configs/gir/fno-div2k-rgb.yaml`，训练一个三通道共享的 FNO；沿用现有网格 MSE/面积/Beltrami 约束，并验证“图像→网格→图像”往返误差。
   - 若纯 FNO 往返质量不足，再作为独立可选阶段接 RefineNet；第一版不把 RefineNet 设为硬依赖。

4. **增加 μ→网格与 RGB 恢复**
   - 新增 `gir/solver.py`，把 `/root/gir/OT-Semi-SR` 中 `compute_metric + _edge_weight + sparse solve` 的逻辑整理为 `solve_mesh_from_mu(mu, H, W, boundary)` API，并固定边界/角点以消除解的不唯一性。
   - 第一版求解器用于验证和推理，可采用 SciPy/C++ 稀疏求解；LIIF 主训练仍在 μ 域完成，不要求求解器反向传播。
   - 解码前对预测 μ 做径向投影，使 `|μ| <= 1-eps`；恢复时每个 RGB 通道独立求网格并调用批量 recovery。推理阶段用 LR 通道均值估计 HR 总质量，训练/验证阶段同时报告使用真实 HR 质量与估计质量的差异。

5. **接入 EDSR+LIIF，但不污染 baseline**
   - 新增 `models/gir_liif.py`，组合冻结 `GIRCodec` 与现有 `liif_old`；EDSR 的 `n_colors` 改为 6，MLP `out_dim` 改为 6，原始 3 通道模型注册和配置保持不变。
   - 新增 `datasets/gir_wrappers.py`：保留完整 HR patch，并返回 `sample_idx`，使 HR μ 与 LIIF 的 `coord/cell` 使用完全相同的采样位置；裁剪与翻转先在 RGB 域完成，再转 μ。
   - 新增 `train_gir.py`：冻结 FNO，用它在线生成 LR/HR μ；LIIF 以 `L1(mu_pred, mu_gt)` 为主损失，叠加 `|μ|<1` 约束和可选平滑损失。先做单图/单 patch 过拟合，再跑完整 DIV2K。
   - 新增 `configs/train-div2k/train-edsr-baseline-liif-gir.yaml`，单独配置 FNO checkpoint、`measure_eps`、6 通道统计、μ 约束权重和求解器参数。

6. **测试、评估与可复现性**
   - 新增 `test_gir.py` 和对应 DIV2K 配置，执行完整 `RGB→μ→SR μ→RGB`，支持分块 LIIF 查询，保存 μ、网格和 RGB 中间结果用于排错。
   - 单元测试覆盖：测度归一化、RGB batch 重排、网格↔μ shape、恒等网格 `μ≈0`、`|μ|` 投影、μ→网格→μ、网格→RGB、checkpoint 加载。
   - 评估对比原 EDSR+LIIF 与 GIR-EDSR+LIIF，在 DIV2K x2/x3/x4 及至少一个非整数尺度上报告 RGB/Y PSNR、SSIM、μ L1、往返重建误差、无效网格比例和耗时/显存。
   - 更新 `requirements.txt` 与 README，记录 FNO 数据生成、FNO 训练、GIR-LIIF 训练和测试的顺序；数据、OT 网格和 checkpoint 放在仓库外并加入忽略规则，避免进入 git。

## 关键风险与阶段门槛
- **FNO 是前置门槛**：没有可靠 FNO，就没有稳定的在线图像→μ；必须先通过独立往返重建验证再训练 LIIF。
- **μ 不能直接恢复图像**：必须经过 μ→网格求解；先实现非可微推理版，可微 RGB 联合损失作为后续增强。
- **任意尺度一致性**：OT/μ 对裁剪和分辨率敏感，FNO 监督 patch 必须覆盖 LIIF 实际的 48 到约 192 像素范围及多种尺度。
- **RGB 独立处理的颜色偏移**：恢复需要保存或估计三通道质量；评估时必须单独记录估计质量带来的误差。
- **验收顺序**：原 baseline 回归通过 → FNO 往返通过 → 单 patch μ-SR 过拟合 → μ/网格约束通过 → 完整 DIV2K 对比。
