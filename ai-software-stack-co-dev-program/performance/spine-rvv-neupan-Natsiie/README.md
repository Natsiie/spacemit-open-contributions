# SpacemiT K3 SpineKernel RVV 1.0 算子优化（LayerNorm / Tanh）与 NeuPAN 实时机器人端到端闭环验证

> **活动赛道**：进迭时空 AI 软件栈共建计划 · 性能优化赛道（`Refs #2`）
> **核心交付**：两项独立的 `spacemit-com/spine-kernel` RVV 1.0 算子优化（`spe_layernorm_nc`、`spe_unary<Tanh>`）+ 算子融合边界实测（含回退归因）+ 窄矩阵 `Linear` 分块与原版 `hanruihua/NeuPAN` 实时机器人避障闭环验证。

**作者与分工 / Authors and roles**

- **[@Natsiie](https://github.com/Natsiie)**：微架构瓶颈分析、RVV 1.0 算子实现与汇编审计、K3 X100/A100 双核官方单测与 AB/BA 压测、NeuPAN 端到端及 3 场景闭环避障真机验证。

**设备、系统和关键版本 / K1 or K3, OS and software versions**

| 项目 | 实测环境信息 |
| :--- | :--- |
| **设备型号** | `SpacemiT K3 BS01DCMA`（16 核异宽融合：8× X100 + 8× A100，16 GiB RAM） |
| **核心与向量拓扑** | **CPU 0–7**：`spacemit,x100`（`VLEN = 256 bit`，`vlenb = 32 B`，`VLMAX(e32m1) = 8`）<br>**CPU 8–15**：`spacemit,a100`（`VLEN = 1024 bit`，`vlenb = 128 B`，`VLMAX(e32m1) = 32`，每核 384 KiB TCM，主频 1.8 GHz） |
| **操作系统** | `Bianbu 4.0.5`（`GNU/Linux 6.18.3-generic riscv64`） |
| **编译器与选项** | `g++ (Bianbu 15.2.0-16ubuntu1bb5) 15.2.0`，`-O3 -march=rv64gcv_zba_zbb`（官方单测开启 `_zfh_zvfh`） |
| **运行时与绑核** | **A100 核**：板载 `SpeRT`（`/usr/lib/libspert.so.0.6.3`）`spine_require_stream_with_config(1, &core=8)` 固定单核 `CPU 8`<br>**X100 核**：`taskset -c 0` 固定单核 `CPU 0` |
| **上游代码基线** | `spacemit-com/spine-kernel` 最新主干 commit `ca3f8b0`<br>`hanruihua/NeuPAN` commit `62d5928`（预训练权重 `example/model/diff_robot_default/model_5000.pth`） |
| **关联上游 PR** | - **PR 1（`spe_layernorm_nc`）**：[spacemit-com/spine-kernel#21](https://github.com/spacemit-com/spine-kernel/pull/21)（commit `1e2ccfd`）<br>- **PR 2（`_spe_unary_f32f32_tanh`）**：[spacemit-com/spine-kernel#22](https://github.com/spacemit-com/spine-kernel/pull/22)（commit `67f5341`） |

---

## 本次贡献 / Contribution

从真实机器人实时局部规划模型 `hanruihua/NeuPAN`（6 层 `ObsPointNet`，特征维 `C = 32`，单帧点云 `N = 1100`）在 SpacemiT K3 异宽拓扑（`X100 VLEN=256` + `A100 VLEN=1024`）上的部署痛点出发，分 **4 个相互独立、互不混淆的模块** 完成优化与边界实测：

### 贡献一（独立上游 [PR #21](https://github.com/spacemit-com/spine-kernel/pull/21)）：`SpineKernel` `spe_layernorm_nc<float>` VLA 四级寄存器驻留优化
- **改动文件**：`src/rvv/spe_norm_nc.cc`（基于最新主干 `ca3f8b0`）
- **发现的跨宽度退化问题**：在 `1100 × 32` 下，最新主干 `ca3f8b0` 的 `LayerRows` 固定使用 `e32m4` 并在 `ReduceSum` 中对 `vfredosum_vs_f32m4` 拉满 `VLMAX`，导致向量宽度大 4 倍的 **A100（`468.10 µs`）反而比 X100（`113.49 µs`）慢 4.12×**（`VLMAX(e32m4)=128` 造成 75% 拍数对 `0.0` 做串行归约，叠加两趟输入读取、`gamma/beta` 每 2 行重载及未融合 `vfmadd`）。
- **优化方案**：在连续通道 FP32 路径引入严格 VLA 四级自适应分派（`c ≤ VLMAX(e32m1)` 4 行单趟驻留 11/32 寄存器 → `e32m2` 4 行 21/32 → `e32m4` 2 行 25/32 → 宽行 2 行分块），`gamma/beta` 提至行循环外、精准有效 `vl = c` 硬件树形归约 `vfredusum`、完整保留上游双精度矩方差相减语义（严格通过 `F32UsesUpstreamMomentVariance` / `MomentSubtractionUsesDoublePrecision`）与硬件单指令 `fsqrt.d`（0 向量溢出、0 `sqrt@plt`），支持任意 `row_stride`、`beta == nullptr`、`in == out` 原地别名与 `C == 1` 标量回退。

### 贡献二（独立上游 [PR #22](https://github.com/spacemit-com/spine-kernel/pull/22)）：`SpineKernel` `_spe_unary_f32f32_tanh` VLA 双分流与 `vfrec7 + 2NR` 优化
- **改动文件**：`src/rvv/inner-kernel/spe_unary_inner_kernel.h`（基于最新主干 `ca3f8b0`）
- **微架构根因与消融发现**：原版使用 `e32m8` 内联汇编（仅剩 4 组寄存器），每轮循环反复执行 11 次 `vfmv.v.f`（搬运 88 个物理寄存器）+ 未流水化长延迟 `vfdiv.vv`。K3 消融实验证实 **`vfdiv.vv` 独占 ~70% 耗时**：单去 `vfmv.v.f` 仅提速 `1.01×`，换 `vfrec7.v + 2 轮残差牛顿迭代` 后瞬间跃升至 **`3.03×`**，叠加 8 常数循环外常驻与 4 路 ILP 后进一步冲至 **`3.50×`**。
- **优化方案**：改用干净的 RVV 1.0 C Intrinsics，保留原 `SpeTanhConstants_RVV` 13/6 阶有理逼近系数，将第一步拆为标量乘加省出 4 个向量槽位，循环外常驻 8 常数（0 溢出），并用 **`vfrec7.v` + 2 轮残差 NR**（第二轮借 `vfnmsub` 原地覆写已死亡的 `q` 省掉 `vmv`）替代 `vfdiv.vv`；按 `VLMAX(e32m1) >= 16` 做严格 VLA 双分流（A100 走 4 路 `e32m1`，X100 走交错 `e32m2`）。

### 贡献三（适用边界与回退复盘）：`LayerNorm + Tanh` 寄存器内融合实测
- 实测将 `LayerNorm(32)` 与 `Tanh` 在寄存器内融合（单层消除 `281.6 KB` 中间张量读写，3 层省 `844.8 KB`），**诚实复现并定位了正收益与性能回退两条边界**：
  - **正收益区**：A100 `N=1100` / `2200`（`e32m1` 27/32 寄存器 **0 溢出**，工作集留在 384 KiB TCM 内），`3×(LN+Tanh)` 再提速 **`1.19×–1.20×`**；
  - **回退区 1（X100 `N=1100`）**：`C=32` 落入 `e32m4`（仅 8 组寄存器），`objdump` 抓到 `vs4r/vl4r` 栈溢出且被迫退回 1 行无常驻常数，导致融合反而退化至 **`0.79×`**；
  - **回退区 2（A100 `N=4400`）**：双 buffer 达 `1.13 MB` 超出 384 KiB TCM/L2 后，大循环体 4 行跨距读写预取不如紧致分步流式扫描，退化至 **`0.82×`**。
- **工程决策**：因此 `SpineKernel` 上游 PR 保持纯独立算子（零回退），融合仅作为部署级特定尺寸参考。

### 贡献四（端到端扩展与真实机器人闭环验证）：窄矩阵 `Linear` 多行分块 + NeuPAN 3 场景实机闭环
- 在 `LayerNorm`（PR 1）与 `Tanh`（PR 2）优化后，6 层 `Linear` 占比升至 86.9%；进一步设计严格 VLA 多行寄存器分块 `Linear`（`M_r = 8 × e32m1 / e32m2`，8× 权重复用、0 溢出）及面向 A100 `L13 (32→4)` 的 4 行常驻权重满通道点积，将 **6 层 `Linear` 再提速 4.66×（A100）/ 3.35×（X100）**；
- **纯独立算子（零融合）**将整套 6 层 `NeuPAN` DUNE（`N=1100`）在 K3 A100 从 **`9.44 ms → 0.81 ms`（11.62×）**、X100 从 **`5.02 ms → 0.70 ms`（7.17×）**，并在原版 `NeuPAN` + `ir-sim` 3 个闭环避障场景中通过 K3 A100 真机实时执行 **881 次整网前向推理**，实现 **100% 到达目标、0 碰撞、0 NaN**。

---

## 复现方法 / Reproduction

所有压测程序源码与原始逐轮 CSV 均已随本目录提交（见 `scripts/` 与 `data/`）。

### 1. 统一压测协议
- **固定单核**：A100 经板载 `SpeRT` 固定 `CPU 8`，X100 经 `taskset -c 0` 固定 `CPU 0`；
- **预热与 AB/BA 镜像计时**：所有算子与整网测试均先执行 3 轮预热，随后执行 **20 轮镜像交替计时**（偶数轮正序 `A→B→C`，奇数轮反序 `C→B→A`）以消除温控/频偏漂移，每次采样动态调整内循环次数使单次窗口 ≥ 2 ms；
- **汇总方法与单位**：所有表格报告均基于 20 轮原始耗时（单位：`µs`）统计 **Mean / P50 / P95 / P99**，所有原始单轮数据完整保留在 `data/*.csv`。

### 2. 编译与运行命令（K3 板端）

```bash
# 1) 新版官方 GoogleTest 单元测试（基于 ca3f8b0，X100 与 A100 双核）
#    - PR 1: test_layernorm_nc.cc + test_norm_nc.cc -> X100 10/10 PASS, A100 10/10 PASS
#    - PR 2: test_unary.cc                          -> X100 5/5 PASS,   A100 5/5 PASS
taskset -c 0 /tmp/test_rebased_norm --gtest_brief=1
USE_A100=1   /tmp/test_rebased_norm --gtest_brief=1
taskset -c 0 /tmp/test_rebased_unary --gtest_brief=1
USE_A100=1   /tmp/test_rebased_unary --gtest_brief=1

# 2) 模块一：LayerNorm AB/BA 压测（直接对比 ca3f8b0 main vs PR 1 spe_norm_nc.cc）
#    见 scripts/bench_layernorm_ca3f8b0.cc，输出 data/layernorm_abba_{a100,x100}.csv

# 3) 模块二：Tanh 6 变体消融与 AB/BA 压测
g++ -O3 -march=rv64gcv_zba_zbb -DUSE_SPERT scripts/bench_tanh_rvv.cc -lspert -o bench_tanh_a100
./bench_tanh_a100 data/tanh_abba_a100.csv 20
g++ -O3 -march=rv64gcv_zba_zbb scripts/bench_tanh_rvv.cc -o bench_tanh_x100
taskset -c 0 ./bench_tanh_x100 data/tanh_abba_x100.csv 20

# 4) 模块三：P1 Linear 分块消融与完整 5 阶段 NeuPAN DUNE 阶梯压测
g++ -O3 -march=rv64gcv_zba_zbb -DUSE_SPERT scripts/bench_linear_rvv.cc -lspert -o bench_linear_a100
./bench_linear_a100 data/linear_abba_a100.csv 20
g++ -O3 -march=rv64gcv_zba_zbb -I<shim_dir> -Iscripts -DUSE_SPERT \
  scripts/bench_dune_full_p1.cc -lspert -o bench_dune_p1_a100
./bench_dune_p1_a100 neupan_dune_weights.bin data/dune_full_ladder_a100.csv 20
```

---

## 实测结果 / Results

> **耗时对比（含回退）· 正确性和同机两组原始耗时**：以下四组结果均在同一块 SpacemiT K3（`A100 CPU 8` & `X100 CPU 0`）上固定单核、FP32 精度、相同 3 轮预热与 20 轮镜像 AB/BA 计时完成，逐项独立呈现，全量逐轮原始耗时（单位：`µs`）均存档于 `data/` 目录。

### 结果一（独立算子 PR 1）：`spe_layernorm_nc<float>`（`ca3f8b0` vs PR 1）

- **正确性**：新版官方 `test_layernorm_nc.cc` + `test_norm_nc.cc` 在 **X100 (`10/10`)** 与 **A100 (`10/10`)** 全部通过（含 `F32UsesUpstreamMomentVariance`、`MomentSubtractionUsesDoublePrecision`、`ExactInputOutputAlias` 与全布局步长校验）；36 组压测矩阵对 FP64 黄金参考最大绝对误差 `4.8e-07 ~ 9.5e-07`（优于原版 `9.5e-07 ~ 1.4e-06`）。
- **K3 A100（`CPU 8`, `VLEN=1024`，20 轮 AB/BA，原始数据：[data/layernorm_abba_a100.csv](data/layernorm_abba_a100.csv)）**：

| 形状 (`N × C`) | 命中路径 | `ca3f8b0` 基线 Mean / P50 / P99 (µs) | **PR 1 优化 Mean / P50 / P99 (µs)** | **P50 提速** | 最大误差 (基线 / 优化) |
| :--- | :--- | ---: | ---: | ---: | ---: |
| `1100 × 16` | `m1` 4 行 | `465.99 / 466.46 / 467.38` | **`71.70 / 71.39 / 74.17`** | **6.53×** | `9.5e-07 / 7.2e-07` |
| `1100 × 31` | `m1` 4 行 | `505.59 / 504.86 / 509.17` | **`79.50 / 79.29 / 81.44`** | **6.37×** | `7.2e-07 / 4.8e-07` |
| **`1100 × 32` (NeuPAN)** | **`m1` 4 行** | **`468.14 / 468.10 / 471.84`** | **`72.25 / 72.10 / 73.60`** | **6.49×** | **`9.5e-07 / 4.8e-07`** |
| `1100 × 33` | `m2` 4 行 | `504.48 / 503.96 / 505.83` | **`114.64 / 114.38 / 116.24`** | **4.41×** | `9.5e-07 / 4.8e-07` |
| `1100 × 64` | `m2` 4 行 | `494.35 / 494.80 / 495.21` | **`107.22 / 107.25 / 107.41`** | **4.61×** | `1.2e-06 / 4.8e-07` |
| `1100 × 128` | `m4` 2 行 | `551.24 / 550.90 / 556.17` | **`162.90 / 159.06 / 185.40`** | **3.46×** | `9.5e-07 / 4.8e-07` |
| `1100 × 256` | `wide` 优化 | `696.15 / 693.73 / 723.28` | **`385.36 / 378.75 / 428.22`** | **1.83×** | `1.4e-06 / 4.8e-07` |
| `1100 × 768` | `wide` 优化 | `1168.61 / 1166.59 / 1189.44` | **`844.37 / 839.01 / 875.43`** | **1.39×** | `1.2e-06 / 4.8e-07` |
| `8800 × 32` | `m1` 4 行 | `4900.19 / 4923.29 / 5029.70` | **`953.36 / 634.73 / 1727.82`** | **7.76×** | `1.2e-06 / 9.5e-07` |

- **K3 X100（`CPU 0`, `VLEN=256`，原始数据：[data/layernorm_abba_x100.csv](data/layernorm_abba_x100.csv)）**：全 18 组形状零回退，`1100 × 16` **2.90×**（`113.38 → 39.12 µs`）、**`1100 × 32` `1.99×`（`113.49 → 56.94 µs`）**、`1100 × 64` **1.65×**、`1100 × 128` **1.50×**、`1100 × 256` **1.32×**、`1100 × 768` **1.16×**。

---

### 结果二（独立算子 PR 2）：`_spe_unary_f32f32_tanh`

- **正确性**：新版官方 `test_unary.cc` 在 **X100 (`5/5`)** 与 **A100 (`5/5`)** 全部通过（且在 `00a592a` 旧全量套件上 `341/341` 双核通过）；扩展边界测试（`Size = 0..35200`、原地/异地、`±0.0`/`±9.0`/`±inf`/subnormal）全过，对 FP64 `std::tanh` 最大绝对误差 **`2.98e-07`（≤ 5 ULP）**（原版 `vfdiv` 为 `2.38e-07`, 4 ULP）。
- **K3 A100（`CPU 8`, `VLEN=1024`，20 轮 AB/BA P50，原始数据：[data/tanh_abba_a100.csv](data/tanh_abba_a100.csv)）**：

| 张量长度 `Size` | `base_m8` (原版) | `v1_m2_div` (仅提常数) | `v2_m2_nr2` (换 NR2) | **`v3_m1x4_nr2` (A100 默认)** | `v5_m4_vf_nr2` (不提常数) | **最终提速** |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `32` | `0.56 µs` | `0.22 µs` | `0.12 µs` | **`0.08 µs`** | `0.19 µs` | **6.63×** |
| `512` | `1.86 µs` | `1.88 µs` | `0.68 µs` | **`0.58 µs`** | `0.68 µs` | **3.19×** |
| `4096` | `14.91 µs` | `15.70 µs` | `6.16 µs` | **`5.17 µs`** | `5.85 µs` | **2.89×** |
| **`35200` (NeuPAN)** | **`125.36 µs`** | **`123.68 µs`** | **`40.88 µs`** | **`35.86 µs`** | **`43.62 µs`** | **3.50×** |
| `131072` (512 KB) | `466.63 µs` | `456.99 µs` | `160.19 µs` | **`157.93 µs`** | `190.53 µs` | **2.95×** |
| `1048576` (4 MB) | `3740.66 µs` | `3649.42 µs` | `1342.20 µs` | **`1307.25 µs`** | `1531.99 µs` | **2.86×** |

- **K3 X100（`CPU 0`, `VLEN=256`，原始数据：[data/tanh_abba_x100.csv](data/tanh_abba_x100.csv)）**：VLA 自动命中 `v2_m2_nr2`，全尺寸零回退：`32` **3.00×**、`1024` **2.34×**（`3.50 → 1.50 µs`）、**`35200` `2.36×`（`120.33 → 51.06 µs`）**、`1048576` **2.36×**（`3603.42 → 1523.91 µs`）。

---

### 结果三（算子融合适用条件与回退边界）：`LayerNorm + Tanh` 融合实测

原始数据：[data/dune_tanh_fusion_a100.csv](data/dune_tanh_fusion_a100.csv) / [data/dune_tanh_fusion_x100.csv](data/dune_tanh_fusion_x100.csv)（20 轮 AB/BA P50）：

| 核心 / 批量 `N` | 非融合 `3×(LN+Tanh)` | 寄存器融合 `3×(LN+Tanh)` | 融合倍率 | 归因分析 |
| :--- | ---: | ---: | ---: | :--- |
| **A100 / `N=1100`** | `318.9 µs` | **`265.2 µs`** | **1.20× ✅** | `e32m1` 27/32 寄存器 0 溢出 + 140.8 KB 完整命中 384 KiB TCM |
| **A100 / `N=2200`** | `649.9 µs` | **`547.1 µs`** | **1.19× ✅** | 281.6 KB 仍在 TCM 内，兑现中间访存减半红利 |
| **A100 / `N=4400`** | **`1246.0 µs`** | `1525.6 µs` | **0.82× ⚠️ 回退** | 双向缓冲 1.13 MB 溢出 TCM/L2，大循环体 4 行跨距读写预取不如紧致分步流式扫描 |
| **X100 / `N=1100`** | **`328.6 µs`** | `414.8 µs` | **0.79× ⚠️ 回退** | `C=32` 落入 `e32m4`（仅 8 组寄存器），`objdump` 抓到 `vs4r/vl4r` 栈溢出且降为 1 行无常驻常数 |

---

### 结果四（端到端扩展与机器人闭环稳定性）：NeuPAN DUNE 分步阶梯 + 3 场景真机闭环

#### 4.1 独立阶段端到端阶梯（纯独立算子、零融合，`N=1100`，20 轮 AB/BA，原始数据：[data/dune_full_ladder_a100.csv](data/dune_full_ladder_a100.csv) / [data/dune_full_ladder_x100.csv](data/dune_full_ladder_x100.csv)）

**K3 A100（`CPU 8`, `VLEN=1024`）**

| 独立阶段 | 整网 P50 / P99 (µs) | `Linear` (6层) | `3×LN` | `3×Tanh` | `ReLU` | 本步单独提速 | **累计提速** | FP64 最大误差 |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| **S0：原始基线** | `9439.1 / 9455.5` | `2247.5` | `1758.6` | `5420.4` | `16.7` | `1.00×` | `1.00×` | `2.98e-07` |
| **S1：+ PR1 `LayerNorm`** | `7874.0 / 7890.7` | `2248.5` | **`193.7`** | `5412.6` | `16.8` | **1.20×** (`LN 9.08×`) | `1.20×` | `5.51e-07` |
| **S2：+ PR2 `VLA Tanh`** | `2577.3 / 2579.8` | `2248.4` | `193.7` | **`116.8`** | `16.5` | **3.06×** (`Tanh 46×`) | `3.66×` | `6.71e-07` |
| **S3：+ P1 `Linear` 分块** | **`812.3 / 823.3`** | **`482.6`** | `193.7` | `117.2` | `17.2` | **3.17×** (`Lin 4.66×`) | **11.62×** | **`6.56e-07`** |

**K3 X100（`CPU 0`, `VLEN=256`）**

| 独立阶段 | 整网 P50 / P99 (µs) | `Linear` (6层) | `3×LN` | `3×Tanh` | `ReLU` | 本步单独提速 | **累计提速** | FP64 最大误差 |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| **S0：原始基线** | `5019.6 / 5092.4` | `1181.7` | `403.0` | `3413.8` | `18.0` | `1.00×` | `1.00×` | `2.98e-07` |
| **S1：+ PR1 `LayerNorm`** | `4794.5 / 4831.5` | `1182.1` | **`175.1`** | `3412.7` | `18.0` | **1.05×** (`LN 2.30×`) | `1.05×` | `5.51e-07` |
| **S2：+ PR2 `VLA Tanh`** | `1530.6 / 1541.0` | `1182.1` | `174.8` | **`153.6`** | `18.0` | **3.13×** (`Tanh 22×`) | `3.28×` | `6.71e-07` |
| **S3：+ P1 `Linear` 分块** | **`699.7 / 713.8`** | **`352.4`** | `174.5` | `153.5` | `18.0` | **2.19×** (`Lin 3.35×`) | **7.17×** | **`6.71e-07`** |

#### 4.2 原版 `NeuPAN` 3 场景闭环避障真机稳定性验证（整网 6 层实时跑在 K3 A100）

| 闭环场景 | PyTorch 原生步数 | **K3 A100 三步 RVV 步数** | 到达 (`arrive`) | 碰撞 / NaN | K3 真机整网调用 / 单次中位耗时 | 轨迹一致性 |
| :--- | ---: | ---: | :---: | :---: | ---: | :--- |
| **`corridor/diff`**（窄廊 6 墙） | `211` | **`212`** | **True ✅** | **0 / 0** | `391 次` / **`752.4 µs`** | 开环全网最大误差 `3.50e-07`；前 75 步位置差 `0.10 mm` |
| **`convex_obs/diff`**（圆+矩形） | `157` | **`157`** | **True ✅** | **0 / 0** | `201 次` / **`206.6 µs`** | 前 75 步位置差 `0.00 mm`，终点位置差 **`0.5 mm`** |
| **`polygon_robot/diff`**（多边形车） | `335` | **`254`** | **True ✅** | **0 / 0** | `289 次` / **`129.2 µs`** | 随机障碍图平稳无碰抵达 |
