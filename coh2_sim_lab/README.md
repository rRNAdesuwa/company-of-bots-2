# CoH2 无渲染 1v1 仿真实验室与双阵营 LNN-MoE 训练平台

`coh2_sim_lab` 提供纯 CPU、C11 编写的《英雄连 2》1v1 仿真器，支持苏联（Soviet）与东线德军（Ostheer）的模型训练、锁定盲评和实机推理桥接。

**Round 4.1 的全部战绩均来自无渲染实验室。该轮权重尚未进行实机对战测试。**

| 标识 | 含义 |
|---|---|
| `CTRL_LNN_MOE` | 本项目训练的 Dual-Brain CfC LNN-MoE 神经网络模型 |
| `CTRL_BUILTIN_AI` | 实验室内置AI代理，由规则控制器实现 |
| `RelicCoH2.exe` 内置AI | 真实游戏中的内置AI，战绩与实验室严格分开统计 |

## Round 4.1 锁定盲评与确认性结果

每次正式盲评包含 **3,840 局**（5 张地图 × 2 个出生点 `Spawn0/Spawn1` × 2 个玩家槽位 × 4 种实验室AI代理性格 × 4 种微观决策周期 × 12 次重复），保守胜率 `WR = W/N`（截断局计入分母按非胜处理），`pp` 表示百分点。

- `hf=0.0` 为纯神经网络配置（关闭 `home_fuel_bias`），`hf=3.2` 为默认配置。
- 所有配对对照均基于 Round 4.1 锁定二进制与锁定基线 `v75_best`（完整 SHA-256 见 `audit_logs_r41/LOCKED_MANIFEST.json`）。

### 苏联（Soviet）——已通过发布门槛并晋级 `checkpoints/soviet_lnn_moe.bin`

#### 1. 三独立种子复现（主筛选种子 `0xB11D20260401`，`N=3,840`，上限 2,400 s）

| 对手（实验室内置AI代理） | `hf` | `v75_best` | `v88_s1` | `v88_s2` | `v88_s3` | 三种子均值 ± 标准差 |
|---|---:|---:|---:|---:|---:|---:|
| Expert（1.60×） | 0.0 | 7.79% | **12.92%** | 11.85% | 12.66% | **12.47% ± 0.56 pp** |
| Expert（1.60×） | 3.2 | 8.26% | **10.13%** | 9.48% | 9.19% | **9.60% ± 0.48 pp** |
| Hard（1.25×） | 3.2 | 88.83% | 91.51% | **92.03%** | 91.17% | **91.57% ± 0.43 pp** |

主筛选种子上 `v88_s1` vs `v75_best` 配对检验：`Expert hf=0.0` 精确 McNemar `p=5.47e-15`（Holm `p=4.93e-14`，`Spawn0 9.53%→15.42%`，`Spawn1 6.04%→10.42%`，最差图 `4.69%→6.38%`）；`Expert hf=3.2` 精确 McNemar `p=0.00316`（Holm `p=0.00949`，`Spawn0 9.58%→12.24%`，`Spawn1 6.93%→8.02%`）。

#### 2. 独立确认性盲评与延长时限截断敏感性（全新未参与选优种子 `0xC0FFEEEE20260402`，`N=3,840`）

选定 `v88_s1`（`gen=1275`，SHA-256 前 16 位 `4ff26a8440616637`）冻结后，在独立确认种子上复测：

| 评测配置 | 上限 | `v75_best` | `v88_s1` | 配对差 ΔWR [95% CI] | Holm 校正 p | Spawn0 / Spawn1 变化 | 最差地图 WR（`v75 → v88_s1`） |
|---|---:|---:|---:|---:|---:|---|---|
| Expert `hf=3.2` | 2,400 s | 7.86% | **10.52%** | **+2.66 pp** [+1.44, +3.87] | `8.90e-05` | +3.44 / +1.88 pp | 1.95% → **2.08%** |
| Expert `hf=0.0` | 2,400 s | 8.46% | **12.29%** | **+3.83 pp** [+2.55, +5.10] | `3.00e-08` | +5.16 / +2.50 pp | 4.04% → **6.77%** |
| Hard `hf=3.2` | 2,400 s | 88.05% | **91.85%** | **+3.80 pp** [+2.58, +5.02] | `8.76e-09` | -1.15 / +8.75 pp | 72.92% → **76.17%** |
| Expert `hf=3.2`（截断敏感性） | 3,600 s | 8.36% (Trunc 9) | **11.51%** (Trunc 16) | **+3.15 pp** [+1.90, +4.40] | `4.54e-06` | +4.06 / +2.24 pp | 1.95% → **2.21%** |
| Expert `hf=0.0`（截断敏感性） | 3,600 s | 9.17% (Trunc 12) | **14.04%** (Trunc 24) | **+4.87 pp** [+3.53, +6.21] | `1.18e-11` | +6.93 / +2.81 pp | 4.43% → **7.03%** |

- 苏联 `v88_s1` 在 3 独立种子、双出生点、最差地图、独立确认种子及 3,600 s 延长时限截断敏感性上均通过验收，已归档至 `checkpoints_v88_best/` 并更新 `checkpoints/soviet_lnn_moe.bin`。
- 在纯神经 `hf=0.0` 下胜率反超带 `hf=3.2`（`12.29%–14.04%` vs `10.52%–11.51%`），证明收益源自神经网络与 `PT_SCORER` 权重本身。

### 东线德军（Ostheer）——仅作研究归档，发布权重未更新

`v88_s1`（`checkpoints_v88_best/ostheer_v88_s1_research.bin`）在 Hard 上取得显著进展，但 **Expert 自然胜率尚未突破，未覆盖 `checkpoints/ostheer_lnn_moe.bin`**。

| 对手（实验室内置AI代理） | `hf` | `v75_best` | `v88_s1` | 配对 ΔWR / ΔVP [95% CI] | 分组备注 |
|---|---:|---:|---:|---|---|
| Hard（1.25×） | 3.2 | 77.60% | **79.51%** | **+1.90 pp** (`p=0.028`) / **+24.5 VP** | 最差图 Rhine `60.42%→66.15%`，S0 `+3.23pp` / S1 `+0.57pp` |
| Expert（1.60×） | 3.2 | 0.16%（6/3,840） | 0.05%（2/3,840） | -0.10 pp / +9.7 VP [+6.7, +12.7] | 尚未突破 Expert 胜率壁垒 |
| Expert（1.60×） | 0.0 | 0.05%（2/3,840） | 0.08%（3/3,840） | +0.03 pp / +19.7 VP [+16.6, +22.8] | 尚未突破 Expert 胜率壁垒 |

## 仿真器与模型架构

### 仿真环境

`coh2_sim_core.h` 与 `coh2_trainer.c` 实现纯 CPU C11 无渲染仿真（Win32 原生多线程池）及训练流程。地图数据提取自 `MPScenarios.sga`（5 张真实图：`across_the_rhine_2v2`、`arnhem_checkpoint`、`crossing_in_the_woods`、`crossroads`、`angoville`）。

| 时间参数 | Tick 数 | 仿真物理时间 |
|---|---:|---:|
| 仿真步长 `SIM_DT` | 1 | 0.5 s |
| 训练单局上限（`SIM_MAX_TICKS`） | 4,400 | 2,200 s |
| 盲评默认单局上限（`SIM_EVAL_MAX_TICKS`） | 4,800 | 2,400 s（可用 `--eval-max-sec` 覆盖） |

以下经济倍率仅适用于实验室内置AI代理（`CTRL_BUILTIN_AI`）：

| Easy（简单） | Standard（普通） | Hard（困难） | Expert（专家） | ULTRA |
|---:|---:|---:|---:|---:|
| 0.60× | 1.00× | 1.25× | 1.60× | 3.20× |

在 i7-14700KF、24 线程、5 张真实 `.coh2map` 地图条件下，实测盲评均摊约 **3–6 ms/局**，PPO 训练均摊约 **21–37 ms/局**。

### Dual-Brain CfC LNN-MoE

`coh2_lnn_moe.h` 定义每个阵营独立的神经网络模型，共 **97,961 个 float32 参数**：

| 网络模块 | 参数量 | 职责 |
|---|---:|---|
| Macro（CfC + Top-2 MoE） | 64,376 | 科技、建造、生产、补员、升级与 5 维战略上下文广播 |
| Micro（CfC + Top-2 MoE） | 32,096 | 班组战术指令、掩体/进攻/侧翼/撤退、技能与连续目标偏置 |
| `PT_SCORER` | 1,489 | 结合班组隐状态与局部点位特征计算选点残差（仅作用于 `CTRL_LNN_MOE`，按物理时间 5.0 s 粘性保持） |

## 模型训练与验证

Round 4.1 采用 **Actor-Critic PPO + GAE** 作为主优化器：

- 按 `(tier_bucket, map_idx, spawn)` 分层进行 GRPO + GAE 混合优势中心化，消除地图与出生点优势偏置。
- 全部 4 个策略头采用 Dual-Clip（`c=3.0`）与独立 3 块 KL 信任域，支持严格逐字节权重及 Adam `m/v` 冻结。
- 历史 ES 通道已采用成对差值 RMS 标准化（非秩归一化）；实测 ES 梯度跨种子余弦 `|cos| ≤ 0.023`，本轮已全面采用 PPO。

### 开发验证与正式选优

训练内部 `run_dual_seed_eval` 每次执行 **400 局开发验证**（两组各 200 局，分别由 `0xD1B54A32D192ED03` 与 `0x94D049BB133111EB` 经 SplitMix64 派生）。因固定开发种子反复参与选优存在过拟合风险，正式晋级必须通过锁定配置的 3,840 局盲评及独立未见确认种子检验。

> `.bin` 文件头中的 `best_vs_expert_wr` 仅记录历史开发验证峰值（`historical_best_validation_wr`），禁止跨仿真器版本比较或当作正式盲评胜率。

## 快速开始（Windows PowerShell）

### 构建与自动化验证

```powershell
Set-Location .\coh2_sim_lab
gcc -O3 -march=native -std=c11 -Wall -Wextra -Wno-unused-function -o coh2_trainer.exe coh2_trainer.c -lm
gcc -O3 -shared -std=c11 -Wall -Wextra -Wno-unused-function -o coh2_live_infer.dll coh2_live_dll.c -lm
gcc -O2 -std=c11 -Wall -Wextra -Wno-unused-function -o test_fidelity.exe test_fidelity.c -lm

.\test_fidelity.exe
.\coh2_trainer.exe --mode test-grad
pytest -v test_fidelity.py
```

### 锁定盲评与配对统计审计

```powershell
# 3,840 局全因子分层盲评（示例：苏联 vs Expert，默认 2,400 s；截断敏感性测试改 --eval-max-sec 3600）
.\coh2_trainer.exe --mode blind-eval --maps-dir maps `
    --ckpt-sov checkpoints\soviet_lnn_moe.bin --ckpt-ger checkpoints_v75_best\ostheer_lnn_moe.bin `
    --blind-faction soviet --diff 3 --blind-reps 12 --home-fuel-bias 3.2 `
    --eval-max-sec 2400 --seed 0xB11D20260401 --csv-out audit_logs_r41\eval_sov.csv

# 配对 McNemar + Holm 校正 + 双出生点 + 最差地图 + VP 尾部审计
python .\audit_r41_report.py --pair "Sov_Exp_hf32=audit_logs_r41\r41_v75_sov_exp_hf32.csv:audit_logs_r41\eval_sov.csv"
```

### PPO 训练与模块冻结参数

```powershell
.\coh2_trainer.exe --mode soviet --algo ppo --maps-dir maps --ckpt-dir checkpoints_run `
    --max-tier expert --start-stage 3 --threads 24 --ppo-batch 240 --ppo-epochs 3 `
    --max-gens 55 --ppo-lr 0.00035 --ppo-temp 0.30 --warmup 6 --sp-lambda 0.002 `
    --freeze-mic --seed 0x2026040102
```

| 冻结参数 | 冻结范围（权重与 Adam `m/v` 均逐字节冻结） |
|---|---|
| `--scorer-only` | 冻结全部 Macro + Micro，仅更新 `PT_SCORER`（1,489 参数） |
| `--freeze-mic` | 冻结 Micro，训练 Macro + `PT_SCORER` |
| `--freeze-mic-cfc` | 冻结 Micro 的 CfC 与 Top-2 Router，仅训练 Micro 8 个 Expert MLP（与未冻结头） |
| `--freeze-mac` | 冻结 Macro |
| `--freeze-mac-cfc` | 冻结 Macro 的 CfC 与 Top-2 Router（15,496 参数），仅训练 Macro 8 个 Expert MLP（48,880 参数）与未冻结头 |

## 实机桥接与历史实机记录

- `coh2_live_infer.dll` 与 `live_bridge.py` 已通过 11/11 项 Python–C 特征差分测试；`test_fidelity.exe` 已通过 12/12 组 C 夹具（含 10,000 次 FOW 反事实零泄漏、PPO `E02`–`E08` 数学与冻结断言、ES 锚定与寻路夹具）。
- 完整实机时序与动作生效一致性仍需通过真实 `RelicCoH2.exe` 对局验证；命令回执不等于动作生效。

### 历史模型对战真实游戏内置AI测试（2026-12-09 至 12-10，苏联旧版权重）

| Easy（简单） | Standard（普通，枚举 1） | Hard（困难） | Expert（专家） |
|---:|---:|---:|---:|
| 1–0 | 1–1 | 1–11（另 1 局未完赛） | 0–3 |

**Round 4.1 新权重尚无实机测试记录。**
