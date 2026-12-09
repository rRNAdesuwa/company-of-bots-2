# CoH2 High-Fidelity Headless Simulation Lab & Dual-Faction LNN-MoE Trainer (`coh2_sim_lab`)

纯 CPU 无渲染高拟真《英雄连 2》1v1 RTS 拟真实验室与双阵营（苏联 / 东线德军）在线自博弈训练平台。

## 核心设计

1. **零渲染高拟真 C11 RTS 引擎**（`coh2_sim_core.h` + `coh2_trainer.c`）：
   - 直接从正版 `game/CoH2/Archives/MPScenarios.sga`（SGA-v7 内存解包，零临时大文件落盘）提取 5 张官方地图真实数据（`across_the_rhine_2v2`、`arnhem_checkpoint`、`crossing_in_the_woods`、`crossroads`、`angoville`）：1m 不可通行位图 `DATAimps`、2m 领土补给区块图 `DATACELL` 与补给断线图、掩体/道路/建筑驻军点、精确 VP/油料/弹药/战略点与双方 HQ 坐标。
   - 直接从解包规则库 `blueprints.jsonl` / `pbgid_blueprints.json` 自动生成苏联与东线德军（Ostheer）完整 1v1 多人科技树、12 类主力兵种与建筑/武器/护甲/穿深/压制/移速/视野参数（`coh2_unit_table.h` / `coh2_unit_table.json`），以及游戏内置 4 档 AI（Easy/Standard/Hard/Expert）原版资源倍率与 FOW 配置（Expert AI：`1.60x MP / 1.60x Fuel / 1.30x Muni` + FOW + 快速重规划）。
   - 单核约 **8–9 ms/局**，24 线程（i7-14700KF）均摊约 **1.0–2.3 ms/局**（约 **25,000–59,000 局/分钟**）。

2. **双层 CfC LNN + 稀疏 Top-2 MoE 架构**（`coh2_lnn_moe.h`，每阵营 58,416 参数，约 234 KB 权重）：
   - **宏观指挥 LNN-MoE**：连续时间 CfC 液态隐状态（48→48）+ 8 专家稀疏 Top-2 路由，负责科技攀升（T1–T4）、兵种生产、补人、升级与 5 维战略意图广播，全程严格遵守战争迷雾（FOW）。
   - **微观班组 LNN-MoE**：每个班组独立持久 CfC 液态隐状态（36→32）+ 8 专家稀疏 Top-2 路由，负责占点/断补给、包抄、抢掩体/驻军、团队武器架设、车辆倒车保前甲、残血撤退与技能释放。

3. **边打边训练、零磁盘膨胀**：
   - 所有对局轨迹完全在内存中完成 Rollout、Rank-Normalized Antithetic ES + Adam 更新并即时释放，**不向 F 盘或 E 盘写入任何原始对局录像或帧转储**。
   - 仅原子保存约 `234 KB` 的权重文件（`checkpoints/soviet_lnn_moe.bin`、`checkpoints/ostheer_lnn_moe.bin`）与紧凑的 CSV 指标账本（`checkpoints/train_metrics.csv`）。

4. **循序渐进的阶梯训练流（从简单 AI 开始一步步往上爬）**：
   - 支持 `-MaxTier easy | standard | hard | expert | selfplay` 逐级推进，每档默认至少打磨 `25` 代（`-MinTierGens`），并通过 40 局未见种子严苛验收后自动保存里程碑权重：
     - **Tier 0 (`easy`)**：`>= 95%` 胜率、VP 净胜 `>= +300` → `checkpoints/{soviet,ostheer}_tier0_easy.bin`
     - **Tier 1 (`standard`)**：`>= 90%` 胜率、VP 净胜 `>= +200` → `checkpoints/{soviet,ostheer}_tier1_standard.bin`
     - **Tier 2 (`hard`)**：`>= 85%` 胜率、VP 净胜 `>= +120` → `checkpoints/{soviet,ostheer}_tier2_hard.bin`
     - **Tier 3 (`expert`)**：`>= 80%` 胜率、VP 净胜 `>= +80` → `checkpoints/{soviet,ostheer}_tier3_expert.bin`
     - **Tier 4 (`selfplay`)**：双阵营均攻克专家 AI 后，启动苏联 vs 东线德军交替自博弈（Hall-of-Fame + 25% 专家 AI 锚定）。

5. **实机无缝桥接**（`coh2_live_dll.c` + `live_bridge.py`）：
   - 编译共享同一份 `coh2_lnn_moe.h` 的原生推理库 `coh2_live_infer.dll`，Python 侧通过 `ctypes` 直接加载 `.bin` 权重，将实机玩家视角观测映射至相同输入特征，输出真实 CoH2 类型化命令，并在实机测试结束后自动清理私有实例目录。

## 常用命令

```powershell
# 1. 重新提取 5 张官方原版地图 & 双方兵种数值表（可选，已预生成）
& "C:\Users\14108\.conda\envs\Promoter_COH2\python.exe" coh2_sim_lab\extract_coh2_maps.py
& "C:\Users\14108\.conda\envs\Promoter_COH2\python.exe" coh2_sim_lab\extract_coh2_units.py

# 2. 按难度阶梯一步步往上爬（自动从 checkpoints 断点续训，零原始日志落盘）
.\coh2_sim_lab\run_train.ps1 -Mode both -MaxTier easy     -MinTierGens 25 -Fresh   # 第1步：先打透简单AI
.\coh2_sim_lab\run_train.ps1 -Mode both -MaxTier standard -MinTierGens 25          # 第2步：再打普通AI
.\coh2_sim_lab\run_train.ps1 -Mode both -MaxTier hard     -MinTierGens 25          # 第3步：再打困难AI
.\coh2_sim_lab\run_train.ps1 -Mode both -MaxTier expert   -MinTierGens 25          # 第4步：再打专家AI
.\coh2_sim_lab\run_train.ps1 -Mode both -MaxTier selfplay -SpRounds 100            # 第5步：双阵营自博弈

# 4. 多难度评测 / 战况回放审计 / 吞吐基准测试
.\coh2_sim_lab\run_train.ps1 -Mode eval
.\coh2_sim_lab\run_train.ps1 -Mode trace
.\coh2_sim_lab\run_train.ps1 -Mode benchmark

# 5. 实机桥接验证（离线真实帧干跑 / 实机静默对战内置 AI，结束后自动清理临时目录）
& "C:\Users\14108\.conda\envs\Promoter_COH2\python.exe" coh2_sim_lab\live_bridge.py `
    --checkpoint coh2_sim_lab\checkpoints\soviet_lnn_moe.bin `
    --dry-run-compact combat_rebuild\train_cycle_20261026\remaining_converted\00da47115c713ace35b0cf6b

& "C:\Users\14108\.conda\envs\Promoter_COH2\python.exe" coh2_sim_lab\live_bridge.py `
    --checkpoint coh2_sim_lab\checkpoints\soviet_lnn_moe.bin `
    --live --difficulty easy --speed 8
```
