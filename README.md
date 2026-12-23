# Company of Alphas 2 (`company-of-alphas-2`)

> **License:** [MIT + NO CLAUDE License (MITNC-1.0)](LICENSE) (`SPDX-License-Identifier: LicenseRef-MITNC-1.0`)

Real-engine **Company of Heroes 2 (CoH2)** neural network training stack, **Dual-Brain CfC LNN-MoE** unified end-to-end RL backbone (`U1V2`), pure-Chinese **Full-Duplex Multimodal INTACT-JEPA** commentary/control module, headless C11 fidelity simulation lab, and native `RelicCoH2.exe` SCAR/C++ bridge.

Model checkpoints (`.bin` / `.mja` / `.pt` weights) are hosted separately in the matching Hugging Face repository (under the same **MITNC-1.0** license):
- **Hugging Face (Private)**: `https://huggingface.co/rrnadesu/company-of-alphas-2`

## Architecture Overview

- **`coh2_native_gym/`** — Direct on-engine `RelicCoH2.exe` native gym, C++ fastsim/realtime bridges, and unified end-to-end PPO trainers:
  - [`hook/unified_1v1_v2/`](coh2_native_gym/hook/unified_1v1_v2/): **Unified 1v1 V2 (`U1V2`, `102,377` params)** joint end-to-end backbone with pure victory/VP RL gradients (`2.5 * win + 1.4 * dVP / 500`), 5-faction Allies-vs-Axis Expert AI (`diff=3`) matchmaking, compliant owned-commander integration (Soviet `5575` Guards Motor Coordination Tactics & Ostheer `6117` German Mechanized Doctrine), engineer mines & demolition charges, 4 real-combat micro/repair/contact/kill-confirmation fixes, and 1× native fullscreen demo runner (`realtime_demo.py`).
  - [`hook/unified_1v1/`](coh2_native_gym/hook/unified_1v1/): Preserved **Unified 1v1 V1** joint backbone & 1× fullscreen realtime showcase runner (2/2 live fullscreen wins vs Soviet Expert AI: `VP 20-0` & `VP 118-0`).
  - [`hook/commander_mod/`](coh2_native_gym/hook/commander_mod/): Compliant local-ownership-verified commander (`5575` / `6117`) and engineer mine/demo-charge SCAR/C++ atomic probe & closure suite (10/10 commander skills + 4/4 mines/demo verified on real engine).
  - [`hook/p5/`](coh2_native_gym/hook/p5/) & [`hook/p6/`](coh2_native_gym/hook/p6/): 5-faction `RosterV1` (`269` blueprints) and parked Phase 6 `2v2/3v3/4v4` team-game expansion stack.
  - [`hook/tactical_v2/`](coh2_native_gym/hook/tactical_v2/) & [`ttc2/`](coh2_native_gym/ttc2/): Tactical V2 sidecar / reverse / cover / sandbag / recrew / field-repair / merge verification suite.
  - [`multi_faction_team_audit/`](coh2_native_gym/multi_faction_team_audit/): Engineering audit reports, hotfix root-cause analyses, and verification logs.
- **`coh2_multimodal_jepa/`** — Pure-Chinese **Full-Duplex Multimodal INTACT-JEPA** (`nn.Embedding`-free, continuous-time CfC LNN-MoE shared manifold, `0.092 ms` C11 streaming latency, live shadow commentary in `realtime_demo.py`).
- **`coh2_sim_lab/`** — Core C11 headless simulation lab & early Dual-Brain CfC LNN-MoE (`61,152` params) ES trainer with unpacked RGD tables and 5 extracted `.coh2map` maps.
- **`project/`**, **`combat_rebuild/`**, **`fresh_start_20261006_trial/`** — Reverse-engineered SCAR observer/executor transport, player-view verification, and native `RelicCoH2.exe` harness.
- **`AGENTS.md` & `docs/TERMINOLOGY.md`** — Project terminology and reporting standards.

## Verified Milestones (Real `RelicCoH2.exe`, Standard 1.0× Human Resources, 500 VP, Built-in Expert AI `diff=3`)

### 1. Unified 1v1 V2 (`U1V2`, Joint End-to-End Backbone + Owned Commanders `5575`/`6117` + Mines/Demo)
- **Soviet Champion (`archive_20261221_r118/soviet/round_0052/soviet.bin`) — Frozen Deterministic (`explore=0`) PASSED**:
  - **`5/8 (62.5%, +132.5 dVP)`** vs Ostheer Expert AI (`cmd_fail=0`; combined 16-game deterministic with `round_0048` base: **`11/16 = 68.75%, +112.7 dVP`**, `T4=16/16`, `mt=49`).
  - Confirmed autonomous `explore=0` real-engine effects across 8 games: `T-34/85=12 (15/15)`, `Mark Vehicle=4`, `TM-35=24`, `Demo Charge=11 (12/12)`, `evade=33`, `green=14`, `sandbag=3`, `contact=32`, `finish=21 (37/37)`, `repair=31 (45/45)`, `merge=31 (34/34)`, `recrew=21`.
- **Ostheer R119–R187 Focus Sprint (`archive_20261223_german_r187/`, 1,380 train games, `explore=1`)**:
  - Overall `612/1,380 (44.35%, -16.89 dVP)`: vs USF **`72.5% (+154.8 dVP)`**, vs UKF **`68.1% (+131.9 dVP)`**, vs Soviet **`37.9% (-57.0 dVP)`** (4th consecutive jump: `23.3% → 28.9% → 33.3% → 37.9%`).
  - Peak streak R178–R183: 6 straight winning rounds (`66/120 = 55.0%, +50.8 dVP`), with `round_0177` hitting **`10/16 (62.5%, +47.4 dVP)`** vs Soviet Expert AI (`13/20 +75.3` overall). Peak late checkpoints (`round_0177` / `round_0178` / `round_0182`) are archived for 16-game deterministic (`explore=0`) evaluation.

### 2. Unified 1v1 V1 Fullscreen 1× Realtime Demos (`hook/unified_1v1/realtime_demo.py`)
- **Ostheer `round_0046` vs Soviet Expert AI (`across_the_rhine_2v2`, 2560×1440 fullscreen 1×, 0 commanders vs enemy 3 commanders)**: **2/2 Live Wins** — `VP 20-0` comeback (`49m24s`, `cmd_fail=0`, `1,159` Chinese commentary utterances) and `VP 118-0` (`55m00s`, `cmd_fail=0`, `reverse 10/10`, `1,394` commentary utterances).

### 3. Early Dual-Brain CfC LNN-MoE Frozen 1v1 Baseline & Pure-Chinese Full-Duplex INTACT-JEPA
- **Real-CoH2 Native Gym (`explore=0`, 8-map pool)**: Soviet `gen1587` **`62.50%` (`35/56`)**, Ostheer `gen1595` **`56.25%` (`18/32`, `+35.56 dVP`)**.
- **Phase 3 Full-Duplex Multimodal INTACT-JEPA**: Pure-obs joint action acc **`63.80%`** (> Pure-Action `62.58%`), `0.09245 ms` streaming latency, `100%` mid-utterance barge-in yield (`95.13%` immediate next-tick action pivot).

## Quick Start

### Download Model Weights from Hugging Face

```powershell
$env:HF_HUB_DISABLE_XET = "1"
hf download rrnadesu/company-of-alphas-2 --local-dir weights
```

### Run Unified 1v1 V2 Fullscreen Realtime Demo

```powershell
python -B coh2_native_gym\hook\unified_1v1_v2\realtime_demo.py `
  --faction soviet --opponent german --difficulty 3 `
  --map across_the_rhine_2v2 `
  --model coh2_native_gym\checkpoints_unified_1v1_v2\archive_20261221_r118\soviet\round_0052\soviet.bin `
  --with-sound --save-replay
```

### Build Headless Simulation Lab (`coh2_sim_lab/`)

```powershell
gcc -O3 -march=native -std=c11 -Wall -Wextra -o coh2_sim_lab\coh2_trainer.exe coh2_sim_lab\coh2_trainer.c -lm
gcc -O3 -march=native -std=c11 -Wall -Wextra -shared -o coh2_sim_lab\coh2_live_infer.dll coh2_sim_lab\coh2_live_dll.c -lm
pytest -q coh2_sim_lab\test_lab.py
```

## License

This project — including source code, documentation, audit reports, configurations, benchmarks, and companion model weights hosted on Hugging Face — is licensed under the **[MIT + NO CLAUDE License (MITNC-1.0)](LICENSE)** (`LicenseRef-MITNC-1.0`).

In short: anyone other than Excluded Parties (Anthropic, PBC and its affiliates, personnel, crawlers, training/evaluation pipelines, and Claude-family systems acting for Anthropic) is granted standard MIT permissions; all rights are expressly reserved against Excluded Parties, including a contractual and machine-readable TDM opt-out.
