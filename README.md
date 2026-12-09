# Company of Alphas 2 (`company-of-alphas-2`)

Zero-rendering, pure-CPU **Company of Heroes 2 (CoH2)** 1v1 headless fidelity simulation lab, **Dual-Brain CfC LNN-MoE** online trainer, and live `RelicCoH2.exe` SCAR/native bridge for **Soviet** and **Ostheer** neural network agents.

Model checkpoints (`.bin` weights) are hosted separately in the matching Hugging Face repository:
- **Hugging Face (Private)**: `https://huggingface.co/rrnadesu/company-of-alphas-2`

## Architecture Overview

- **`coh2_sim_lab/`** — Core C11 simulation lab & live bridge:
  - [`coh2_lnn_moe.h`](coh2_sim_lab/coh2_lnn_moe.h): Dual-Brain Closed-Form Continuous-Time (CfC) Liquid Neural Network + Top-2 Sparse Mixture-of-Experts (`61,152` float32 params, `244 KB` checkpoint; `MAC_IN=52 -> MAC_OUT=30`, `MIC_IN=36 -> MIC_OUT=16`).
  - [`coh2_sim_core.h`](coh2_sim_lab/coh2_sim_core.h): High-fidelity C11 1v1 RTS engine (`~1.8–2.2 ms/match` amortized on 24 threads) with real unpacked RGD weapon/armor/HP/suppression tables, 5 extracted `.coh2map` multiplayer maps, TrueSight LOS, directional & destructible cover, shell craters, collapsible garrisons, fixed-casemate vs 360°-turret firing arcs, supply-chain territory BFS, Commander call-ins/off-map abilities, latency domain randomization, and 5-tier built-in AI (`Easy / Standard / Hard / Expert / ULTRA`).
  - [`coh2_trainer.c`](coh2_sim_lab/coh2_trainer.c): Multi-threaded Win32 Antithetic Rank-Normalized OpenAI-ES + Adam + Automatic Difficulty Curriculum (ADC) + Soviet-vs-Ostheer Self-Play Arms Race with zero raw rollout disk storage.
  - [`coh2_live_dll.c`](coh2_sim_lab/coh2_live_dll.c) & [`live_bridge.py`](coh2_sim_lab/live_bridge.py): Exact 1:1 FOW-clean ctypes inference bridge from trained C11 weights to live `RelicCoH2.exe` (~`0.88s` command loop with 11 compiled native opcodes).
  - [`extract_coh2_maps.py`](coh2_sim_lab/extract_coh2_maps.py) & [`extract_coh2_units.py`](coh2_sim_lab/extract_coh2_units.py): Direct extractors from CoH2 `MPScenarios.sga` and unpacked `AttribArchive` RGD blueprints.
  - [`maps/`](coh2_sim_lab/maps): 5 extracted CoH2 multiplayer maps (`across_the_rhine_2v2`, `angoville`, `arnhem_checkpoint`, `crossing_in_the_woods`, `crossroads`).
- **`project/`**, **`combat_rebuild/`**, **`fresh_start_20261006_trial/`** — Reverse-engineered SCAR observer/executor transport, player-view verification, and native `RelicCoH2.exe` harness.
- **`AGENTS.md` & `docs/TERMINOLOGY.md`** — Project terminology and reporting standards.

## Quick Start

### 1. Build Trainer & Live Inference DLL (MinGW GCC / C11)

```powershell
gcc -O3 -march=native -std=c11 -Wall -Wextra -o coh2_sim_lab\coh2_trainer.exe coh2_sim_lab\coh2_trainer.c -lm
gcc -O3 -march=native -std=c11 -Wall -Wextra -shared -o coh2_sim_lab\coh2_live_infer.dll coh2_sim_lab\coh2_live_dll.c -lm
```

### 2. Download Weights from Hugging Face

```powershell
hf download rrnadesu/company-of-alphas-2 --local-dir coh2_sim_lab
```

### 3. Run Unit Tests, Benchmark & Evaluation

```powershell
pytest -q coh2_sim_lab\test_lab.py
.\coh2_sim_lab\coh2_trainer.exe --mode benchmark --threads 24
.\coh2_sim_lab\coh2_trainer.exe --mode eval --threads 24
```

### 4. Train Soviet / Ostheer LNN-MoE Models (Online, Zero Disk Bloat)

```powershell
.\coh2_sim_lab\coh2_trainer.exe --mode soviet --max-tier expert --pop 160 --max-gens 260 --threads 24
.\coh2_sim_lab\coh2_trainer.exe --mode german --max-tier expert --pop 160 --max-gens 260 --threads 24
```

## Current Milestones

### Headless Simulation Lab (v5.5, 40-game eval per tier)
- **Soviet LNN-MoE (`gen=405`)**: Easy `100%` | Standard `100%` | Hard `90.0%` (`100.0% @1.5s-LIVE`, `VK=3.2`) | Expert `27.5%–35.0%` (`VK=2.7–3.5`)
- **Ostheer LNN-MoE (`gen=85`)**: Easy `100%` | Standard `100%` | Hard `92.5%` (`VP +401`, `Upg=100%`) | Expert `30.0%` (ADC ramp `90%`)

### Verified Real `RelicCoH2.exe` Live Skirmish Matches
- **Soviet vs Built-in Easy AI (`enum 0`)**: **WIN `496–0`**
- **Soviet vs Built-in Standard AI (`enum 1`)**: **WIN `484–0`**
- **Soviet vs Built-in Hard AI (`enum 2`)**: v3 `gen=275` reached `99.8%` ACK at `0.888 gs/obs` (`4` vehicles killed, loss); v5.5+ T-34/76 & T-34/85 armor-tuned models queued for upcoming live Hard → Expert certification.
