> 术语修订（2026-10-22）：模型＝本项目神经网络模型；AI＝游戏内置AI；外置脚本称规则控制器，单位个体称兵模。历史状态仍属于原记录时间，不构成当前运行指令。完整约定：E:/work/Programming/Promoter_Game_training/docs/TERMINOLOGY.md

# COH2 连续训练交接

交接日期为 2026 年 10 月 4 日，所有时间均为北京时间。本文件供接手采集训练的开发者或 Codex 使用，说明正式入口、停机证据、训练数据约束和恢复方式。用户要求持续运行 8 路采集、每路请求 16 倍速，每个有效对局单独更新参数，不安排独立评估局。查看状态和生成报告不构成停止训练的授权。

## 当前运行入口

项目工作目录是 `E:\work\Programming\Promoter_Game_training`。实际模型、独立源码与游戏实例位于 F 盘，E 盘的 `runtime` 等目录包含链接。正式恢复分支为：

```text
F:\Programs\Promoter_Game_training\coh2training\runtime\infantry_hierarchy_20260928_01\continuous_eight_lane_training_20261004_0125
```

后文 `$Run` 均指此目录。Python 必须使用 `C:\Users\14108\.conda\envs\Promoter_COH2\python.exe`。不要改用系统 Python、其它项目的 Python 或旧 GUI 的训练环境。

正式入口的调用关系为：

```text
E:\work\Programming\Promoter_Game_training\Start_COH2_ContinuousTraining.ps1
  → $Run\Start_ContinuousTraining.ps1
  → $Run\continuous_supervisor.py
  → $Run\per_game_controller.py --run 或 --run --resume
  → $Run\source\tools\run_full_policy_live.py
  → $Run\source\tools\update_online_full_joint_policy.py
```

启动脚本幂等检查外层监督器；监督器有自己的文件锁，控制器另持有全局游戏与更新锁。现有监督器还在运行时，再次调用正式启动脚本只返回已有进程。监督器自动观察和恢复控制器意外退出，不会另开一套重复训练器。安全 guard 缺失且没有安全停止标记时，监督器会启动对应 guard。

## 停机时间与证据

旧分支为 `eight_lane_speed16_training_20261003_1730`。10 月 3 日 20:16:14.337，seed `1791031041` 记录最后一条失败 MOVE 决策的 wall_time，随后执行时未收到对应 SCAR ACK；此时间在查询和推理之前记录，不是独立测得的发送时刻。控制器在 20:16:19.775 归档首个 `ScarCommandError` 并按旧逻辑停止新增对局。没有独立的 `stop_at`，此时刻是故障记录时间。`state.json` 的自然收尾完成时间为 20:20:16.790，不能冒称独立测得的操作系统退出时间。

六局失败中，1041、1037 为具体 MOVE ACK 超时；当时观察状态仍在推进，不能一概说成引擎冻结。1040、1036、1038、1039 的实例 `user\warnings.log` 明确记录约 90 秒未渲染帧、`timeoutthread.cpp/111` 和错误码 `1129468744`，引擎自行退出。上层报告的 `exit code 0` 不代表正常终局。尚未证明渲染停滞的上游原因，也没有证据归因于 Steam。

旧分支在停止时完成 153 局，其中 152 局已训练，模型为第 400 版；seed `1791031042` 的 612 条有效样本尚未更新。恢复时已在独占锁下消费一次，将模型更新到第 401 版，并使旧分支的完成和更新计数均为 153。六个失败局共 1330 条残缺样本没有自然终局，不进入此次训练。

恢复基线 policy SHA256 为 `f2797d7fe99cd2beff65861cc0c0f68cffdd58999c08debb7c983c159ab081dc`；critic SHA256 为 `71843259dbe47a195bb73b49c746e82b43d36fce133cadc6ac3f718630e4cfe3`。运行后的最新版本以正式分支 `state.json` 为准。

`$Run\HANDOFF_COMPLETED.json` 绑定旧状态、153 个有效对局、六个失败局的清理和隔离证据及第 401 版模型。`$Run\parent_failure_native_logs` 保存了启动新游戏前的八份原生警告日志，避免实例日志被后续游戏覆盖。保留旧分支及全部失败输出。

## 训练与数据约束

- 8 个并行槽位，每路 `--speed 16`；这是请求的模拟速度，不保证墙钟吞吐恰好为 16 倍。
- 每波目标是 8 个有效完成的训练局。已证明完整清理的失败尝试被隔离，换新种子补局；失败尝试不推进模型版本。
- 每个有效终局分别进行一次累计 PPO 更新。消费凭据与 rollout SHA256 防止重复训练同一局。
- 策略 79 个参数张量、900844 个参数全部进入优化器且学习率为正；价值模型也训练。旧分支 153 份接受报告的优化器覆盖率均为 1，冻结张量为 0，critic 均有更新步数。
- 一局没有某类有效标签时，该类参数可能没有非零梯度。全部参数可训练不等于每局全部张量数值都改变；不要制造假梯度或假标签。
- 同波保存原行为模型，用于重建真实采样概率；训练模型每局更新。原行为快照不等于冻结训练参数。8 个有效局的最大行为版本滞后为 7，接纳检查不能绕过。
- 保留任务观察、施工任务查询、正常 `host_wait`、现有采样温度、奖励及 critic v2。没有独立评估局，不根据胜负把失败训练局丢弃。
- 不关闭用户其它游戏或 GPU 程序。新局准入门槛仍为 RAM 可用至少 12 GiB、显存可用至少 3072 MiB、F 盘可用至少 80 GiB；不足时保持等待。

## 工具调用入口

先定义以下变量；下面的检查命令均在 PowerShell 执行：

```powershell
$Py = 'C:\Users\14108\.conda\envs\Promoter_COH2\python.exe'
$Run = 'F:\Programs\Promoter_Game_training\coh2training\runtime\infantry_hierarchy_20260928_01\continuous_eight_lane_training_20261004_0125'
$Src = Join-Path $Run 'source'
```

| 用途 | 入口 | 调用与约束 |
| --- | --- | --- |
| 正式启动与恢复 | `E:\work\Programming\Promoter_Game_training\Start_COH2_ContinuousTraining.ps1` | `& 'E:\work\Programming\Promoter_Game_training\Start_COH2_ContinuousTraining.ps1'`。统一使用此入口，不另起直接 controller。 |
| 只读状态 | `E:\work\Programming\Promoter_Game_training\tools\Get_COH2_Training_Status.ps1` | `& 'E:\work\Programming\Promoter_Game_training\tools\Get_COH2_Training_Status.ps1'`，调用 `$Run\inspect_status.py`，同时核 PID 与创建时间。 |
| 持续进程监督 | `$Run\continuous_supervisor.py` | 正式脚本内部调用，监督器状态在 `SUPERVISOR_STATUS.json`。不要另起第二个。 |
| 对局和更新控制 | `$Run\per_game_controller.py` | 内部使用 `--run` 或 `--run --resume`；不带 `--run` 只校验冻结清单。无 `--max-waves`。 |
| 原生策略采样 | `$Src\tools\run_full_policy_live.py` | 控制器调用，参数保存在每局 `state.active[*].command`。仅查看接口可用 `& $Py -B (Join-Path $Src 'tools\run_full_policy_live.py') --help`。 |
| 单局 PPO 更新 | `$Src\tools\update_online_full_joint_policy.py` | 控制器串行调用；`--checkpoint` 是累计训练模型，`--behavior-checkpoint` 是该局原行为模型。不得手动重放已消费命令。 |
| 历史 AI 对局采集 | `$Src\tools\collect_spectator_batch.py` | 会启动原生游戏，不是只读工具。当前 8 路运行时不要另开争用实例。参数以 `--help` 为准。 |
| AI 对局汇总 | `$Src\tools\aggregate_collection_batch.py` | `--batch-root <采集目录> --out-root <新目录> --observer-bucket 4`；阵营与 owner 身份必须核对。 |
| 行为模仿缓存 | `$Src\tools\prepare_bound_policy_cache.py` | `--manifest <manifest.json> --out <新缓存目录> --full-parameters`；缺乏可靠参数标签时仍会 mask。 |
| 通用行为模仿训练 | `$Src\tools\train_bound_policy.py` | `--cache <index.json> --out <新模型目录>`。没有 `--checkpoint`，从新模型初始化，不能冒充接续当前模型。 |
| 四本与施工分析 | `two_lane_tier4_training_20261003_1412\analyze_tier4_efficiency.py` | 用 `--root $Run --output <独立报告> --limit N`；分析最早 N 个已接受更新的对局，不能把 `--limit 0` 当全量。 |
| 全局鼠标安全 guard | `F:\Programs\Promoter_Game_training\coh2training\runtime\combat_priority_cycle_20260925_01\coh2_mouse_safety_watchdog_v10.py` | 监督器检查既有 guard 后按需恢复；不能重复启动或清除安全停止文件。 |
| 私有安全 guard | `F:\Programs\Promoter_Game_training\coh2training\runtime\infantry_hierarchy_20260928_01\engineer_live_20260929\watchdog.py` | 覆盖全部八个实例；由监督器检查，不使用旧训练器替代。 |
| 实例验证与准入 | `$Run\run_training_recovered.py` | 是控制器内部 helper，包含实例、资源、锁、清理和安全逻辑；不要运行它的旧独立训练 main。 |
| 一次性基线准备 | `$Run\prepare_run.py` | 已完成后不能重复运行或重新写清单。 |
| 一次性交接补更新 | `$Run\complete_parent_handoff.py` | 已完成 seed1042 补更新，不能再消费。只查看 `HANDOFF_COMPLETED.json`。 |

updater 的 `--help` 首句仍有旧“只更新行为头”文案。实际全参分派应以 `joint_config.json`、`coh2-end-to-end-joint-ppo-v1` 契约、优化器覆盖率和参数摘要为准。

## 运行检查

只读状态入口在尚未启动时也可使用。下面的详细文件检查应在首次产生 `state.json` 和日志后执行；不能将准备阶段文件缺失误报为运行故障。

```powershell
& $Py -B (Join-Path $Run 'inspect_status.py')
$State = Get-Content -LiteralPath (Join-Path $Run 'state.json') -Raw | ConvertFrom-Json
$State | Select-Object status,phase,iteration,wave,completed_games,updated_games,max_parallel,resource_snapshot | ConvertTo-Json -Depth 4
Get-Content -LiteralPath (Join-Path $Run 'events.jsonl') -Tail 20
Get-Content -LiteralPath (Join-Path $Run 'controller.stderr.log') -Tail 30
Get-Content -LiteralPath (Join-Path $Run 'supervisor.events.jsonl') -Tail 20
Get-FileHash -LiteralPath $State.model,$State.critic -Algorithm SHA256
nvidia-smi --query-gpu=name,memory.total,memory.free,memory.used,utilization.gpu --format=csv
Get-CimInstance Win32_OperatingSystem | Select-Object TotalVisibleMemorySize,FreePhysicalMemory
```

`state.json` 是当前采集、参数版本和待更新队列的真源；`progress.json` 是摘要别名，可能滞后。PID 必须结合创建时间和完整命令核对，不能仅看到 Python 或游戏进程就宣布当前链运行。`SUPERVISOR_STATUS.json` 表示外层监督状态，`STARTUP_WAITING.json` 保存启动等待原因；文件可能保留历史原因，应结合时间戳与当前状态阅读。

训练产物在 `$Run\updates\game_<序号>_seed_<种子>`，每局有 `policy.pt`、`critic.pt`、`update_report.json` 和同级 `.consumption.json`。接纳证据至少包括独立 episode、原行为与累计模型 SHA、rollout SHA、正学习率、覆盖率 1、冻结张量 0、模型与 critic 版本绑定。不要只依据文件存在宣布更新成功。

## 故障恢复

已完整清理的原生失败由控制器记录隔离材料，退避后换新 seed 补足本波八个有效局，不再触发整套采集永久停止。资源不足、guard 缺失或安全停止、清理不明、learner 产物或消费 journal 不一致会形成可见等待状态。等待期间保留控制器及所有证据，不能靠删除标记、重复 optimizer 或伪造终局来“恢复”。

监督器消失或系统重启后，调用正式启动脚本。它检查已有进程并由控制器 `--resume` 核对冻结清单、消费记录和原进程身份；仍在执行的既有 runner 或 learner 只接管观察，不重复启动。若某份已占用消费凭据的产物不完整，必须查明原因并完成可验证修复，不能删除消费凭据后重训同一局。

Codex 心跳自动化 `coh2-5` 每五分钟回查当前唯一分支及进程身份，可恢复缺失的外层监督器并处理持续故障。正常运行、已自动补局或资源等待不变时保持安静。旧 `coh2-4` 只负责两局四本回查，已完成并暂停；不能复活旧分支或旧自动化替代当前链。

## 历史数据与四本分析

截至恢复前接受的 153 局，报告汇总的四本完成为 0、重装甲出现为 0；两局轻装甲均为 M3A1 侦察车，不能称为坦克。30 局曾观察到燃油至少 100，但不证明同一决策同时满足人力与三本前置。上述是接受报告的聚合，没有据此宣称战力或四本效率改善。

四本分析必须分开记录提交、实际正施工进度、实际完工和坦克入场；燃油足够或命令收到 ACK 均不等于建筑完成。以下命令只写分析报告，不控制训练；当前 `--limit 10` 是最早十局：

```powershell
$T4 = 'F:\Programs\Promoter_Game_training\coh2training\runtime\infantry_hierarchy_20260928_01\two_lane_tier4_training_20261003_1412\analyze_tier4_efficiency.py'
& $Py -B $T4 --root $Run --output 'E:\work\Programming\Promoter_Game_training\_tmp\T4_continuous_snapshot.json' --limit 10
```

不要对新分支使用 `--wait-first-two`，它硬绑定旧种子 1791030882 和 1791030883。近期历史 `ai_observer_tier4_relearn_20261002_1350\train_all_BC.py` 是只更新 opcode 79 的一次性计划，绑定旧边界和输出，不能重跑并接管当前模型；`activate_BC_evaluation.py` 也不是当前持续训练入口。模型重新学习、范本生成和真正应用于训练需分别查对应消费凭据与更新报告。

## 文件保护和退出约束

查看状态时不创建 `STOP_AFTER_MATCH`，不执行 `Stop-Process`，不重启正在正常运行的 controller 或 guard。该停止标记只为后续明确的用户停止授权保留；即使显式停止，控制器也应完成已接纳有效对局的待更新队列后才退出。

`E:\work\Programming\Promoter_Game_training\Start_Coh2Train_Current.ps1` 指向 2026 年 9 月 23 日的 v0.3.37 GUI，其“开始训练”使用旧 `run_online_training.py` 链。不要通过旧 GUI 的开始、停止或重置功能管理当前八路训练。

`manifest_recovered.json` 绑定全部独立源码及启动输入。它固定的是运行代码与溯源输入，不是冻结可训练参数。不要原地修改正在运行的清单、源文件或模型；必要修复应保留证据，建立明确继承分支，处理所有有效待更新局，再切换唯一正式入口和自动化目标。

## Codex 工具调用方式

本地只读检查和命令执行通过 `functions.exec` 内的 `tools.exec_command`，PowerShell 的 `workdir` 使用项目 E 盘目录；编辑文档或修复文件用 `tools.apply_patch`。启动背景进程统一使用 `Start-Process -WindowStyle Hidden`，避免弹出窗口扰动其它程序。

独立审计可通过 `collaboration.followup_task` 或 `spawn_agent` 分配，但这些协作工具必须直接调用，不能写进 `functions.exec`。自动化管理用 `tools.mcp__codex_app__automation_update`，修改现有回查时保留正确 ID 与其它字段，不手写 Codex 自动化 TOML。打开本交接文件用 `tools.mcp__codex_app__open_in_codex` 的 `target.type='file'`；打开文件不等于已检查训练状态。

接手后先运行只读状态入口，核对正式分支与真实进程。没有用户明确暂停授权时，保持持续采集和故障恢复；不要把文档阅读、诊断、分析报告或一轮完成误当成停机条件。

## 本次交接验收

20 项独立 CPU 生命周期测试已通过，覆盖失败补局、单局更新、资源与安全等待、未知清理、停止后补待更新局及进程恢复去重。213 个训练源码文件与旧八路分支逐字节一致；本次改变运行生命周期和外层监督，不改变训练架构、奖励或采样配置。

10 月 4 日 01:45:44，正式外层监督器已启动。已实际核对监督器 PID 57600 与控制器 PID 22068 的创建时间和命令；首个新游戏 seed1791031043 的 runner 与 native 身份通过，guard 已看到该 native。启动基线为第 401 版，八个槽位逐路准入。PID 和活动局数是本次快照，接手时必须重新运行只读入口；不能将该快照当作永久实时状态。
