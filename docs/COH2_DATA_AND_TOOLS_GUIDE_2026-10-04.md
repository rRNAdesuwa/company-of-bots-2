> 术语修订（2026-10-22）：模型＝本项目神经网络模型；AI＝游戏内置AI；外置脚本称规则控制器，单位个体称兵模。历史状态仍属于原记录时间，不构成当前运行指令。完整约定：E:/work/Programming/Promoter_Game_training/docs/TERMINOLOGY.md

# COH2 数据与工具指引

本文件记录 2026 年 10 月 4 日核验的入口、参数和产物。项目目录为 `E:\work\Programming\Promoter_Game_training`；游戏、训练源码和模型实际保存在 F 盘。本文不执行训练切换。

## 正式运行目录

```powershell
$Py = 'C:\Users\14108\.conda\envs\Promoter_COH2\python.exe'
$Run = 'F:\Programs\Promoter_Game_training\coh2training\runtime\infantry_hierarchy_20260928_01\continuous_eight_lane_training_20261004_0125'
$Src = Join-Path $Run 'source'
$Reports = Join-Path $Run 'reports'
```

正式链为 `Start_ContinuousTraining.ps1 → continuous_supervisor.py → per_game_controller.py → run_full_policy_live.py / update_online_full_joint_policy.py`。8 个槽位、请求速度 16、每个有效终局分别更新一次、全参数可训练、无独立评估，均由正式分支绑定。单波行为版本最大滞后为 7。RAM 12 GiB、显存 3072 MiB、磁盘 80 GiB 是新局准入门槛；资源等待也由这条链处理。

## 状态、恢复与原始证据

| 用途 | 入口或产物 | 是否改变运行 |
| --- | --- | --- |
| 只读状态 | [Get_COH2_Training_Status.ps1](E:/work/Programming/Promoter_Game_training/tools/Get_COH2_Training_Status.ps1) | 否；输出正式分支、PID 和创建时间、活动局与 learner、等待原因、模型版本。 |
| 正式幂等启动和恢复 | [Start_COH2_ContinuousTraining.ps1](E:/work/Programming/Promoter_Game_training/Start_COH2_ContinuousTraining.ps1) | 已有监督器时返回已有进程；缺失时调用正式分支启动脚本恢复。 |
| 直接状态入口 | `$Run\inspect_status.py` | 否；无业务参数，不带参数运行即可。 |
| 外层监督器 | `$Run\continuous_supervisor.py --run` | 内部入口，由启动脚本管理，不是另一套采集器。 |
| 对局控制器 | `$Run\per_game_controller.py --run` 或 `--run --resume` | 内部入口；监督器根据保存状态选择。没有 `--max-waves`、`--parallel` 或 `--speed` 参数。 |
| 当前状态真源 | `$Run\state.json` | 文件读取不改变运行；`progress.json` 只是可能滞后的别名。 |
| 监督器与启动等待 | `$Run\SUPERVISOR_STATUS.json`、`STARTUP_WAITING.json` | 只读；结合文件时间与当前真实进程身份。 |
| 生命周期和故障 | `$Run\events.jsonl`、`supervisor.events.jsonl`、`controller.stderr.log`、`supervisor.stderr.log` | 只读；原生失败与实际自然终局分别记录。 |
| 接纳及独立更新 | `$Run\updates\game_<序号>_seed_<种子>` 与同级 `.consumption.json` | 保存模型、critic、报告与 rollout 消费凭据。 |
| 旧分支移交 | `$Run\HANDOFF_COMPLETED.json` | 绑定旧八路 153 个有效更新和六个失败局隔离证据。 |

```powershell
& 'E:\work\Programming\Promoter_Game_training\tools\Get_COH2_Training_Status.ps1'

# 同一个只读入口，也可直接调用
& $Py -B (Join-Path $Run 'inspect_status.py')

# 幂等恢复入口
& 'E:\work\Programming\Promoter_Game_training\Start_COH2_ContinuousTraining.ps1'
```

当前持续训练约束包含不关闭其它程序、不创建停止标记、不复活旧 controller 或 GUI 链、不重复消费 rollout。冻结清单校验训练源码与输入；它不冻结可训练模型参数。原始失败局、旧版本和消费账本均保留。

## 最近 200 局数据入口

固定快照：[LATEST200_SNAPSHOT.json](F:/Programs/Promoter_Game_training/coh2training/runtime/infantry_hierarchy_20260928_01/continuous_eight_lane_training_20261004_0125/reports/LATEST200_SNAPSHOT.json)。截止时间为北京时间 **2026 年 10 月 4 日 02:13:28.614739**。它保存五个分支当时的状态与消费记录；生成报告不会重新挑选后续新增对局。

只读分析器：[analyze_latest200_games.py](F:/Programs/Promoter_Game_training/coh2training/runtime/infantry_hierarchy_20260928_01/continuous_eight_lane_training_20261004_0125/reports/analyze_latest200_games.py)。实际参数为 `--snapshot`、`--output`、`--limit`，均有默认值。不带参数重建该固定快照的最近 200 局。分析器只读取原始记录、写独立分析报告，没有训练、游戏启动或停止接口。

```powershell
& $Py -B (Join-Path $Reports 'analyze_latest200_games.py') --help

& $Py -B (Join-Path $Reports 'analyze_latest200_games.py') `
  --snapshot (Join-Path $Reports 'LATEST200_SNAPSHOT.json') `
  --output (Join-Path $Reports 'LATEST200_GAMES.json') `
  --limit 200
```

完整表：[COH2_RECENT_200_GAMES_2026-10-04.md](E:/work/Programming/Promoter_Game_training/docs/COH2_RECENT_200_GAMES_2026-10-04.md)。结构化数据：[LATEST200_GAMES.json](F:/Programs/Promoter_Game_training/coh2training/runtime/infantry_hierarchy_20260928_01/continuous_eight_lane_training_20261004_0125/reports/LATEST200_GAMES.json)。

表格渲染器为 `$Reports\render_latest200_games.py`，实际参数是 `--input`、`--reward-audit`、`--output`、`--markdown`，均有默认值。它读取上述分析结果和独立比分/奖励核验结果，输出精简 JSON 与完整 200 行 Markdown，不重新读取训练状态，也不启动游戏或训练。

```powershell
& $Py -B (Join-Path $Reports 'render_latest200_games.py') --help

& $Py -B (Join-Path $Reports 'render_latest200_games.py') `
  --input (Join-Path $Reports 'LATEST200_GAMES.json') `
  --reward-audit (Join-Path $Reports 'LATEST200_REWARD_SCORE_AUDIT_20261004.json') `
  --output (Join-Path $Reports 'LATEST200_SUMMARY.json') `
  --markdown 'E:\work\Programming\Promoter_Game_training\docs\COH2_RECENT_200_GAMES_2026-10-04.md'
```

选取的是截止快照内最近 200 个**有效自然终局且已接受参数更新**的 episode，按原始报告完成时间排序并去重。进行中、有效但尚未接受更新、无终局的中断轨迹不进入该表。报告完成时间不冒充精确终局或操作系统退出时间。

| 表中指标 | 原始来源与统计口径 |
| --- | --- |
| 行为版本、更新版本 | 控制器 state、消费凭据和 update_report；每个有效局分别绑定采样模型与更新结果。 |
| 交战窗口 | 原生可验证交战事件及已存在的窗口统计；不是去重后的独立战斗次数。未记录独立次数时保留空值。 |
| 交换记录 | 原生击杀查询与己方实体 HP0 记录；终局才出现的 HP0 单列待定，有限采样下不冒称完整精确交换比。 |
| 四本 | 实际施工进度或建筑完成证据；提交科技指令、收到 ACK 或资源足够不等于完工。 |
| 装甲 | 己方实际车辆实体及 blueprint；M3A1 侦察车与重装甲分列。 |
| 最大占点、VP | states 中归属峰值，分别保留进行中与包含终局快照的峰值；总占点包含 VP。 |
| 终局人力、弹药、燃料 | terminal state 的 `resources.manpower`、`munition`、`fuel`。 |
| 终局人口占用与上限 | terminal state 的 `population` / `population_cap`，与人力资源分别显示。 |
| 最后终局前资源 | 最近一次非 terminal 快照，另存其 tick、游戏秒、行号；不替代缺失的终局资源。 |
| 终局比分 | 原生终局 `score`，按我方与敌方身份核对。 |
| 训练奖励总分 | immutable `online_rollout.json` 的 `reward_total`，与每步奖励之和交叉核对；它不是终局 VP 比分。 |
| 可复核证据 | 每局保留 report、rollout、states、events、actions、update_report、消费凭据、模型及 replay 的绝对路径和 SHA256。 |

地图原始记录和阵营身份以各局证据为准，缺失数据写空值；0 表示已观察到零，不表示缺失。本批 160 局有真正的终局资源和人口，40 局原始 terminal 资源缺失；200 局均有最后终局前快照，分别列出，不把终局前值填成终局值。这 200 局的有效奖励配置相同；两种历史训练配置仅部分学习率不同。

## 采集、范本转换与训练工具

以下为正式分支 `source\tools` 中的真实工具。`--help` 只展示接口；正式采集和训练调用会启动原生进程或写模型，不属于只读检查。

| 工具 | 用途与真实接口 |
| --- | --- |
| `run_full_policy_live.py` | 正式采样 runner；完整命令保存在 `state.active[*].command`，由控制器管理实例、行为模型和原始输出。 |
| `update_online_full_joint_policy.py` | `--checkpoint --behavior-checkpoint --max-policy-lag {0..7} --critic --rollouts --training-config --joint-config --out --device {cuda,cpu}`；写 policy、critic 和 update_report。当前 joint schema 调用端到端全参数 learner；帮助开头的旧“only heads”描述已过时。 |
| `collect_spectator_batch.py` | `--count N --map across_the_rhine_2v2 --speed 16 --tickets 50 --batch-root OUTPUT --export-replay --require-pure-observation`；实际启动原生 AI 游戏并写 states、events、replay，不更新模型。 |
| `aggregate_collection_batch.py` | `--batch-root RAW --out-root DATA --observer-bucket 4`；汇总、绑定阵营命令、生成 provisional manifest 和数据划分，不更新模型。 |
| `audit_collection_dataset.py` | `RAW --out AUDIT.json [--manifest DATA/manifest.json]`；只读批次原件、写数据审计报告。 |
| `prepare_bound_policy_cache.py` | `--manifest DATA/manifest.json --out CACHE --full-parameters`；写 `CACHE/index.json` 和逐局 npz，缺乏有效证据的参数标签仍被 mask，不更新模型。 |
| `train_bound_policy.py` | `--cache CACHE/index.json --out BC --epochs 6 --batch-size 384 --device cuda`；真实优化诊断 BC，并包含离线 validation/frozen_test；没有 `--checkpoint`，不是当前 PPO 模型的接续入口，也不是当前完整任务头策略。 |
| `train_imitation.py` | `--manifest MANIFEST --epochs 8 --out-root OUT --log-root LOG --device cuda`；默认 LargeRts 架构，`--diagnostic-bound-baseline` 才选 compact 诊断基线。真实更新权重，包含离线验证，没有 `--no-eval` 参数。 |
| 旧两路 `analyze_tier4_efficiency.py` | 离线四本施工分析；`--root --output --limit`。它的 limit 取最早的 accepted 对局，不是最近 N 局；`--wait-first-two` 绑定旧两个 seed，不适用于当前最近 200 局。 |

```powershell
& $Py -B (Join-Path $Src 'tools\collect_spectator_batch.py') --help
& $Py -B (Join-Path $Src 'tools\aggregate_collection_batch.py') --help
& $Py -B (Join-Path $Src 'tools\audit_collection_dataset.py') --help
& $Py -B (Join-Path $Src 'tools\prepare_bound_policy_cache.py') --help
& $Py -B (Join-Path $Src 'tools\train_bound_policy.py') --help
& $Py -B (Join-Path $Src 'tools\train_imitation.py') --help
& $Py -B (Join-Path $Src 'tools\update_online_full_joint_policy.py') --help
```

`train_imitation.py --dry-run` 仍执行两个训练 batch、反向传播和 optimizer.step，并非只读校验。PPO updater 自身也不管理正式分支的消费去重；一次消费由 controller 和 `.consumption.json` 保证。

正式训练控制、原生游戏实例和消费账本由当前唯一链管理。这些工具名不构成另开原生采集器、手动重训已消费 rollout 或运行独立评估的入口授权。

## 已保存模型与旧入口身份

模型文件核验结果：[ROLLBACK_CANDIDATES_20261004.json](F:/Programs/Promoter_Game_training/coh2training/runtime/infantry_hierarchy_20260928_01/continuous_eight_lane_training_20261004_0125/reports/ROLLBACK_CANDIDATES_20261004.json)。它记录选定 checkpoint 的完整路径、SHA256、策略与 critic 配对、架构和有限性检查。恢复存档权重与恢复进程/RNG/优化器状态是不同范围；报告记录的 checkpoint 未保存 Adam optimizer state，当前 learner 本身每局新建 Adam。

第 221 版原始策略配旧 Tanh critic；后来兼容 v2 的 critic 是另建网络并拟合历史目标，不能称为原始价值网络回滚。第 236、246、248、401 版等保留与当前 v2 结构兼容的同期策略和价值模型。这里只描述保存状态，不判断版本优劣，也不执行回滚。

`Start_Coh2Train_Current.ps1` 属于 9 月 23 日旧 GUI；`activate_BC_evaluation.py` 属于旧 BC 评估链；`complete_parent_handoff.py` 已完成旧 pending episode 的一次性交接更新；这些均不是当前正式训练启动入口。

更完整的故障、guard、锁和冻结继承说明：[COH2_CONTINUOUS_TRAINING_HANDOFF_2026-10-04.md](E:/work/Programming/Promoter_Game_training/docs/COH2_CONTINUOUS_TRAINING_HANDOFF_2026-10-04.md)。

## Codex 工具调用入口

| 入口 | 调用方式和范围 |
| --- | --- |
| PowerShell 命令 | `functions.exec` 中调用 `tools.exec_command({cmd: ..., workdir: 'E:\\work\\Programming\\Promoter_Game_training'})`；上文 CLI 使用指定 Conda Python。 |
| 文件编辑 | `functions.exec` 中调用 `tools.apply_patch`；本次只写派生分析脚本和文档。 |
| 打开文档 | `tools.mcp__codex_app__open_in_codex({target:{type:'file',path:'绝对路径'}})`；只打开应用文件面板。 |
| 持续回查 | `tools.mcp__codex_app__automation_update`；现有 `coh2-5` 为 ACTIVE，目标是本文唯一正式运行目录，正常运行保持安静。 |
| 审计代理协作 | 直接调用 `collaboration.followup_task` / `send_message` / `list_agents`；不能放进 `functions.exec`。 |

本次状态读取、统计生成、文件打开均不影响正式采集进程。旧 GUI 的开始、停止或重置没有接管当前正式链。
