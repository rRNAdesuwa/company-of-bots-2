# 从对局到更新 · Unified 1v1 V2

本文描述公开版的训练入口、原生计算和验证方法。命令均从源码或运行包根目录执行。实机前先读 [AGENTS.md](../AGENTS.md)、[逆向与数据管线详解](COH2_REVERSE_ENGINEERING_AND_DATA.md) 和 [MIT License](../LICENSE)。

## 一帧数据如何流动

1. **组局。** `run.py` 读取计划，按八图池、阵营和种子产生 RosterV1 请求。每个工作进程在独立的临时目录、桌面及用户副本中运行。对手是内置专家 AI。实际槽位、阵营、资源、迷雾和难度必须从引擎回读。
2. **观测。** `session.scar`、`rl_gym_ext.scar`、`hook/p5/seat.scar` 与 V2 的 SCAR 片段组合为局内脚本。读入可见目标、资源和单位状态。`safety.py` 在实机组合前验证私有记录、指挥官、地雷和规则包，启动前再检查游戏进程。
3. **决策。** `native/gym_engine.h` 和 `coh2_sim_lab/coh2_lnn_moe.h` 在本地调用循环主干。宏观、微操和点位计算共享同一个 U1V2 检查点。`decision.inc` 对可用战术动作打分。主干 97,961 个参数，加上 24 行 × 184 列，合计 102,377。头部 16 字节，载荷为小端 float32，总计 409,524 字节。
4. **执行与结算。** `commerce.scar`、`ledger.scar`、`service.scar` 等处理合法性、资源锁和回读。分开统计机会、选择、下发、生效、拒绝和中断。只有 `status=2` 计入生效。付款、抵达、建成等条件取决于动作类型。
5. **验证与更新。** `episodes.py` 交叉检查日志、进程、轨迹头和动作计数，调用 `joint_ppo.exe --verify` 检查采样身份。`ppo.cpp` 计算循环前向、反向梯度、Adam、KL 和必要的回退。拒绝的命令仍是策略结果。非法或损坏的局次单独记录，不能只丢掉失败局。
6. **并行解说。** `duplex_live.c` 从共享队列读取事件，`mja_duplex.h` 推进每小队的持续状态。影子模块不向 V2 写回命令，详见[中文全双工模块](../coh2_native_multimodal/README.md)。

## 配置与接口

| 文件 | 维护内容 |
| --- | --- |
| [roster.json](../coh2_native_gym/config/roster.json) | 地图标识、引擎场景、容量、阵营、对手与别名。地图顺序决定轨迹索引 |
| [units.json](../coh2_native_gym/config/units.json) | 单位和实体的角色、装甲与车辆分类，供 SCAR 构建使用 |
| [commanders.json](../coh2_native_gym/config/commanders.json) | 5575、6117 对应技能、指挥点、执行对象、工兵与地雷、资源价格、评测限制 |
| [policy.json](../coh2_native_gym/config/policy.json) | 固定动作编号、中文名称、初始概率、系数、V1 代数和 SHA-256 |
| [training.json](../coh2_native_gym/config/training.json) | 种子、对手比例、采样温度、预算、并发上限和锚点 KL |
| [runtime.json](../coh2_native_gym/config/runtime.json) · [display.json](../coh2_native_gym/config/display.json) | 运行路径、演示权重、显示参数。所有默认路径以安装位置解析 |
| [architecture.json](../coh2_native_multimodal/architecture.json) | MJA4 的维度、话轮状态、种子、训练阶段与相对路径 |

C/C++ 的结构体、SCAR 的动作编号和磁盘布局构成固定协议。变更它们需要同步迁移读写端和权重。命令行覆盖运行参数，不能通过编辑配置取消授权条件。权重校验与旧格式迁移使用 NumPy 的连续数组操作，二进制读写、反向传播和逐帧推理保留在原生层。

## 从源码构建

推荐 Windows 10/11 x64、CPython 3.12 x64、Visual Studio 2022 的 MSVC x64 与 Windows SDK、CMake 3.20+。多模态原生测试另需含 `gcc` 和 `g++` 的 MinGW-w64。选择安装包路径时无需本节的编译器。

```powershell
git clone https://github.com/rRNAdesuwa/company-of-bots-2.git
Set-Location company-of-bots-2
python -m pip install -r requirements-dev.txt
$entry = "coh2_native_gym\hook\unified_1v1_v2"
powershell.exe -NoProfile -ExecutionPolicy Bypass -File "$entry\build.ps1" -Python (Get-Command python).Source -Jobs 2
if ($LASTEXITCODE) { throw "原生构建或 CTest 失败" }
gcc -O3 -std=c11 -ffp-contract=off -s -shared -o coh2_native_gym\duplex_live.dll coh2_native_gym\duplex_live.c -lm
if ($LASTEXITCODE) { throw "MJA4 动态库编译失败" }
python -B -m pytest -q
```

选择独立的源码目录执行构建。两套 CMake 目标共享 `native/`，全屏版通过 `COH2_GYM_VISIBLE_DUEL` 区分。只在各自的 `hook/build/` 子目录生成 DLL、哈希、原生程序和四个 `u_*.py` 适配模块。预编译包仅保留一份共享适配模块和一个 PPO 程序。每套 CTest 检查原生策略、苏军梯度、东德梯度。固定输入在 `offline/` 生成，不依赖用户权重或游戏，禁止将它们作为训练锚点。

## 从计划到评测

### 1. 区分数据来源

**AI 示范采集**是独立的数据来源。V2 的在线 PPO 使用当前模型自己产生的轨迹。规则控制器验证可以证明执行条件，不能算作模型战绩。多模态的历史轨迹划分由 `episodes.json` 记录，公开仓库不附带原始对局。

**模型训练**从 V1 锚点初始化。原始 160 列保留，增加战术特征和新动作行。`policy.py` 校验 V1 文件头、代数、浮点数和固定摘要。东德可直接使用 `weights/best/german_v1_showcase.bin`。苏军训练需要另备 `COH2_V1_PARENTS` 下的 `round_0048/soviet.bin`，其原始 V1 文件未列入精简权重包。苏军 V2 推理无需该文件。双阵营训练必须同时满足两侧锚点条件。

### 2. 离线查看计划

先按[部署手册](../AGENTS.md)获取权重并校验。以下命令只读检查点和输出 JSON。

```powershell
$entry = "coh2_native_gym\hook\unified_1v1_v2"
$opts = @("--seed","52","--only-faction","german","--resume-german","weights\best\german_v2_r258_aligned.bin","--reset-optimizer","--german-soviet-games","16","--backbone-anchor-kl","0.04","--eval-west")
python -B "$entry\run.py" --plan @opts
```

`through_round` 记录档案覆盖的最后一轮。网络代数与日程轮次可能不同。R258 计划从第 259 轮开始，东德单边每轮 20 局，16 局对苏军，其余均分美军、英军。双边默认每阵营 10 局。指定 `--reset-optimizer` 时生成与当前代数对应的零步 Adam 状态。恢复已有本地优化器时去掉此开关，校验同名 `.json` 和 `.opt` 的代数、长度和哈希。

### 3. 受控实机训练

确认获得明确授权，按 [实机准备](../AGENTS.md#实机准备)完成本机检查，停止于任何未满足的条件。不得终止现有游戏进程。以下三行分别是不同任务的入口，按需单独执行。`--smoke` 和 `--health` 使用双边锚点。只具备东德锚点时使用前述单边计划。

```powershell
$env:COH2_V2_MAX_WORKERS = "2"
python -B "$entry\run.py" --live --smoke
python -B "$entry\run.py" --live --health
python -B -u "$entry\run.py" --live --overnight @opts
```

`--smoke` 检查真实组局、隔离与证据，`--health` 进行一轮 4+4 局和原生更新。`--overnight` 默认总预算 36,000 秒。可用 `--max-rounds 1 --eval-latest` 限制为一轮再测最新子代。总锚点 KL 示例为 0.04，单步上限维持 0.01。先检查内存与磁盘余量，再按资源设定并发。训练与无头评测均禁存录像，轨迹消费后仅回收本次私有临时文件。

### 4. 模型对战 AI 测试

默认根据实际生成过训练局的候选检查点评分，不把尚未出场的子代计作优胜者。`--eval-latest` 指定最新代。评测关闭探索，主对手的八张地图各有基线和候选一局。`--eval-west` 另增加美英各一对，单独统计。

结果位于 `coh2_native_gym/hook/build/unified_1v1_v2/runs/<批次>/`。用 `start.json` 检查输入与版本，用每轮 `complete.json` 和对应阵营元数据检查更新与回退，最后从 `summary.json` 的 `evaluation` 核对候选、基线、完整性、胜负和动作回读。只看实际完成的候选局，不能将基线场次并入候选分母。

## 结果与边界

`bridgeB` 只允许通过本机记录核对的研究轨道。原生指挥官选择、服务器所有权与全部战报加成的等价性不能由本地回执证明。重机枪和突击炮穿甲、T-70 伤害、铁拳实际费用及 SU-76 生产时间仍有未核实项。固定策略种子也不保证引擎世界种子相同。发布页的历史评测与离线构建验证分开报告。
