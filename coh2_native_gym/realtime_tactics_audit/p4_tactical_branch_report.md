# P4 统一战术分支与真引擎 PPO 验收

2026-12-16，JST。**训练链路通过。** 两份 97,961 参数冠军只读。原训练 DLL、V4 和原生优化器保持原状。每方战术分支经历对专家 AI、自博弈、4+2+2 混合批次三次更新，能从上轮权重与 Adam 状态继续训练。未启动长训，未把冒烟权重提升为冠军。

**零差异的适用范围**是关闭分支时的固定输入回归。分支开启、初始权重、关闭探索时，额外实机双槽核验共 78/78 次保留主干原计划。开启分支还会收紧专家 AI 对局的视野边界。不能据此保证重新启动的两个世界逐帧相同。六次更新都降低了各自批内目标函数，尚无跨批收敛、胜率非劣或无效反甲暴露减少的统计证据。

## 1. 对局账目

|项目|实测|统计边界|
|---|---|---|
|AI 示范采集|0 局|无示范训练|
|模型训练|14 局，20 席，447 个有效候选决策，6 次分阵营 PPO 更新|每席只优化自己的战术头。8 局对专家 AI，6 局自博弈|
|模型对战 AI 测试|独立冻结评测 0 局|下列专家 AI 胜负全部来自探索训练对局，不能拿来发布胜率|
|冻结自博弈核验|2 局，4 席|一局保留采样查账，一局关闭探索查热启动。均未更新权重|

共启动 16 个离线世界，每局单独进程，私有桌面、窗口化、禁止渲染和声音、标准战争迷雾、固定出生、500 VP、标准初始资源、`FASTSIM_ACTIVE burst=8`。模型槽燃油速率 4.00，资源倍率 1.0。专家 AI 保留游戏原生收入规则。东德对专家 AI 使用双槽 1v1。逐局核对 `DUEL_ROSTER`、人类席位与阵营、己方内置 AI 关闭、对方 `isAI=true aiEnabled=true reqDiff=3 actualDiff=3` 和 `SLOT_RATES`。自博弈核对两席均关闭内置 AI、起始互不可见、两边票数、时间、胜负与 V4 公共奖励互反。V4 的 4 是自博弈来源标签，专家 AI 是 3。

|批次|对局与自然胜负|采样温度|苏军决策|东德决策|
|---|---|---:|---:|---:|
|[苏军](p4/soviet/batch_00001/experts.json)、[东德](p4/german/batch_00001/experts.json) 对专家 AI|各 2 局，各 1 胜 1 负。地图 Across the Rhine、Angoville|12|82|46|
|[双槽自博弈](p4/selfplay/batch_00001/pairs.json)|2 局，各胜 1 局|8|20|26|
|[混合自博弈](p4/mixed/batch_00001/pairs.json) 与 [混合专家对局](p4/mixed/batch_00001/experts.json)|4 局自博弈各胜 2 局。苏军对专家 AI 0/2，东德 1/2。8 个工作进程退出码全为 0|6|151|122|
|[核账复测](p4/funds/batch_00001/pairs.json)|同图同席位，训练关闭|6|26|18|
|[初始热启动](p4/warm/batch_00001/pairs.json)|确定性自博弈，苏军 184 比 0。倒车、避甲、施工分别有 7、8、63 次可选机会，全部选 0|贪心|47|31|

首批和混合批次对专家 AI 合计苏军 1/4、东德 2/4。对局太少，且有高温探索和地图差异。未与历史对照合并。逐席数据见 [seats.csv](p4/seats.csv)，含原日志相对路径、日志哈希、两种已消费轨迹的 SHA-256、胜负、票数、温度、掩码和回读。原日志与权重保存在本机各运行子目录。

## 2. 独立推理与边界

- [启动器](../train_native.py)、[工作进程](../worker_loop.py)、[联赛](../selfplay.py) 通过 `--tactical-branch` 选择 [分支入口](../tactical_branch.py)。只接受隔离标准资源路径，拒绝回放导出、旧资源设置、并行规则覆盖与自定义 SCAR。主干 `explore=0`，只由战术头采样。未传两个 `--tactical-*` 权重选项时按需生成初始副本。显式传入的路径是只读来源，存在对应 `.bin.opt` 时先核对代数和绑定的权重哈希。
- [独立 DLL](../hook/build/tactical/bin/Release/coh2_fastsim_bridge.dll) 只在启用时加载。SHA-256 为 `D89968CEE12AE9BFA088E94A196144E608D5CF525973CA0F7A436FE417F366B9`。新增 C++ 逻辑由 `COH2_GYM_TACTICAL` 控制，构建目录限定为 `hook/build/tactical`。原 48 字节头加 97,961 个 float32 共 391,892 字节，未改读写格式。
- [原生分支](../hook/src/gym_tactical.h) 在主干完成当拍推理后复制宏观 64 维与该班最近的微操 44 维状态。新班尚无微操状态时用零向量，查找不向主干容器插入元素。另加 32 个现场特征与常量 1。每席独立 4 个动作分数和 1 个训练基线，共 705 个参数。文件 `tactical_branch_v1.bin` 的 16 字节头为小端 magic、阵营、代数、维数，其后是 5×141 个 float32，总长 2,836 字节。独立 SplitMix64 采样，种子随批次、席位、工作进程和局次分开。自博弈双方先形成观测、主干命令和战术选择，再下发本轮命令。
- [战术 SCAR](../tactical_branch.scar) 在己方视野内计算反甲槽武器、本次对具体目标可用的技能、可见中重装甲距离与相对单位向量、双方目标关联、受袭、实体朝向点积、原始掩体 −1/0/1/2、己方已建或已预留沙包位置、脱战窗口、近点进度、本部警报、友方反甲支持、血量、预算及原计划等。己方工事登记采用保守去重，成品被摧毁后本局也可能继续避开旧位置。敌班须通过班和位置可见检查，正面威胁还查实体可见。专家路径也去掉隐藏名册消失计数、敌总部真实坐标和视野外经济点敌方归属，用地图中心对称方向估计敌方起始方向。世界实体扫描只在己方曾观测的施工占位物消失、原位置可见时用于核实替换，不向策略提供全图实体或敌军名册。
- 选择按班执行。无替代动作时直接保留原计划，不伪造样本。当前候选条件互斥，掩码只会是 3、5、9，各自表示保留原计划加一个合法替代动作。初始权重全零，只有 KEEP 偏置为 8。温度 1 时其概率约 99.9665%，关闭采样时必选 KEEP。训练默认温度 3，可线性退火。冒烟用较高温度取得动作证据，不强制采样任何动作。

|动作|准入与执行|回读通过判据|
|---|---|---|
|0 `KEEP_BASE_PLAN`|不改原命令，保留无新指令状态|记录模型选择，不把主干命令效果归给分支|
|1 `SAFE_REVERSE`|复用 [P2 倒车路径](../tactical_exec.scar)。仅 T-34/76、四号、ZiS-3、PaK 40。可见前方威胁距离 ≤40、前向点积 ≥0.94、目标在后方。炮班只允许短拉，禁止回总部长途分段。受袭且血量低于 85% 的近敌车辆还可选一次短段|同一车体或炮架 ID，后退投影 ≥9，或超过 7 且已停，朝向点积 ≥0.85。复查超时及朝向变化单记|
|2 `ANTI_ARMOR_EVADE`|[资格检查](../anti_armor.scar) 要求无有效反甲、名单内中重装甲 ≤18，敌方锁定或本班锁定且刚受袭。优先附近不需越过装甲的护卫，否则朝可见方向短拉 7。冷却 18 秒|护卫进入攻击目标且原装甲不再是目标，或同一可见装甲距离增加 ≥2、本班自身向外投影 ≥3 且未撤退。最长观察 6 秒|
|3 `BUILD_HEAVY_COVER`|动员兵 `bag`、东德工兵 `fence`。闲置，距总部 >32，最近敌人 >42，近 8 秒未交火，本部无警报、当前无重掩体、15 内无己方重复工事，须通过 [fieldcraft_exec](../fieldcraft_exec.scar) 预检并在派发时再验。遇险中止施工|己方施工 ID 消失，同位置 0.4 内出现不同 ID 的对应世界成品且进度达 1。另查原班距成品 ≤3.5 且掩体变成 2。必要时执行一次走到掩体侧的移动，未传送或强制完工|

单雷、泰勒雷、雷场在非标定接口直接返回 `unverified_cost`，战术候选和派发都只允许两类免费工事。未加载标定探针、炸药包或指挥官动作。待执行期间让原选择有时间完成，撤退、维修、施法和基地建设等优先命令可打断，不把延续、回退或中止另计成模型采样。

## 3. 真实回读与费用

下表只计 14 局训练，排除两局核验。共 447 次选择，332 次保留，其余 115 次均有派发记录。91 次达到各自的生效判据。详见 [逐次选择与回读](p4/selected.csv)，可按运行目录、PID、阵营和局内 ID 联查 [施工流水](p4/construction.csv)。

|动作|可选次数|苏军生效 / 选择|东德生效 / 选择|未达到生效标准|
|---|---:|---:|---:|---|
|倒车|34|4/4|3/3|0。此次实机只触发车辆，短距炮班仅做离线门控回归|
|避甲|201|35/42|7/9|9 次未确认。通过的 42 次含 41 次短拉和 1 次读到护卫目标|
|重掩体|212|10/14|32/43|2 次有成品未读到重掩体，13 次遇险中断|

**实机示例**

- [苏军 PID 46760](p4/soviet/batch_00001/job_w00/native_logs/coh2_frame_bridge_46760.log) 第 270–273 行，935.875 秒选择倒车，938.875 秒同一 T-34/76 实体 180706 后退 9.23，点积 0.9837。[东德 PID 51068](p4/german/batch_00001/job_w00/native_logs/coh2_frame_bridge_51068.log) 第 357–360 行，四号实体 180584 后退 9.93，点积 0.9947。这说明采样时保持朝向，不推断整个路径无损或必然获救。
- [苏军 PID 44936](p4/soviet/batch_00001/job_w01/native_logs/coh2_frame_bridge_44936.log) 第 275–277 行，动员兵 50037 原计划 AMOVE，`at=NONE`，掩码 5，选择 2。1.5 秒后自身拉离投影 4.63，同一目标 50034 距离由 16.12 增至 20.75。51 次选择的原指令有 47 次为本拍无新指令，2 次 AMOVE 均通过，2 次新 CAP 均未确认。本拍无新指令不能反推正在做什么。现有数据不足以判断占点损员或总体暴露是否下降。
- 上述苏军 PID 46760 第 284–291 行，动员兵 50002 的沙包从 180765 替换为 180770，掩体 0 → 2，班距 2.04，窗口净支出 0.000251。东德 PID 51068 第 174–184 行，工兵 50002 的围栏有 180376 → 180377、180378 → 180385 两次替换，掩体 0 → 2，班距 2.17，窗口净支出 0.000005。只确认使用时的掩体等级，不据此推断伤害减免或胜率收益。

**弹药核账。** 57 次施工即时扣款均为 0。按期初余额加自然收入减期末余额，46 个无并发支出或显著采样误差的窗口绝对差最大 0.001227，低于 0.01。其余 11 个窗口单列，不能把全队余额变化全部归给施工。早期按 1.5 秒采样，混合批次起改为每 0.125 游戏秒采样并记录累计收入、结束余额和次数。未见免费施工造成异常净增弹药。

|运行与决策 ID|余额变化解释|
|---|---|
|东德 51068 的 7、8，46628 的 4|早期窗口分别显示 +0.115279、−0.114419、−0.023001 的未校正净支出。均有收入率切换，按前后两档收入在 0.125 秒粒度分段，差额与零相容。老日志不能还原唯一切换帧|
|自博弈 2488 苏军 6、混合 38492 苏军 6|另一个班有 20 弹药技能请求。首轮读到先扣后退与收入率切换，净值 −0.250049。混合批次相同事件在 978.750 秒扣 20、981.125 秒退 20，整窗 −0.000049|
|自博弈 17464 东德 13、混合 6024 东德 15、28280 东德 11|30、30、35 的变化与同期其他班的付费技能请求及价格吻合。请求和余额可关联，不能据此断言命中或把这些窗口当作无其他消费的独立对照|
|混合 29176 东德 18、6024 东德 11|分别匹配其他工兵和掷弹兵的 `EQUIP_REQ spent=60.0`|
|混合 6024 东德 4|首轮未记录总部升级即时余额。[同图同席位复测 11160](p4/funds/batch_00001/job_w02/native_logs/coh2_frame_bridge_11160.log) 新增独立升级记录。382.375 秒地堡 33332 的医疗升级使余额 60.940548 → 0.940548，403.375 秒确认升级。去掉新加的升级日志及系统时间戳，原有 121 行战术事件完全相同。复测未用于训练|

## 4. 轨迹、奖励与 PPO

[Tactical PPO](../tactical_ppo_update.py) 独立运行。V4 只供联赛验证结果，不交给原生优化器。原 `native_ppo_update.c` 未改。独立轨迹先写临时文件再原子改名。按席位、工作进程、PID、局次、地图、对手类型、冠军代数、分支代数、胜负、票数和时长与 V4 交叉核验。消费时转内存并立即删除两个文件，失败或中断也清理本批轨迹。无效样本、非有限值、非法掩码、过期权重和对数概率不匹配均阻断更新。

- `.ttraj` V1 小端 68 字节头，12 个 int32 加 5 个 float32。每条 608 字节，含帧、班 ID、掩码、选择、状态、目标、时刻、行为 logp、票差、累计控点值、结果时刻及 141 个输入。状态 0 保留、1 已派发待确认、2 已生效、3 拒绝、4 有成品、5 中断或未确认。每条选择只计一次，日志另存执行细节。
- 团队信号为 `2.5 × 胜负符号 + 1.4 × 最终票差 / 500 + H终`。每拍 `H = clamp(H + 0.0002 × 双方所控胜利点数差 × dt, −0.45, 0.45)`。该拍回报减去当时已积累的票差项与 H，同一拍多个班使用同一个剩余团队回报。无动作次数、回执、成品、击杀、存活或重掩体奖励，无额外局部奖励开关。
- 行为策略在相同温度、相同掩码下复算，非法概率与梯度严格为零。使用整批 PPO 裁剪目标、价值基线、均方根缩放的优势、熵正则和梯度范数上限 1。Adam 候选先按 float32 量化，再算旧策略到新策略的整批平均精确 KL。超过上限就减半步长回试，不接受的步不推进 Adam。发布前验证新权重与优化器，按轮次目录成对发布。历史席位不参与本轮更新。
- 训练使用三轮整批梯度步，学习率 0.003，clip 0.2，熵系数 0.003，KL 上限 0.012。每方 Adam 时钟依次为 3、6、9。各次更新只在本批内比较首尾 loss。所有数值有限，无 NaN/Inf。详细梯度、KL 和哈希见 [updates.json](p4/updates.json)。

|来源|阵营|代数|样本|批内 loss 首 → 尾|最终 KL|策略参数变化 L2|
|---|---|---|---:|---:|---:|---:|
|专家 AI|苏军|0 → 1|82|2.10049 → 1.71996|0.00007763|0.20524|
|专家 AI|东德|0 → 1|46|2.74903 → 2.57609|0.00037879|0.20119|
|自博弈|苏军|1 → 2|20|2.29268 → 2.16019|0.00099708|0.15169|
|自博弈|东德|1 → 2|26|3.18744 → 3.02134|0.00056444|0.14033|
|4+2+2|苏军|2 → 3|151|4.49005 → 4.37582|0.00111000|0.13733|
|4+2+2|东德|2 → 3|122|2.95104 → 2.84899|0.00014721|0.11383|

末轮权重分别为 [苏军](p4/mixed/round_00001/soviet/tactical_branch_v1.bin) 和 [东德](p4/mixed/round_00001/german/tactical_branch_v1.bin)，对应 Adam 在同目录 `.bin.opt`。首次热启动、继续训练、双槽和实际 4+2+2 各跑通。混合批次从空历史池开始，未实机覆盖跨多批 PFSP 抽样、定期锚点评估和回滚。

## 5. 复跑与大规模训练命令

以下命令从本机项目目录运行。私有归档池使用现有离线资料，不涉及在线登录或选将。专用 DLL 已编译，通常从第二段直接启动。需要重建时只构建下列路径。

```powershell
Set-Location -LiteralPath 'E:\work\Programming\Promoter_Game_training\coh2_native_gym'
cmake -S hook -B hook/build/tactical -G "Visual Studio 17 2022" -A x64 -DCOH2_GYM_TACTICAL=ON
cmake --build hook/build/tactical --config Release --parallel 4
```

### 4+2+2 正式训练预设，未执行

选用全新的保护性第 0 代战术头。默认 8 图轮换，4 个自博弈进程、2 个苏军对专家 AI、2 个东德对专家 AI，每批各一局，共 1,000 批。25% 为有历史池后可抽取历史对手的概率。这里的批数、退火长度与温度是建议起点，未经长训调优。输出为新目录。停止时在该目录创建 `STOP_TRAIN`。

```powershell
Set-Location -LiteralPath 'E:\work\Programming\Promoter_Game_training\coh2_native_gym'
$py = "$HOME/.conda/envs/Promoter_COH2/python.exe"
$sov = 'checkpoints_sov_d3_unsat_20261215_120759/best_soviet_lnn_moe.bin'
$ger = 'checkpoints_ost_d3_duel_r5_20261216_021816_400/ostheer_lnn_moe.bin'
$out = 'checkpoints_p4_league_' + (Get-Date -Format 'yyyyMMdd_HHmmss_fff')
$league = @(
    '--mode', 'selfplay', '--tactical-branch', '--reuse-archives', '--sync-batches',
    '--init-soviet', $sov, '--init-german', $ger, '--diff', '3',
    '--workers', '8', '--expert-mix-workers', '4', '--batch-eps', '8',
    '--tickets', '500', '--burst', '8', '--iters', '1000', '--stagger-s', '1',
    '--update-schedule', 'both', '--history-prob', '0.25', '--history-size', '8',
    '--history-seed', '42', '--tactical-seed', '42', '--tactical-temp', '3',
    '--anneal-iters', '700', '--temp-end-ratio', '0.5', '--epochs', '3',
    '--tactical-lr', '0.003', '--tactical-clip', '0.2', '--tactical-ent', '0.003',
    '--tactical-kl', '0.012', '--out-dir', $out
)
& $py -B -u train_native.py @league
```

若明确希望接续本次第 3 代，将上段最后一行替换为下段。两种起点任选其一。生产预设未采用高温冒烟权重。

```powershell
$last = 'realtime_tactics_audit/p4/mixed/round_00001'
& $py -B -u train_native.py @league --tactical-soviet "$last/soviet/tactical_branch_v1.bin" --tactical-german "$last/german/tactical_branch_v1.bin"
```

### 复跑冒烟

以下独立命令在新目录复现训练参数。仅复现配置，游戏结果可能变化。首轮苏德任务现场同时运行，下面顺序执行，后两轮读取上一轮结果。

```powershell
Set-Location -LiteralPath 'E:\work\Programming\Promoter_Game_training\coh2_native_gym'
$py = "$HOME/.conda/envs/Promoter_COH2/python.exe"
$sov = 'checkpoints_sov_d3_unsat_20261215_120759/best_soviet_lnn_moe.bin'
$ger = 'checkpoints_ost_d3_duel_r5_20261216_021816_400/ostheer_lnn_moe.bin'
$run = 'checkpoints_p4_smoke_' + (Get-Date -Format 'yyyyMMdd_HHmmss_fff')
$common = @('--tactical-branch','--reuse-archives','--diff','3','--tickets','500','--burst','8','--sync-batches','--iters','1','--stagger-s','1')
$expert = @('--mode','train','--workers','2','--batch-eps','2','--tactical-temp','12','--maps','across_the_rhine_2v2,angoville')
& $py -B -u train_native.py @common @expert --faction soviet --init-model $sov --out-dir "$run/soviet"
& $py -B -u train_native.py @common @expert --faction german --german-1v1 --init-model $ger --out-dir "$run/german"
$pair = @('--mode','selfplay','--init-soviet',$sov,'--init-german',$ger)
$first = @('--tactical-soviet',"$run/soviet/round_00001/soviet/tactical_branch_v1.bin",'--tactical-german',"$run/german/round_00001/german/tactical_branch_v1.bin")
& $py -B -u train_native.py @common @pair @first --workers 2 --batch-eps 2 --tactical-temp 8 --out-dir "$run/selfplay"
$second = @('--tactical-soviet',"$run/selfplay/round_00001/soviet/tactical_branch_v1.bin",'--tactical-german',"$run/selfplay/round_00001/german/tactical_branch_v1.bin")
& $py -B -u train_native.py @common @pair @second --workers 8 --expert-mix-workers 4 --batch-eps 8 --tactical-temp 6 --out-dir "$run/mixed"
& $py -B -u train_native.py @common @pair @second --workers 1 --batch-eps 1 --worker-offset 2 --maps crossing_in_the_woods --tactical-temp 6 --freeze --sample-eval --eval-eps-per-worker 1 --out-dir "$run/funds"
& $py -B -u train_native.py @common @pair --workers 1 --batch-eps 1 --freeze --eval-eps-per-worker 1 --out-dir "$run/warm"
```

## 6. 测试与收尾

[初始清单](p4/before.sha256) 与 [结束校验](p4/final_checks.txt) 逐项一致。两份冠军、原 DLL、`verified/phase2` 与 `verified/phase3` 中 21 件合计 24/24，两个目录文件集合相同。

|冻结文件|SHA-256|
|---|---|
|苏军第 1587 代| `4074C064684D4BBCAD4FC2603CAE350CDECFC92CB92D54810FEA25EF4C91F76D` |
|东德第 1595 代| `2899617FE87DD072378A8686488DB18BAA1FA94089D5493D8BD259E5445B00E5` |
|原训练 DLL| `A0D3F5B217B48E38474D1D8E0EE97AA7CC18D904A7A5162C51E496162DD70A4B` |

**143 项通过。** 原生目录 100 项，含原 84 项和 [新增 16 项](../test_tactical_branch.py)。另有配置审计 8 项和临时副本中的多模态 35 项。子断言不重复计数。新增测试在 Lua 5.1 和实际编译的 C++ 中核验掩码、热启动、反甲资格、视野、工事间距与非法雷、隐态复制、独立 RNG、二进制互读、拒绝伪造记录、梯度数值差分、KL 回试、参数变化和失败清理。旧归档测试只用临时伪数据，未让游戏写回放。

**关闭分支 0-diff。** [原始生成测试](../test_tactical_exec.py) 逐字节对照已保存脚本，关闭跟踪时两边各为 149,169 字节。[冠军一致性测试](../test_champion_parity.py) 在修改前后对两军各 16 帧相同真实输入复跑，比较命令、宏观与逐班微操状态及 RNG、序列化轨迹。各项 SHA-256 见结束校验。

|阵营|关闭时 SCAR SHA-256|命令 / 状态含 RNG / 轨迹字节|差异|
|---|---|---|---|
|苏军|`8f7b59eaca175dd4322ae9e901a27924f9f7e8bd0764fdfab2a20b4bfe23320f`|76 / 9,728 / 12,560|0|
|东德|`0684836e9d2a409d621c9b5a27699ce5a828ecbb4ab161272cb7490b61299f0a`|122 / 10,104 / 16,560|0|

本次所有引擎进程启动前均在隔离用户目录以非空目录占用 `playback/temp.rec`，关闭回放保存与导出，退出时核对阻挡文件仍在、没有回放文件、进程退出和文件还原。P4 目录 `.rec = 0`、`.traj* = 0`、`.ttraj* = 0`。原生目录全部临时轨迹为零，已有 8 份历史回放原样保留。系统 `Coh2Battle.exe = 0`、`RelicCoH2.exe = 0`。未启动 TTS 或音频进程，未操作在线登录或选将。

本机在 `coh2_native_gym` 下执行 `& "$HOME/.conda/envs/Promoter_COH2/python.exe" -B p4_audit.py` 可用本次原始日志、已保存的摘要与权重重建四份证据表，不启动游戏。该复核依赖本次独立 DLL、运行目录和日志。轨迹按要求已删，行为概率复算和训练时的逐记录校验在消费阶段完成。
