# 1v1 Tactical V2 实现与验收清单

2026-12-17　范围为 1v1。两个 Release 构建和离线回归已完成。2v2、3v3、4v4 暂停。未启动、附加或终止实机进程，未播放音频。AI 示范采集、实机模型训练、模型对战 AI 测试均未开展。七项机制待下一阶段逐项实机验收。

## 演示入口

[realtime_duel.py](../realtime_duel.py) 默认依次运行苏联和东德各一场，己方模型对战专家 AI（难度 3），500 VP，物理全屏，Phase 3 中文解说。保留 `--with-sound`、`--map`、`--windowed`、`--no-duplex`。`--no-tactical-branch` 关闭 P4。训练和探针阻止录像，演示归档 `.rec`，`--export-playback` 另将自然终局导出至回放目录。

| 阵营 | 冻结基座 | 默认 P4 文件 |
|---|---|---|
| 苏联 | 1587 | `checkpoints_p4_league_r3_20261217_020154_753/round_00006/soviet/tactical_branch_v1.bin` |
| 东德 | 1595 | `checkpoints_p4_league_r4_20261217_045414_991/round_00018/german/tactical_branch_v1.bin` |

P4 启用 `tactical_r3=True` 的完整窗口。`result.json` 记录地图及索引、基座和旁路代数、文件路径及 SHA-256、DLL 路径及 SHA-256、开局核验、回放和动作回读。基座与 TTC2 校对原生日志路径，P4 旧 DLL 只报告代数，路径证据来自私有环境与文件复核。离线指挥官配装交接未核实，未启用选将或推断槽位。检查 `opening_verified`、双方槽位、实际难度、`trajectory_committed`、`readback.by_action` 与 `tactical.effective`。只有 `status=2` 计入确认，单独派发、施工成品、拒绝、中断分开记录。

## 隔离实现

- [独立 CMake 工程](../hook/tactical_v2/CMakeLists.txt) 仅在 `COH2_GYM_TACTICAL_V2=ON` 和两个指定目录构建。[生成脚本](../hook/tactical_v2/overlay.py) 校验旧引擎摘要后只改构建目录内的副本。原版源码、CMake 工程及旧 DLL 保持原样。
- [原生决策](../hook/tactical_v2/ttc2.h) 在优先目标约束以后恢复合法撤退。压制达 0.50、已压制或钉死均保留 RET，钉死的可撤步兵只允许 RET。按 sid 在首次接敌、近战威胁、压制突升、掉人、离开掩体或占领停滞 4.5 秒时打断等待。取消 VP 近敌例外，按最终派发清理被改写的 CAP。历史 M1128 帧压制 0.67，旧掩码 16，V2 离线复算 1040，1587 选 RET。新增观测位为合成输入。
- [观测](../tactical_v2_view.scar) 和 [执行脚本](../tactical_v2.scar) 仅用可见威胁。按朝向估计 MG42 ±60°、Maxim ±45°，半径 45，检查当前位置、目标和每 3 米采样的直线路径。它们不证明实际开火、精确寻路或掩体减伤。普通步枪绕开工事，喷火、炸药、反坦克武器、迫击炮和装甲另作效能判断。野战维修向友方侧选取 26、30 或 34 米安全点。极危血线不高于 26% 或找不到安全会合方案时保留后方退路。
- [TTC2 与 PPO](../tactical_v2_ppo.py) 读取冻结基座的 64 维宏观和 44 维微操隐藏状态、48 维局部特征和偏置。8 个动作与 1 个价值输出共 1,413 个参数，权重文件 5,668 字节。KEEP 始终合法，零初始化时确定性演示保留基座计划，训练在合法动作间采样。按可选动作家族均衡并降低同班连续机会的权重，PPO 裁剪 0.18，KL 上限 0.02。校验 V4、TTR2、地图、代数、进程、胜负和旧策略对数概率。
- KEEP、替代动作和派发失败共用延迟结果窗口。通常 20 秒，有沙包候选时 40 秒，终局截短。奖励取实际 HP、确认阵亡、占领进度、VP 差和胜负。身份不明时不给局部奖励，点击、派发、开工、完工和回读状态都没有固定奖励。

## 下一阶段实机命令

在 PowerShell 依次按需执行。当前 P4 演示可独立运行。先检查七项脚本机制，再决定是否开始 TTC2 模型训练。

```powershell
Set-Location 'E:\work\Programming\Promoter_Game_training\coh2_native_gym'
$py = 'C:\Users\14108\.conda\envs\Promoter_COH2\python.exe'

# 已验收的 P4 权重，全屏有声
& $py -B realtime_duel.py --faction both --map crossroads --with-sound --export-playback

# 两个槽的内置 AI 均关闭，只测执行脚本。追加 --action 1 到 --action 7 可单测
& $py -B tactical_v2_probe.py --live

# 两个阵营各 8 轮，每轮每方 4 局，最多 4 个并行工作进程
& $py -B tactical_v2_ppo.py --live --faction both --rounds 8 --batch 4 --workers 4

# 训练后分别读取最新完整轮次
& $py -B realtime_duel.py --faction both --map crossroads --with-sound --export-playback --tactical-v2
```

`checkpoints_tactical_v2/<批次>/round_00008/complete.json` 记录分阵营权重摘要和更新统计。每轮查看 `families`、`kl` 及每局 `verified.json` 的机会、选择和生效数。最新完整轮次尚未经过独立胜率验收。指定单方文件可用 `--faction soviet --tactical-v2 --tactical-v2-model <文件路径>`，东德用 `german`。零机会无法验证该机制，8 轮不保证收敛。

## 七项实机验收

查看 `probe_ttc2_*/probe.json` 及对应的原生日志。同一班组、同一决策必须存在合法掩码、派发和效果回读。无候选、超时或证据缺失均判失败。7/7 只能说明七个脚本场景各通过一次。真实对局另行统计模型自主选择率、被打断率、生效率和自然胜负。

| 编号 | 必须看到的效果 |
|---|---|
| 1 倒车 | 下一拍 MOVE 被锁拦下，同一车体后退至少 7.5 米，初始正面和朝向保持点积均不低于 0.766。实机探针抽测 T-34/76，十类车炮均有离线覆盖。 |
| 2 脱离 | 对近战目标距离增加至少 2 米，进入 22–32 米且脱离可见机枪扇区。 |
| 3 原生绿盾 | 每拍最多两次半径 5 搜索，缓存 3 秒。到达遮挡侧并停稳，连续两次掩体等级 2。地图没有适合墙体也不能算通过。 |
| 4 早期沙包 | 满 35 秒且安全守点、附近搜索无现成掩体。按来火方向施工，工地替换为新实体，进入保护侧并连续两次读到等级 2。 |
| 5 重操 | 可见无主武器可合法重操，己方最终持有同一武器实体，允许班组编号改变。 |
| 6 抢修 | 距 HQ 大于 50，指定工兵会合并施放维修，连续观察到至少两次回血，血线达到 88%。 |
| 7 补人 | 苏联动员兵使用 `merge_ability_mp`（306），己方缺员架设兵模增加，转出方减少且至少剩 3 人。 |

## 离线复核

合并运行通过 323 项测试，其中 `test_tactical_v2.py` 60 项、`test_p5.py` 91 项、legacy 172 项。另有 53 个子测试和 5 项 CTest 全部通过。涵盖 Lua 5.1 七套合成场景、双阵营原生轨迹、掩码、假奖励拒绝和两轮合成更新。日志见 `hook/build/tactical_v2/offline_results.txt`。

`hook/build/v2_baseline.json` 与 `hook/build/v2_verified.json` 对照 242 个文件，大小、修改时间和 SHA-256 零变化。范围包括 1587/1595、R3/R4、5B、旧 DLL、Phase 2/3。另行只读对比 P6 历史 `protected.json` 的 126 项，5 个源码文件存在差异，分别为 `realtime_duel.py`、`reverse_smoke.py`、`smoke_gym.py`、`test_realtime_duel.py` 和 `worker_loop.py`。保留历史清单，恢复 P6 前仍需复核其源码校验。P6 的两项原生 CTest 已运行，`test_p6.py` 未计入以上 Python 套件。

| Release 产物 | SHA-256 |
|---|---|
| `hook/build/tactical_v2/bin/Release/coh2_fastsim_bridge.dll` | `9988d0510aa2c5aa0f3e54033c6c2923a07ca01e364ed4c8bcca0c2849c2795e` |
| `hook/build/realtime_tactical_v2/bin/Release/coh2_fastsim_bridge.dll` | `c8a1edac589e9efd0f619372f0880f289cf2c451a019132838bb24f90abfa01c` |

以下命令仅构建两套 V2。沿用上面的工作目录与 Python 解释器。

```powershell
foreach ($v in 'tactical_v2','realtime_tactical_v2') {
    $visible = if ($v -eq 'realtime_tactical_v2') { 'ON' } else { 'OFF' }
    cmake -S hook/tactical_v2 -B hook/build/$v -G 'Visual Studio 17 2022' -A x64 -DCOH2_GYM_TACTICAL_V2=ON "-DCOH2_GYM_VISIBLE_DUEL=$visible" "-DPython3_EXECUTABLE=$py"
    if ($LASTEXITCODE) { throw 'CMake configure failed' }
    cmake --build hook/build/$v --config Release --parallel 4
    if ($LASTEXITCODE) { throw 'Release build failed' }
}
& $py -B hook/tactical_v2/offline.py legacy p5 v2
if ($LASTEXITCODE) { throw 'Offline regression failed' }
foreach ($v in 'tactical_v2','realtime_tactical_v2','p5','p6') {
    ctest --test-dir hook/build/$v -C Release --output-on-failure
    if ($LASTEXITCODE) { throw 'CTest failed' }
}
```
