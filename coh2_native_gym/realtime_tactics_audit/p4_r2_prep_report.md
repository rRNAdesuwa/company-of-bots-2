# P4 R2 单批验收与联赛交接

2026-12-16 JST · 冻结主干苏军 1587、东德 1595 · 500 VP · 8 图

**三项改动通过单批运行验证。施工连拍归零，按局等权生效，三类动作均被采样。候选仍偏向避甲，更新后贪心越零为 0/281。** 单批不足以确认模型已学会主动替换 KEEP 或获得胜率增益。

AI 示范采集 0 局。模型训练仅 1 批 8 局，4 局自博弈、苏军和东德各 2 局对专家 AI，共 12 个训练席位。独立模型对战 AI 测试 0 局，未跑锚点或长训。8 个进程均正常结算。逐局核对实际场景、终局和加载日志，双模型槽均关闭内置 AI，对专家 AI 时己方内置 AI 关闭、对手 `actualDiff=3`。主干 `explore=0`，分支 `sample=1 temp=1.5`。见[逐席记录](p4_r2/seats.csv)和[运行摘要](p4_r2/smoke.log)。

## 施工与动作采样

[施工门控](../tactical_branch.scar)仅允许满 180 秒的 existing 或 AMOVE，新 CAP 在候选及施工持续阶段均保留。每班掩码 9 询问后等 15 秒，包含 KEEP 和派发被拒，成功派发后延至 90 秒。倒车和避甲分别保留 10、18 秒独立冷却。可见性、交战、免费施工合法性及异常雷场封锁保留。

|训练批次|倒车 / 避甲 / 施工候选|施工占比|同班 1.5 秒连拍|间隔不足 15 秒|原命令为新 CAP 的施工候选|单席最多施工询问|
|---|---:|---:|---:|---:|---:|---:|
|R1 首批|26 / 164 / 173|47.66%|53|57|94|33|
|R2 冒烟|51 / 192 / 38|13.52%|0|0|0|8|

两批采用相同分图，游戏世界独立。表中 CAP 统计候选的原命令。R2 最早施工询问在 181.375 秒，同席同班复问 12 次，最短 15 秒。派发后仅 1 次同班再问，间隔 1,426.5 秒。90 秒边界另由 Lua 测试覆盖。[对照明细](p4_r2/comparison.json)

|动作|候选占比|苏军选择 / 候选|东德选择 / 候选|合计采样率|派发|状态 2 生效|
|---|---:|---:|---:|---:|---:|---:|
|倒车|18.15%|6 / 29|3 / 22|17.65%|9|8|
|避甲|68.33%|30 / 156|7 / 36|19.27%|37|37|
|施工|13.52%|1 / 25|2 / 13|7.89%|3|2|

第 0 代理论替代概率均为 20.86%。消费时逐行核对 logp，按种子 42 和席位复算原生抽样，281/281 一致。实际 KEEP 232 次。施工选择偏少，3/38 仅能确认采样通路。两次东德围栏均先状态 4 再状态 2。苏军沙包已派发并读到占位物，未确认成品或入掩体，状态 5。同一窗口另有技能记录，不能把期间的资源变化归给沙包。另一次苏军倒车朝向未达标，状态 5。见[施工日志第 451–479 行](p4_r2/smoke/batch_00001/job_w00/native_logs/coh2_frame_bridge_52200.log)与[倒车日志第 570 行](p4_r2/smoke/batch_00001/job_w01/native_logs/coh2_frame_bridge_57228.log)。

## 更新与回归

[按局 PPO](../tactical_ppo_update.py) 对每个阵营的有效局按 `1/(E × nₑ)` 给每行赋权，统一用于优势 RMS、裁剪策略损失、价值回归、熵、梯度及原策略到 float32 候选的精确 KL。保留原 RMS 下限 1。零候选局单列且不补行。本批每方 6 局均有效，每局权重 1/6，苏军 83 行的局与 13 行的局等权。按倒、避、建汇总权重，苏军 23.23% / 57.68% / 19.09%，东德 33.20% / 47.49% / 19.31%。

|阵营|各局有效行数|损失前 → 后|精确 KL|更新后最大分差（倒 / 避 / 建）|
|---|---|---:|---:|---:|
|苏军|15、24、16、13、83、59|2.177138 → 2.106783|0.0056642|−1.647 / −1.462 / −1.789|
|东德|6、15、14、9、13、14|2.454884 → 2.397164|0.0064396|−1.538 / −1.434 / −2.004|

两方均从第 0 代更新为第 1 代，Adam 时钟 3，3 轮均接受，回试 0 次，无 NaN/Inf，KL 上限 0.008。[批摘要](../tactical_branch.py) 的 `cand / pick / greedy_gt0` 顺序均为倒、避、建。前两项来自采样，第三项为更新后候选在本批输入上的严格正分差计数，平分归 KEEP。锚点回滚前读数不能当作部署表现。[updates.json](p4_r2/smoke/batch_00001/updates.json) 另含采样平均概率、更新后分差分位数及最大值、派发、成品与生效数。

- [两份新初值](../checkpoints_p4_r2_init/) 均由 `initialize(path, side, init_keep_bias=2.0)` 生成，2,836 字节，`gen=0`，5×141 仅 `w[0,-1]=2`，无 `.bin.opt`。默认仍为 8。冒烟只更新副本。
- [回归](../test_tactical_branch.py)共 **157 项通过**，原生 114、配置 8、多模态隔离副本 35，另有 37 个子测试。覆盖冷却、CAP、零候选、705 个参数的数值差分、独立复算 KL、整局行重复 9 倍后权重字节不变、初值及贪心边界。
- 关闭分支时两军 SCAR 各 149,169 字节，两军各 16 帧命令、隐态含 RNG、轨迹均与历史基准 0-diff。[冻结清单](p4/before.sha256) 24/24 SHA-256 和修改时间不变，含两份冠军、原训练 DLL、verified 两期 21 件。独立 P4 DLL 也未变。[结束校验和初值哈希](p4_r2/final_checks.txt)
- 全程未启动朗读或音频进程。隔离桌面窗口模式，禁用渲染、声音、回放录制和导出。8/8 退出回执 `rec=0`，本次 `.rec=0`，原生目录 `.traj* / .ttraj*=0/0`。9 份既有回放仅核对文件元数据。`Coh2Battle.exe=0`，`RelicCoH2.exe=0`。

## 总控命令

以下 PowerShell 代码按顺序使用，已离线验证启动参数，未执行正式联赛或对照评估。

### 公共设置

```powershell
Set-Location -LiteralPath 'E:\work\Programming\Promoter_Game_training\coh2_native_gym'
$py = "$HOME/.conda/envs/Promoter_COH2/python.exe"
$env:PYTHONUTF8 = '1'
$env:PYTHONDONTWRITEBYTECODE = '1'
$env:OPENBLAS_NUM_THREADS = '1'
$env:OMP_NUM_THREADS = '1'
$sov = 'checkpoints_sov_d3_unsat_20261215_120759/best_soviet_lnn_moe.bin'
$ger = 'checkpoints_ost_d3_duel_r5_20261216_021816_400/ostheer_lnn_moe.bin'
$init = 'checkpoints_p4_r2_init'
$maps = 'across_the_rhine_2v2,arnhem_checkpoint,crossing_in_the_woods,angoville,crossroads,caen,bayeux,novgorod_outskirts'
$common = @(
    '--tactical-branch','--reuse-archives','--diff','3','--tickets','500',
    '--workers','8','--burst','8','--stagger-s','1','--maps',$maps
)
```

### 正式联赛

从全新初值开始，每批 4+2+2，共 24 批 192 局模型训练。另按 R1 诊断第 6.1 节每 6 批各方做 16 局锚点，共 128 局。采用零胜门槛记录诊断，不自动回滚。保留每批候选，预先固定第 24 批用于 C 组，避免按同一组锚点胜数选择终验权重。

```powershell
$league = @(
    '--mode','selfplay','--sync-batches','--init-soviet',$sov,'--init-german',$ger,
    '--tactical-soviet',"$init/soviet/tactical_branch_v1.bin",
    '--tactical-german',"$init/german/tactical_branch_v1.bin",
    '--expert-mix-workers','4','--batch-eps','8','--update-schedule','both',
    '--history-prob','0.25','--history-size','8','--history-seed','42','--tactical-seed','42',
    '--tactical-temp','1.5','--anneal-iters','0','--epochs','3',
    '--tactical-lr','0.0015','--tactical-clip','0.15','--tactical-ent','0.015','--tactical-kl','0.008'
)
$out = 'checkpoints_p4_league_r2_' + (Get-Date -Format 'yyyyMMdd_HHmmss_fff')
Write-Output $out
& $py -B -u train_native.py @common @league --iters 24 --anchor-every 6 --anchor-eps-per-worker 2 --anchor-min-wins 0 --out-dir $out
if ($LASTEXITCODE -ne 0 -or !(Test-Path "$out/round_00024")) { throw 'R2 incomplete' }
```

本次冒烟使用同一公共设置及 `$league`，仅将启动行尾参数设为 `--iters 1 --anchor-every 0 --out-dir realtime_tactics_audit/p4_r2/smoke`。该目录已用过。

### B/C 全八图对照

同一 PowerShell 会话沿用 `$out`。若另开会话，先执行公共设置，再把 `$out` 设为正式联赛打印的目录名。B 为 R1 第 0 代贪心全 KEEP，C 为 R2 第 24 批。两组启用同一 P4 观测，固定出生、标准资源、500 VP，对专家 AI，主干和分支均关闭探索。每方每组 8 图 × 2 局，合计 64 局。苏军先 B 后 C，东德反序。按图等权比较 C−B，另核对实际场景、加载哈希及状态 2。

```powershell
$B = 'checkpoints_p4_league_r1_20261216_204118_820/initial'
$C = "$out/round_00024"
$stamp = Get-Date -Format 'yyyyMMdd_HHmmss_fff'
foreach ($side in 'soviet','german') {
    $base = if ($side -eq 'soviet') { $sov } else { $ger }
    $order = if ($side -eq 'soviet') { 'B','C' } else { 'C','B' }
    foreach ($group in $order) {
        $src = if ($group -eq 'B') { $B } else { $C }
        $dst = "eval_p4_r2_${side}_${group}_16_$stamp"
        $opts = @('--mode','eval','--eval-eps-per-worker','2','--faction',$side,
            '--init-model',$base,"--tactical-$side","$src/$side/tactical_branch_v1.bin",'--out-dir',$dst)
        if ($side -eq 'german') { $opts += '--german-1v1' }
        & $py -B -u train_native.py @common @opts
        if ($LASTEXITCODE -ne 0) { throw "Eval failed $dst" }
        $games = (Get-Content -Raw -Encoding UTF8 "$dst/batch_00001/experts.json" | ConvertFrom-Json).episodes
        if ($games.Count -ne 16) { throw "Incomplete $dst" }
        foreach ($map in $maps.Split(',')) {
            if (@($games | Where-Object { $_.map -eq $map }).Count -ne 2) { throw "Check $dst $map" }
        }
    }
}
```
