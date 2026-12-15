# 英雄连二 · 全双工中文多模态模型

[第三阶段验收报告](verified/phase3/report.md) · [完整指标](verified/phase3/metrics.json) · [整局回放](verified/phase3/duplex_trace_demo.json) · [设计](DESIGN.md) · [原生接口](c_runtime/README.md)

第三阶段面向苏军，使用中文文字输入和文字解说。每个小队一个事件循环。观测、输入块、动作读取、逐字解说可以交错到达。模型先根据最新观测和已确认意图发布动作。解说途中收到输入，控制头可立即让话。末块到达时，同一帧即可重新读取新动作。这里的动作均为离线首选，未接入实机控制。

### 运行第三阶段

使用已安装的 CPU 环境和 MinGW GCC/G++。以下均在本目录执行，PowerShell 运行前设置四线程。所有第三阶段入口还会载入 [cpu4.py](cpu4.py)。不需要音频、游戏、桥接进程或联网。

```powershell
Set-Location -LiteralPath E:/work/Programming/Promoter_Game_training/coh2_multimodal_jepa
$py = 'C:/Users/14108/.conda/envs/Promoter_COH2/python.exe'
$env:OMP_NUM_THREADS = '4'
$env:MKL_NUM_THREADS = '4'
$env:OPENBLAS_NUM_THREADS = '4'
$env:PYTHONUTF8 = '1'
$env:CUDA_VISIBLE_DEVICES = '-1'
& $py -B snapshot.py
& $py -B shadow_duplex.py --episode 12 -o outputs/phase3/replay.json
```

[影子适配器](shadow_duplex.py) 只重放固定清单的已完成 GYM2 轨迹。示例日志包含每个宏观帧、各队首选、解说片段、被取消的后缀、分块输入及每次插话前后的首选。独立重放请输出到 `outputs/phase3/`，以保留验收日志的哈希。

| 文件 | 用途 |
|---|---|
| [inference.pt](verified/phase3/inference.pt) · [unified_duplex.mja](verified/phase3/unified_duplex.mja) | 固定部署种子 42。另附带后缀 `_73` 的复核权重 |
| [duplex.py](duplex.py) · [events.py](events.py) | 共享网络、逐事件参考实现和单小队会话 |
| [mja_duplex.h](c_runtime/mja_duplex.h) · [native_duplex.py](native_duplex.py) | C11 和 C++17 头文件、导出及数值对齐 |
| [fit_duplex.py](fit_duplex.py) · [verify_duplex.py](verify_duplex.py) | 训练集校准、两种子对照复算和硬门禁 |
| [barge.py](barge.py) · [checks_duplex.py](checks_duplex.py) | 配对打断、梯度、语料和算子检查 |

仅重放需要部署件和归档。完整复算额外使用本机 `outputs/phase2/` 中的 `closed_42.pt`、`closed_73.pt`、`action_42.pt`、`action_73.pt`。脚本核对第二阶段指标中登记的哈希。这四份实验权重没有打进第二阶段的轨迹压缩包。旧测试还只读使用冻结的原作战模型二进制和静态头文件。

```powershell
# 可选，重新训练将更新第三阶段权重
& $py -B -u fit_duplex.py
# 复算、校验、测试及生成报告
& $py -B -u verify_duplex.py
& $py -B -m pytest -q -p no:cacheprovider --basetemp=outputs/phase3/tests_$PID | Tee-Object -Variable testLog
if ($LASTEXITCODE -ne 0) { throw '测试失败' }
$testLog | Set-Content -Encoding utf8 -LiteralPath verified/phase3/pytest.log
& $py -B report_duplex.py -o verified/phase3/report.md
```

`verified/phase3/before.json` 与 `after.json` 记录本次只读核验。复核用 `powershell -NoProfile -ExecutionPolicy Bypass -File isolation_phase3.ps1`，如果其他任务已经改变源文件，复核会报差异。旧版打包命令会覆盖第二阶段基线，第三阶段流程不运行这些命令。

---

## 第二阶段历史用法

[第二阶段离线报告](RESULTS.md) · [架构与损失](DESIGN.md) · [中文语料与来源](corpus/README.md) · [C11 接口](c_runtime/README.md)

第二阶段面向苏军。一次调用可以只给战场观测，也可以在收到反馈的时刻给一条中文。模型先选出动作，把动作写入共享状态，再从这个状态生成中文。下一帧沿用该状态和缓慢衰减的意图。解说只产生文字和原始字节。

## 直接运行

从项目根目录打开 PowerShell。已测 Python 3.12.14、PyTorch 2.11.0、NumPy 2.5.3、pytest 9.1.1 和 MinGW GCC/G++ 16.2.0。第二阶段历史实验使用 CPU 单线程。仓库中需要保留原冻结权重和静态头文件。

```powershell
Set-Location -LiteralPath E:/work/Programming/Promoter_Game_training/coh2_multimodal_jepa
$py = 'C:/Users/14108/.conda/envs/Promoter_COH2/python.exe'
$env:PYTHONUTF8 = '1'
$env:OMP_NUM_THREADS = '4'
$env:MKL_NUM_THREADS = '4'
$env:OPENBLAS_NUM_THREADS = '4'
$env:CUDA_VISIBLE_DEVICES = ''
& $py -B snapshot.py
& $py -B run_stream.py --frames 4
& $py -B run_stream.py '先抢油点' --frames 4
& $py -B run_stream.py '地盘该往外推了' --row 5 --frames 12 -o outputs/trace.json
```

示例默认读取复核集第一局，按固定顺序取同小队连续窗口。首句只注入一次。未传文字的默认窗口实测连续四次给出 `[11,0,1]`，中文为“先争近星。后方准备补齐斯班。”首帧给“先抢油点”后，连续四次改为 `[11,1,-1]` 和“星少了。油区这边我去争。”微操更换后不能复用旧点位，故第三项为负一。结果仅表示离线首选。可用 `--traj` 指定另一份已完成的苏军 GYM2 轨迹。

`choice` 依次为宏观、微操和局部点位槽，均从零计数。槽号只在当前帧有效。`generated` 是未过滤文本，`payload` 为原始字节的十六进制，`broadcast` 是可选展示门。`intent_norm` 是慢意图范数。对于包含拉丁字母、半角数字或半角标点的消息，当前三字节接口会报输入错误。没有提供通用问答或任意对话的保证。

## 已核验文件

| 文件 | 用途 |
|---|---|
| [inference.pt](verified/phase2/inference.pt) | 第二阶段部署种子 42，含训练目标副本，使用 fit_stream.restore 加载 |
| [unified.mja](verified/phase2/unified.mja) | 原生 MJA3 权重，含冻结先验，无目标副本 |
| [metrics.json](verified/phase2/metrics.json) | 分组、逐种子、逐局、逐帧干预、样例及原生数值 |
| [calibration.json](verified/phase2/calibration.json) | 独立读出校准及父权重摘要 |
| [first_pass.json](verified/phase2/first_pass.json) | 改进前保留的失败试验 |
| [pytest.log](verified/phase2/pytest.log) | 旧版与新版测试 |
| [isolation.json](verified/phase2/isolation.json) | 冻结检查点和桥接文件分段快照 |
| [replay.zip](verified/phase2/replay.zip) | 17 份整局输入和两份历史 v1 评分权重，成员逐个验哈希 |
| [episodes.json](episodes.json) | SHA-256、划分、地图和代次，数组下标即报告中的局号 |

`snapshot.py` 只向本目录的 outputs 补齐缺失文件，拒绝覆盖不一致的历史输入。它不会去活动训练目录搜寻新局。早期 MJA1、MJA2 与两种原始 V1 参数布局仍由 legacy.py、export.py、mj.h 和原测试覆盖。verified 直接下属文件为历史存档，历史指标保留原数据。第二阶段中文训练使用 fit_stream.py，评分使用 score_stream.py，旧 demo.py、train.py、verify_multimodal_jepa.py 仅供第一阶段兼容检查。

## 复核与重训

```powershell
& $py -B -m pytest -q --basetemp=outputs/phase2/pytest_local
& $py -B write_report.py -o outputs/phase2/historical_report.md
```

完整复现会重写本项目下的实验副本和第二阶段发布件。权重和训练日志在 `outputs/phase2/`。去掉 `--reuse` 会重训所有组。启用时仅复用源码、数据、配置与权重摘要都吻合的结果。编译器只生成隔离测试库。训练之外的打包步骤只读核对外部文件元数据及哈希。

```powershell
& $py -B snapshot.py
& $py -B fit_stream.py --arms action closed shuffled --seeds 42 73 --steps 1400 --batch 96 --tune 450 --reuse
& $py -B polish.py
& $py -B score_stream.py
& $py -B native_stream.py
& $py -B package_phase2.py
& $py -B -m pytest -q --basetemp=outputs/phase2/pytest_repeat
& $py -B write_report.py -o outputs/phase2/historical_report.md
```

复现报告针对固定清单和本次实验，首次失败记录、分段快照与测试日志为本次现场证据。不要将 GYM3 的新奖励语义与 GYM2 混用。没有启动游戏、派发命令或采集新的示范。
