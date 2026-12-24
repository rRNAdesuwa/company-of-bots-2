# 项目术语

- “模型”专指本项目训练的神经网络模型，包括查询模型、作战模型及其网络模块。
- “AI”专指游戏内置AI。中等/普通AI（Standard，实际难度枚举1）与简单AI（Easy）必须区分。
- 外置人工规则程序称“规则控制器”“执行脚本”或“脚本教师”；助手、编程代理、第三方语言模型明确写出名称，不简称本项目模型或AI。
- 兵模、游戏AI配置、界面数据结构均不得简称“模型”。程序标识、原始日志、路径和证据中的字面量保持原样，正文解释实际含义。
- 分别报告“AI示范采集”“模型训练”“模型对战AI测试”。AI战绩不算模型战绩，脚本测试不算模型表现；回执不等于动作生效。
- 历史文档中的运行状态和指令属于当时记录；执行当前任务以用户最新要求和已核验现场为准。

完整约定见 `docs/TERMINOLOGY.md`。

---

## 自动部署手册

先阅读 [LICENSE](LICENSE)（标准 MIT License；同时注意 README 顶部声明：本项目不对 Claude / Anthropic 开放）。默认目标是让离线干检通过。只有用户明确要求实机或训练后，才进入相应步骤。所有命令从解压目录或源码根目录执行。

### 1. 只读检查

先执行以下 PowerShell 检查。推荐 Windows 10/11 x64、PowerShell 5.1 或更高版本、CPython 3.12 x64。代码使用 `Path.is_junction` 等 3.12 接口。

```powershell
Get-CimInstance Win32_OperatingSystem | Select-Object Caption, OSArchitecture
$PSVersionTable.PSVersion
Get-Process -Name Steam,Coh2Battle,RelicCoH2 -ErrorAction SilentlyContinue | Select-Object Name, Id
python -B -c "import sys,struct; print(sys.version); assert sys.version_info[:2]==(3,12) and struct.calcsize('P')==8"
```

有游戏进程时，只做离线操作。不得代用户终止进程，不得并发启动探针、演示或另一组训练。实机需要 Steam 正在运行且本人账号已登录并持有正版游戏。绝不上传、打印或代填凭证与库存。

### 2. 部署最小运行包

从 [v2.0.0](https://github.com/rRNAdesuwa/company-of-bots-2/releases/tag/v2.0.0) 下载 `company-of-bots-2-minimal-runtime-v2.0.0-win64.zip`，展开到新目录。ZIP 可独立进行离线干检。不要覆盖已有私有副本或历史训练目录。用以下命令检查每个文件，遇到错误立即停止。

```powershell
$ErrorActionPreference = "Stop"
Get-Content -Encoding UTF8 .\MANIFEST.sha256 | ForEach-Object {
    $digest, $file = $_ -split '  ', 2
    if ($digest -notmatch '^[a-f0-9]{64}$' -or
        (Get-FileHash -LiteralPath $file -Algorithm SHA256).Hash -ne $digest) {
        throw "校验失败 $file"
    }
}
python -m pip install -r requirements-minimal.txt
if ($LASTEXITCODE) { throw "依赖安装失败" }
python -B -c "import numpy, psutil; from lupa.lua51 import LuaRuntime"
if ($LASTEXITCODE) { throw "依赖导入失败" }
$entry = "coh2_native_gym\hook\unified_1v1_v2"
python -B "$entry\realtime_demo.py" --help
```

### 3. 下载并核验权重

使用同一 Python 环境中的 `hf`。必须在访问 HF 前禁用 Xet。权重只保存到 `weights/`。如果需要核验 PyTorch 参数，请另取 `native_multimodal/*`。

```powershell
$env:HF_HUB_DISABLE_XET = "1"
hf download rrnadesu/company-of-bots-2 --include "best/*" "MANIFEST.json" "LICENSE" --local-dir weights
if ($LASTEXITCODE) { throw "权重下载失败" }
$manifest = Get-Content weights\MANIFEST.json -Encoding UTF8 -Raw | ConvertFrom-Json
foreach ($group in @($manifest.weights, $manifest.sidecars)) {
    foreach ($item in $group.PSObject.Properties) {
        if ($item.Name -like 'best/*') {
            $path = Join-Path weights $item.Name
            if ((Get-FileHash -LiteralPath $path -Algorithm SHA256).Hash -ne $item.Value.sha256) {
                throw "权重或元数据不匹配 $path"
            }
        }
    }
}
```

苏军 V2 默认选 `soviet_v2_champion.bin`，东德 V2 默认选 `german_v2_r258_aligned.bin`。对照测试可显式选 `german_v2_r177_peak.bin`。V1 东德展示权重只供旧版展示或东德训练锚点，不能传给 V2 演示入口。

### 4. 先做离线干检

```powershell
python -B "$entry\realtime_demo.py" --dry-run --no-sound --no-duplex --no-save-replay --faction soviet --opponent german --difficulty 3 --map across_the_rhine_2v2 --model weights\best\soviet_v2_champion.bin
if ($LASTEXITCODE) { throw "离线干检失败" }
```

确认 `launch=false`、`scar_mode="syntax_only"`、`parameters=102377`、权重 SHA-256 和实时 DLL 哈希。此时 `authorization="not_checked_offline"`，不能据此声称已获得指挥官权限。要增加 MJA4 只读文本流检查，设置 `$env:COH2_DUPLEX_WEIGHTS = (Resolve-Path weights\best\unified_duplex.mja).Path` 并去掉 `--no-duplex`。不启用时保留该开关。

## 实机准备

这一步只在明确要求部署实机时执行。检查游戏进程为空，确认 Steam 和正版授权、主屏 2560×1440、用户本地档案完整，以及本人合法拥有苏军 5575 与东德 6117。当前 `bridgeB` 要同时核对这两项。发现缺项就停下并说明缺少什么。

| 输入 | 默认路径或设置 |
| --- | --- |
| 本机 Steam 正版安装 | `game/` 或 `COH2_GAME_DIR`，含匹配版本的 `RelicCoH2.exe` 和 `Archive.exe` |
| 同版本私有规则索引 | `local/rules/blueprints.jsonl` 或 `COH2_BLUEPRINTS`。应为本机合法导出的原始顺序，含 `blueprint`、`source_sha256` 和 `rules`。发布包不提供该文件或生成器 |
| 私有副本池 | `local/native_gym_workers/` 或 `COH2_WORKER_POOL`，不得指向游戏安装目录。首次部署需要足够空间 |
| 本人 Steam 本地档案 | 游戏文档目录中的现有文件。`COH2_LOCAL_ITEMS_DIR` 可定位已有本地文件，不能替代授权或跳过原档一致性检查 |

确认以上本地输入齐备后，首次在空的新位置执行 `python -B "$entry\prepare_local.py" --stage`。该命令创建私有副本，用本机工具生成自研规则包。已有副本仅执行 `python -B "$entry\prepare_local.py"`。程序核对版本、账户记录、两份属性归档与规则包。`server_entitlement_checked=false` 表明这只是本机记录核对，Steam 与 Relic 的校验依然有效。不得修改或绕过 `safety.py`，不得伪造库存、凭据或规则数据。

## 1× 全屏演示

只有用户明确要求启动且以上步骤通过，才执行下列命令。示例开启游戏声音和原生回放，关闭可选的中文文本流。

```powershell
if (Get-Process -Name Coh2Battle,RelicCoH2 -ErrorAction SilentlyContinue) { throw "已有游戏运行" }
python -B "$entry\realtime_demo.py" --faction soviet --opponent german --difficulty 3 --map across_the_rhine_2v2 --model weights\best\soviet_v2_champion.bin --with-sound --save-replay --no-duplex
```

结果写入 `coh2_native_gym/hook/build/realtime_unified_1v1_v2/demos/` 下的新目录。查看 `demo_result.json` 的开局校验、阵营与槽位、胜负来源、终局 VP、回放路径及退出状态。启用多模态后另有 `duplex_live.jsonl`。出现授权、库存、脚本哈希或显示模式错误时，保留错误信息，修复相应输入，再从离线干检开始。

## 训练和文件安全

训练前先运行 `run.py --plan`。公开检查点续训需要 `--reset-optimizer`，完整本地续训则核验同代 `.opt`。并发上限由 `COH2_V2_MAX_WORKERS` 控制。训练和无头评测不得保存录像，要求 `rec=0`。只清理本次任务拥有的临时轨迹，保护已有档案、私有副本和运行中的目录。不得向 Git 提交二进制权重、日志、游戏资源或账号信息。

源码开发使用 [完整构建和训练说明](docs/ARCHITECTURE_AND_TRAINING.md)。在独立工作目录验证两套 CTest 与全部离线测试，再进行发布。不要把任何历史战绩写成本次验证结果。
