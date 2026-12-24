# Company of Bots 2

在《英雄连 2》的本地隔离对局中，作战模型每次接收可见战场状态，选择宏观行动、微操和目标点。SCAR 将命令交给引擎，并在后续帧核对结果。项目同时提供无头训练、1× 全屏演示，以及只读的纯中文无 Embedding 原生全双工多模态模块。

[下载 Windows x64 最小运行包](https://github.com/rRNAdesuwa/company-of-bots-2/releases/download/v2.0.0/company-of-bots-2-minimal-runtime-v2.0.0-win64.zip) · [获取权重](https://huggingface.co/rrnadesu/company-of-bots-2) · [架构与训练](docs/ARCHITECTURE_AND_TRAINING.md) · [自动部署手册](AGENTS.md) · [MITNC-1.0](LICENSE)

## 先跑一次离线干检

在 Windows 10/11 x64 上将 Release ZIP 解压到一个新目录。打开 PowerShell，切换到解压目录，使用 CPython 3.12 x64。安装前按 `QUICKSTART.md` 校验 `MANIFEST.sha256`。源码开发者另见[从源码构建](docs/ARCHITECTURE_AND_TRAINING.md#从源码构建)。

```powershell
python -m pip install -r requirements-minimal.txt
$env:HF_HUB_DISABLE_XET = "1"
hf download rrnadesu/company-of-bots-2 --include "best/*" "MANIFEST.json" "LICENSE" --local-dir weights
$entry = "coh2_native_gym\hook\unified_1v1_v2"
python -B "$entry\realtime_demo.py" --dry-run --no-sound --no-duplex --no-save-replay --faction soviet --opponent german --difficulty 3 --map across_the_rhine_2v2 --model weights\best\soviet_v2_champion.bin
```

退出码应为 0。检查 JSON 中的 `launch=false`、`scar_mode="syntax_only"`、阵营、代数和哈希。干检编译不可部署的 Lua/SCAR 预览，既不启动游戏，也不检查玩家库存。`display_compatible=false` 表示当前主屏不满足实机演示要求。

**实机有额外前提。** 需要正版 Steam 游戏、有效本地档案、本人拥有的 5575 和 6117、匹配版本的本地规则索引以及独立私有副本。完成[实机准备](AGENTS.md#实机准备)并确认没有游戏进程后，才能明确选择启动演示。运行包不附带游戏文件、库存、第三方凭证或权重。

## 已发布的模型

下表是历史**模型对战内置专家 AI** 的测试记录。dVP 是每局己方剩余胜利点减去对方剩余胜利点的平均值。V2 评测使用 `explore=0`。

| 权重，位于 `best/` | 使用场景 | 历史结果 |
| --- | --- | --- |
| `soviet_v2_champion.bin` | 苏军 V2，R52 | 对东德单组 5/8，+132.5 dVP。合并 11/16，68.75%，+112.7 dVP |
| `german_v2_r258_aligned.bin` | 东德 V2，R258，训练与评测行为对齐后 | 对苏军 4/8，+10.88 dVP |
| `german_v2_r177_peak.bin` | 东德 V2，R177，跨阵营比较 | 对苏军 8/16，+38.38 dVP。对美英合计 4/4，+416.0 dVP |
| `german_v1_showcase.bin` | 东德 V1，R46，旧版展示与 V2 训练锚点 | 1× 全屏对苏军 2/2，终局 VP 为 20–0、118–0 |
| `unified_duplex.mja` | MJA4 中文流式推理 | 离线复核，两种子直接联合准确率均值 63.80%，无实机胜率结论 |

R258 对苏军的八局回读中，工兵修车生效 24 次、炮镜 11 次、紧急维修 4 次、两种地雷合计 14 次、补刀与倒车组合动作 17 次。完整计数见 [HF 清单](https://huggingface.co/rrnadesu/company-of-bots-2/blob/main/MANIFEST.json)。小样本、对手组成和引擎随机性都会影响比较。未核实的战报加成差异见[训练边界](docs/ARCHITECTURE_AND_TRAINING.md#结果与边界)。

## 代码按职责划分

| 层 | 入口 | 职责 |
| --- | --- | --- |
| JSON | [共享配置](coh2_native_gym/config)、[多模态配置](coh2_native_multimodal/architecture.json) | 八图池、阵营、单位、技能、24 个动作、先验、超参和部署路径 |
| C / C++ | [V2](coh2_native_gym/hook/unified_1v1_v2)、[C 运行时](coh2_native_multimodal/c_runtime) | 循环主干、战术打分、轨迹校验、PPO 更新和 MJA4 逐事件推理 |
| SCAR | [引擎扩展](coh2_native_gym/rl_gym_ext.scar)、[指挥官规则](coh2_native_gym/hook/commander_mod) | 战场观测、候选合法性、资源结算、动作执行与回读 |
| Python | [训练入口](coh2_native_gym/hook/unified_1v1_v2/run.py)、[演示入口](coh2_native_gym/hook/unified_1v1_v2/realtime_demo.py) | 计划、进程隔离、鉴权、校验和测试。多模态离线拟合使用 PyTorch |

V2 共有 102,377 个参数。启动时预读配置，帧内计算使用固定布局。无头版和全屏版直接编译同一份原生源码。修改接口尺寸或动作顺序时必须同步二进制接口并重跑测试。

**只查看训练计划**可以用下列命令。它不创建对局。公开权重未携带 Adam 状态，示例明确重置优化器。R258 的下一轮是 R259。

```powershell
python -B "$entry\run.py" --plan --seed 52 --only-faction german --resume-german weights\best\german_v2_r258_aligned.bin --reset-optimizer --german-soviet-games 16 --backbone-anchor-kl 0.04 --eval-west
```

实际训练需要通过本地鉴权并提供对应的 V1 锚点。参见[从计划到评测的完整流程](docs/ARCHITECTURE_AND_TRAINING.md)。AI 示范采集、模型训练和模型对战 AI 测试分别记录，术语见[项目约定](docs/TERMINOLOGY.md)。

## 未来规划 · 外部 LLM API Key 与世界书（Worldbook）

目标是让玩家能在对局中连续提问、纠正意图和打断解说，也能听懂或读懂模型为何改令。当前 [MJA4](coh2_native_multimodal/README.md) 已支持中文 UTF-8 分块、持续输入、让话与流式文本输出，在演示中只读战局。以下是下一阶段的设计，当前版本没有外部 LLM 接口，也不需要 API Key。

1. **按需接入外部语言模型。** 玩家自备 API Key，通过环境变量或本机凭据管理器提供。计划兼容 OpenAI 风格的接口及本机 Ollama、vLLM 服务。独立异步任务只接收经用户允许的可见战况摘要。密钥、库存和原始回放不进入提示词或日志。超时、断网、限流时，作战模型继续本地推理。
2. **编写可核验的世界书。** 每条记录写明阵营、地图、战术术语、触发条件、所需资源、冲突条件、失效时间和依据。例如玩家说“先保油，别追车”，系统只检索当前可见油点、可用反坦克手段和撤退条件。世界书与即时观测冲突时，以最新合法观测为准。
3. **让对话和战斗并行。** 外部语言模型给出带生效时限的目标建议。作战模型保留逐帧决策权，SCAR 继续检查视野、归属、费用与冷却。新指令到达时取消过期请求、截断旧解说，并让新意图进入下一次决策。语言模型不直接下发引擎命令。
4. **用可复查的对局验收。** 先做只读回放和影子评测，记录首字延迟、打断延迟、过期建议丢弃率、事实错误和帧耗时，再比较相同地图与对手上的胜率、dVP 和动作生效回读。把“玩家提出了什么、模型采纳了什么、引擎实际做了什么”分开呈现。

## 许可

源码、配置、文档与发布权重适用 [MIT + NO CLAUDE（MITNC-1.0）](LICENSE)，包含排除条款和再分发条件。游戏及第三方资产归各自权利人所有。
