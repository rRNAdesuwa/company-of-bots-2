# CoH2 离线训练与实机演示的指挥官可行性调研

2026-12-18（JST） · Windows 版 CoH2 4.0.24336.0 · Steam 构建 8972565 · 只读核查

## 结论与决策

**首选路线 1b，用官方 Win Condition Pack 在本地自定义遭遇战里对称禁用指挥官。** Relic 明确给出了规则开关。在独立的胜利条件 `.win` 中设置下行，保留情报简报、外观与终结打击。沿用原版 500 票胜利点及歼灭判定，人口上限 100。首轮只需验证胜利条件包，保留原版 AI 配装表和现有模型权重。[Relic 的胜利条件格式，第 89–90 行](https://modding.companyofheroes.com/win-condition-file-format)

```lua
permitted_categories = intel_bulletin + skin_pack + vehicle_decal + fatality
```

**有两个必须分开验收的问题。** 第一，实际进入这项规则的本地对局，双方特别是游戏内置 AI 是否确实无法选将和取得专属效果。第二，训练与演示能否通过获准的正常入口选中同一份包。官方明确支持按类别禁用，本机已有同写法的包，但在现有自动开局代码中未查到指定自定义胜利条件的步骤。本回合未实测，不能交付“隔离环境 0 对 0 已打通”的结论。

| 用户目标 | 建议 | 当前可证范围 |
| --- | --- | --- |
| 让双方在指挥官方面公平 | **1b 先验收** | 有官方开关、本机包样本、原版对照资料和回放判据。另有情报简报差异，详见下文 |
| 恢复原版三个候选槽 | **2 单独用正常 Steam 原版人工验证** | 当前活动账号的本机存档确有苏军和东德各三项。能否带入新对局需看实际登录、库存同步和建局 |
| 使模型学会按 CP 使用技能 | **1a 后续做独立模组规则** | 可设计自定义战术树，需验证技能前置、收费、游戏 AI 使用和模型动作接入。没有找到受支持的填充库存槽接口 |

**许可范围影响最终能否共用。** 官方模组格式、原版人工单人局和外部自动操控是三个不同问题。现有 `Coh2Battle.exe` 是项目改制的运行程序，演示和训练都依赖外部桥。不能把官方支持 `.sga` 推广为对改制程序、第三方 DLL、自动建局或模型代打的许可。没有找到覆盖这些行为的明确授权。因此下文的共用评分表示规则的潜力，录屏结束并获批后，建议先在**干净的官方客户端**里用官方工具制作的本地包做人工单人验证。自动接入另受许可和技术条件约束。

## 一、本机究竟缺了什么

### 1. 账号配装和对局不是同一份数据

按 Windows 实际 Documents 路径、Steam 的 `SteamPath` 与 `ActiveUser` 定位文件。只对当前账号做文件指纹复核，未输出账号、实例号、令牌或缓存明文。以下三份文件的 SHA-256 全值与 [12 月 16 日配装取证](../commander_audit/loadout_static.md) 一致，表内仅列前 12 位。阵营及物品关联沿用这批相同字节的[脱敏解析结果](../realtime_tactics_audit/phase2_evidence/loadout.json)，没有运行预检、同步或登录程序。

| 文件或目录 | 本次复核 | 能说明什么 |
| --- | --- | --- |
| Steam 客户端 `userdata\<ActiveUser>\231430\remote\loading.log` | 7,216 字节，`04bc708ebcbe`。本地 `remotecache.vdf` 第 29–40 行的大小、SHA-1 匹配，`syncstate=1` | v18 多阵营存档，5 份 `loadouts`，12 个非空引用均关联到同账号库存定义。不能证明服务器当前许可 |
| Documents 下 `loading.log` | 同长，`b4b80124cb23` | 内容不同。历史解析未通过，不能当作 Steam 那份的等价副本 |
| Documents 下活动账号 `*item-coh2-coh2.dat` | 6,494 字节，`2517ce5be269`，与双槽种子同哈希。目录中共两份账号文件 | v13 库存 101 项。历史解析的对局位置 3 只有美军 186415、186414、186413，苏德已保存的六项在位置 0。位置遍历顺序不能充当槽序 |
| `local.ini`、`configuration_user.lua`、`Cache` | `local.ini` 第 17、29 行为 `latest_race=german`、`recommended_loadout=1`。`Cache\Data\Game` 下只有 `COH2Cloud.swf` | 两份设置文件未见阵营三槽表。另有 `live.dat`、物品类别及捆绑缓存、`AutomatchCache.dat`，文件存在本身不证明装备或授权 |

按 `commander0/1/2` 后缀排序，列的是定义号。用户看到的“苏军三个，换德军也有”有本机存档支持。

| 阵营 | Steam 本地保存的三个槽 | 隔离局既有前端记录 |
| --- | --- | --- |
| 苏军 `soviet` | **5575、5576、6120** | 5575、5576、5580 |
| 东德 `german` | **6116、452454、6117** | 5570、5571、5572 |
| 西德 `west_german` | 452452、186418、186417 | 非本次苏德对照目标 |
| 美军 `aef` | 186413、186415、186414 | 同上 |
| 英军 `british` | 三槽空 | 同上 |

`remote` 指 Steam 客户端本机目录。存档匹配、库存记录、服务器授权和本局可用性分别判断。蓝图中的 `store_item=gamepassdefaultcommanders`、`common`、`rare` 或出现在默认列表，也都不能单独证明“基础版自带”或目前拥有。仅对游戏正常确认的本人内容做原生验证。独立技能原型再限于核实为基础版的条目，无法确认就排除。

### 2. 五份归档回放给出了双方不对称的直接证据

本次只读取已结束的 `.rec`，没有启动回放。五份回放中，模型控制的人类槽均写了 **3 个空条目**，内置 AI 侧均有 **3 个 CPU 候选**。每份在回放 tick 9 都出现 1 条 `PCMD_SetCommander`，其 CPU 物品载荷与该局候选之一逐字节相同。三项是候选，一局选其中一名。没有证据支持同时使用三棵技能树。

| 归档，按文件名时间定位 | SHA-256 前 8 位 | 本地 / CPU 指挥官数量字段偏移，十进制 | CPU 候选蓝图号 → 选将命令匹配项（定义号） |
| --- | --- | --- | --- |
| [12/18 15:46 东德，完整局](../demo_runs/unified_1v1/20261218_154657_999691_german_vs_soviet/demo_result.json) | `43ae38a4` | 1824 / 1995 | 苏军 14919、22、2253 → **22（5579）** |
| [12/18 16:41 东德，中断局](../demo_runs/unified_1v1/20261218_164107_025336_german_vs_soviet/demo_result.json) | `c9c8ce16` | 1824 / 1995 | 同组 → **2253（7543）** |
| [12/17 16:10 苏军，中断局](../eval_realtime_soviet_d3_20261217_161000/) | `3d166bff` | 1824 / 1999 | 东德 2247、2249、2 → **2（6117）** |
| [12/17 16:22 苏军，完整局](../eval_realtime_soviet_d3_audio_20261217_162244/) | `dee89d15` | 1824 / 1999 | 同组 → **2（6117）** |
| [12/17 17:01 苏军，中断局](../eval_realtime_soviet_p4r3_r06_20261217_170135/) | `2ade46a1` | 1797 / 1972 | 同组 → **2247（7538）** |

12 月 18 日完整局的 [native.log](../demo_runs/unified_1v1/20261218_154657_999691_german_vs_soviet/native.log) 第 1、6–8、12 行记录离线边界、己方东德人类槽 1003 且内置 AI 关闭、苏军 1001 为专家 AI（`actualDiff=3`）、禁探索。对应结果第 78–110 行显示己方 `(0,0)×3`、对方 `(2,2)×3`，并写明 `selection_enabled=false`、`loadout_verified=false`。单凭这些类型不能证明已选将。回放另外记录了匹配 5579 的选将命令、14 条加强型 IL-2 空袭命令（蓝图 3472）和 6 条突击队召唤命令（359），两者都在 5579 技能链上（BP 2410、1091、1224，BP 记法见文末）。**这是对方 AI 发出的命令计数，无法据此确认每次扣费、出兵或命中。** 不据此估算胜率损失。

**还有一项独立差异。** 五局己方三条 `Bulletin` 也全空。敌方苏军为 14、83、129，敌方东德为 119、20、100，与下文 AI 配装表同时吻合。只禁指挥官足以单独检验指挥官影响。若目标还包括消除情报简报带来的配装加成，第二组另用 `permitted_categories = skin_pack + vehicle_decal + fatality`，保留外观及终结打击。双方资源、阵营、难度差异仍需独立记录，尤其不能把专家 AI 的基础规则改动算作指挥官效果。

**回放复核方法。** 对照工具链 `src\promoter_coh2\replay_decoder.py` 第 456–510、551–574、630–663、723–793 行，按版本 24336 分块、逐 tick、逐命令检查边界，未执行项目解析器。数量 3 后三个 `0x0001` 为空，`0x0109` 带玩家物品载荷，`0x0206` 带 CPU 载荷。类型 99、子类型 `0x16` 按完整 7 字节 CPU 条目与头部匹配，不套用普通玩家实例解析，也不把回放玩家字节直接当世界席位号。完整东德局的选将命令体起点 2542，尾部 7 字节与头部 2006 处相同。类型 86 的技能号用本机属性表复核。

这也解释了[旧审计第 114–133 行](demo_combat_gap_audit.md)中一份回放后段越界的差异。工具链的 `u16` 命令长度已含自身 2 字节，旧 `coh2_ai_lab/coh2_ai_lab/replay/rec_decode.py` 第 466–486 行又前进了 2 字节。按前者逐层校验，五份都能走到文件末尾，包括 219,810 字节的中断局。文件边界完整不等于对局自然结束。

**旧样本对照。** Documents 的 `playback` 共 285 个回放。排除 `temp.rec`，仅查其余 284 份头部。235 份三席旧记录的苏军人类槽为 5575、5576、**6119**，46 份双席和 2 份四席苏军记录均为空，另 1 份为单人战役。旧记录只说明不同入口曾经产生过带物品或空槽的回放，不认定为当前账号、现行双槽、当前在线状态或独立模型测试。今天保存的苏军第三槽是 **6120**。

## 二、路线 1 的控制边界

### 三槽、选将、解锁、执行由不同层负责

[Feral 的 CoH2 Steam 版手册](https://www.feralinteractive.com/en/manuals/companyofheroes2/latest/steam/)在 Loadout 和 Commanders 两节说明各阵营分别保存配装，最多带三名，一局用一名，按指挥点逐项开放。该手册用于解释玩法，Windows 侧判断依据是本机文件、原版脚本与回放。

| 环节 | 实证 | 对官方模组的意义 |
| --- | --- | --- |
| 前端保存与本局带入 | 本人每阵营存档、库存实例和本地参与者会话物品可能不同。既有记录可区分 `SessionSetup` 类型、实际玩家槽与已选状态 | 原生三槽依赖游戏认可的装备和本局交接。单独一个 `SessionSetup`、库存文件或蓝图名都不足以说明全部状态 |
| 对局允许哪些类别 | `.win` 的 `permitted_categories` 缺省允许全部，显式为 0 禁全部，可单独排除 `commander` | 允许某类只让原本有效的物品有资格使用。它不分配物品，也不把三个空槽补满 |
| 选中后有哪些技能 | `attrib/commander` 定义阵营、物品定义、能力引用。`commander_ability` 可指向能力或升级。`army_bag.abilities` 中可以预先列出仍需前置的技能 | 能读到技能或看到按钮，尚不能证明已获得对应升级。自定义面板可独立制作 |
| 何时可用及如何生效 | `upgrade`、`abilities` 及相关生产表含 CP、玩家升级、建筑、目标、人口、费用、冷却和动作 | SCAR 可查条件和请求施放。技能是否执行、扣费、产生效果要分别验证 |

本机 `AttribArchive.sga` 目录含 80 个 `attrib/commander`、271 个 `attrib/commander_ability`、5 个 `attrib/army`、1,454 个 `attrib/abilities` 和 1,377 个 `attrib/upgrade` 条目。这里计的是归档条目，不代表账号拥有数量或编辑器的可编辑清单。

`Tools\WSciteAPI\BIA_enums.api` 第 272、281、324、430、459、566 行有能力事件、`GE_PlayerCommanderSelected`、`PCMD_SetCommander`、`RT_Command` 及解锁界面事件。事件名和枚举不能替代可调用的三槽设置函数。检索本机 API、`Data.sga` 中 88 份 SCAR、74 份 Lua、10 份 .win 和 AI 脚本，结合[既有绑定清单](../commander_audit/bindings.txt)，未找到能在遭遇战合法创建或填入库存槽的 `Player_SetCommander`、`Player_GetCommanders` 或同等公开入口。`XP1_SetActiveCommander` 是战役接口。[SCAR 函数索引](https://scardoc.coh.fi/function_list.htm)中的 `UI_SetAbilityCardVisibility` 只描述显示状态。结论限于可核实的公开机制。

### 路线 1b　先禁类别，保留原版战斗规则

**为什么优先选择 Win Condition。** [官方格式](https://modding.companyofheroes.com/win-condition-file-format)直接规定如何禁指挥官。[Tuning Pack 说明](https://modding.companyofheroes.com/property-bag-group-pack)允许调整属性和 AI 个性文件，但没有承诺能在建局前覆盖库存配装。把 `permitted_categories` 写进 `.win`，让引擎在应用胜利条件时处理，不依赖逐项屏蔽施放或逐席猜测 AI 人选。缺省省略该字段会放行全部，写 `0` 还会关掉其他类别。

**AI 三项候选确有数据表。** 在 `AttribArchive.sga!attrib/tuning/tuning.rgd` 的 `loadout_info` 下，`default_loadouts`、`ai_loadouts`、`recommended_tow_loadouts` 分开。`ai_loadouts` 共 22 组。标为 `multiplayer` 的苏、东德各 4 组，西德、美军、英军各 2 组。另有按场景与年份区分的组。这里的 `multiplayer` 是属性中的场景分类，不能据此判断本地局发生过联网战斗。

- 本次五份回放与 `ai_loadouts.loadout@3`（苏军）和 `loadout@7`（东德）的指挥官、情报简报顺序逐项相符。蓝图行号见 BP 9836、2377、2383、2385、2401、2410、2414 及[对照清单](../commander_audit/crosscheck.txt)第 3–13 行。同一组三候选出现不同选将命令，候选表不等于最终选择算法。
- 本机扫描的 59 份 `ai_settings`、38 份 `ai_personality` 以及 `Data.sga` 的 21 份 `.ai`、29 份 `.squadai` 未见明确的全局禁选开关。`ai_ability` 可以关联具体技能，无法据此认定能清空候选。`game/aiarmyplans.lua` 写的是旧 COHO 和盟军步兵等示例，未见其驱动本版苏德三槽的证据。
- Documents 的 20 个 Tuning 包中，13 个含 `attrib/army/`，3 个含 `attrib/commander/`，3 个含 `attrib/commander_ability/`，**没有一个含 `attrib/tuning/tuning.rgd`**。例如 `339354805.sga` 有 31 个指挥官和 17 个指挥官能力条目。既有成品证明有过这种归档结构。较早的[编辑器社区实测](https://www.coh2.org/topic/44505/switching-commander-abilities)记录过这两类编辑受限。缺少本机当前编辑器可克隆范围、载入时序及空表回退证据，不能断言这些表今天可写，也不能由零样本推出绝对不可写。

**判断。** 不推荐靠 Tuning 清空 `ai_loadouts` 来保证 0 对 0。即便编辑器允许，也要证明前端采用新表、空表不会回退、其他配装和场景不受波及。逐项移除 `army` 能力还可能漏掉被动、建筑和生产解锁，影响常规单位。若类别规则在 AI 侧失效，先定位仍然可用的路径，不能把隐藏头像、AI 本局没放技能或关闭整个 AI 当作成功。

### 路线 1a　自制战术树可验证，原版三槽不承诺

[官方属性说明](https://modding.companyofheroes.com/attributes)区分覆盖根属性和新增属性。[Win Condition Pack](https://modding.companyofheroes.com/win-condition-pack)可包含 `.win`、`.scar` 以及属性，[SCAR 界面文档](https://modding.companyofheroes.com/scripting-ui)支持按钮、面板与标签。建议先在 1b 规则下做一个清楚标为“模组战术”的单技能原型。可用 Tuning Pack 定义经允许的阵营能力、模组专属科技条件与技能费用，用胜利条件 SCAR 管理互斥选择、显示和核验。若不需覆盖根属性，可先验证只用包含新增属性的 Win Condition Pack。引用自制蓝图遵循 `<mod GUID>:<名称>`。不要依赖原生三槽已有物品才启动自定义面板。

**为什么 `Player_AddAbility` 不足以恢复指挥官。** 以苏军 5575 为例，BP 2405 的第一项指向 `guard_troops`。BP 2629 的 `commander_ability_bag.ability` 为空，`upgrade` 指向 `guard_troops`。BP 11187 是玩家升级。BP 2280 的苏军 `army_bag.abilities` 第 15 项已经有 `cmd_guard_troops`。BP 1215 仍要求该玩家升级、2 CP 和真实费用。因此把能力再加一次不能据以断定已解锁，更不会在库存面板创建 5575。

| 仅供核准后选样的静态规则 | 前置和目标 | 原版费用、冷却与效果核验 |
| --- | --- | --- |
| 5575 的 `cmd_guard_troops`，BP 1215 | `guard_troops`、2 CP、位置目标，另核人口与落点 | 360 人力，36 秒。核对新己方 `guards_troops_mp` 小队、所属人和唯一小队号 |
| 6120 的 `il-2_recon`，BP 2398、2280、1087 | `il-2_recon` 升级、4 CP、位置目标 | 60 弹药，90 秒。核对侦察效果、视野变化与冷却。该项只作费用示例，使用前另核基础版资格 |

这两项的 `required_resource.command` 是门槛，`cost.command=0`，成功时不要求 CP 下降。保留游戏的自然 CP、视野、人口、科技、冷却和经济约束。使用官方编辑器允许的自制分支条件，与原生库存、物品号和原生指挥官授权解耦。不能核准来源、原版前置不能在官方规则内满足或编辑器不开放时，缩到允许的基础能力。不要直接发放原版指挥官升级、免费造兵、增加 CP 或手工扣资源来模拟成功。

**SCAR 可用范围。** 本机 `BIA_ScarFunctions.api` 第 160、183、232、238–239、724、730–733、771、782、788、804、817、861、865 行及 `Data.sga!scar/command.scar` 第 1106–1109、1240–1267 行支持以下判断。

1. 用 `Player_GetResource(p, RT_Command)` 读 CP，分开检查 `Player_HasUpgrade`、`Player_HasAbility` 以及目标对应的 `Player_CanCastAbilityOn…`。`Player_AddAbility` 是加玩家能力，原版 `scar/theatreofwar.scar` 第 351 行和 `scar/fatalities/fatalities.scar` 第 39 行有使用例。`Player_SetAbilityAvailability` 等改变可用性，均非装备接口。
2. 仅对已合法开放的模组技能发正常请求。位置型可参考 `Cmd_Ability(p, bp, pos, nil, false, false)`，明确保留费用和前置检查。玩家分支按有无位置、方向转入三种 `Command_Player…Ability`，不传递排队参数。目标小队、载具标记、被动与工厂生产需分别处理。
3. 选将、升级标记为真、达到 CP、可以施放、请求返回、扣费、效果出现分项记录。[历史 B1](../commander_audit/history_evidence.md)第 27–32 行有 0 CP 已见升级、2 CP 后才可施放、队表仍没有相应新单位的实例。SCAR 回调先做原版阳性对照，不能从未触发的回调推出已禁用。
4. 双方应看到各自合法的同类机会。AI 不会因为有自定义按钮就自动学会选择。先用不需点选的单条规则验证两边的资格，再验证 AI 是否有相应的能力使用配置和真实行为。例如 BP 1931 的 `ai_ability` 引用了 `il-2_recon`，还需实测内置 AI 是否识别模组技能。只给本地玩家的版本限功能调试，不能进入公平评测。规则控制器成功或 AI 成功均不能记作模型掌握。

## 三、本机打包、发现模组和真正加载

### 安装状态

| 检查点 | 现场事实 | 决策含义 |
| --- | --- | --- |
| Steam 库 | `libraryfolders.vdf` 列出 E 盘 Steam 与 `D:\SteamLibrary`。`D:\SteamLibrary\steamapps\appmanifest_231430.acf` 指向 `common\Company of Heroes 2`，构建 8972565 | 该目录是联接点，经项目 `game` 指向 `F:\Programs\Promoter_Game_training\E_work\game`。三处不是三套独立安装 |
| 游戏及工具 | `RelicCoH2.exe` 与种子 `Coh2Battle.exe` 均为 52,867,544 字节，版本同为 4.0.24336.0，SHA-256 前 12 位分别为 `568d7c64f90b`、`b17936071ba6`。零售目录有 `Archive.exe`（2,255,872 字节）、`WorldBuilder_CoH_2.exe`、`Tools\WSciteAPI` | 版本号相同不代表同一运行程序。项目工具链 `battle_runtime.py` 第 90–93、141–165 行明确使用另行处理的程序 |
| Mod Tools | 两库均未见 `appmanifest_313220.acf`、`appmanifest_379800.acf`。在所查 Steam 常规目录、游戏目录及 PATH 未找到完整的 Mod Builder 和 Attribute Editor 工具链 | [Tools 313220](https://steamdb.info/app/313220/config/) 和 [Tools Data 379800](https://steamdb.info/app/379800/) 是核查线索。无法排除其他位置的手工安装。按[官方 Mod Builder 指南](https://modding.companyofheroes.com/mod-builder)从 Steam 工具库核实及安装，当前未安装或启动任何东西 |
| 原版基线 | Steam 指向的目录存在 `CoH2\Data\scar\winconditions\None.scar` 项目包装、`promoter_*.lua`、`CoH2\Data\attrib\ebps` 下 215 份松散 RGD。种子也有 215 份。Documents 最近的 `warnings.log` 第 3 行含 `-dev` | 不能把这个路径直接当干净对照。未判定松散数据是否被实际采用。后续需另核无开发覆盖的官方环境，不能在联接点上直接执行修复、覆盖或清理 |

[Archive Tool 文档](https://modding.companyofheroes.com/archive)说明 `Archive.exe` 负责按归档定义封装。[Mod Builder](https://modding.companyofheroes.com/mod-builder)还负责编译源文件及组织模组结构。旧 `game\mods\invincible_mods\README.md` 第 19–20 行曾记录直接建包失败。当前磁盘有包，仅能证明文件存在，无法证明本机现有工具可重建。未运行 `Archive.exe`，也未选用旧改包或任何无敌属性。

### 文件与加载证据

- **官方标准路径。** [Tuning Pack 向导](https://modding.companyofheroes.com/property-bag-group-pack-wizard)和 [Win Condition 向导](https://modding.companyofheroes.com/win-condition-pack-wizard)分别将构建产物放到 Documents 下的 `My Games\Company of Heroes 2\mods\tuning` 与 `mods\gamemode`。在自定义游戏选项中分别选择调整包或胜利条件。本地测试不要求发布到创意工坊。两个程序旁的 `RelicCoH2.module` 第 15、16 行都有相同的 `PropertyBagGroupPackFolder` 和 `WinConditionPackFolder` 声明。第 22 行的 `CommanderPackFolder` 字样本身不构成官方开放库存槽编辑的证据。
- **本机零售端。** Documents 中有 5 个 `mods\tuning\all_units_invincible_*.sga`、15 个 `tuning\subscriptions` 包、10 个 `gamemode\subscriptions` 包。`mods\gamemode` 根下没有独立包。`warnings.log` 第 113 行登记安装目录的 `ArdennesAssault.sga`，114–133 行登记上述 20 个 Tuning，134–143 行登记 10 个游戏模式。第 277、313–314、324 行依次有库存、物品及配装管理器初始化和登录结果 0。该次记录能证明扫描，未证明某个自定义包在完全离线时已选中并生效。
- **本机隔离端。** 检查 `native_gym_workers\*\user\warnings.log` 共 56 份，均出现 `Coh2Battle`、`-userdir` 和安装侧 `ArdennesAssault.sga`。51 份中共 82 条 `Win Condition Qualified Name`，全部为 `00000000000000000000000000000000:16123440`，未见用户自定义 Tuning 或 Game Mode 归档登记。种子日志第 3、75、217–218、224–225、231、266 行对应私有目录、内置包、登录 −1、扩展错误 −4、`victory_point`、加载模组阶段及原版 VP 脚本成功。所查训练实例的用户目录里没有自定义 `.sga` 可供检验，不能从这些负样本推断引擎不支持。
- **结论分级。** 零售原生自定义游戏有官方支持和本地发现证据。断网后、指定新 `-userdir` 后是否从该根扫描并可手选，仍要独立验证。改制程序有目录声明和内置包初始化证据，**缺少隔离用户包被发现、被选择和在局内生效的完整链条**。没有找到官方保证的命令行选包参数。单放文件、看到 `Mod Packs` 或加 `-dev` 都不能证明选中了包。

### 现成包能否直接用

本次在内存中以只读方式查阅 10 个游戏模式归档中的 166 份 `.win`，两个例子尤其有用。

| 本机 `mods\gamemode\subscriptions` 中的包 | 归档内可核实的设计 | 不直接使用的原因 |
| --- | --- | --- |
| `815639070.sga`，SHA-256 前缀 `8365f1cb` | `game/winconditions/default.win` 第 1–5 行名称为 `AN - No Commanders & 500 PopCap`，第 5 行正是本文开头的类别表达式 | 第 8–14 行替换胜利点。`scar/winconditions/default.scar` 第 60–70 行设置 500 人口并只对非人类席位移除多种火箭炮、自行火炮生产。会改变胜负规则及 AI 战斗力 |
| `536957797.sga`，前缀 `6262fdc0` | `wcfilevp.win` 第 5–8 行为 VP 显示，并排除指挥官与简报。`scarfilevp.scar` 第 8、12、27 行引入、初始化 `DoctrinePanel` | 是自制战术界面的参考。[作者说明](https://steamcommunity.com/sharedfiles/filedetails/?id=536957797)要求配套 Wikinger Tuning。不能将其当原版单变量对照，也不复制其实现 |

**最小包的参照。** 两端 `Data.sga!game/winconditions/victorypointplusannihilate.win` 字节一致，原版名 `victory_point`，脚本 `DATA:Scar/WinConditions/VictoryPointPlusAnnihilate.scar`，显示 `vp_ticker`，票数 250 / 500（默认）/ 1000，未指定类别限制。该脚本第 9–23 行引入歼灭判定并注册 `VPTicker_OnInit`，`scar/prototype/vptickerwin-annihilate_functions.scar` 第 70 行从 `Setup_GetWinConditionOption()` 获取初值。后续用自己的唯一名称和包标识，仅改变指挥官类别许可，优先验证能否直接引用原版脚本或由官方包装脚本单次引入，保留原版条件和初始化顺序。不要沿用向导默认的歼灭模板，不替换地图脚本，不重复注册计票器。路径解析和选项传递须实测。

## 四、路线 2 与现有训练、演示的接入条件

### 为何 Steam 有配装，演示却为空

**`-userdir` 是最小化的私有目录，并非全空。** [演示入口](../hook/unified_1v1/realtime_demo.py)第 151–175、197–216、461–471 行通过 [realtime_duel.py](../realtime_duel.py)第 73–83、145–155 行设置 `COH2_LOOP_LOCAL_PARTY=1`、`COH2_LOOP_LOCAL_ONLY=1`、`COH2_LOOP_OFFLINE=1`，直接使用 `Coh2Battle.exe`、`-multiple_instances -userdir <stage>\user` 和 `launch_via_steam=False`。演示为 1 倍速可见桌面。当前适配器明确拒绝经 Steam 启动。

[isolated_stage.py](../isolated_stage.py)第 21–47、106–119、122–155 行按活动账号查找已有离线 DAT，临时目录带入种子的 `live.dat`、`configuration_user.lua`、`local.ini` 和图形模板，阵营选择仅更新私有 `latest_race`。没有把 Steam 的多阵营存档或 Documents 用户模组目录作为常规输入。共享的是种子的游戏归档。已有静态证据显示，配装管理器可请求平台用户文件，部分失败分支才尝试本地文件。仅凭 `-userdir` 不能确定 Steam 客户端是否返回过缓存。

**既有四组对照已经排除“只补文件就行”。** [基线苏军](../realtime_tactics_audit/phase2_evidence/handoff_sov/handoff.json)、[基线东德](../realtime_tactics_audit/phase2_evidence/handoff_ger/handoff.json)、[历史副本苏军](../realtime_tactics_audit/phase2_evidence/copy_sov/handoff.json)、[历史副本东德](../realtime_tactics_audit/phase2_evidence/copy_ger/handoff.json)当时没有挂模型，对手为普通 AI（Standard，实际枚举 1）。四组均有库存 101 项、本地会话 7 项，匹配位置 3 的三个美军物品，与活动苏德阵营前端匹配 0/3，己方包装三项全零。两组历史副本也一样。参见[配装纠偏第 28–39 行](../commander_audit/loadout_correction.md)。

因此可定位到两处差异，即**原版保存值未完整反映在私有前端，活动阵营装备又未进入本地会话**。无法精确断言哪一个文件打开、平台返回、房间刷新时点或引擎检查造成清槽。用户已经登录 Steam 与私有对局已获配装是不同事实。`AET_Login` 历史结果仅供比较，未查询本次远端授权。

### 为什么不能直接改一个离线开关

| 约束 | 代码和现场依据 | 实际影响 |
| --- | --- | --- |
| 启动与隔离 | [coh2_frame_bridge.cpp](../hook/src/coh2_frame_bridge.cpp) 第 302–331 行还识别改制本地入口。可见版生成的 `private/src/roster.inc` 第 63–70 行核验私有路径和三个本地标志。演示入口第 282–294 行、`python/u_worker.py` 第 75、136、260 行核验离线隔离 | 去掉环境变量不等于原生 Steam 登录，反而会破坏当前启动与验收约束。日志中的网络边界只描述游戏导入项 |
| 房间与选包 | 工具链 `tools/spectator_probe.py` 第 152–174 行生成场景、队伍大小和请求数据。`src/promoter_coh2/lobby.py` 第 19、234–249 行只列 VP 和歼灭，未见独立包标识。[session_bootstrap.cpp](../hook/src/session_bootstrap.cpp) 第 1051–1074 行的本地分支用 `Game_StartSkirmish` 传场景和回调，不走正常人工选项流程 | 没有显式指定 Tuning 或 Win Condition 包的步骤，也没有等待真实三槽交接的验收。是否继承上次选项未知。不能把预选、扫描或同名当作选中 |
| SCAR 与胜负 | [统一演示入口](../hook/unified_1v1/realtime_demo.py) 第 180–213 行绑定独立生成的会话脚本、桥和摘要。`hook/build/unified_1v1/example.scar` 第 531–557、637–642、686–694、715–742、3450 行用配置填模式、依赖 VP 及歼灭回调、核验 500 票。两版 `u_worker.py` 第 39–44 行要求 `victory_point` 和 500/500 | SCAR 桥与官方胜利条件是两个入口。模式字段可能来自请求，计票器还可能按目标修正。已有核验不能证明包身份。重复初始化、回调失效或改了胜负定义都足以污染训练 |
| 记录与回放 | 演示入口第 392–400、426–450 行过滤日志，只从已关闭写入的私有 `playback/temp.rec` 归档，`export=False`。[replay_archive.py](../replay_archive.py) 第 42–81 行校验新鲜度、大小和摘要。训练 `u_worker.py` 第 158–176、247–250 行专门阻止录像 | 现存演示 `warnings.txt` 没保留完整模组登记和胜利条件限定名。原生人工局写入位置和生命周期不同。不得让私有流程指向真实用户根。新模组录像要在相同版本、包标识、内容摘要和依赖下另验回放 |

**路线 2 适合人工确认原生配置。** 录制结束并获批后，在无项目改动生效的官方客户端，通过本人正常 Steam 和 Relic 登录，仅创建本地单人自定义遭遇战，核对苏军与东德各自的菜单、房间、入局三槽和已选状态。允许正常认证与同步，不进入匹配、公共房间或其他玩家对战。若要求物理断网，这条路线不能保证刷新授权。本机存档足以解释用户的观察，当前没有证据表明可合规地把登录会话交给既有桥。不要把外部 DLL、私有脚本装载、自动重开或回放收尾逻辑移到已登录客户端。

### 对当前模型权重的影响

本次复核了 [policy.py](../hook/unified_1v1/policy.py) 第 16–17、30–36 行和 [joint.h](../hook/unified_1v1/joint.h) 第 5–16、27–38 行。默认东德第 1645 代、苏军第 1639 代均为 `U1V1`，99,081 个参数，396,340 字节，文件摘要与演示入口第 27–34 行一致。已有七类附加动作是倒车、规避、绿盾、沙包、重操、维修和合并。当前未见按三槽、CP 和指挥官技能进行自主决策的动作头。现有 [rl_gym_ext.scar](../rl_gym_ext.scar) 第 310–345、561–609 行的付费调用主要面向小队，不能代表具备玩家级指挥官决策。

- **1b** 无需增改模型输入输出。权重可保留，敌方可用单位和技能分布会改变，旧胜率、回报、对局难度不可直接横比。按包摘要和允许类别分组评测。
- **2** 即便原生三槽恢复，演示入口第 265–279、507–508 行仅观察类型，未启用选将。桥里历史 `RequestOwnedCommander` 只接受实槽中唯一的 5575，并非通用选将。[原始实现](../hook/src/session_bootstrap.cpp)第 805–867 行和两份生成版 `gym_engine.h` 第 715–720 行还显示生产候选跳过 `is_callin`，专家分支另跳过苏军 `u==14`。简单恢复面板不能让旧权重学会这些动作。
- **1a** 在允许接入的前提下，先冻结原权重。用独立、可关闭、带版本的观测和决策分支表示等待、互斥路线、技能、目标，记录 CP、前置、成本、人口、可见性、冷却和拒绝原因。关闭新增功能时逐帧比对原输入、动作分布与命令。先只记录建议，再以合法样本训练新分支，避免把新选项直接塞进原有概率分布。参见[历史兼容方案](../commander_audit/policy_evidence.md)第 35–39 行。

## 五、评分、合规判断与最小验证

每项 1–5 分，越高越好。“开发成本”高分代表改动少，按达到对应目标所需工作估计。“共用”评估同一套规则覆盖离线训练和实机演示的技术潜力，“合规安全性”仅评估表中限定的官方用法。四项等权，均为工程判断，不是成功概率或许可认定。

| 路线 | 训练与演示共用 | 开发成本 | 合规安全性 | 现有权重兼容 | 总分 | 主要取舍 |
| --- | ---: | ---: | ---: | ---: | ---: | --- |
| **1b　胜利条件对称禁用** | 4 | 4 | 5 | 5 | **18/20** | 明确的官方类别开关。首要不确定性是自动开局能否选包、AI 是否同样受限 |
| **2　原版登录，人工单人局** | 1 | 5 | 5 | 2 | **13/20** | 最快核对原生三槽，不能据此接入现有自动演示或批量离线训练。低成本仅指人工验证 |
| **1a　独立战术树** | 4 | 1 | 4 | 2 | **11/20** | 能设计真正有技能的玩法，需核基础内容来源、实现 AI 与模型的选择、目标和效果核验 |

**许可判断。** [Relic 模组规则](https://modding.companyofheroes.com/legal:modding-rules)与 [CoH2 Mod Tools 许可](https://store.steampowered.com/eula/379800_eula_0)限制以免费提供 DLC 为唯一目的、整类发放 DLC、作弊内容及未获许可的程序改动。本报告采用更窄范围，只考虑自制本地规则、本人可合法使用且核实为基础版的技能，或由原生前端验证的本人实际配装。既有第三方模组只作结构证据，不复制或分发。

[游戏许可第 6 节](https://store.steampowered.com/eula/231430_eula_0)和 [Steam 订户协议第 4 节 B、C](https://store.steampowered.com/subscriber_agreement/?l=english#4)还约束未经许可的执行干预及非人控自动化。未找到“断网、只打电脑就自动豁免”的依据。**三条路线都不为当前外部自动控制链提供额外授权。** 若要将官方模组用于模型自动操作、改制程序或并行实例，应先明确适用许可或取得相应授权。未能确认时，保留原版人工验证及已有合法数据的离线分析，不把自动化迁入真实登录会话。不写缓存、伪造身份、修改物品位置、操作会话内存或绕过反作弊。本节是技术范围及许可风险评估。

### 录屏结束且用户另行批准后，按顺序验证

1. **先建立原版对照。** 核实官方安装无项目覆盖生效，使用正常前端、无外部桥、单人自定义、同一地图、固定出生点、标准资源与迷雾、100 人口、500 VP、己方内置 AI 关闭。首轮固定专家 AI（实际枚举 3）以匹配演示，两个方向使用同样设置。原版无包，苏军和东德各一局，记录菜单、房间、入局候选、选中一名、自然增长的 CP 和至少一项合法技能。若要检查普通 AI，用 Standard（枚举 1）单列。原版若未观察到选将，就缺少阳性对照，不能据此宣布禁用成功。
2. **只做一个变量。** 用官方 Tools 新建独立 Win Condition Pack，按上文保留 VP 与歼灭规则，唯一玩法改动为排除 `commander`。记录唯一包 GUID、名称、版本、文件摘要与所选票数。只在本地选用，不发布、不叠加其他 Tuning。苏、东德各换边一局，形成首轮最小的 2 局原版加 2 局有包对照。
3. **逐层验收。** 先看选择界面，再看当次 `warnings.log` 的 `ARC` 路径和包标识、`GAME -- Win Condition Qualified Name`、`Win Condition Name`、`SimWorld::LoadWinCondition` 成功记录及自制规则独有标记。不能接受仍是原版全零 GUID 且没有其他生效证据的样本。核对 500/500 起票、正常扣票、人口、难度、原版歼灭及 VP 终局，检查无双计票和 SCAR 错误。两个终局分支若首轮未覆盖，再补缺项。
4. **验证双方功能真的关闭。** 以回放头查各席候选，命令流查 CPU 与人类选择和专属动作，用经阳性对照确认有效的事件、升级及可施放检查交叉验证。覆盖开局、自然到达 2 CP 和更高门槛、终局。不能只看图标、一次没有出兵或仅查三项升级。若回放仍序列化候选但双方均被规则可靠禁用，记为“功能禁用，槽记录仍在”，不可写成“三槽物理清零”。选将命令仍出现需查拒绝与效果，无法排除 AI 获益则不通过。实际得到专属升级、技能或单位即回退调查。再按需要加做同时排除简报的对照。
5. **分开测离线与隔离。** 保持同一包和地图，在官方允许的离线单人入口先复测正常用户根，再单独验证新 `-userdir` 下的 `mods\gamemode\<自制包>.sga`。若需要 1a，另用可观测、无战斗加成的 `mods\tuning\<自制包>.sga` 单独验收。确认扫描来自期望路径、前端可选、实际加载和效果一致，排除从原目录重复发现。只带自制包，不搬账号文件。普通根有效而隔离根不显示时，先查目录发现。显示但进入原版则查选择交接。
6. **评估自动化共用条件。** 仅在外部自动操作和相应运行环境获明确许可、且有受支持的选包方式后，先分别核实单个隔离训练实例与单个 1 倍速演示实例的实际限定名、包内容、同一规则标记及双方状态，演示另验录像可完整重放。若自动入口不能选择或会退回原版，停在人工验证结论，不动现有离线边界，不放行批量训练或宣称已公平。通过后再以冻结权重、同地图换边做独立模型对战 AI 测试。
7. **只有确需技能才追加 1a。** 在确认基础版使用资格后，先测一个位置型能力。自然低于门槛、资源不足、无效目标和冷却中均应被拒绝且不产生效果。满足条件时，核对扣费（计入同期收入）、冷却和新单位或侦察效果。人工与脚本的验证结果分别记录。只有模型自主选择、发出请求并观察到效果才计为模型成功。

**停止条件和恢复。** 发现正常登录需要改变项目隔离措施、需改写库存、使用未授权接入、胜利条件回落、AI 仍获专属效果、回放不同步或原版规则变化，均不进入下一阶段。恢复时通过正常选项取消自制包并复核原版限定名，无需改动账号、原版数据归档或权重。AI 示范采集、模型训练、模型对战 AI 测试分别记账。本次三个环节均未新运行。

## 证据定位与本次边界

- 项目相对链接从本报告所在目录出发。`hook/build` 下的生成文件均相对 `coh2_native_gym`，核对 `unified_1v1` 与 `realtime_unified_1v1`。二者的 `python/u_worker.py` 哈希一致。外部工具链根为 `F:\Programs\Promoter_Game_training\coh2training\fresh_start_20261004\toolchain`。
- **BP 行号** 指同一 `fresh_start_20261004\rules\blueprints.jsonl`。对正文核查的关键蓝图，以源摘要与现有 `AttribArchive.sga` 中解压条目逐项核对。两端该归档 SHA-256 前缀均为 `c257ac2aa893`。归档规则不代表未核实的运行时覆盖结果。读取方式参照[项目中的 SGA 目录说明与读取逻辑](../commander_audit/archive_scan.py)第 22–47 行，未执行该文件的写出流程。
- 双槽种子位于 `F:\Programs\Promoter_Game_training\coh2training\native_gym_workers\sov_d2_fix_1215_w00`。用户文档根为 `%USERPROFILE%\Documents\My Games\Company of Heroes 2`。历史来源另见[指挥官审计](../commander_audit/commander_audit.md)、[历史交接证据](../commander_audit/history_evidence.md)、[配装修订](../commander_audit/loadout_correction.md)和[原版规则摘录](../commander_audit/rules.txt)。
- 本回合仅查本机静态文件、活动账号路径信息和公开资料。未读取运行中游戏内存，未启动、注入、重启、结束游戏进程或控制全屏窗口，未调用朗读及音频程序，未写游戏、用户配置、缓存、项目源码或权重。唯一交付写入为本报告。所有新建包、启动验证和接入工作均留待录屏结束且用户另行批准后。
