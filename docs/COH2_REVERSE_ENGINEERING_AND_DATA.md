# 《英雄连 2》逆向工程成果与真引擎数据采集/后处理管线

> 本文档补充说明项目的底层引擎工程部分：**《英雄连 2》原生引擎逆向接入、FOW 干净观测协议、多进程隔离采集与二进制轨迹后处理管线**。神经网络结构（Dual-Brain CfC LNN-MoE 联合主干与无 `nn.Embedding` 原生多模态）与训练入口见 [ARCHITECTURE_AND_TRAINING.md](ARCHITECTURE_AND_TRAINING.md)。

---

## 1. 引擎逆向核心成果（`RelicCoH2.exe`）

所有原生逆向代码均开源在 [`coh2_native_gym/hook/unified_1v1_v2/native/`](../coh2_native_gym/hook/unified_1v1_v2/native)，并在加载前通过双层安全校验（Python 层 SHA-256 校验 + 进程内 PE `TimeDateStamp = 0x62A8E808` & `SizeOfImage = 0x03537000` 校验），版本不匹配直接 fail-closed，绝不盲写内存。

### 1.1 进程内 Lua 5.1 C-API 直连（零键鼠模拟、零文件轮询）
实现位置：[`gym_engine.h`](../coh2_native_gym/hook/unified_1v1_v2/native/gym_engine.h)

| 逆向符号 | 相对虚拟地址 (RVA) | 作用 |
| :--- | :--- | :--- |
| `lua_tolstring` | `0x008E1640` | 在引擎帧内直接读取 SCAR 组装的观测帧字符串 |
| `lua_pushlstring` | `0x008E18E0` | 向 SCAR 零拷贝返回本步决策命令串 |
| `lua_pushcclosure` | `0x008E1A90` | 将 C++ 观测解析、策略推理与轨迹记录函数注册为 Lua C 闭包 |
| `lua_setfield` | `0x008E1F00` | 挂载到 Lua 全局表 (`LUA_GLOBALSINDEX = -10002`)，供 SCAR 同步调用 |

- **工程收益**：观测采集、策略前向推理（CfC LNN-MoE + 24 条件头）、轨迹内存写入与命令下发全部发生在**同一个游戏模拟帧内**，单步延迟微秒级，不存在外部 OCR 误识别、窗口焦点丢失或 IPC 帧错位。

### 1.2 无头零渲染与多帧突发加速（FastSim Burst）
实现位置：[`fastsim_burst.h`](../coh2_native_gym/hook/unified_1v1_v2/native/fastsim_burst.h)、[`coh2_frame_bridge.cpp`](../coh2_native_gym/hook/unified_1v1_v2/native/coh2_frame_bridge.cpp)

| 逆向挂钩点 / 全局变量 | 相对虚拟地址 (RVA) | 逆向机理与用途 |
| :--- | :--- | :--- |
| `GameApp::RunFrame -> MainTick` | `0x004BE945` (`-> 0x004BDE50`) | 在单次主循环内执行 `burst` 次连续 `MainTick + SimFlush` 突发推进 |
| `SimFlush` | `0x004BE981` (`-> 0x00817060`) | 镜像引擎原生刷新路径（检查 `[app+0x10] != 0` 后对 `[app+0x4F8]` 执行刷新），确保突发帧之间状态一致 |
| `SimUpdate` / `SimulationController::Pause` | `0x00817005` / `0x00835AA0` | 监控模拟步进并恢复离线引导偶发暂停态 |
| `ScarUpdate` / `SimWorld` | `0x00817019` / `0x0052D51D` | 分项计时统计 SCAR 与世界模拟真实耗时 |
| `UI Update (Ui1 / Ui2 / Ui3)` | `0x004BE027` / `0x004BE045` / `0x004BE074` | 无头训练模式下可安全跳过冗余 UI 轮询开销 |
| `WorldGlobal` / `SimTick` | `0x02DC7D30` / `0x02DC7EBC` | 监测 `WorldGlobal + 0x190` 终局状态标志：一旦对局结束，立即打断 burst 并平滑恢复 1× 时钟，防止终局回放/清理阶段崩溃 |
| D3D9/D3D11 `Present` & Windows 时钟 API | `QPC` / `GetTickCount64` / `timeGetTime` / `Sleep` | 无头模式抑制 GPU Present、默认不分配像素共享内存、提供平滑无跳变虚拟加速时钟；实机演示版则保持原生 1× 渲染 |

### 1.3 无界面程序化自建房引导（Zero-UI Session Bootstrap）
实现位置：[`session_bootstrap.cpp`](../coh2_native_gym/hook/unified_1v1_v2/native/session_bootstrap.cpp)

- **绕开脆弱的 UI 模拟点击**：直接操作零售版大厅底层对象模型——通过 `PartyManager` (`0x02D0BFE0`) → `HostParty` (`0x0068ED10`，宿主机 `Party` 位于 `+0x10`) → 嵌入式 `MatchInfo` (`+0x80`)，依次调用原生 `GetPartySlotCount` (`0x0050A070`)、`SetPartySlotAi` (`0x00515770`)、`ClosePartySlot` (`0x00506490`) 与 `StartPartyModel` (`0x00529A60`)。
- **关键逆向避坑**：厘清了 `HostedParty` 嵌入式 `MatchInfo` (`+0x80`) 与直连遭遇战 `Party` (`+0x220`) 的结构偏移差异，彻底解决了 2v2/4v4 房间槽位读取为 0 的历史难题。
- **SCAR 注入**：待对局前端 SCAR 宿主 (`kScarFrontendOwnerPtrRva = 0x02DC7EB0`) 就绪后，经注册绑定 `kFrontendDoStringRva` (`0x0082EC20`) 安全注入观测与控制脚本。

### 1.4 合规指挥官机制与游戏规则/武器数据逆向
实现位置：[`coh2_native_gym/hook/commander_mod/`](../coh2_native_gym/hook/commander_mod)、[`weapons.py`](../coh2_native_gym/hook/unified_1v1_v2/weapons.py)、[`features.scar`](../coh2_native_gym/hook/unified_1v1_v2/features.scar)

- 明确离线自动引导不经过在线匹配大厅时原生指挥官槽位为空的根因；
- 在**严格不绕过 Steam/Relic 鉴权、不伪造库存**的前提下，`safety.py` 仅做本机账户所有权只读核验，引擎内通过 SCAR 账本完整还原真实 CP、人力、弹药、油料、人口、冷却与 HQ 转发技能逻辑，并撤销未授权伴生研究；
- 逆向梳理引擎内 15 类载具引擎/主炮严重临界损伤名称（`Entity_HasCritical`）、满血修复判据（`hp >= 0.995` 且无严重损伤才清红灯），以及从本机合法解包规则中提取多阵营武器射程/移动精度/压制弹道参数与 269 蓝图编目。

---

## 2. 严格 FOW-Clean 观测协议（`R1` 线协议）

实现位置：[`protocol.h`](../coh2_native_gym/hook/unified_1v1_v2/native/protocol.h)、[`rl_gym_ext.scar`](../coh2_native_gym/rl_gym_ext.scar)

每步 SCAR 将当前帧打包为带 64 位摘要、严格字节长度与单调递增帧号校验的文本协议 `R1|<digest>|<frame>|<seats>|<bytes>|<b>|<p>|<s>|<a>|<e>|<f>`，C++ 侧使用 `std::from_chars` 零拷贝严格解析并校验有限性与实体 ID 唯一性（任一字段异常即 fail-closed）：

1. **`H`（全局态 40 字段）**：时间、三资源存量与每分钟流速、人口/上限（固定校验 100）、双方 VP（`0..500`）、HQ 血量与双方坐标、T0–T4 建筑完工/在建掩码与生产实体 ID、东德 Phase 2–4 进度、碉堡与待续建工地、医疗/反甲升级、队列长度、击杀/战损与命令账本。
2. **`X`（合法性阻塞 5 字段）**：`blocked_units`、`blocked_phases`、`build_pending`、`upgrade_pending`、`can_mobilize`。
3. **`B`（生产建筑）**：T1–T4 实体 ID、坐标、血量。
4. **`P`（地图战略点，至少含 3 个 VP 点且按 EID 稳定排序）**：点类型（`0=领土, 1=油, 2=弹, 3=VP`）、归属（`-1/0/1`）、坐标、补给连通态、占点贡献小队 ID、局部危险度（`0..3`）。
5. **`S`（己方每支小队 23 字段）**：`sq_id`、兵种索引、坐标、血量比、当前/最大兵模数、压制、撤退/交战/掩体/移动/占点/驻防、老练度、升级、可补人、近基地、建造中、受阻、队列、架设与战术角色。
6. **`E` / `A` / `F`（视野内敌方小队 / 盟友 / 工事 10 字段）**：严格只采集己方视野可见实体，包含角色、坐标、血量比、载具/机枪/反坦克炮/迫击炮标志与压制值。
7. **24 维条件实战特征注入（[`features.scar`](../coh2_native_gym/hook/unified_1v1_v2/features.scar)）**：对每一笔条件决策在特征尾部 `160..183` 注入实时逐武器硬点火力对比（当前距离、`d±5m`、`8m` 贴脸）、严重临界损伤、装填进度、残血斩杀估算、直瞄射界与实时 CP/资源余额。

---

## 3. 真引擎数据采集架构与二进制轨迹格式

### 3.1 多进程隔离采集（[`episodes.py`](../coh2_native_gym/hook/unified_1v1_v2/episodes.py)、[`pool_storage.py`](../coh2_native_gym/hook/unified_1v1_v2/pool_storage.py)）
- **独立私有副本沙盒**：绝不污染用户正版 Steam 安装目录与个人存档；每个并发槽位拥有独立运行目录与环境变量隔离。
- **动态资源保护**：根据可用内存与可选 `COH2_V2_MAX_WORKERS` 动态分批并发，杜绝同时拉起过多实例击穿 Windows 虚拟内存提交上限；训练与无头评测强制 `.rec=0`，每局结束校验进程归零、文件清理与自然终局。
- **失败隔离**：超时、瞬时 OS/引擎错误按单槽独立重试，已完成自然终局的结果绝不重跑刷分，残局绝不进入训练集。

### 3.2 二进制轨迹结构（`GYM4` + `UJT2`）
定义位置：[`gym_traj.h`](../coh2_native_gym/hook/unified_1v1_v2/native/gym_traj.h)、[`joint.h`](../coh2_native_gym/hook/unified_1v1_v2/joint.h)

每局自然终局后由 C++ 一次性落盘二进制 `.traj`，避免对局中高频磁盘 I/O 拖慢引擎：

- **`GymTrajHeader`（`GYM4`）**：阵营、对手难度、胜负、终局双方 VP、局时、各类步数（`n_mac/n_mic/n_pt`）、科技/中坦/命令统计、采样温度与总回报。
- **`GymMacStep[]`**：`x[52]`、`h_in[64]`、`dt`、`t_sec`、最多 20 个合法候选索引与先验偏置、`chosen_ci`、`logp_cand`、3 位门控掩码/选择/`logp_gates`。
- **`GymMicStep[]`**：`sq_id`、`x[48]`、`h_in[44]`、`dt`、`t_sec`、12 位合法指令掩码、`chosen_ord`、`logp_ord`。
- **`GymPtStep[]`**：`sq_h[44]`、`t_sec`、最多 `20×16` 候选点特征、`chosen_ci`、`logp_pt`。
- **`JSuffix` + `JDecision[]`（`UJT2` 后缀）**：记录全部 24 个条件战术头的决策瞬间——帧号、`sq_id`、合法掩码、动作选择、采样 `logp`、`184` 维完整特征 `x[184]`，以及**后续帧回读结果**（`status`、`readSec`、`endSec`、`hp0/hp1`、`progress`）。

---

## 4. 数据后处理与训练对齐关键设计

1. **命令回执 ≠ 动作生效（状态回读过滤）**  
   SCAR 层对每类战术动作建立独立账本与后续帧核验（如倒车检查真实位移与朝向、修车检查血量净升与满血去红灯、地雷/建筑检查完工实体或取消退款、补刀检查攻击目标确认），防止把“发了命令但被引擎拒绝/打断”的假阳性当成有效样本。
2. **Train/Eval 分布严格对齐（根治贪心断崖）**  
   早期发现：若探索模式（`explore=1`）对部分动作头附加额外探索偏移或放宽资源预览，PPO 会在偏移分布上优化，导致真实 logit 漂过 0 阈值后在确定性部署（`explore=0`）时断崖归零。现已统一两套桥接、预览与 PPO 的同一原始打分函数 `j_score`，确保底层概率零偏差。
3. **纯终局回报与稀疏头防漂移（[`ppo.cpp`](../coh2_native_gym/hook/unified_1v1_v2/ppo.cpp)）**  
   - 统一采用纯胜负/VP 终局回报 `2.5 * sign + 1.4 * dVP / 500` 与批内留一基线优势，不引入手工局部塑形奖励；
   - 本批无合法机会的条件战术头梯度强制置零（阻止 Adam 动量/衰减把冷门头悄悄推死）；
   - 同时约束主干单步 KL、主干相对冻结基线的联合锚点 KL、条件头逐族单步 KL，以及对称跨零贪心翻转保护。
4. **纯中文原生多模态数据切片（[`coh2_native_multimodal/`](../coh2_native_multimodal)）**  
   直接从真实对局事件流与中文战术语料构造无词表 UTF-8 字节块流式样本，同步训练动作预测、门控中文文本生成与中途打断（barge-in）让话机制，并导出为零依赖 C11 二进制格式 `MJA4`（可在实时演示中只读挂接，不影响作战模型帧率）。
