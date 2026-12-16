# 配装来源取证附页

2026-12-16，时间为 JST。只读本机文件，未启动零售游戏、调用服务或保存任何明文账号和物品实例编号。

## 前端三槽的实物证据

本机当前 Steam 账号的 `userdata/<ActiveUser>/231430/remote/loading.log` 是 CoH2 的多阵营配装存档。原检查把扩展名为 `.log` 的 Steam 远程存储文件当成普通日志，漏掉了这份存档。这里的 remote 指本机 Steam 客户端保存的内容。没有连接云端核对服务器版本。

两处同名文件长度均为 7,216 字节，修改时间均为 2026-12-16 16:21:14.487459+09:00。实际内容和可解析性不同。

| 取证位置 | SHA-256 | 同一账号的只读解析结果 |
| --- | --- | --- |
| Steam 的 `231430/remote/loading.log` | `04bc708ebcbeb5f007e1fd675b88b4bbc3d124ef38aac18a040ee52bb967d906` | 版本 18，5 项 `loadouts`，空 `configurations`，空 `custom`。另有 `breadcrumbs` |
| Documents 的 `My Games/Company of Heroes 2/loading.log` | `b4b80124cb236378629a841d8be6788b8ac199d772c4afe9515f90b66ec2da2a` | 当前账号常规解码未通过。拒绝将其视为有效副本 |
| 同账号 Documents 的 `*item-coh2-coh2.dat` | `2517ce5be2697c682701afda9f8a42521377dec819fc7845e6ee82538857f004` | 版本 13，101 个实例，供关联物品定义 |

`231430/remotecache.vdf` 第 29–40 行中，`loading.log` 记录大小为 7,216，`syncstate=1`。本地文件的 SHA-1 与第 36 行完全一致，均为 `8b2a56602b207b4537b05eee5abcd645b354ec8b`。

[只读读取器](loadout_log.py) 在系统 Python 3.12 与 Promoter_COH2 环境两次得到同一结果。将 Steam 存档的 `id` 作为阵营键，按数字后缀读取三个字段。每个非空字段在该存档中为类型 1 的实例引用。再按同账号 DAT 的 `itemInstances[].id` 关联 `itemDefinition.id`，12/12 个非空槽均匹配。下表只列定义编号。

| 阵营 | commander0 | commander1 | commander2 |
| --- | ---: | ---: | ---: |
| 苏军 soviet | 5575 | 5576 | 6120 |
| 东德 german | 6116 | 452454 | 6117 |
| 西德 west_german | 452452 | 186418 | 186417 |
| 美军 aef | 186413 | 186415 | 186414 |
| 英军 british | 空 | 空 | 空 |

字段在文件中的出现顺序是 0、2、1。DAT 对局位置 3 的美军遍历顺序为 186415、186414、186413。两种遍历顺序都不能代替槽号。苏军第三项与 [较早的同账号前端快照](history_evidence.md) 的 6119 有别，本次以最新可解析 Steam 存档的 6120 为准。

## 数据流和核查依据

- **REA 证据** `ev_868f35d0c153700e8786d78955e0e1defafc7156fe7fac6f1aab8ab17769f7d8` 为 `inspect_pe_resources` 的 PE 身份和资源清单。目标 `game/RelicCoH2.exe` 为 x64、52,867,544 字节，SHA-256 为 `568d7c64f90bb878b397f4bd7b655efa1a1a139e230c386f4c26ab378c0e8e32`，与 D 盘 SteamLibrary 原版相同。REA 未配置 Ghidra 和 IDA，Hopper 不支持当前主机，无法用其深度提供程序解析函数。
- **本机 pefile 和 Capstone 证据** 下表按 PE 的函数范围、引用、调用点与参数复核。数值为原版映像内 RVA。逐段与双槽种子 `sov_d2_fix_1215_w00/engine/Coh2Battle.exe` 的相同 RVA 对比，表中 14 个函数的代码范围均相同。后者完整 SHA-256 为 `b17936071ba635a290f51ea7b7cb9251dd5aa4528196b6569ff724050f7c5670`。这些是文件层面的证据，不能证明某次启动执行过每条分支。

| 路径 | 函数 RVA | 核对结果 |
| --- | --- | --- |
| 读取配装 | `4fce50`、`4e4ee0` | `4fcfe9` 传入 `loading.log`，提交平台读取，保存请求号供回调匹配 |
| 平台实现 | `1c19a20`、`1c19720`、`353680` | 平台表 `2424580` 的 +40h 和 +38h 对应读写，包含 `PlatformReadUserFileJob`、`PlatformWriteUserFileJob` 和 `SteamPlatform.cpp`。两者取 `2c19fa8` 所指的初始化器，使用 `STEAMREMOTESTORAGE_INTERFACE_VERSION014` |
| 回调和本地后备 | `4fd050`、`4e4d80` | 读事件匹配请求号后，结果 0 使用平台返回的缓冲。该缓冲解析失败或部分其他结果才尝试 `userdata` 本地目录的 `loading.log`。另有直接退出该段的分支。没有证据表明所有失败都会回退 |
| 账号与解码 | `3534b0`、`4e4300`、`d115b0` | 客户端使用 `SteamUser020` 的账号上下文读取存档，去掉 4 字节前缀后解析配置。读取器仅用当前 ActiveUser 关联原件，以有限字面量语法解析，禁止执行文件内的 Lua |
| 解析 | `4fa2f0`、`4fca50` | `4fd25d` 调用配置解析，先处理 `version`、`loadouts`，再处理 `configurations` 里的 `loadouts` 与 `selected`。单项解析含 `commander%u`、`bulletin%u`、`swatches` 等字段。实文件的预设集合为空 |
| 保存 | `4fda90`、`4fd690`、`4e43d0` | `4fd7e4` 的 `commander%u` 循环写入 0 至 2，`4fe314` 指向 `loading.log`。存在本地用户文件与平台用户文件两个输出通路 |

## 解释边界

原版前端的多阵营显示有独立的存档依据。DAT 中的 `m_GetInventoryItemsEvent` 只提供当次库存及对局位置快照。操作系统上的文件读回既不能替代库存授权，也没有证明某场游戏中的实际槽位。原生程序中另可找到 RLink 的 `ItemLoadoutCache` 和 `ItemGetItemLoadoutsEvent` 字符串，单靠这些名称无法断言该用户的三个槽来自某个在线服务。

隔离入口只向临时用户目录复制指定文件，双槽种子本次亦无 `loading.log`。游戏设置为离线也不能据此排除 Steam 客户端返回已缓存的平台用户文件。应在同账号合法会话中先观察前端活动阵营和三个实例，再与本地参与者导入集合、SessionSetup 包装、Player 实槽按身份关联。若前端三项齐全而会话只含美军，问题在交接层。若前端本身缺失，才进一步区分平台读取、活动阵营选择和初始化时间。不得通过改写库存地点、加载其他账号文件或注入定义来替代合法装备。
