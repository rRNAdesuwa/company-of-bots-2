## 本机标准地图池与 500 VP 胜利条件

推荐先用 **4 张 2v2、5 张 3v3、7 张 4v4**。这 16 张都通过了本机档案和静态布局核对。每张都有 3 个中立胜利点、2 个油点、2 个弹药点、两侧等数的地图入口和足额独立出生位。下表只标注档案证据，实际载入、开局双方 500 票与扣票情况以本次逐局记录为准。尚未逐图验证 AI 寻路或双方胜率。

**证据与范围。** 隔离实例 `sov_d2_fix_1215_w00/engine/RelicCoH2.module` 第 81、96–97 行引用 `CoH2/Archives` 下的 Data、MPScenarios、MPXP1Scenarios。两份地图档案分别读出 137、19 份有 `maxplayers` 的元数据，包含变体及非标准条目。以外部工具链 `promoter_coh2/lobby.py` 的 `MAP_CATALOG` 中 45 个多人图 ID 为可调度范围，交叉核验 46 条档案记录，`west_wall_4v4` 在两包都有。只读解析了 `.options`、`.info` 和同路径 `.sgb`，未导出游戏文件。按 `FOLDSMEG` 内的 `DATAEBPT`、`DATAENTI`、`DATAINFO`、`DATAEGRP` 对照实际放置实体、所属方和坐标。全部 46 条的槽数、不同出生位数和上述五类点位逐项匹配，平面坐标最大误差小于 0.000007。

**500 票设置。** `Data.sga/game/winconditions/victorypointplusannihilate.win` 的 `victory_point` 模式要求 VP 计数器，选项为 250、500、1000，默认 500。对应 `scar/prototype/vptickerwin-annihilate_functions.scar` 第 70、76、80、147、156、224 行从对局选项取初值，按队维护，每 4 个模拟秒按 VP 差扣票。这一模式同时包含歼灭终局，不能只看票数是否归零。对每张图还需读回初始票数、三 VP、实际玩家数和自然终局类型。

以下路径共用前缀 `MPScenarios.sga/scenarios/mp/`，同目录同名的 `.info` 给出容量。入口列为每侧入口数，点数包含 VP、油、弹药、普通点，排除出生位与基地。末列依次为两侧的 VP、油、弹药、普通点直线距离差异百分比，越低越接近。

| 槽 / 出生 | map_id | 档案相对路径 | 入口 | 点数 | 距离差异 % |
|---|---|---|---:|---:|---|
| 4 / 4 | `across_the_rhine_2v2` | `4p_across_the_rhine/4p_across_the_rhine.sgb` | 4 | 17 | 2.61 / 4.27 / 6.85 / 3.44 |
| 4 / 4 | `crossing_in_the_woods_2v2` | `4p_crossing_in_the_woods/4p_crossing_in_the_woods.sgb` | 2 | 17 | 3.06 / 1.44 / 2.84 / 2.28 |
| 4 / 4 | `fields_of_winnekendonk_2v2` | `4p_fields_of_winnekendonk/4p_fields_of_winnekendonk.sgb` | 2 | 17 | 2.66 / 0.80 / 1.93 / 1.51 |
| 4 / 4 | `rothe_erde_station` | `4p_rothe_erde_station/4p_rothe_erde_station.sgb` | 2 | 19 | 0.45 / 4.71 / 3.39 / 5.40 |
| 6 / 6 | `across_the_rhine_3v3` | `6p_across_the_rhine/6p_across_the_rhine.sgb` | 4 | 17 | 2.47 / 4.55 / 3.73 / 3.61 |
| 6 / 6 | `angermuende_3v3` | `6p_angermuende/6p_angermuende.sgb` | 3 | 19 | 2.36 / 2.52 / 6.91 / 3.04 |
| 6 / 6 | `fields_of_winnekendonk_3v3` | `6p_fields_of_winnekendonk/6p_fields_of_winnekendonk.sgb` | 2 | 17 | 6.83 / 4.29 / 4.76 / 6.32 |
| 6 / 6 | `hill_400_3v3` | `6p_hill_400/6p_hill_400.sgb` | 4 | 17 | 1.37 / 4.29 / 9.17 / 3.73 |
| 6 / 6 | `rzhev_3v3` | `6p_rzhev_frontline/6p_rzhev_frontline.sgb` | 4 | 17 | 2.93 / 6.29 / 1.10 / 4.70 |
| 8 / 8 | `angermuende_4v4` | `8p_angermuende/8p_angermuende.sgb` | 3 | 19 | 2.22 / 2.57 / 7.89 / 2.65 |
| 8 / 8 | `essen_steelworks` | `8p_essen_steelworks/8p_essen_steelworks.sgb` | 4 | 19 | 1.55 / 9.41 / 1.90 / 5.10 |
| 8 / 8 | `hill_400_4v4` | `8p_hill_400/8p_hill_400.sgb` | 4 | 17 | 2.13 / 4.29 / 9.17 / 3.73 |
| 8 / 8 | `redball_express` | `8p_redball_express/8p_redball_express.sgb` | 4 | 17 | 2.76 / 4.01 / 1.27 / 1.15 |
| 8 / 8 | `road_to_arnhem` | `8p_roadtoarnhem/roadtoarnhem.sgb` | 4 | 19 | 2.40 / 1.12 / 1.25 / 2.63 |
| 8 / 8 | `sittard` | `8p_sittard_2/8p_sittard_2.sgb` | 5 | 19 | 5.62 / 3.31 / 3.92 / 5.04 |
| 8 / 8 | `whiteball_express` | `8p_whiteball_express/8p_whiteball_express.sgb` | 4 | 17 | 1.21 / 1.95 / 0.50 / 2.71 |

**筛选口径。** 本次优先开放大厅可见、多人模式、明确无冰、无额外特殊点、两队各一处共享基地且地图入口等数的版本。静态出生点按 owner ID 排序等分，逐点核对其离本侧中心更近，两侧起始领地分别归各组首位。对每一类目标，取每个目标到本侧最近出生位的直线距离，双方各自从小到大排序成 A、B，再算 `200 × Σ|Aᵢ−Bᵢ| / Σ(Aᵢ+Bᵢ)`。本次取 VP 差异 ≤7%、其余各类 ≤10% 做初筛。这是审计自定的几何筛选，无法覆盖桥梁、掩体、路网、资源连通性、阵营或出生侧胜率。建议同图同阵容按出生侧镜像核验首个占点时间、卡路率与自然胜率，再扩大训练。训练集和留出集按布局家族分组，跨人数同图、Red Ball 和 White Ball 等近似版本放在同一组。

**排雷。** `8p_achelous_river` 实际 6 槽，`6p_swamps` 实际 8 槽，`8p_narva_v2` 的 `visible_in_lobby=false`。`4p_across_the_rhine` 的静态出生 owner 为 1000、1001、1003、1004，两个共享领地和入口归 1000 与 1003。运行时必须用实际队号与本地玩家身份建立关系，禁用静态编号、相邻编号或槽位奇偶推断敌我。入选图的 17–19 个静态点位不能当作所有场景和动态枚举的数组上限。旧工具链的 `VERIFIED_DIRECT_MAP_IDS` 在这 16 张里只含 `across_the_rhine_2v2`、`crossing_in_the_woods_2v2`、`hill_400_4v4`，该历史清单与本轮实机验收分开记录。

在审计目录运行 `python -B maps.py` 可只读复核。两次运行的 [maps.csv](maps.csv) 和 [maps.json](maps.json) 逐字节一致，分别提供 46 条路径、筛选失败项、成员 SHA-256 及档案计数与胜利条件摘要。
