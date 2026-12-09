> 术语修订（2026-10-22）：模型＝本项目神经网络模型；AI＝游戏内置AI；外置脚本称规则控制器，单位个体称兵模。历史状态仍属于原记录时间，不构成当前运行指令。完整约定：E:/work/Programming/Promoter_Game_training/docs/TERMINOLOGY.md

# Minimal controlled Soviet trial observer

This is trial-only SOURCE, not an adopted native callback or an actual-game result.
The old AI collection v4 extension and parser stay unchanged.

Use `promoter_trial_combined.scar` as the single session SCAR payload, or concatenate
the exact pinned retained capability bridge followed by this trial extension.
The actual bootstrap/deployment stays under root's control. No loose `None.scar`
copy is necessary for the native adapter's staged session-SCAR path.

The trial renderer must transform its retained Lua configuration with
`render_trial_config.render_trial_session_config_lua(base_lua, model_player_index=...)`.
The index is **one-based `World_GetPlayerAt` roster index**, not an inferred native
world ID. An actual `model_player_id` can instead be supplied after it is known.
When both are supplied they must identify the same roster player. If neither is
available before bootstrap, only a unique Soviet human or AI-origin slot with
`AI_IsEnabled(player)==false` is eligible, and its actual `Player_GetID` must equal
the request's observer world ID. Multiple eligible players reject.

The transform preserves the original episode token and config values except
`read_only_observer=false`, and adds `trial_resource_owner_mode=trial_model_controlled`
plus optional model ID/index. Missing trial mode, old read-only config, unknown
role, enabled native AI, or observer mismatch reject before resource reads.
This observer does **not disable AI**: root's bootstrap/role receipt must prove
the model player is disabled and the German enemy's actual Easy AI is enabled.

The read-only `GET_VISIBILITY` route keeps the original callback sequence,
exact token, one `World_GetGameTime` sample, owner-bound balances/rates,
optional population, own squad/member/motion census and engine FOW-visible IDs.
The retained bridge's cross-player diagnostic vision census is reduced to only
the requested observer's entry before it reaches the trial parser. Opponent
inventory/queues/upgrades/hidden positions are not added.

New wire fields:

* `aux_resource_owner_mode=trial_model_controlled`
* `aux_resource_producer_version=controlled_soviet_resource_owner_v5`
* `aux_resource_player_is_ai`, `aux_resource_player_is_human` are actual booleans
  encoded 0/1; `aux_resource_player_ai_enabled=0` is checked, not assumed.
* Existing callback/owner/getter/unit fields remain, with no foreign/human fallback.
* `aux_information_schema=controlled_player_information_v1`
* `aux_information_hex` is hex UTF-8 JSON, internally capped at 64KiB decoded.

The JSON envelope is `{schema,player_id,game_time,domains}`; its clock is exactly
the same callback sample as `aux_game_time`. `domains.public_vp` uses the real
roster's `Player_GetTeam` IDs with `World_GetTeamVictoryTicker`, stores availability
per team, and returns `null` for an unavailable ticker. It never guesses 0/1
team IDs or fills missing VP/population with zero. `extended_information` explicitly
remains unavailable with `reason=minimal_trial_scope`.

The new producer is a version declaration; actual loaded-file SHA/adoption needs
bootstrap evidence. Engine rate semantics are per game second, with upkeep/gross
decomposition and runtime calibration unproved. There is no full legal-menu,
queue, technology, territory, cooldown, effect or command-success guarantee.
Those information gaps remain in the prior `CURRENT_INFORMATION_GAPS.json`.

Tests are pure Lua5.1 engine mocks and configuration tests. They exercise ownership,
field names, FOW filtering and syntax; they do not validate native API runtime,
model consumption, wins, Easy difficulty adoption, or actual ten games.
