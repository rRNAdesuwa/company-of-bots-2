"""Independent actual reward deltas against their continuous raw references."""
from pathlib import Path
import json,math


def close(a,b):
    if not math.isclose(a,b,rel_tol=1e-9,abs_tol=1e-11):raise ValueError(('actual reward differs',a,b))


def audit(folder):
    folder=Path(folder);report=json.loads((folder/'REPORT.json').read_bytes())
    meta=json.loads((folder/'trajectory.json').read_bytes());config=meta['reward_config']
    assert config==report['reward_config'] and config['reward_cap_mode']=='none'
    events=[json.loads(l) for l in (folder/'reward_events_complete.jsonl').open(encoding='utf8')]
    frames=[e for e in events if 'vp' in e.get('components',{}) and not e.get('terminated')]
    natives=[e for e in events if e.get('kind')=='native_infantry_exchange_reward']
    needed={(e['frame']['row_sequence'],e['frame']['completed_tick']) for e in frames+natives}
    raw={}
    owner=meta['roles']['model_player_id'];own=meta['roles']['model_team']-1;enemy=meta['roles']['enemy_team']-1
    for line in (folder/'episode_0001/states.jsonl').open('rb'):
        row=json.loads(line);key=(row.get('seq'),row.get('sample_completed_world_ticks'))
        if key not in needed:continue
        assert key not in raw
        aux=row['own_auxiliary'];assert aux['resource_player_id']==owner
        raw[key]=aux
    assert set(raw)==needed
    prev_clock=prev_seq=prev=None;absolute=total=0.;nonzero=0
    for event in frames:
        ref=event['frame'];aux=raw[ref['row_sequence'],ref['completed_tick']]
        assert aux['game_time']==ref['game_time'] and aux['resource_callback_sequence']==ref['callback_sequence']
        vp=aux['player_information']['domains']['public_vp'];assert vp['getter']=='VPTicker_GetTeamTickers'
        tickets={t['team_id']:t['tickets'] for t in vp['teams'] if t.get('available') and type(t.get('tickets')) is int}
        valid=vp.get('available') is True and own in tickets and enemy in tickets
        potential=(tickets[own]-tickets[enemy])/config['initial_tickets'] if valid and config['vp_enabled'] else None
        clock=aux['game_time'];seq=aux['resource_callback_sequence'];expected=0.
        if prev_seq is not None and seq==prev_seq:
            assert clock==prev_clock and event['status']=='duplicate_no_reward'
        elif prev_clock is not None and clock==prev_clock:
            assert event['status']=='nonadvancing_clock_baseline_reset'
            prev=None;prev_seq=seq
        else:
            assert event['status']=='frame'
            if potential is not None and prev is not None:expected=config['vp_weight']*(potential-prev)
            prev_clock,prev_seq,prev=clock,seq,potential
        close(event['components']['vp'],expected);close(event['reward'],expected)
        total+=expected;absolute+=abs(expected);nonzero+=expected!=0
        close(event['observed_absolute_totals']['vp'],absolute)
    prev_clock=prev_tick=prev=None;total_native=0.;native_nonzero=dk_total=dl_total=0;disabled=False
    for event in natives:
        ref=event['frame'];aux=raw[ref['row_sequence'],ref['completed_tick']]
        counters=aux['player_information']['domains']['own_battle_statistics']['counters']
        clock=aux['game_time'];tick=ref['completed_tick'];dk=dl=0;expected=0.
        duplicate=clock==prev_clock or tick==prev_tick
        values=[counters[k] for k in ('Stats_SoldiersKilled','Stats_InfantryLost')]
        if duplicate:assert event['status']=='duplicate_no_reward'
        else:
            prev_clock,prev_tick=clock,tick
            if disabled or not config['native_exchange_enabled']:assert event['status']=='disabled'
            elif not all(v['available'] for v in values):
                prev=None;assert event['status']=='unknown_no_reward_baseline_reset'
            else:
                now=tuple(v['value'] for v in values)
                if prev is None:assert event['status']=='baseline'
                else:
                    dk,dl=(a-b for a,b in zip(now,prev))
                    if dk<0 or dl<0:
                        disabled=True;dk=dl=0;assert event['status']=='counter_regression_disabled_for_episode'
                    else:
                        assert event['status']=='observed_native_delta'
                        expected=config['native_exchange_weight']*(dk-config['infantry_loss_multiplier']*dl)
                prev=now
        assert event['reward_version']==config['reward_version']
        close(event['delta_kills'],dk);close(event['delta_losses'],dl);close(event['reward'],expected)
        close(event['components']['native_infantry_exchange'],expected)
        total_native+=expected;close(event['cumulative_native_reward'],total_native)
        dk_total+=dk;dl_total+=dl;native_nonzero+=bool(dk or dl)
    terminals=[e for e in events if e.get('terminated')]
    assert len(terminals)==1 and events[-1]==terminals[0]
    terminal=terminals[0];evidence=meta['terminal']
    assert evidence==report['model_result']['terminal'] and evidence['natural_model_game_qualified'] is True
    assert evidence['native_poll_terminal'] is True and evidence['effective_terminal_reason']=='natural'
    assert evidence['winner_source'] in ('scar_ccm_winning_team','scar_vp_tickers')
    assert evidence['winner_team'] in (meta['roles']['model_team'],meta['roles']['enemy_team'])
    expected_terminal=1. if evidence['winner_team']==meta['roles']['model_team'] else -1.
    assert terminal['status']=='natural_terminal' and terminal['truncated'] is False
    close(terminal['reward'],expected_terminal);close(terminal['components']['terminal'],expected_terminal)
    close(terminal['components']['vp'],0.);close(terminal['components']['micro_exchange'],0.)
    return dict(status='PASS',raw_references=len(raw),vp_frames=len(frames),vp_nonzero=nonzero,
        native_events=len(natives),native_nonzero=native_nonzero,kills=dk_total,losses=dl_total,
        vp_reward=total,native_reward=total_native,reward_version=config['reward_version'],
        config=config,terminal_reward=expected_terminal,natural_winner_binding_verified=True,
        missing_intervals_never_bridged=True,optimizer_steps=0)
