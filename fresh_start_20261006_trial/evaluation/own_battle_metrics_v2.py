"""Callback-bound lightweight OWN stocks, population and native kill/loss ratios.

These measurements do not award rewards or change actions. Native player
statistics attribute kills to OWN; they do not establish per-hit damage, the
cause of every loss, a victim identity, tank births or resource cost exchange.
"""
from copy import deepcopy
import hashlib
import json
import math
from .controlled_resources import validate_binding, require

PAIRS = {'infantry': ('Stats_SoldiersKilled', 'Stats_InfantryLost'),
         'vehicles': ('Stats_VehiclesKilled', 'Stats_VehiclesLost'),
         'buildings': ('Stats_StructuresKilled', 'Stats_BuildingsLost')}
COUNTERS = tuple(n for pair in PAIRS.values() for n in pair) + ('Stats_KillsTotal', 'Stats_TotalSquadsLost')
MAX_OBSERVATIONS = 1024
MAX_RETAINED_BYTES = 24 * 1024 * 1024

def encoded(value):
    return json.dumps(value, sort_keys=True, separators=(',', ':'), allow_nan=False).encode('utf-8')

def observation(row, owner, reference):
    aux = row['own_auxiliary']
    validate_binding(aux, owner)
    require(type(row.get('world_ticks')) is int and type(row.get('sample_completed_world_ticks')) is int
            and row.get('game_state') == 0 and 0 <= row['world_ticks'] <= row['sample_completed_world_ticks'],
            'battle metrics require completed causal live frame')
    require(reference.get('game_time') == aux['game_time'], 'battle metrics reference clock')
    require(aux['resource_player_is_human'] is True and aux['resource_player_is_ai'] is False
            and aux['resource_player_ai_enabled'] is False, 'battle metrics human controlled OWN')
    domain = aux['player_information'].get('domains', {}).get('own_battle_statistics')
    require(type(domain) is dict and domain.get('schema') == 'own_native_battle_statistics_v1'
            and type(domain.get('player_id')) is int and domain['player_id'] == owner
            and domain.get('scope') == 'OWN_player_native_cumulative_statistics'
            and domain.get('damage_attribution') == 'UNKNOWN', 'native battle statistics unavailable/source mismatch')
    counters = domain.get('counters')
    require(type(counters) is dict and set(counters) == set(COUNTERS), 'battle counter schema')
    for name, item in counters.items():
        require(type(item) is dict and type(item.get('available')) is bool, 'counter availability typed')
        if item['available']:
            require(type(item.get('value')) is int and item['value'] >= 0, 'counter must be nonnegative integer')
        else:
            require(item.get('value') is None and item.get('reason') in ('getter_missing', 'getter_failed_or_invalid'),
                    'unavailable counter remains UNKNOWN')
    # Keep the complete original ACK message and request context for independent
    # reparse after raw states/NPZ are legally pruned. Periodic bounded sampling
    # avoids duplicating large callback messages for every action.
    return dict(schema='own_resource_battle_observation_v1', owner_id=owner,
        frame=deepcopy(reference), sample_tick=row['world_ticks'], complete_tick=row['sample_completed_world_ticks'],
        game_time=aux['game_time'], resources=deepcopy(aux['resources']),
        income_rates=deepcopy(aux['resource_income_rates']), income_semantics=aux['resource_income_semantics'],
        population=deepcopy(aux['resource_population']), counters=deepcopy(counters),
        original_auxiliary=deepcopy(aux), damage_attribution='UNKNOWN',
        production_costs='UNKNOWN', tank_births_and_losses='UNKNOWN')

def ratios(counters):
    result = {}
    for category, (kill, loss) in PAIRS.items():
        k, l = counters.get(kill, {}), counters.get(loss, {})
        known = k.get('available') is True and l.get('available') is True
        kval, lval = k.get('value') if known else None, l.get('value') if known else None
        result[category] = dict(kills=kval, losses=lval,
            ratio=kval/lval if known and lval > 0 else None,
            status='KNOWN' if known and lval > 0 else 'ZERO_DENOMINATOR' if known else 'UNKNOWN',
            definition=kill+'/'+loss, basis='native OWN cumulative counters; loss causes not individually attributed')
    return result

class ObservationSeries:
    def __init__(self, owner, *, period_seconds=30):
        require(type(owner) is int and owner > 0 and type(period_seconds) in (int,float)
                and math.isfinite(period_seconds) and period_seconds > 0, 'finite observation cadence')
        self.owner, self.period = owner, period_seconds
        self.records, self.last, self.bytes, self.omitted = [], None, 0, 0
        self.previous = None
        self.counter_regressions = set()
        self.last_known_counters = {}

    def add(self, row, reference):
        current = observation(row, self.owner, reference)
        if self.previous is not None:
            require(current['game_time'] > self.previous['game_time'] and
                    current['complete_tick'] >= self.previous['complete_tick'], 'observation clock/tick regression')
        for name in COUNTERS:
            b = current['counters'][name]
            if b['available']:
                if name in self.last_known_counters and b['value'] < self.last_known_counters[name]:
                    self.counter_regressions.add(name)
                self.last_known_counters[name] = b['value']
        self.previous = current
        self.last = current
        if self.records and current['game_time']-self.records[-1]['game_time'] < self.period:
            self.omitted += 1
            return
        size = len(encoded(current))
        if len(self.records) >= MAX_OBSERVATIONS-1 or self.bytes+size > MAX_RETAINED_BYTES//2:
            self.omitted += 1
            return
        self.records.append(current); self.bytes += size

    def finish(self):
        records = list(self.records)
        if self.last is not None and (not records or records[-1] != self.last):
            records.append(self.last)
        require(len(encoded(records)) <= MAX_RETAINED_BYTES, 'bounded lightweight OWN observations')
        final = deepcopy(self.last['counters']) if self.last else {}
        for name in self.counter_regressions:
            final[name] = dict(available=False, value=None, reason='counter_regression')
        interval = {}
        for name in COUNTERS:
            first = records[0]['counters'][name] if records else {}
            last = final.get(name,{})
            known = first.get('available') is True and last.get('available') is True
            interval[name] = dict(available=known, value=last['value']-first['value'] if known else None)
        return dict(schema='own_resource_battle_series_v1', records=records,
            retained_sha256=hashlib.sha256(encoded(records)).hexdigest(),
            cadence_seconds=self.period, omitted_frames=self.omitted,
            counter_regressions=sorted(self.counter_regressions),
            latest_cumulative_native_ratios=ratios(final), observed_interval_native_ratios=ratios(interval),
            coverage='first to latest completed callback; terminal gap remains UNKNOWN',
            per_hit_damage_exchange='UNKNOWN', resource_cost_exchange='UNKNOWN',
            individual_loss_causes='UNKNOWN', tank_births_and_losses='UNKNOWN', training_reward_changed=False)
