"""Optional execution assistance after a model-selected base-building order.

The model selects actor, building and timing. This script only queries native
placement near its own HQ and reserves that actor until real completion,
explicit stop/retreat, disappearance or a bounded timeout. It never debits
resources, creates entities, selects a technology or issues a second order.
"""
import math
from pathlib import PurePosixPath


class ConstructionTasks:
    def __init__(self, symbols, *, timeout_game_seconds=180., max_probes=16):
        self.symbols = symbols
        self.timeout = timeout_game_seconds
        self.max_probes = max_probes
        self.jobs = {}
        self.history = []
        self.last_tick = -1

    def observe(self, row):
        tick = row['sample_completed_world_ticks']
        if tick < self.last_tick:
            raise ValueError('construction task callback regressed')
        self.last_tick = tick
        squads = {s['id'] for s in row['own_auxiliary']['squads']}
        tech = row['own_auxiliary']['player_information']['domains'].get('own_technology', {})
        now = row['own_auxiliary']['game_time']
        events = []
        for actor, job in list(self.jobs.items()):
            matches = [b for b in tech.get('buildings', [])
                if b.get('id') not in job['prior_building_ids'] and b.get('blueprint') == job['blueprint']
                and isinstance(b.get('position'), list) and len(b['position']) == 2
                and math.dist(b['position'], job['position']) <= 4.]
            reason = None
            if tech.get('available') is True and any(b.get('progress') == 1 for b in matches):
                reason = 'actual_owned_building_completed'
            elif actor not in squads:
                reason = 'builder_absent_from_current_owned_census_not_confirmed_death'
            elif now - job['started_game_time'] >= self.timeout:
                reason = 'execution_timeout_not_success'
            if reason:
                events.append(self.release(actor, reason, tick=tick, buildings=matches))
        return events

    def release(self, actor, reason, **evidence):
        job = self.jobs.pop(actor)
        event = dict(actor=actor, reason=reason, job=job, **evidence)
        self.history.append(event)
        return event

    def prepare(self, decision, row, roles, channel):
        actor = decision['actor_id']
        if actor in self.jobs and decision['opcode'] not in (39, 54):
            raise ValueError('builder reserved by acknowledged construction task')
        if decision['opcode'] != 79:
            return decision, None
        bp = self.symbols.get(decision.get('argument_symbol'), '')
        if '/base_building/' not in bp:
            return decision, None  # Field structures/mines retain model coordinates.
        if actor not in {s['id'] for s in row['own_auxiliary']['squads']}:
            raise ValueError('construction actor is not currently owned')
        hqs = [e for e in row['entities'] if e.get('owner_id') == roles['model_player_id']
               and e.get('blueprint', '').endswith('/hq/hq_mp')]
        if len(hqs) != 1:
            raise ValueError('unique current own HQ required for base-placement tool')
        hq = hqs[0]
        proposed = decision['position']
        if not all(math.isfinite(float(v)) for v in (hq['x'], hq['z'], *proposed)):
            raise ValueError('finite construction position required')
        name = PurePosixPath(bp).stem
        direction = decision['direction_bin']
        if type(direction) is not int or direction not in range(32):
            raise ValueError('model construction direction missing')
        angle = (direction + .5) * (2 * math.pi / 32)
        offsets = [(radius * math.cos(i*math.pi/4), radius * math.sin(i*math.pi/4))
                   for radius in (10., 16., 22., 28.) for i in range(8)]
        points = [(hq['x']+dx, hq['z']+dz) for dx, dz in offsets]
        points.sort(key=lambda p: math.hypot(p[0]-proposed[0], p[1]-proposed[2]))
        probes = []
        for x, z in points[:self.max_probes]:
            legal = channel.can_construct(actor, name, x, z,
                player_index=roles['model_player_index'], orientation_radians=angle)
            probes.append(dict(position=[x,z], native_legal=legal))
            if legal is True:
                execution = dict(decision, position=[x, 0., z], queued=False)
                proof = dict(tool='base_construction_v1', placement_and_queue_from_execution_script=True,
                    model_actor_building_and_direction_preserved=True, original_decision=dict(decision),
                    executed_decision=execution, own_hq_id=hq['id'], own_hq_position=[hq['x'],hq['z']],
                    probes=probes, observed_tick=row['sample_completed_world_ticks'])
                return execution, proof
        raise ValueError('no native-confirmed legal base placement within bounded tool probes')

    def acknowledged(self, decision, row, proof):
        actor = decision['actor_id']
        if actor in self.jobs and decision['opcode'] in (39, 54):
            return self.release(actor, 'model_explicit_stop' if decision['opcode'] == 39 else 'model_retreat',
                                tick=row['sample_completed_world_ticks'])
        if proof is None:
            return None
        assert actor not in self.jobs
        buildings = row['own_auxiliary']['player_information']['domains'].get('own_technology', {}).get('buildings', [])
        job = dict(blueprint=PurePosixPath(self.symbols[decision['argument_symbol']]).stem,
                   argument_symbol=decision['argument_symbol'], position=decision['position'][::2],
                   prior_building_ids=[b['id'] for b in buildings],
                   started_game_time=row['own_auxiliary']['game_time'],
                   started_tick=row['sample_completed_world_ticks'])
        self.jobs[actor] = job
        return dict(actor=actor, reason='reserved_after_native_ack_not_completion', job=job)
