"""Player-information disclosure boundary and timestamped query memory.

The provider owns an already admitted, causal frame. The policy receives only
``observation()``. Replay queries reveal existing evidence at a frozen timestamp;
they are simulated acquisition, never recorded human/AI query demonstrations.
"""
from copy import deepcopy
from dataclasses import dataclass
import hashlib
from .compact import canonical, require
from .alignment import REQUIRED_DOMAINS
from .catalogue import ArmyCatalogue, leaves

SCHEMA = 'player_basic_view_explicit_queries_v1'
KINDS = ('unit_details', 'production', 'technology', 'skills', 'commander', 'catalogue')
DETAIL_DOMAINS = {'unit_health', 'unit_members', 'unit_veterancy', 'unit_equipment',
                  'unit_status', 'unit_orders', 'unit_identity_body'}
EVENT_FIELDS = {'under_attack', 'suppressed', 'pinned', 'retreating', 'idle'}
HUD_FIELDS = {'manpower', 'munition', 'fuel', 'population_used', 'population_cap',
              'manpower_income', 'munition_income', 'fuel_income', 'game_seconds'}
RELATIONS = {'production': ('produce',), 'technology': ('construct', 'upgrade'), 'skills': ('ability',)}


from .query_input import Request


def fact(domain, subject, field, value, knowledge='current', **extra):
    return dict(domain=domain, subject=subject, field=field, value=value,
                knowledge=knowledge, age_seconds=0., **extra)


def basic_fact(f, subjects):
    d, s, k = f['domain'], f['subject'], f['field']
    if d == 'economy_population': return s == 'own_hud' and k in HUD_FIELDS
    if d == 'terrain_cover': return s == 'public_map'
    if d == 'objectives_supply': return True
    if s not in subjects: return False
    if d == 'world_visibility_events': return k == 'knowledge_scope'
    if d == 'unit_identity_body': return k in {'blueprint', 'position.x', 'position.z', 'heading.x', 'heading.z'}
    if d == 'unit_status': return k in EVENT_FIELDS
    return False


class QuerySession:
    """No hidden-frame metadata or unrequested catalogue values cross this API."""
    def __init__(self, catalogue=None, *, max_queries=3, mode='replay_simulated_acquisition'):
        self.catalogue = catalogue or ArmyCatalogue()
        self.max_queries = max_queries
        self.mode = mode
        self.memory = {}
        self.log = []
        self.used = 0
        self.frame = None
        self.source_id = None
        self.sightings = {}
        self.evicted_responses = 0
        self.max_memory_responses = 8

    def advance(self, frame, *, episode):
        # Episode identity is mandatory; memory cannot carry runtime IDs between games.
        require(self.source_id in (None, episode), 'query memory crossed episode identity')
        if self.frame is not None:
            require(frame['completed_tick'] >= self.frame['completed_tick'], 'query frame moved into past')
        self.source_id = episode
        self.frame = frame
        for c in frame['bindings']['candidates']:
            if c['known_relation'] != 'visible_foreign': continue
            target = c['subject']
            self.sightings.pop(target, None)
            self.sightings[target] = (frame['completed_tick'], [deepcopy(f) for f in frame['facts']
                if f['subject'] == target and basic_fact(f, {target})])
        while len(self.sightings) > 128:
            self.sightings.pop(next(iter(self.sightings)))

    def begin_decision(self):
        self.used = 0

    def _candidate(self, target):
        return next((c for c in self.frame['bindings']['candidates'] if c['subject'] == target), None)

    def requests(self):
        out = []
        for c in self.frame['bindings']['candidates']:
            if c['known_relation'] not in ('own', 'visible_foreign'): continue
            out.append(Request('unit_details', c['subject']))
            if c['known_relation'] == 'own':
                out.extend(Request(k, c['subject']) for k in RELATIONS)
        out.append(Request('commander', 'own_commander'))
        # An index of names is available; the rule values themselves are not.
        out.extend(Request('catalogue', s) for s in sorted(self.catalogue.symbols)
                   if s.split(':')[0] in ('sbps', 'ebps', 'upgrade', 'abilities'))
        return out

    def _canonical_bp(self, c):
        binding = self.frame['bindings']['static_blueprints'].get(c['subject'], {})
        return binding.get('canonical_blueprint', c.get('blueprint'))

    def answer(self, request, *, wall_seconds=0., game_seconds=0.):
        require(self.frame is not None, 'query before legal observation')
        require(self.used < self.max_queries, 'query budget exhausted; return to action decision')
        require(request in self.requests(), 'query target is not currently player-accessible')
        self.used += 1
        tick = self.frame['completed_tick']
        c = self._candidate(request.target)
        domains = {'production': {'production_reinforcement'}, 'technology': {'technology_commander', 'abilities_upgrades', 'production_reinforcement', 'unit_orders'},
                   'skills': {'abilities_upgrades'}, 'commander': {'technology_commander', 'abilities_upgrades'}}
        selected = []
        menus = []
        options = {}
        public = {}
        if request.kind == 'catalogue':
            bp = self.catalogue.symbols[request.target]
            entry = self.catalogue.data['entries'][bp]
            public[request.target] = deepcopy(entry)
        else:
            menus = [m for m in self.frame['bindings']['menus'] if m.get('actor_subject') == request.target]
            prefixes = tuple(f"ui_command:{m['node']}:{m['route']}:" for m in menus)
            for f in self.frame['facts']:
                s, d = f['subject'], f['domain']
                bound_menu = bool(prefixes) and s.startswith(prefixes)
                if request.kind == 'unit_details':
                    include = s == request.target and d in DETAIL_DOMAINS
                else:
                    owner_hud = request.kind == 'commander' and s.startswith('ui_command:') and ':localPlayer.' in s
                    include = (s == request.target or bound_menu or owner_hud) and d in domains[request.kind]
                if include: selected.append(deepcopy(f))
            if c is not None:
                bp = self._canonical_bp(c)
                for relation in RELATIONS.get(request.kind, ()):
                    options[relation] = sorted(self.catalogue.options[(bp, relation)])
                if request.kind == 'unit_details' and bp in self.catalogue.data['entries']:
                    entry = self.catalogue.data['entries'][bp]
                    # The requested unit sheet, not the recursive army catalogue.
                    selected.extend(fact('unit_identity_body', request.target, 'unit_sheet/'+'/'.join(k), v,
                                         'public_static') for k, v in leaves(entry['public_base_stats']))
            # Commander is already the active player's authenticated normal HUD.
            # Unbound generic menu slots are never assigned to a unit by guessing.
        previous = self.memory.get((request.kind, request.target))
        payload = dict(facts=selected, options=options, public=public)
        digest = hashlib.sha256(canonical(payload)).hexdigest()
        result = dict(kind=request.kind, target=request.target, completed_tick=tick,
                      facts=selected, options=options, public=public, menus=deepcopy(menus),
                      source_observer_sha256=self.frame.get('observer_row_sha256'),
                      source_frame_index=self.frame.get('index'), mode=self.mode,
                      wall_seconds=wall_seconds, game_seconds=game_seconds,
                      content_sha256=digest, repeated_unchanged=bool(previous and previous['content_sha256'] == digest),
                      current_availability_inferred_from_static_rules=False,
                      status='answered' if selected or options or public else 'unknown')
        self.memory.pop((request.kind, request.target), None)
        self.memory[(request.kind, request.target)] = result
        while len(self.memory) > self.max_memory_responses:
            self.memory.pop(next(iter(self.memory))); self.evicted_responses += 1
        self.log.append(result)
        self.log = self.log[-64:] # Live audit persists every response separately.
        return deepcopy(result)

    def observation(self):
        require(self.frame is not None, 'no admitted basic view')
        frame = self.frame
        tick = frame['completed_tick']
        candidates = [{k: deepcopy(c[k]) for k in ('subject', 'kind', 'runtime_id', 'known_relation', 'position', 'blueprint') if k in c}
                      for c in frame['bindings']['candidates']]
        subjects = {c['subject'] for c in candidates}
        facts = [deepcopy(f) for f in frame['facts'] if basic_fact(f, subjects)]
        for target, (seen_tick, seen_facts) in self.sightings.items():
            if target in subjects: continue
            for original in seen_facts:
                f = deepcopy(original); f['knowledge'] = 'last_seen'
                f['age_seconds'] = None; f['query_age_ticks'] = tick-seen_tick
                facts.append(f)
            facts.append(fact('history', target, 'last_visible_age_ticks', tick-seen_tick))
        menus, options, public = [], {}, {}
        history = []
        for (kind, target), response in self.memory.items():
            dt = tick - response['completed_tick']
            require(dt >= 0, 'future query result')
            for original in response['facts']:
                f = deepcopy(original)
                if f['knowledge'] == 'current' and (dt > 0 or (target not in subjects and target != 'own_commander')):
                    f['knowledge'] = 'last_seen'
                f['query_age_ticks'] = dt
                # Game tick frequency is deliberately not guessed as wall seconds.
                if dt > 0: f['age_seconds'] = None
                facts.append(f)
            if target in subjects:
                options.setdefault(target, {}).update(response['options'])
                if dt == 0: menus.extend(response['menus'])
                for relation, symbols in response['options'].items():
                    facts.append(fact('history', target, 'queried_options/'+relation, symbols, 'public_static'))
            public.update(response['public'])
            history.append(dict(kind=kind, target=target, age_ticks=dt, status=response['status']))
        for h in history:
            for key in ('age_ticks', 'status'):
                # Runtime targets are pointer subjects, never category values.
                facts.append(fact('history', h['target'], f"query/{h['kind']}/{key}", h[key]))
        facts.append(fact('history', 'query_memory', 'remaining_budget', self.max_queries-self.used))
        facts.append(fact('history', 'query_memory', 'evicted_response_count', self.evicted_responses))
        # Never copy the full receipt, surface census, production binding table,
        # admission coverage, or UI identities into the policy-side observation.
        bindings = dict(candidates=candidates, menus=menus, static_blueprints={
            s: {k: v for k, v in frame['bindings']['static_blueprints'].get(s, {}).items()
                if k in ('canonical_blueprint', 'blueprint_subject')} for s in subjects
                if 'blueprint_subject' in frame['bindings']['static_blueprints'].get(s, {})},
            production_blueprints={}, ui_identities={})
        return dict(schema=SCHEMA, query_handler_version=2, completed_tick=tick, facts=facts, bindings=bindings,
                    input_complete=False, admission=dict(coverage_statuses={d:'query_scoped' for d in REQUIRED_DOMAINS}),
                    query_options=options, queried_public=deepcopy(public), query_history=history,
                    queries_remaining=self.max_queries-self.used,
                    query_scope='basic_view_resources_events_plus_explicit_results',
                    acquisition_mode=self.mode)
