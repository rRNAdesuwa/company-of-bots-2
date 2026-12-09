"""Live native JSONL collector using the existing serial sampler channel.

The caller starts this collector before starting native UI capture. Every
GET_VISIBILITY on that shared channel is retained with its actual acquisition
times. No saved QA snapshot is used as a substitute for a live observation.
"""
from __future__ import annotations
from .human_semantic_copy_v80 import clone
import hashlib
import json
from pathlib import Path
import threading
import time

from .human_native_facts_v68 import (NativeFactSource, NativeFactMemory,
    NativeIdentityMemory, _at_filetime, require, scope_from_auxiliary)
from .human_accessible_input_v65 import canonical
from .human_static_mechanics_v66 import StaticMechanicsCatalogue
from .player_display_v23 import selectable_entity


class NativeTraceTail:
    """Read complete appended records; retain partial final lines for later."""
    def __init__(self, path, *, pid):
        self.path = Path(path); self.pid = pid; self.offset = 0
        self.buffer = b''; self.sequence = 0; self.digest = hashlib.sha256()
        self.last_failure = None

    def read(self):
        marker = self.path.parent/'TRACE_IO_FAILURE_V80.json'
        if marker.exists():
            failure = json.loads(marker.read_text(encoding='utf8'))
            require(failure.get('schema') == 'reliable_native_trace_io_v80' and
                    failure.get('pid') == self.pid and failure.get('poisoned') is True,
                    'native trace IO failure marker identity/schema differs')
            self.last_failure = dict(schema='native_trace_transaction_failure_v80', path=str(self.path),
                pid=self.pid, committed_offset=self.offset, committed_sequence=self.sequence,
                cursor_advanced=False, input_continuity_proved=False, native_io_failure=failure,
                failure_marker_path=str(marker), failure_marker_sha256=hashlib.sha256(marker.read_bytes()).hexdigest())
            raise ValueError('native trace writer failed: committed sequence ' +
                str(failure.get('last_committed_sequence')) + ', attempted sequence ' +
                str(failure.get('last_attempted_sequence')) + ', OS error ' + str(failure.get('last_error')))
        if not self.path.exists():
            return []
        require(self.path.stat().st_size >= self.offset, 'native trace was truncated')
        with self.path.open('rb') as stream:
            stream.seek(self.offset); chunk = stream.read()
        # Parse and validate a transaction before moving the committed cursor.
        # Otherwise a bad record would consume the bytes and let the following
        # read return an empty/successful batch after an unreported gap.
        buffered = self.buffer + chunk
        lines = buffered.split(b'\n'); remainder = lines.pop()
        next_sequence = self.sequence; next_digest = self.digest.copy()
        record_offset = self.offset - len(self.buffer)
        frames = []
        for line in lines:
            frame = None
            try:
                require(bool(line.strip()), 'empty native trace record')
                frame = json.loads(line)
                require(frame.get('pid') == self.pid, 'native trace PID mismatch')
                require(frame.get('sequence') == next_sequence + 1,
                        'native trace sequence missing/repeated: expected ' + str(next_sequence + 1) +
                        ', observed ' + str(frame.get('sequence')))
                _at_filetime(frame)
            except Exception as error:
                self.last_failure = dict(schema='native_trace_transaction_failure_v80',
                    path=str(self.path), pid=self.pid, committed_offset=self.offset,
                    committed_sequence=self.sequence, failed_record_offset=record_offset,
                    expected_sequence=next_sequence + 1,
                    observed_sequence=frame.get('sequence') if isinstance(frame, dict) else None,
                    record_sha256=hashlib.sha256(line).hexdigest(), error=str(error),
                    cursor_advanced=False, input_continuity_proved=False)
                raise
            next_sequence = frame['sequence']; next_digest.update(line + b'\n'); frames.append(frame)
            record_offset += len(line) + 1
        self.offset += len(chunk); self.buffer = remainder
        self.sequence = next_sequence; self.digest = next_digest; self.last_failure = None
        return frames


class OwnMenuCensus:
    """Closed own-actor census; a newly appearing actor always needs inspection.

    Cached menus are observations with their original age. They are never
    relabelled as current, and dynamic menu facts are refreshed by each sweep.
    """
    ROUTES = frozenset(('selection.commandCardIssuables', 'selection.upgradeCardIssuables',
                        'selection.buildQueueInProductionItems'))

    def __init__(self, *, episode, observer, static_catalogue=None):
        self.episode = episode; self.observer = observer; self.active = {}; self.inspected = {}; self.facts = {}
        self.actor_surfaces = {}
        self._signatures = {}; self._dirty = {}
        self._known_signature_fields = {}; self._known_global_tech = {}
        self.static_catalogue = static_catalogue; self.required_routes = {}; self.not_applicable = {}

    def update(self, source):
        require(source.episode == self.episode and source.observer == self.observer, 'menu census episode/owner')
        aux = source.correlation['auxiliary']
        native = aux['player_information']['domains']['player_view_v23']
        expected = {'squad:' + str(s['id']): ('squad', s['id'], s['blueprint']) for s in native['own_squads']}
        for b in native['own_buildings']:
            if selectable_entity(b):
                expected['entity:' + str(b['actor_id'])] = ('entity', b['actor_id'], b['blueprint'])
        buildings = {'entity:' + str(b['actor_id']): b for b in native['own_buildings']}
        self.required_routes = {subject: set(self.ROUTES) for subject in expected}
        previous_not_applicable = {s:p for s,p in self.not_applicable.items() if self.active.get(s) == expected.get(s)}
        self.not_applicable = {}
        bound_routes = {}
        for menu in source.menu_bindings():
            bound_routes.setdefault(menu['actor_subject'], set()).add(menu['route'])
        catalogue = self.static_catalogue or getattr(source, 'static_catalogue', None)
        if catalogue is not None:
            for subject, building in buildings.items():
                if subject not in expected:
                    continue
                capability = catalogue.capabilities_for(building['blueprint'])
                if capability is None:
                    continue
                excluded = []
                observed_routes = bound_routes.get(subject, set())
                no_spawner = capability['spawner_extension_present'] is False
                actual_no_queue_ui = (source.frame.get('tree_complete') is True and
                    {'selection.commandCardIssuables','selection.upgradeCardIssuables'} <= observed_routes and
                    'selection.buildQueueInProductionItems' not in observed_routes)
                saved = previous_not_applicable.get(subject, {})
                queue_ui_absence = saved.get('normal_selected_queue_ui_absence')
                if actual_no_queue_ui:
                    queue_ui_absence = dict(frame_sha256=source.frame_sha256, native_sequence=source.frame['sequence'],
                        callback_sha256=source.scope.evidence_sha256, observed_at=source.ui_at,
                        complete_native_tree=True, complete_selected_routes=sorted(observed_routes),
                        normal_selection_binding=True)
                no_queue = (building.get('has_production_queue') is False or
                            (building.get('queue_size') == 0 and queue_ui_absence is not None))
                if no_spawner and no_queue:
                    excluded.append('selection.buildQueueInProductionItems')
                if (building.get('has_production_queue') is False and
                        capability['standard_upgrades_field_exists'] and capability['standard_upgrades_present'] is False):
                    excluded.append('selection.upgradeCardIssuables')
                self.required_routes[subject] -= set(excluded)
                self.not_applicable[subject] = dict(routes=excluded, public_static_capability=capability,
                    runtime_has_production_queue=building.get('has_production_queue'),
                    current_queue_size=building.get('queue_size'), normal_selected_queue_ui_absence=queue_ui_absence,
                    callback_sha256=source.scope.evidence_sha256,
                    source_path=['player_information','domains','player_view_v23','own_buildings'],
                    default_commands_still_require_normal_observation=True)
        # Absence is only a census membership change, never an inferred death.
        self.inspected = {s:v for s,v in self.inspected.items() if s in expected and self.active.get(s) == expected[s]}
        for subject, inspection in self.inspected.items():
            if not self.required_routes[subject] <= set(inspection['complete_routes']):
                self._dirty[subject] = 'previously_inapplicable_normal_menu_surface_now_required'
        self.facts = {s:v for s,v in self.facts.items() if s in self.inspected}
        self.actor_surfaces = {s:v for s,v in self.actor_surfaces.items() if s in expected and self.active.get(s) == expected[s]}
        for subject, proofs in getattr(source, '_actor_surface_proofs', {}).items():
            if subject in expected:
                self.actor_surfaces[subject] = clone(proofs)
        known_fields = {s:clone(self._known_signature_fields.get(s, {})) for s in expected
                        if self.active.get(s) == expected[s]}
        self.active = expected
        global_tech = {f['field']:f['value'] for f in source._facts.values()
                       if f['domain'] == 'technology_commander' and f['subject'] == 'own_commander' and
                       f['knowledge'] == 'current' and f['field'] != 'command_points'}
        global_changed = any(k in self._known_global_tech and self._known_global_tech[k] != v for k,v in global_tech.items())
        self._known_global_tech.update(clone(global_tech))
        new_signatures = {}
        for subject in expected:
            relevant = [(f['domain'], f['field'], f['value']) for f in source._facts.values()
                        if f['subject'] == subject and f['knowledge'] == 'current' and
                        (f['domain'] == 'unit_equipment' or (f['domain']=='unit_veterancy' and f['field']=='rank') or
                         (f['domain'] == 'unit_members' and f['field'] == 'remaining_models'))]
            previous_fields = known_fields.setdefault(subject, {})
            changed = any((domain, field) in previous_fields and previous_fields[domain, field] != value
                          for domain, field, value in relevant)
            previous_fields.update({(domain, field):clone(value) for domain,field,value in relevant})
            retained = sorted((domain,field,value) for (domain,field),value in previous_fields.items())
            value = hashlib.sha256(canonical([expected[subject], sorted(self._known_global_tech.items()), retained])).hexdigest()
            new_signatures[subject] = value
            if subject in self._signatures and (changed or global_changed):
                self._dirty[subject] = 'blueprint_equipment_veterancy_members_or_technology_changed'
        self._known_signature_fields = known_fields
        self._signatures = new_signatures
        self._dirty = {s:r for s,r in self._dirty.items() if s in expected}
        groups = {}
        for menu in source.menu_bindings():
            groups.setdefault(menu['actor_subject'], set()).add(menu['route'])
        for subject, routes in groups.items():
            if subject in expected and self.required_routes[subject] <= routes:
                self.inspected[subject] = dict(observed_at=source.ui_at, native_sequence=source.frame['sequence'],
                    frame_sha256=source.frame_sha256, callback_sha256=source.scope.evidence_sha256,
                    complete_routes=sorted(routes))
                self._dirty.pop(subject, None)
                prefixes = {('ui_command:' + m['node'] + ':' + m['route'] + ':'): m['route']
                            for m in source.menu_bindings() if m['actor_subject'] == subject}
                saved = []
                for fact in source._facts.values():
                    prefix = next((p for p in prefixes if fact['subject'].startswith(p)), None)
                    if prefix is not None:
                        saved.append(dict(actor_subject=subject, semantic_field='menu:' + prefixes[prefix] + ':' + fact['subject'][len(prefix):] + '.' + fact['field'],
                                          origin=clone(fact), origin_sha256=hashlib.sha256(canonical(fact)).hexdigest()))
                    elif fact['subject'] == subject and fact['evidence'].get('kind') == 'native_ui_dto_v68':
                        saved.append(dict(actor_subject=subject, semantic_field=fact['field'], origin=clone(fact),
                                          origin_sha256=hashlib.sha256(canonical(fact)).hexdigest()))
                self.facts[subject] = saved
        return self.receipt(source.decision_time)

    def emit_to(self, source, *, _borrow_for_drain=False):
        count = 0
        for subject, rows in self.facts.items():
            if subject not in self.active:
                continue
            for item in rows:
                prior = item['origin']
                key = prior['domain'], item['actor_subject'], item['semantic_field']
                if (*key, 'current') in source._facts:
                    continue
                existing = source._facts.get((*key, 'last_seen'))
                if (existing is not None and existing['evidence'].get('kind') == 'normal_actor_menu_memory_v70'
                        and existing['evidence'].get('origin_fact_sha256') == item['origin_sha256']
                        and existing['evidence'].get('actor_binding') == self.inspected[subject]):
                    count += 1
                    continue
                # Internal drain sources cannot escape its RLock. Preserve
                # every _insert validation, borrowing immutable menu evidence
                # only until the final returned source is fully detached.
                fact = dict(prior) if _borrow_for_drain else clone(prior)
                fact['subject'] = item['actor_subject']
                fact['field'] = item['semantic_field']
                if (fact['domain'], fact['subject'], fact['field'], 'current') in source._facts:
                    continue
                fact['knowledge'] = 'last_seen'; fact['access'] = 'last_seen'
                fact['evidence'] = dict(kind='normal_actor_menu_memory_v70', episode=self.episode,
                    observer=self.observer, origin_fact=prior if _borrow_for_drain else clone(prior),
                    origin_fact_sha256=item['origin_sha256'],
                    actor_binding=self.inspected[subject] if _borrow_for_drain else clone(self.inspected[subject]))
                source._insert(fact); count += 1
        return count

    def pending(self, *, decision_time, max_age_seconds=None):
        require(max_age_seconds is None or max_age_seconds >= 0, 'menu age limit')
        return [dict(subject=s, kind=v[0], runtime_id=v[1], blueprint=v[2]) for s,v in self.active.items()
                if s not in self.inspected or s in self._dirty or (max_age_seconds is not None and
                    decision_time - self.inspected[s]['observed_at'] > max_age_seconds)]

    def receipt(self, at):
        missing = sorted((set(self.active) - set(self.inspected)) | set(self._dirty))
        return dict(schema='normal_own_menu_census_v69', expected_subjects=sorted(self.active),
                    inspected=clone(self.inspected), missing_subjects=missing,
                    actor_surface_proofs=clone(self.actor_surfaces),
                    required_routes={s:sorted(r) for s,r in self.required_routes.items()},
                    not_applicable_routes=clone(self.not_applicable),
                    refresh_reasons=clone(self._dirty),
                    all_current_actors_inspected=not missing,
                    last_observation_ages={k: at-v['observed_at'] for k,v in self.inspected.items()},
                    cached_menu_is_current=False)


class NativeCollector:
    def __init__(self, *, trace_path, pid, episode, observer, sampler, channel, output,
                 static_catalogue=None, selection_sweep=None, clock=time.time, wait=time.sleep,
                 deadline_seconds=15., requested_native_speed=16):
        from .human_native_speed_model_v112 import validate_requested_speed
        self.requested_native_speed = validate_requested_speed(requested_native_speed)
        self.episode = episode; self.observer = observer; self.sampler = sampler; self.channel = channel
        require(channel.expected_session_token == episode, 'collector shared channel episode')
        self.tail = NativeTraceTail(trace_path, pid=pid); self.output = Path(output)
        self.output.mkdir(parents=True, exist_ok=True)
        self.clock = clock; self.wait = wait; self.deadline_seconds = deadline_seconds
        self.static_catalogue = static_catalogue; self.selection_sweep = selection_sweep
        self.identity = NativeIdentityMemory(episode=episode, observer=observer)
        self.history = NativeFactMemory(episode=episode, observer=observer)
        self.menus = OwnMenuCensus(episode=episode, observer=observer, static_catalogue=static_catalogue)
        self.correlations = []; self.rows = {}; self.pending = []; self.latest = None
        self._seen_frames = []; self._sweep_receipts = []
        self.lock = threading.RLock(); self.selection_epoch = 0; self.closed = False
        self._speed_first = None; self._speed_latest = None; self._speed_count = 0
        self._speed_monotonic = True; self._speed_settings = []; self._speed_missing = []
        self._original_visibility = channel.visibility
        def visibility(points, **kwargs):
            with self.lock:
                require(not self.closed, 'collector closed')
                before = self.clock(); result = self._original_visibility(points, **kwargs); after = self.clock()
                correlation = dict(before=before, after=after, auxiliary=clone(channel.last_auxiliary),
                                   selection_epoch=self.selection_epoch)
                scope_from_auxiliary(correlation['auxiliary'], episode=episode, observer=observer)
                self._record_speed(correlation)
                self.correlations.append(correlation)
                self._append('LIVE_OBSERVER_UI_CORRELATION.jsonl', correlation)
                return result
        self._visibility = visibility; channel.visibility = visibility
        from .player_terrain_v23 import load, BINDING_SHA, ASSET_SHA
        geometry = load()[0]
        self.map_geometry = dict(geometry, public_geometry_verified=True,
            evidence=dict(binding_sha256=BINDING_SHA, authored_asset_sha256=ASSET_SHA))

    def _append(self, name, value):
        with (self.output / name).open('a', encoding='utf8') as stream:
            stream.write(json.dumps(value, ensure_ascii=False, separators=(',', ':')) + '\n')

    def _record_speed(self, correlation):
        from .controlled_resources import parse_fields
        aux = correlation['auxiliary']; point = dict(wall=correlation['after'], game=aux['game_time'])
        if self._speed_latest is not None:
            self._speed_monotonic &= point['wall'] >= self._speed_latest['wall'] and point['game'] >= self._speed_latest['game']
        self._speed_first = self._speed_first or point; self._speed_latest = point; self._speed_count += 1
        fields = parse_fields(aux['resource_source']['ack_message'])
        names = ('aux_human_sim_multiplier','aux_human_engine_rate','aux_human_rate_applied')
        absent = [n for n in names if n not in fields]
        if absent:
            self._speed_missing = sorted(set(self._speed_missing) | set(absent))
        else:
            values = tuple(fields[n] for n in names)
            if values not in self._speed_settings:
                self._speed_settings.append(values)

    @property
    def speed_observation(self):
        from .human_native_speed_model_v112 import verify_native_speed
        first, last = self._speed_first, self._speed_latest
        wall = 0. if first is None else last['wall'] - first['wall']
        game = 0. if first is None else last['game'] - first['game']
        verified = bool(self._speed_settings) and not self._speed_missing
        try:
            # The retained renderer deliberately leaves SCAR at retail rate.
            # Native adapter applies the requested multiplier after bootstrap;
            # stacking another SCAR multiplier is not the speed contract.
            verified &= all(float(x[0]) == 1. and float(x[1]) == 8. and x[2] in ('1', 'true') for x in self._speed_settings)
        except (TypeError, ValueError):
            verified = False
        bridge = verify_native_speed(self.output, self.tail.pid, first, last,
                                     requested_speed=self.requested_native_speed)
        verified &= bridge['verified']
        return dict(requested_native_speed=self.requested_native_speed, native_setting_verified=bool(verified),
            native_multiplier_receipts=bridge,
            native_setting_readbacks=clone(self._speed_settings), missing_fields=list(self._speed_missing),
            first_observation=first, latest_observation=last, observed_callbacks=self._speed_count,
            game_time_monotonic=self._speed_monotonic, game_seconds=game, wall_seconds=wall,
            game_to_wall_ratio=game/wall if wall > 0 else None, observed_throughput_is_not_native_speed_setting=True)

    def note_selection_change(self):
        """Call immediately before every ordinary UI selection dispatch."""
        with self.lock:
            self.selection_epoch += 1

    def remember_row(self, row):
        if row is None:
            return
        aux = row.get('own_auxiliary')
        if not aux:
            return
        scope_from_auxiliary(aux, episode=self.episode, observer=self.observer)
        key = aux['resource_source']['ack_message_sha256']
        self.rows[key] = clone(row)

    def sample(self):
        """Real filtered sampler row and actual shared-channel acquisition."""
        with self.lock:
            observation = self.sampler.sample()
            row = self.sampler.last_completed_state_row
            if row is None:
                from .human_terminal_boundary_v79 import CollectorTerminalBoundary
                pending = getattr(self.sampler, 'pending_non_match_boundary', None)
                event = getattr(observation, 'last_event', None)
                if ((event == 'non_match_boundary_pending' and pending) or
                        (event == 'match_ended' and getattr(self.sampler, 'last_game_state', None) == 1)):
                    raise CollectorTerminalBoundary(observation, pending=pending)
            require(row is not None, 'native sample did not complete; no stale row reuse')
            self.remember_row(row)
            return row

    def drain(self):
        """Consume every complete native frame for which real evidence exists."""
        with self.lock:
            self._read_frames(); count = 0
            finalization = None
            try:
                while self.pending:
                    frame = self.pending[0]; at = _at_filetime(frame)
                    after = next((c for c in self.correlations if c['after'] >= at), None)
                    if after is None:
                        break
                    before = next((c for c in reversed(self.correlations) if c['after'] < at), None)
                    key = after['auxiliary']['resource_source']['ack_message_sha256']
                    row = self.rows.get(key)
                    # A visibility-only UI probe can authenticate a DTO, but a
                    # decision needs a persisted row from that exact callback.
                    if row is None:
                        later = next((c for c in self.correlations if c['after'] >= at and
                                      c['auxiliary']['resource_source']['ack_message_sha256'] in self.rows), None)
                        if later is None:
                            break
                        after = later; row = self.rows[after['auxiliary']['resource_source']['ack_message_sha256']]
                    if before is not None and before['selection_epoch'] == after['selection_epoch']:
                        source = NativeFactSource.from_bracket(frame, before, after, episode=self.episode,
                            observer=self.observer, row=row, identity_memory=self.identity)
                    else:
                        lower = before['after'] if before is not None else after['before']
                        require(lower <= at, 'capture started before first real observer acquisition')
                        correlation = dict(before=lower, after=after['after'], auxiliary=after['auxiliary'])
                        source = NativeFactSource(frame, correlation, episode=self.episode, observer=self.observer,
                                                  row=row, identity_memory=self.identity)
                    self.history.apply(source); menu_receipt = self.menus.update(source)
                    menu_receipt['retained_actor_menu_facts'] = self.menus.emit_to(source, _borrow_for_drain=True)
                    finalization = source, row, menu_receipt
                    self.latest = source; self.pending.pop(0); count += 1
            finally:
                # Each frame still builds/validates every source and menu fact,
                # advances identity/history/census, and stays in the raw chain.
                # Only this last source can escape drain. Detach its borrowed
                # values even if a later frame fails, preserving last-good state.
                if finalization is not None:
                    source, row, menu_receipt = finalization
                    for key, fact in source._facts.items():
                        if fact['evidence'].get('kind') == 'normal_actor_menu_memory_v70':
                            source._facts[key] = clone(fact)
                    source.observer_row = clone(row)
                    source.collector_receipt = dict(schema='live_native_collector_v69',
                        processed_sequence=source.frame['sequence'], trace_path=str(self.tail.path),
                        trace_prefix_sha256=self.tail.digest.hexdigest(), trace_read_sequence=self.tail.sequence, own_menus=menu_receipt,
                        actual_observer_row_sha256=hashlib.sha256(canonical(row)).hexdigest())
            if self.latest is not None:
                cutoff = _at_filetime(self.pending[0]) if self.pending else self.latest.ui_at
                older = [c for c in self.correlations if c['after'] < cutoff]
                self.correlations = older[-1:] + [c for c in self.correlations if c['after'] >= cutoff]
                keep = {c['auxiliary']['resource_source']['ack_message_sha256'] for c in self.correlations}
                self.rows = {k:v for k,v in self.rows.items() if k in keep}
                self._seen_frames = self._seen_frames[-64:]
            return count

    def _read_frames(self):
        added = self.tail.read(); self.pending.extend(added); self._seen_frames.extend(added)

    def next_frame(self, after_time, timeout):
        """Wait for real native capture without inventing an observer row."""
        deadline = self.clock() + timeout
        while True:
            self._read_frames()
            result = next((f for f in self._seen_frames if _at_filetime(f) >= after_time), None)
            if result is not None:
                return result
            require(self.clock() < deadline, 'no native UI frame for normal menu bracket')
            self.wait(.025)

    def capture_callback(self, label):
        row = self.sample(); key = row['own_auxiliary']['resource_source']['ack_message_sha256']
        result = next(c for c in reversed(self.correlations)
                      if c['auxiliary']['resource_source']['ack_message_sha256'] == key)
        self.drain()
        return dict(clone(result), label=label)

    def capture_stable_selection(self, *, settle_seconds=.35):
        """Two real completed samples with no selection command in between."""
        self.sample(); self.drain(); previous = self.tail.sequence
        self.wait(settle_seconds); self.sample(); self.drain()
        require(self.latest is not None and self.latest.frame['sequence'] > previous,
                'no new native UI frame in stable selection bracket')
        return self.latest

    def reconcile_pending_menus(self, *, max_rounds=8, timeout_seconds=90.):
        """Close the latest census even when actors change during restoration.

        Each normal sweep covers only its requested snapshot. The simulation
        keeps running, so a successful restore may also reveal a newly owned
        point, unit, or changed menu. Recompute pending from that real source
        and inspect just the remaining actors before admitting the input.
        """
        require(type(max_rounds) is int and max_rounds > 0 and timeout_seconds > 0,
                'normal menu reconciliation budget')
        require(self.latest is not None, 'normal menu reconciliation needs a source')
        started = self.clock(); rounds = []
        first_sequence = self.latest.frame['sequence']
        while True:
            pending = self.menus.pending(decision_time=self.latest.decision_time)
            if not pending:
                receipt = self.menus.receipt(self.latest.decision_time)
                require(receipt['all_current_actors_inspected'], 'normal menu census pending mismatch')
                receipt['retained_actor_menu_facts'] = self.menus.emit_to(self.latest)
                self.latest.collector_receipt['own_menus'] = receipt
                result = dict(schema='normal_menu_reconciliation_v78', complete=True,
                    first_native_sequence=first_sequence, final_native_sequence=self.latest.frame['sequence'],
                    elapsed_wall_seconds=self.clock() - started, rounds=rounds)
                self.latest.collector_receipt['menu_reconciliation'] = result
                return result
            if len(rounds) >= max_rounds or self.clock() - started >= timeout_seconds:
                failure = dict(schema='normal_menu_reconciliation_v78', complete=False,
                    reason='bounded_incremental_inspection_exhausted', pending=clone(pending),
                    final_native_sequence=self.latest.frame['sequence'],
                    refresh_reasons=clone(self.menus._dirty), rounds=rounds,
                    elapsed_wall_seconds=self.clock() - started)
                self._append('NORMAL_MENU_RECONCILIATION.jsonl', failure)
                raise ValueError('normal menu reconciliation budget exhausted with pending actors: ' +
                                 ','.join(r['subject'] for r in pending))
            require(self.selection_sweep is not None, 'normal menu inspection transport unavailable')
            before_sequence = self.latest.frame['sequence']
            before_reasons = clone(self.menus._dirty)
            self.selection_sweep(self)
            require(self.latest is not None and self.latest.frame['sequence'] > before_sequence,
                    'normal menu sweep produced no fresh native source')
            remaining = self.menus.pending(decision_time=self.latest.decision_time)
            record = dict(round=len(rounds) + 1, requested=clone(pending),
                refresh_reasons_before=before_reasons,
                before_native_sequence=before_sequence, after_native_sequence=self.latest.frame['sequence'],
                callback_sha256=self.latest.scope.evidence_sha256,
                decision_time=self.latest.decision_time, pending_after=clone(remaining),
                refresh_reasons_after=clone(self.menus._dirty))
            rounds.append(record)
            self._append('NORMAL_MENU_RECONCILIATION.jsonl', record)

    def __call__(self, row):
        with self.lock:
            require(not self.closed, 'collector closed')
            self.remember_row(row); self.drain()
            deadline = self.clock() + self.deadline_seconds
            start = self.latest.frame['sequence'] if self.latest else 0
            while self.latest is None or self.latest.frame['sequence'] <= start:
                require(self.clock() < deadline, 'no fresh native UI capture before input deadline')
                self.sample(); self.drain()
                if self.latest is None or self.latest.frame['sequence'] <= start:
                    self.wait(.05)
            if self.selection_sweep is not None and self.menus.pending(decision_time=self.latest.decision_time):
                self.reconcile_pending_menus()
            source = self.latest
            if self.static_catalogue is not None:
                source.attach_static_catalogue(self.static_catalogue)
            from .human_surface_census_v70 import close_surfaces
            source.collector_receipt['surface_census'] = close_surfaces(source, menu_census=self.menus)
            self._append('LIVE_INPUT_SOURCE_RECEIPTS.jsonl', source.collector_receipt)
            return source

    def close(self):
        with self.lock:
            if not self.closed:
                require(self.channel.visibility is self._visibility, 'shared visibility wrapper was replaced')
                self.channel.visibility = self._original_visibility; self.closed = True


def create_collector(*, adapter, session, roles, output, sampler, channel,
                     trace_path=None, selection_sweep=None, static_catalogue=None, requested_native_speed=16, **unused):
    """Lifecycle factory. This never creates a second SCAR channel or process."""
    if trace_path is None:
        trace_path = Path(output) / 'native_logs' / ('coh2_player_render_semantic_' + str(session.pid) + '.jsonl')
    if static_catalogue is None:
        path = Path('F:/Programs/Promoter_Game_training/coh2training/fresh_start_20261004/rules/human_input/STATIC_MECHANICS_CATALOGUE_V66.json')
        static_catalogue = StaticMechanicsCatalogue(path, expected_sha256='499ed539732014556548d51c4ab814184c9c1ab97346fa3fe5aaa4255a513f2a')
    collector = NativeCollector(trace_path=trace_path, pid=session.pid, episode=channel.expected_session_token,
        observer=roles['model_player_id'], sampler=sampler, channel=channel, output=output,
        static_catalogue=static_catalogue, selection_sweep=selection_sweep,
        requested_native_speed=requested_native_speed)
    if selection_sweep is None:
        def sweep(current):
            import psutil
            from .human_normal_menu_sweep_v70 import normal_menu_sweep, OwnedSelectionTransport
            from .human_normal_selection_api_v75 import NormalSelectionApi
            private_root = Path(adapter._state(session).executable).parent.parent
            real = OwnedSelectionTransport(adapter, session, psutil.Process(session.pid).create_time(), output,
                                           private_instance_root=private_root)
            api = NormalSelectionApi(channel, roles['model_player_id'], episode=current.episode)
            class TrackedTransport:
                def key(self, key):
                    current.note_selection_change(); return real.key(key)
                def click(self, target, *, shift=False):
                    current.note_selection_change(); return real.click(target, shift=shift)
                def selection_api_available(self):
                    return api.available()
                def select(self, actor, auxiliary, *, additive=False):
                    current.note_selection_change(); return api.select(actor, auxiliary, additive=additive)
                def clear_selection(self):
                    current.note_selection_change(); return api.clear()
            pending = current.menus.pending(decision_time=current.latest.decision_time)
            for event in normal_menu_sweep(adapter, session, channel, roles['model_player_id'],
                    capture_callback=current.capture_callback, next_frame=current.next_frame,
                    create_time=real.create_time, output=output, episode=current.episode,
                    transport=TrackedTransport(), expected_actors={(r['kind'], r['runtime_id']) for r in pending},
                    known_bindings=current.latest.ui_identity_bindings()):
                current.drain()
                if event['event'] == 'sweep_receipt':
                    require(event['selection_restored'] is True and event['all_requested_menus_observed'] is True,
                            'normal own menu sweep incomplete')
                    current._sweep_receipts.append(event)
            require(current.latest is not None, 'normal menu sweep produced no source')
            receipt = current.menus.receipt(current.latest.decision_time)
            receipt['retained_actor_menu_facts'] = current.menus.emit_to(current.latest)
            current.latest.collector_receipt['own_menus'] = receipt
            current.latest.collector_receipt['normal_menu_sweep'] = clone(current._sweep_receipts[-1])
        collector.selection_sweep = sweep
    return collector
