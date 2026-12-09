"""Execute ordinary owned-window selection sweeps using ONE existing channel.

The caller supplies capture_callback(label) on its sampler channel and
next_frame(after_time, timeout) on the existing native trace. No channel is
created here. Each yielded actor sample has an authenticated stable selection
bracket; sending an input alone never counts as acquiring that actor's menu.
"""
from __future__ import annotations

import ctypes
import hashlib
import json
import math
from pathlib import Path
import re
import time

from .human_identity_v66 import provider_items
from .human_native_facts_v68 import selection_from_auxiliary
from .human_terminal_boundary_v79 import CollectorTerminalBoundary
from .player_ui_inspect_v23 import KEYS


def require(ok, message):
    if not ok:
        raise ValueError(message)


def frame_time(frame):
    require(type(frame.get('filetime')) is int, 'UI frame clock missing')
    return (frame['filetime'] - 116444736000000000) / 10000000.


def native_roster_targets(frame):
    """Only author-bound native v70 click coordinates, never guessed slots."""
    targets = {}
    for node in frame['nodes']:
        value = node.get('ui_roster_targets')
        if not value or node.get('visible_chain') is not True or node.get('gate_read_complete') is not True:
            continue
        require(value.get('schema') == 'ordinary_roster_targets_v70' and value.get('complete') is True
                and value.get('author_binding_method') == 4480 and value.get('author_click_method') == 4481,
                'roster target native source incomplete')
        roster = node.get('ui_roster') or {}
        providers = [p for p in roster.get('providers', []) if p.get('route') == 'unitDataProvider']
        require(len(providers) == 1, 'roster target has no author provider')
        rows = provider_items(providers[0])
        require(value['provider_length'] == len(rows) == len(value['targets']), 'roster click target census differs')
        indexes = set()
        for target in value['targets']:
            index = target['provider_index']; identity = target['ui_object_identity_not_policy']
            require(type(index) is int and index not in indexes and identity in rows, 'roster target identity/index')
            indexes.add(index)
            require(rows[identity]['provider_index'] == index and rows[identity]['constructor'] == target['constructor'],
                    'roster target/provider binding differs')
            box = target['bounds_stage']; values = [box.get(k) for k in ('x', 'y', 'width', 'height')]
            require(all(type(v) in (int, float) and math.isfinite(v) for v in values) and values[2] > 0 and values[3] > 0,
                    'roster click bounds invalid')
            x, y = values[0] + values[2] / 2, values[1] + values[3] / 2
            require(0 <= x < frame['stage_width'] and 0 <= y < frame['stage_height'], 'roster target outside actual stage')
            targets[identity] = dict(x=round(x), y=round(y), source_frame_sequence=frame['sequence'],
                                     ui_identity_not_policy=identity, node_path=node['path'],
                                     stage_width=frame['stage_width'], stage_height=frame['stage_height'])
    return targets


def selected_ui_identity(frame):
    """Return the actual singleton UI selection, not provider order matching."""
    found = set()
    for node in frame.get('nodes', []):
        roster = node.get('ui_roster')
        if not roster or node.get('visible_chain') is not True or node.get('gate_read_complete') is not True:
            continue
        for provider in roster.get('providers', []):
            if provider.get('route') not in ('unitDataProvider', 'selectionDataProvider'):
                continue
            for identity, item in provider_items(provider).items():
                if item['fields'].get('inSelection') is True:
                    found.add(identity)
    require(len(found) == 1, 'ordinary selection does not have one proven UI identity')
    return next(iter(found))


class OwnedSelectionTransport:
    """Normal WM key/click input to the exact private game lifetime/window."""
    def __init__(self, adapter, session, create_time, output, *, private_instance_root=None):
        self.adapter = adapter; self.session = session; self.create_time = create_time
        self.output = Path(output).resolve(); self.hwnd = None
        self.explicit_instance_root = private_instance_root is not None
        self.instance_root = Path(private_instance_root).resolve() if private_instance_root is not None else self.output / 'physical_instance'
        self.desktop = adapter._state(session).desktop_lease
        require(self.desktop is not None, 'menu sweep requires owned isolated desktop')
        self.definitions = KEYS.read_bytes()
        checks = [(b'select_next_infantry', b'Period'), (b'select_next_vehicle', b'Slash'), (b'escape', b'Escape'),
                  (b'toggle_tactical_map', b'Insert')]
        checks += [('select_production_building{}'.format(i).encode(), ('F' + str(i + 1)).encode()) for i in range(5)]
        for name, key in checks:
            require(re.search(rb'\b' + name + rb'\s*=\s*\{[^\n]*"' + key + rb'"', self.definitions),
                    'ordinary selection keydefinition differs: ' + name.decode())
        self.definition_sha256 = hashlib.sha256(self.definitions).hexdigest()
        self.user = ctypes.WinDLL('user32', use_last_error=True)
        self.user.PostMessageW.argtypes = [ctypes.c_void_p, ctypes.c_uint, ctypes.c_size_t, ctypes.c_ssize_t]
        self.user.PostMessageW.restype = ctypes.c_int
        self.user.GetWindowThreadProcessId.argtypes = [ctypes.c_void_p, ctypes.POINTER(ctypes.c_uint32)]
        self.user.GetClientRect.argtypes = [ctypes.c_void_p, ctypes.c_void_p]
        self._verify()

    def _verify(self):
        import psutil
        process = psutil.Process(self.session.pid)
        diagnostic = self.output.parent.name == 'diagnostics' and self.output.name.startswith('player_view_v23_')
        require((self.explicit_instance_root or diagnostic) and process.create_time() == self.create_time
                and Path(process.exe()).resolve() == self.instance_root / 'engine' / 'Coh2Battle.exe',
                'menu sweep exact private process identity differs')

    def _message(self, message, wparam, lparam):
        if not self.user.PostMessageW(self.hwnd, message, wparam, lparam):
            raise ctypes.WinError(ctypes.get_last_error())

    def _window(self):
        """Resolve the owned game window without changing selection first."""
        from ctypes import wintypes
        from promoter_coh2.loading_gate import select_game_window
        callback_type = ctypes.WINFUNCTYPE(wintypes.BOOL, wintypes.HWND, wintypes.LPARAM)
        windows = []
        self.user.GetClassNameW.argtypes = [wintypes.HWND, wintypes.LPWSTR, ctypes.c_int]
        self.user.EnumDesktopWindows.argtypes = [wintypes.HANDLE, ctypes.c_void_p, wintypes.LPARAM]
        self.user.EnumDesktopWindows.restype = wintypes.BOOL
        @callback_type
        def collect(hwnd, parameter):
            owner = wintypes.DWORD(); self.user.GetWindowThreadProcessId(hwnd, ctypes.byref(owner))
            if owner.value == self.session.pid:
                kind = ctypes.create_unicode_buffer(256); rect = wintypes.RECT()
                self.user.GetClassNameW(hwnd, kind, len(kind)); self.user.GetClientRect(hwnd, ctypes.byref(rect))
                windows.append(dict(hwnd=int(hwnd), window_class=kind.value,
                    width=rect.right-rect.left, height=rect.bottom-rect.top))
            return True
        require(self.user.EnumDesktopWindows(wintypes.HANDLE(self.desktop.handle),
                    ctypes.cast(collect, ctypes.c_void_p), 0), 'owned desktop window enumeration failed')
        self.hwnd = select_game_window(windows)
        require(self.hwnd is not None, 'normal click has no unique owned game window')

    def key(self, key):
        require(key in (0x70, 0x71, 0x72, 0x73, 0x74, 0xbe, 0xbf, 0x1b, 0x2d), 'unproved sweep key')
        self._verify()
        from promoter_coh2.loading_gate import _post_key_to_process
        self.hwnd = _post_key_to_process(self.session.pid, key, self.desktop.handle)
        require(self.hwnd is not None, 'normal selection key had no owned game window')
        return dict(kind='normal_key', virtual_key=key, issued_at=time.time(), hwnd=self.hwnd,
                    keydefinitions_sha256=self.definition_sha256, simulation_commands_sent=0)

    def click(self, target, *, shift=False):
        self._verify(); self._window()
        owner = ctypes.c_uint32(); self.user.GetWindowThreadProcessId(self.hwnd, ctypes.byref(owner))
        require(owner.value == self.session.pid, 'ordinary click window owner changed')
        rect = (ctypes.c_long * 4)()
        require(self.user.GetClientRect(self.hwnd, rect) and tuple(rect) ==
                (0, 0, target['stage_width'], target['stage_height']), 'native stage and client coordinates differ')
        x, y = target['x'], target['y']; require(0 <= x < rect[2] and 0 <= y < rect[3], 'ordinary click range')
        lp = (y << 16) | x
        if shift:
            self._message(0x100, 0x10, 1)
        try:
            self._message(0x200, 0x4 if shift else 0, lp)
            self._message(0x201, 0x1 | (0x4 if shift else 0), lp)
            self._message(0x202, 0x4 if shift else 0, lp)
        finally:
            if shift:
                self._message(0x101, 0x10, 0xc0000001)
        return dict(kind='normal_roster_click', shift=shift, issued_at=time.time(), target=dict(target),
                    simulation_commands_sent=0, mouse_clicks=1)


def normal_menu_sweep(adapter, session, channel, observer, *, capture_callback, next_frame,
                      create_time, output, expected_actors=None, episode=None, pump=None,
                      timeout=90.0, transport=None, private_instance_root=None, known_bindings=None):
    """Yield verified actor brackets and a final restoration/census receipt.

    capture_callback(label) -> {before, after, auxiliary}, using the SAME
    supplied sampler ``channel`` serially. next_frame(after_time, timeout) ->
    an actual retained frame with FILETIME >= after_time. No background read
    thread or second visibility channel is opened here. ``pump`` may perform
    one adapter.poll, never another channel read concurrently.

    ``expected_actors`` optionally supplies current selectable (kind,id) pairs;
    otherwise the authenticated own squad/building census is used. Every actor
    sample retains its own observation time. Samples are not relabelled as
    simultaneous at sweep completion. Fully consume the iterator so restoration
    runs. On an exception restoration is still attempted and its receipt saved.
    Passing only newly appearing/changed actors performs an incremental sweep.
    ``known_bindings`` accepts the current source's proven UI identity bindings
    as target hints only: every clicked actor still needs real selection ACKs.
    """
    require(channel is not None and callable(capture_callback) and callable(next_frame), 'existing channel/capture callbacks required')
    require(0 < timeout <= 180, 'normal menu sweep bound')
    transport = transport or OwnedSelectionTransport(adapter, session, create_time, output, private_instance_root=private_instance_root)
    output = Path(output); ledger = output / ('NORMAL_MENU_SWEEP_' + str(time.time_ns()) + '.jsonl')
    started = time.monotonic(); deadline = started + timeout
    captured = {}; bindings = {}; actions_by_actor = {}; latest = None; actions = []; restored = False
    original = (); restore_result = None; failures = []; map_closed = False; selection_api = False
    restore_plan = None; terminal_boundary = None; restoration_terminal_error = None
    callback_count = 0; bracket_count = 0; game_start = None; game_end = None

    def log(value):
        with ledger.open('a', encoding='utf8') as stream:
            stream.write(json.dumps(value, ensure_ascii=False, allow_nan=False) + '\n')

    def check_time():
        require(time.monotonic() < deadline, 'normal menu sweep deadline reached before complete census')
        if pump is not None:
            pump()

    def selected(receipt):
        nonlocal episode
        aux = receipt['auxiliary']
        if episode is None:
            episode = aux['resource_callback_token']
        scope, rows = selection_from_auxiliary(aux, episode=episode, observer=observer)
        return scope, tuple(sorted((r['kind'], r['runtime_id']) for r in rows))

    def capture(label):
        nonlocal callback_count
        receipt = capture_callback(label)
        callback_count += 1
        require(getattr(channel, 'last_auxiliary', None) == receipt.get('auxiliary'),
                'menu capture did not use the supplied sampler channel')
        return receipt

    def tactical_visible(frame):
        return any((n.get('ui_map') or {}).get('constructor') == '[class _TacticalMapContent]'
                   and n.get('visible_chain') is True for n in frame['nodes'])

    def bracket(label):
        nonlocal latest, bracket_count, game_start, game_end
        for attempt in range(3):
            check_time()
            before = capture(label + '_before')
            _, first = selected(before)
            frame = next_frame(before['after'], min(3.0, max(.01, deadline - time.monotonic())))
            require(frame_time(frame) >= before['after'], 'menu sweep frame precedes before callback')
            after = capture(label + '_after')
            _, second = selected(after)
            require(before['after'] < after['before'] and frame_time(frame) <= after['after'], 'menu sweep invalid frame bracket')
            latest = dict(frame=frame, before=before, after=after, selected=second)
            if first == second:
                bracket_count += 1
                current_scope, _ = selected(after)
                if game_start is None:
                    game_start = current_scope.game_time
                game_end = current_scope.game_time
                return latest
        raise ValueError('normal selection never settled in authenticated callback bracket')

    def expected_current(sample):
        aux = sample['after']['auxiliary']; scope, _ = selected(sample['after'])
        if expected_actors is not None:
            current = set(expected_actors(scope, aux) if callable(expected_actors) else expected_actors)
            return {x for x in current if scope.relation(*x) == 'own'}
        from .player_display_v23 import selectable_entity
        buildings = aux['player_information']['domains']['player_view_v23'].get('own_buildings', [])
        return {('squad', sid) for sid in scope.own_squads} | {('entity', b['actor_id']) for b in buildings if selectable_entity(b)}

    def record(sample, action, prior_selection=()):
        key = sample['selected']
        if len(key) != 1:
            log(dict(event='selection_not_singleton', selected=key))
            return None
        actor = key[0]; scope, _ = selected(sample['after'])
        require(scope.relation(*actor) == 'own', 'ordinary sweep selected a non-own actor')
        ui_identity = selected_ui_identity(sample['frame'])
        bindings[actor] = ui_identity
        # An unbound F2/F3/F4/F5 may leave the previous HQ selected. That does
        # not prove the ineffective key can select HQ later. Keep the first
        # candidate path; only an actual selection transition replaces it.
        if action.get('kind') != 'already_selected' and (actor not in actions_by_actor or prior_selection != (actor,)):
            actions_by_actor[actor] = dict(action)
        captured[actor] = sample
        event = dict(event='actor_menu_bracket', actor=list(actor), ui_identity_not_policy=ui_identity,
                     frame=sample['frame'], before=sample['before'], after=sample['after'],
                     observed_at=frame_time(sample['frame']), ordinary_input=action)
        # Retain each sample; do not collapse it into a later fictitious frame.
        log(dict(event='actor_menu_acquired', actor=list(actor), native_sequence=sample['frame']['sequence'],
                 observed_at=event['observed_at'], callback_sequence=sample['after']['auxiliary']['resource_callback_sequence']))
        return event

    def observe(action, label):
        prior_selection = latest['selected'] if latest is not None else ()
        actions.append(action); log(dict(event='ordinary_input', **action))
        return record(bracket(label), action, prior_selection)

    def missing():
        return expected_current(latest) - set(captured)

    def available_targets(frame):
        from .human_world_units_v74 import native_world_selection_targets
        targets = native_roster_targets(frame)
        world = {}
        for target in native_world_selection_targets(frame):
            world.setdefault(target['ui_identity_not_policy'], []).append(target)
        for identity, rows in world.items():
            if len(rows) == 1:
                targets.setdefault(identity, rows[0])
        return targets

    def restoration_path_missing():
        if selection_api:
            return False
        scope, _ = selected(latest['after'])
        targets = available_targets(latest['frame'])
        return any(scope.relation(*actor) == 'own' and bindings.get(actor) not in targets
                   and actor not in actions_by_actor for actor in original)

    def cycle(vk, label):
        seen = set()
        maximum = len(expected_current(latest)) + 2
        for index in range(maximum):
            if not missing() and not restoration_path_missing():
                break
            check_time(); event = observe(transport.key(vk), label + '_' + str(index))
            if event is not None:
                yield event
                actor = tuple(event['actor'])
                if actor in seen:
                    break
                seen.add(actor)
            else:
                break

    def restore():
        nonlocal restored, restore_result, latest, restore_plan
        # Restoration reads use the same channel. They may take a final bounded
        # grace interval after a sweep failure but never issue simulation orders.
        if latest is None:
            return
        if failures:
            # A dispatch can succeed before capture_callback/collector raises.
            # In that case latest still describes the pre-dispatch selection.
            # Reacquire real readback before allowing the already-restored fast
            # path; an unavailable readback must not certify a stale snapshot.
            latest = bracket('restore_after_failure')
        from .human_selection_restore_v76 import restoration_plan
        restore_plan = restoration_plan(original, latest['after']['auxiliary'], episode=episode, observer=observer)
        target = restore_plan['target']
        if latest['selected'] == target:
            # An already selected pending actor needs no UI mutations at all.
            restored = True
        elif not target:
            action = transport.clear_selection() if selection_api else transport.key(0x1b)
            log(dict(event='restore_empty_selection_attempt', **action))
            latest = bracket('restore_empty')
        elif selection_api:
            for index, actor in enumerate(target):
                action = transport.select(actor, latest['after']['auxiliary'], additive=index>0)
                log(dict(event='restore_ordinary_selection_API', **action))
                latest = bracket('restore_API_' + str(index))
            require(latest['selected'] == target, 'ordinary selection API restore readback differs')
        else:
            wanted = set(target)
            targets = available_targets(latest['frame'])
            missing_click = [a for a in target if bindings.get(a) not in targets]
            require(len(missing_click) <= 1, 'restoration needs multiple non-roster actors without proven ordinary clicks')
            first = missing_click[0] if missing_click else target[0]
            identity = bindings.get(first)
            if identity in targets:
                transport.click(targets[identity]); latest = bracket('restore_first_roster')
            else:
                prior = actions_by_actor.get(first)
                require(prior is not None and prior.get('kind') == 'normal_key', 'original actor has no observed ordinary selection path')
                # Next-unit keys are cycles; repeat until actual readback is the
                # original actor. A production key is also validated by readback.
                for index in range(len(expected_current(latest)) + 2):
                    transport.key(prior['virtual_key']); latest = bracket('restore_key_' + str(index))
                    if latest['selected'] == (first,):
                        break
                require(latest['selected'] == (first,), 'original actor ordinary key path no longer selects it')
            for actor in target:
                if actor == first:
                    continue
                targets = available_targets(latest['frame']); identity = bindings.get(actor)
                require(identity in targets, 'original multi-selection actor lacks current roster click target')
                transport.click(targets[identity], shift=True); latest = bracket('restore_shift_roster')
            require(set(latest['selected']) == wanted, 'ordinary restore selection readback differs')
        restored = latest['selected'] == target
        if map_closed:
            transport.key(0x2d); latest = bracket('restore_tactical_map')
            require(tactical_visible(latest['frame']), 'original tactical map display did not restore')
            require(latest['selected'] == target, 'restoring tactical map changed original selection')
        restore_result = dict(restored=restored, original=list(original), actual=list(latest['selected']),
                              restoration_target=list(target), removed_original_actors=restore_plan['removed'],
                              original_selection_exact_restored=restored and latest['selected']==original,
                              restoration_semantics='exact_current_own_selectable_subset_of_original',
                              before=latest['before'], after=latest['after'], native_sequence=latest['frame']['sequence'])
        log(dict(event='restoration', **restore_result))

    try:
        latest = bracket('initial'); original = latest['selected']
        initial_scope, _ = selected(latest['after'])
        require(all(initial_scope.relation(*actor) == 'own' for actor in original),
                'normal own-menu sweep cannot restore a foreign selection without a proved ordinary target')
        available = getattr(transport, 'selection_api_available', None)
        selection_api = bool(available()) if callable(available) else False
        # Entity's proved normal API has one argument; additive Entity
        # selection remains on the existing ordinary shift-click path.
        if len(original)>1 and any(actor[0]=='entity' for actor in original):
            selection_api = False
        if len(original) == 1:
            bindings[original[0]] = selected_ui_identity(latest['frame'])
            event = record(latest, dict(kind='already_selected', simulation_commands_sent=0))
            if event is not None:
                yield event
        if tactical_visible(latest['frame']):
            action = transport.key(0x2d); log(dict(event='temporarily_close_tactical_map', **action))
            latest = bracket('close_tactical_map')
            require(not tactical_visible(latest['frame']), 'tactical map still overlays roster click targets')
            map_closed = True
        if selection_api:
            # Normal game-authored UI APIs avoid cycling unrelated units. Only
            # actual current own actors with static entity permissions qualify;
            # selection ACK and the displayed DTO still establish each menu.
            attempted = set()
            while missing():
                check_time()
                remaining = sorted(missing() - attempted)
                require(remaining, 'ordinary selection API did not acquire requested actor menus')
                actor = remaining[0]; attempted.add(actor)
                require(len(attempted) <= 256, 'ordinary selection actor sweep bound')
                action = transport.select(actor, latest['after']['auxiliary'])
                event = observe(action, 'needed_API_' + actor[0] + '_' + str(actor[1]))
                require(event is not None and tuple(event['actor']) == actor,
                        'ordinary selection API readback did not select requested actor')
                yield event
        # A current proven UI binding is only a click-target hint. Selection
        # readback below must establish the actual actor; no ID is guessed.
        current_targets = native_roster_targets(latest['frame'])
        hinted = {}
        for identity, proof in (known_bindings or {}).items():
            if proof.get('relation') == 'own' and proof.get('kind') in ('squad', 'entity'):
                hinted[identity] = (proof['kind'], proof['runtime_id'])
        for identity in list(current_targets):
            if not missing():
                break
            if identity in bindings.values() or (identity in hinted and hinted[identity] not in missing()):
                continue
            check_time(); current_targets = native_roster_targets(latest['frame'])
            if identity not in current_targets:
                continue
            event = observe(transport.click(current_targets[identity]), 'needed_roster')
            if event is not None:
                require(event['ui_identity_not_policy'] == identity, 'ordinary roster click selected different UI identity')
                yield event
        # Production keys are needed only for actors without roster buttons,
        # or to acquire an ordinary restoration path for an original building.
        for key in range(0x70, 0x75):
            if not any(kind == 'entity' for kind, _ in missing()) and not restoration_path_missing():
                break
            check_time(); event = observe(transport.key(key), 'production_F' + str(key - 0x6f))
            if event is not None:
                yield event
        yield from cycle(0xbe, 'next_infantry')
        yield from cycle(0xbf, 'next_vehicle')
        # Normal displayed decorators can expose structures absent from the
        # production tabs. Their world actor is learned only after ordinary
        # input and the authenticated selected-ID readback.
        from .human_world_units_v74 import native_world_selection_targets
        if missing():
            for initial_target in native_world_selection_targets(latest['frame']):
                if not missing():
                    break
                path = initial_target['node_path']
                target = next((t for t in native_world_selection_targets(latest['frame'])
                               if t['node_path'] == path), None)
                if target is None or target['ui_identity_not_policy'] in bindings.values():
                    continue
                hint = hinted.get(target['ui_identity_not_policy'])
                if hint is not None and hint not in missing():
                    continue
                check_time(); action = transport.click(target)
                actions.append(action); log(dict(event='ordinary_input', **action))
                sample = bracket('needed_world_decorator')
                if len(sample['selected']) != 1:
                    log(dict(event='world_decorator_click_not_singleton', node_path=path,
                             selected=sample['selected']))
                    continue
                actor = sample['selected'][0]; current_scope, _ = selected(sample['after'])
                if current_scope.relation(*actor) != 'own':
                    log(dict(event='world_decorator_selected_visible_foreign', node_path=path, actor=actor,
                             native_sequence=sample['frame']['sequence']))
                    # The collector can retain normally observed foreign DTOs,
                    # but a foreign menu never satisfies the own actor census.
                    continue
                event = record(sample, action)
                if event is not None:
                    yield event
        # Exact current roster buttons cover squads not included in those key
        # categories. Enumerate UI references first; world ID comes after click.
        for identity in list(native_roster_targets(latest['frame'])):
            if not missing():
                break
            if identity in bindings.values():
                continue
            check_time(); current = native_roster_targets(latest['frame'])
            if identity not in current:
                continue
            event = observe(transport.click(current[identity]), 'remaining_roster')
            if event is not None:
                require(event['ui_identity_not_policy'] == identity, 'ordinary roster click selected different UI identity')
                yield event
        require(not missing(), 'own actor menus remain unobserved: ' + repr(sorted(missing())))
    except Exception as error:
        if isinstance(error, CollectorTerminalBoundary):
            terminal_boundary = dict(observed=True, qualification_granted=False,
                menu_actions_stopped=True, message=str(error))
        failures.append(str(error))
        raise
    finally:
        deadline = max(deadline, time.monotonic() + 15)
        try:
            if terminal_boundary is None:
                restore()
        except Exception as error:
            if isinstance(error, CollectorTerminalBoundary) and not failures:
                restoration_terminal_error = error
                terminal_boundary = dict(observed=True, qualification_granted=False,
                    menu_actions_stopped=True, phase='restoration', message=str(error))
            failures.append('restore: ' + str(error))
        receipt = dict(event='sweep_receipt', schema='normal_menu_sweep_v70', pid=session.pid,
            original_selection=list(original), observed_actors=[list(k) for k in sorted(captured)],
            expected_final_actors=[list(k) for k in sorted(expected_current(latest))] if latest else [],
            selection_restored=restored, restoration=restore_result, failures=failures,
            original_selection_exact_restored=bool(restore_result and restore_result['original_selection_exact_restored']),
            terminal_boundary=terminal_boundary,
            restoration_scope_plan=restore_plan,
            all_requested_menus_observed=bool(latest) and not (expected_current(latest) - set(captured)),
            samples_are_simultaneous=False, channel_reused=True, ordinary_input_count=len(actions),
            elapsed_wall_seconds=time.monotonic()-started, game_time_start=game_start, game_time_end=game_end,
            elapsed_game_seconds=(game_end-game_start) if game_start is not None else None,
            actual_callback_count=callback_count, stable_bracket_count=bracket_count,
            configured_timeout_seconds=timeout, restoration_grace_seconds=15,
            incremental_requested_actors=expected_actors is not None,
            simulation_commands_sent=0, formal_training_allowed=False)
        log(receipt)
    if restoration_terminal_error is not None:
        raise restoration_terminal_error
    require(restored and not failures, 'menu sweep restoration did not complete; failures: ' +
            '; '.join(failures) + '; retained receipt: ' + str(ledger))
    yield receipt
