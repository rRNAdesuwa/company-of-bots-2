"""Versioned public game-mechanics knowledge, separate from dynamic state.

The user explicitly requested unpacked unit body statistics as model knowledge.
These blueprint facts describe fixed mechanics players can learn. They are
never labelled current HP, current equipment, current price, active upgrade or
enemy state. A displayed identity may link to its blueprint knowledge without
revealing where unseen instances are or what they are doing.
"""
from __future__ import annotations
from collections import defaultdict
import copy
import hashlib
import importlib.util
import json
import math
from pathlib import Path

from .human_accessible_input_v65 import canonical

SCHEMA = 'public_static_game_mechanics_catalogue_v66'


def require(ok, why):
    if not ok:
        raise ValueError(why)


def sha(path):
    digest = hashlib.sha256()
    with Path(path).open('rb') as stream:
        for data in iter(lambda: stream.read(1024 * 1024), b''):
            digest.update(data)
    return digest.hexdigest()


def leaves(tree, path=()):
    if isinstance(tree, dict):
        for key, value in tree.items():
            yield from leaves(value, path + (key,))
    elif isinstance(tree, list):
        for index, value in enumerate(tree):
            yield from leaves(value, path + (str(index),))
    else:
        yield path, tree


ENTITY_FIELDS = {
    'health_ext': ('hitpoints', 'armor', 'rear_armor', 'regeneration', 'rear_damage_factor'),
    'moving_ext': ('speed_max', 'rotation_rate', 'acceleration', 'deceleration', 'pass_type'),
    'sight_ext': ('sight_package', 'sight_radius', 'sight_range', 'keen_sight_radius', 'outer_radius'),
    'population_ext': ('personnel_pop', 'vehicle_pop', 'medic_pop'),
}
# Static mechanics only. Runtime conditions remain unknown until separately
# observed. Inheritance/action execution is not simulated to assert modifiers.
FULL_EXTENSIONS = {
    'ebps': ('cost_ext',),
    'sbps': ('squad_loadout_ext', 'squad_population_ext', 'squad_capture_ext',
             'squad_reinforce_ext', 'squad_veterancy_ext', 'squad_requirement_ext'),
    'weapon': ('weapon_bag',),
    'abilities': (),
    'upgrade': (),
}
WEAPON_GROUPS = {'name', 'damage', 'range', 'accuracy', 'penetration', 'reload',
                 'cooldown', 'aim', 'burst', 'moving', 'suppression', 'area_effect',
                 'cover_table', 'target_table', 'tracking', 'setup', 'teardown'}
ABILITY_GROUPS = {'cost', 'time_cost', 'recharge_time', 'recharge_timer_global', 'range',
                  'duration', 'requirements', 'ui_info', 'activation', 'target', 'area_effect'}
UPGRADE_GROUPS = {'time_cost', 'requirements', 'ui_info'}


def _clean_leaf(path, value):
    # Unknown dictionary hashes, localization IDs and implementation actions
    # stay in source diagnostics; they do not become misleading numeric stats.
    if any(p.startswith('#') or p == '$REF' for p in path):
        return False
    if any(p in {'id', 'pbgid', 'screen_name', 'help_text', 'extra_text', 'brief_text',
                 'positive_tooltip', 'negative_tooltip'} for p in path):
        return False
    if any(p.endswith('_actions') or p.endswith('_action') or p in ('actions', 'action_table') for p in path):
        return False
    return value is None or type(value) in (str, bool, int, float)


def _stats(row):
    tree = row['rules']; category = row['blueprint'].split('/')[0]
    selected = []
    if category == 'ebps':
        for extension, fields in ENTITY_FIELDS.items():
            for field in fields:
                if field in tree.get(extension, {}):
                    for suffix, value in leaves(tree[extension][field], (extension, field)):
                        selected.append((suffix, value))
    for extension in FULL_EXTENSIONS.get(category, ()):
        sub = tree.get(extension, {})
        if extension == 'weapon_bag':
            sub = {k: v for k, v in sub.items() if k in WEAPON_GROUPS}
        # Hashed loadout keys are positional slots, not unknown semantic names.
        # Preserve the explicit known type and count of each slot independently.
        if extension == 'squad_loadout_ext':
            for slot, item in enumerate(sub.get('unit_list', {}).values()):
                if isinstance(item, dict):
                    for field in ('type', 'num'):
                        if field in item:
                            selected.append(((extension, 'unit_list', str(slot), field), item[field]))
            continue
        selected.extend(leaves(sub, (extension,)))
    if category in ('abilities', 'upgrade'):
        for extension, sub in tree.items():
            if not isinstance(sub, dict):
                continue
            groups = ABILITY_GROUPS if category == 'abilities' else UPGRADE_GROUPS
            selected.extend(leaves({k: v for k, v in sub.items() if k in groups}, (extension,)))
    result = []
    for path, value in selected:
        if not _clean_leaf(path, value):
            continue
        precision = 'display_text' if isinstance(value, str) else (
            'display_category' if isinstance(value, bool) or value is None else
            'display_integer' if isinstance(value, int) else 'display_decimal')
        # Legacy V65 precision names are wire tokens. public_static and base.
        # distinguish these source numbers from the precision of live HUD data.
        result.append(dict(field='base.' + '.'.join(path), value=value, unit=None,
                           precision=precision, source_path=list(path)))
    return result


def _references(row):
    tree = row['rules']; out = []
    if row['blueprint'].startswith('sbps/'):
        for index, item in enumerate(tree.get('squad_loadout_ext', {}).get('unit_list', {}).values()):
            if isinstance(item, dict) and item.get('type'):
                out.append(dict(kind='loadout_entity', symbol=item['type'], count=item.get('num'),
                                source_path=['squad_loadout_ext', 'unit_list', str(index), 'type'], category='ebps'))
    if row['blueprint'].startswith('ebps/'):
        for path, value in leaves(tree.get('combat_ext', {}).get('hardpoints', {})):
            if path and path[-1] == 'weapon' and isinstance(value, str) and value:
                out.append(dict(kind='blueprint_weapon_option_not_current_equipment', symbol=value,
                                source_path=['combat_ext', 'hardpoints', *path], category='weapon'))
    return out


def build_catalogue(*, unpack_root, parser_path, field_names_path, output_path, archive_path=None):
    """Parse existing extracted payloads, verify RGD CRC, retain source hashes."""
    unpack = Path(unpack_root).resolve()
    spec = importlib.util.spec_from_file_location('public_mechanics_rgd_parser_v66', parser_path)
    parser = importlib.util.module_from_spec(spec); spec.loader.exec_module(parser)
    parser.UNPACK = unpack
    names = json.loads(Path(field_names_path).read_bytes())
    entries = {}; failures = []; parsed = 0; ignored_empty = 0
    for category in ('ebps', 'sbps', 'weapon', 'abilities', 'upgrade'):
        for path in sorted((unpack / 'AttribArchive' / 'attrib' / category).rglob('*.rgd')):
            if path.stat().st_size == 0:
                ignored_empty += 1; continue
            try:
                row = parser.parse_rgd(path); row['rules'] = parser.named(row.pop('entries'), names)
                parsed += 1
                entries[row['blueprint']] = dict(blueprint=row['blueprint'], source_file=row['source_file'],
                    source_sha256=row['source_sha256'], content_crc32=row['content_crc32'],
                    stats=_stats(row), references=_references(row), knowledge='public_static_base_mechanics',
                    current_modifiers_applied=False)
            except Exception as exc:
                failures.append(dict(path=str(path), error=repr(exc)))
    require(not failures, 'RGD parsing failed: ' + repr(failures[:3]))
    short = defaultdict(list)
    for blueprint in entries:
        short[blueprint.split('/')[0], Path(blueprint).stem].append(blueprint)
    unresolved = []
    for blueprint, entry in entries.items():
        for ref in entry['references']:
            symbol = ref['symbol'].replace('\\', '/').lower()
            exact = symbol if symbol.endswith('.rgd') else symbol + '.rgd'
            matches = [exact] if exact in entries else short.get((ref['category'], Path(symbol).stem), [])
            ref['resolved_blueprint'] = matches[0] if len(matches) == 1 else None
            if ref['resolved_blueprint'] is None:
                unresolved.append(dict(from_blueprint=blueprint, symbol=ref['symbol'], candidates=matches))
    result = dict(schema=SCHEMA, entries=entries, parsed_crc_verified=parsed,
                  ignored_zero_byte_aliases=ignored_empty, failures=failures, unresolved_references=unresolved,
                  parser=dict(path=str(parser_path), sha256=sha(parser_path)),
                  field_names=dict(path=str(field_names_path), sha256=sha(field_names_path)),
                  archive=None if archive_path is None else dict(path=str(archive_path), sha256=sha(archive_path)),
                  source_kind='installed_unpacked_game_mechanics',
                  permission='user_requested_public_static_base_statistics',
                  dynamic_state=False, current_cost_or_buff_inferred=False,
                  notes=['Base mechanics are prior knowledge, never live entity attributes.',
                         'Weapon references are possible blueprint options, not proof of current equipment.',
                         'Missing/ambiguous references remain unresolved; no guessed joins.',
                         'No single DPS is invented from damage without timing, accuracy and target conditions.',
                         'Loaded tuning overrides require separate version binding before effective-value claims.'])
    Path(output_path).write_text(json.dumps(result, ensure_ascii=False, separators=(',', ':')), encoding='utf8')
    return result


class StaticMechanicsCatalogue:
    def __init__(self, path, *, expected_sha256):
        self.path = Path(path).resolve(); self.sha256 = sha(self.path)
        require(self.sha256 == expected_sha256, 'static catalogue hash mismatch')
        self.data = json.loads(self.path.read_bytes())
        require(self.data['schema'] == SCHEMA and not self.data['dynamic_state'], 'static catalogue schema')
        self.entries = self.data['entries']; self._verified_sources = set()
        self._capabilities = {}; self._capability_parser = None; self._capability_names = None
        self._short = defaultdict(list)
        for blueprint in self.entries:
            self._short[Path(blueprint).stem].append(blueprint)

    def resolve(self, symbol):
        symbol = symbol.replace('\\', '/').lower()
        exact = symbol if symbol.endswith('.rgd') else symbol + '.rgd'
        if exact in self.entries:
            return exact
        if '/' in exact:
            qualified = [category + '/' + exact for category in ('ebps', 'sbps', 'weapon', 'abilities', 'upgrade')
                         if category + '/' + exact in self.entries]
            return qualified[0] if len(qualified) == 1 else None
        matches = self._short.get(Path(symbol).stem, [])
        return matches[0] if len(matches) == 1 else None

    def facts_for(self, blueprint_symbols, *, observed_at=0., include_references=True):
        """All requested base facts plus resolved loadout/weapon knowledge.

        Subjects are blueprint identities, never live entity/squad IDs. A
        caller may request known faction/production catalogues before seeing
        units: static prior knowledge does not imply those units exist.
        """
        blueprint_symbols = list(blueprint_symbols)
        pending = [self.resolve(s) for s in blueprint_symbols]
        unresolved = [s for s, bp in zip(blueprint_symbols, pending) if bp is None]
        seen = set(); facts = []
        while pending:
            bp = pending.pop()
            if bp is None or bp in seen:
                continue
            seen.add(bp); entry = self.entries[bp]
            if bp not in self._verified_sources:
                require(sha(entry['source_file']) == entry['source_sha256'], 'static RGD source changed')
                self._verified_sources.add(bp)
            domain = 'unit_equipment' if bp.startswith('weapon/') else (
                'abilities_upgrades' if bp.startswith(('abilities/', 'upgrade/')) else 'unit_identity_body')
            facts.append(dict(domain=domain, subject='blueprint:' + bp, field='base.blueprint_identity', value=bp,
                unit=None, precision='display_text', access='public_static', knowledge='public_static',
                observed_at=observed_at, evidence=dict(kind=SCHEMA, catalogue_sha256=self.sha256,
                    blueprint=bp, source_sha256=entry['source_sha256'], blueprint_identity=True)))
            for stat in entry['stats']:
                facts.append(dict(domain=domain, subject='blueprint:' + bp, field=stat['field'], value=stat['value'],
                    unit=stat['unit'], precision=stat['precision'], access='public_static', knowledge='public_static',
                    observed_at=observed_at, evidence=dict(kind=SCHEMA, catalogue_sha256=self.sha256,
                        blueprint=bp, source_sha256=entry['source_sha256'], source_path=stat['source_path'])))
            capability = self.capabilities_for(bp) if 'parser' in self.data and 'field_names' in self.data else None
            if capability is not None:
                for field in ('ability_extension_present', 'spawner_extension_present', 'standard_upgrades_present',
                              'hold_extension_present', 'garrison_model_capacity', 'garrison_squad_capacity',
                              'reject_attack_command'):
                    value = capability[field]
                    if value is None:
                        continue
                    if type(value) is not bool:
                        require(type(value) in (int, float) and math.isfinite(value) and int(value) == value,
                                'public capability integer is fractional or invalid')
                        value = int(value)
                    facts.append(dict(domain=domain, subject='blueprint:' + bp, field='base.capability.' + field,
                        value=value, unit=None, precision='display_category' if type(value) is bool else 'display_integer',
                        access='public_static', knowledge='public_static', observed_at=observed_at,
                        evidence=dict(kind=SCHEMA, catalogue_sha256=self.sha256, blueprint=bp,
                            source_sha256=entry['source_sha256'], capability_field=field)))
            for i, ref in enumerate(entry['references']):
                if ref['resolved_blueprint']:
                    facts.append(dict(domain=domain, subject='blueprint:' + bp,
                        field='base.reference.' + str(i) + '.' + ref['kind'], value=ref['resolved_blueprint'],
                        unit=None, precision='display_text', access='public_static', knowledge='public_static',
                        observed_at=observed_at, evidence=dict(kind=SCHEMA, catalogue_sha256=self.sha256,
                            blueprint=bp, source_sha256=entry['source_sha256'], reference_index=i)))
                    if include_references:
                        pending.append(ref['resolved_blueprint'])
        return facts, dict(requested_unresolved=unresolved, included_blueprints=sorted(seen),
                           fact_count=len(facts), static_only=True, current_modifiers_applied=False)

    def capabilities_for(self, symbol):
        """Exact fixed extension availability, never a dynamic menu guess."""
        bp = self.resolve(symbol)
        if bp is None or not bp.startswith('ebps/'):
            return None
        if bp in self._capabilities:
            return copy.deepcopy(self._capabilities[bp])
        entry = self.entries[bp]
        require(sha(entry['source_file']) == entry['source_sha256'], 'capability RGD source changed')
        if self._capability_parser is None:
            pin = self.data['parser']; names = self.data['field_names']
            require(sha(pin['path']) == pin['sha256'] and sha(names['path']) == names['sha256'], 'capability parser or field names changed')
            spec = importlib.util.spec_from_file_location('public_capability_parser_v71', pin['path'])
            module = importlib.util.module_from_spec(spec); spec.loader.exec_module(module)
            module.UNPACK = next(p.parent for p in Path(entry['source_file']).parents if p.name == 'AttribArchive')
            self._capability_parser = module; self._capability_names = json.loads(Path(names['path']).read_bytes())
        parser = self._capability_parser
        raw = parser.parse_rgd(Path(entry['source_file']))
        require(raw['source_sha256'] == entry['source_sha256'] and raw['content_crc32'] == entry['content_crc32'], 'capability CRC/source mismatch')
        tree = parser.named(raw['entries'], self._capability_names)
        upgrades = tree.get('upgrade_ext', {}).get('standard_upgrades')
        hold = tree.get('hold_ext') or {}
        result = dict(schema='public_base_capabilities_v71', blueprint=bp, source_file=entry['source_file'],
            source_sha256=entry['source_sha256'], catalogue_sha256=self.sha256,
            ability_extension_present=any(k in tree for k in ('ability_ext', 'abilities_ext')),
            spawner_extension_present='spawner_ext' in tree,
            standard_upgrades_present=bool(upgrades), standard_upgrades_field_exists=upgrades is not None,
            hold_extension_present='hold_ext' in tree, garrison_model_capacity=hold.get('num_slots'),
            garrison_squad_capacity=hold.get('num_squad_slots'),
            reject_attack_command=tree.get('combat_ext', {}).get('reject_attack_command'),
            default_command_menu_inferred=False, current_runtime_capability_inferred=False)
        self._capabilities[bp] = result
        return copy.deepcopy(result)

    def verify_fact(self, fact):
        proof = fact.get('evidence', {})
        if (proof.get('kind') != SCHEMA or proof.get('catalogue_sha256') != self.sha256 or
                fact.get('knowledge') != 'public_static' or fact.get('access') != 'public_static'):
            return False
        bp = proof.get('blueprint'); entry = self.entries.get(bp)
        if entry is None or fact.get('subject') != 'blueprint:' + bp:
            return False
        domain = 'unit_equipment' if bp.startswith('weapon/') else (
            'abilities_upgrades' if bp.startswith(('abilities/', 'upgrade/')) else 'unit_identity_body')
        if fact.get('domain') != domain:
            return False
        if proof.get('source_sha256') != entry['source_sha256']:
            return False
        if proof.get('blueprint_identity') is True:
            return (fact['field'] == 'base.blueprint_identity' and fact['value'] == bp and
                    fact['unit'] is None and fact['precision'] == 'display_text')
        if 'capability_field' in proof:
            field = proof['capability_field']; capability = self.capabilities_for(bp)
            if field not in ('ability_extension_present', 'spawner_extension_present', 'standard_upgrades_present',
                             'hold_extension_present', 'garrison_model_capacity', 'garrison_squad_capacity', 'reject_attack_command') or capability is None:
                return False
            value = capability[field]
            if value is not None and type(value) is not bool:
                if type(value) not in (int, float) or not math.isfinite(value) or int(value) != value:
                    return False
                value = int(value)
            return (fact['field'] == 'base.capability.' + field and value is not None and
                    canonical(fact['value']) == canonical(value) and fact['unit'] is None and
                    fact['precision'] == ('display_category' if type(value) is bool else 'display_integer'))
        if 'reference_index' in proof:
            i = proof['reference_index']
            if type(i) is not int or not 0 <= i < len(entry['references']):
                return False
            ref = entry['references'][i]
            return (fact['field'] == 'base.reference.' + str(i) + '.' + ref['kind'] and
                    fact['value'] == ref['resolved_blueprint'] and fact['precision'] == 'display_text' and
                    fact['unit'] is None)
        for stat in entry['stats']:
            if stat['source_path'] == proof.get('source_path'):
                return all(canonical(fact[k]) == canonical(stat[k]) for k in ('field', 'value', 'unit', 'precision'))
        return False
