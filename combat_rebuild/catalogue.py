"""Authored Soviet multiplayer production, construction and upgrade graph.

Public blueprint knowledge is not a claim of live affordability, unlocks,
cooldowns or visibility. Every edge retains its exact unpacked source field.
"""
from collections import defaultdict
import hashlib
import json
from pathlib import Path

W = Path(__file__).resolve().parents[1]
RULES = Path('F:/Programs/Promoter_Game_training/coh2training/fresh_start_20261004/rules')
OUT = Path(__file__).parent / 'PUBLIC_ARMY_CATALOGUE.json'

def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()

def leaves(value, path=()):
    if isinstance(value, dict):
        for k, v in value.items(): yield from leaves(v, (*path, k))
    elif isinstance(value, list):
        for k, v in enumerate(value): yield from leaves(v, (*path, str(k)))
    else:
        yield path, value

def build():
    index = json.loads((RULES / 'pbgid_blueprints.json').read_bytes())
    by_path = {paths[0]: symbol for symbol, paths in index.items() if len(paths) == 1}
    rows, aliases = {}, defaultdict(list)
    with (RULES / 'blueprints.jsonl').open(encoding='utf-8') as stream:
        for line in stream:
            row = json.loads(line); bp = row['blueprint']
            rows[bp] = row
            aliases[(bp.split('/')[0], Path(bp).stem)].append(bp)
    def resolve(kind, name):
        candidates = aliases[(kind, name)]
        # A typed shortname must be unambiguous in the actual game catalogue.
        return candidates[0] if len(candidates) == 1 else None
    roots = {bp for bp in rows if '/soviet/' in bp and bp.endswith('_mp.rgd')
             and bp.split('/')[0] in ('ebps', 'sbps')}
    selected, edges, unresolved = set(), [], []
    pending = sorted(roots)
    while pending:
        bp = pending.pop()
        if bp in selected: continue
        selected.add(bp); row = rows[bp]
        for field, value in leaves(row['rules']):
            if not isinstance(value, str) or not value or field[-1] == '$REF': continue
            relation = kind = None
            if field[0] == 'spawner_ext' and field[-1] == 'squad': relation, kind = 'produce', 'sbps'
            elif field[0] == 'squad_engineer_ext' and field[-1] == 'ebp': relation, kind = 'construct', 'ebps'
            elif field[0] in ('squad_ability_ext', 'ability_ext') and field[-1].split('@')[0] == 'ability': relation, kind = 'ability', 'abilities'
            elif field[0] in ('squad_upgrade_ext', 'upgrade_ext') and field[-1].split('@')[0] == 'upgrade': relation, kind = 'upgrade', 'upgrade'
            elif field[0] == 'squad_loadout_ext' and field[-1] == 'type': relation, kind = 'member', 'ebps'
            elif field[0] == 'combat_ext' and field[-1] == 'weapon': relation, kind = 'weapon', 'weapon'
            elif field[-1] == 'accessory_weapon_item': relation, kind = 'uses_accessory', 'slot_item'
            elif field[0] == 'slot_item_bag' and field[-1] == 'weapon': relation, kind = 'weapon', 'weapon'
            elif field[-1] == 'upgrade_name': relation, kind = 'requires_upgrade', 'upgrade'
            elif field[-1].split('@')[0] == 'upgrade' and ('upgrade_apply' in field[0] or any('upgrade_add' in p for p in field)):
                relation, kind = 'applies_upgrade', 'upgrade'
            elif field[-1] == 'ability' and any('ability' in p for p in field):
                relation, kind = 'conditional_ability_reference', 'abilities'
            if relation is None: continue
            target = resolve(kind, value)
            if target is None:
                unresolved.append(dict(actor=bp, field=list(field), name=value, kind=kind)); continue
            edges.append(dict(actor=bp, relation=relation, target=target,
                              symbol=by_path.get(target), source_field=list(field)))
            pending.append(target)
    from fresh_start_20261006_trial.evaluation.human_static_mechanics_v66 import _stats, _references
    items = {}
    for bp in sorted(selected):
        row = rows[bp]
        source = W / 'audit/training_request_20261012/unpacked/AttribArchive/attrib' / bp
        if not source.exists(): source = Path(row['source_file'])
        assert sha(source) == row['source_sha256'], 'unpacked blueprint differs: ' + bp
        rules = row['rules']
        requirements = {k:v for k,v in rules.items() if k in ('requirement_ext', 'squad_requirement_ext')}
        if bp.split('/')[0] in ('upgrade', 'abilities'):
            requirements.update({k: {s:t for s,t in v.items() if s in ('requirements', 'requirements_self_recharge')}
                                 for k,v in rules.items() if isinstance(v,dict)})
        items[bp] = dict(symbol=by_path.get(bp), source_sha256=row['source_sha256'],
                         source_file=str(source), content_crc32=row['content_crc32'],
                         public_base_stats=_stats(row), public_references=_references(row),
                         authored_rules=rules,
                         requirements=requirements, current_legality_unknown=True)
    report = dict(schema='soviet_public_army_graph_v2', roots=sorted(roots), entries=items,
                  edges=edges, unresolved=unresolved, hidden_runtime_state_used=False,
                  source_pins={str(RULES/n):sha(RULES/n) for n in ('blueprints.jsonl','pbgid_blueprints.json')})
    OUT.write_text(json.dumps(report,ensure_ascii=False,indent=2),encoding='utf-8')
    print(json.dumps(dict(entries=len(items),edges=len(edges),unresolved=len(unresolved),sha256=sha(OUT))))
    return report

class ArmyCatalogue:
    def __init__(self, path=OUT):
        self.data = json.loads(Path(path).read_bytes())
        self.symbols = {v['symbol']: k for k,v in self.data['entries'].items() if v['symbol']}
        self.options = defaultdict(set)
        for edge in self.data['edges']:
            if edge['symbol']: self.options[(edge['actor'],edge['relation'])].add(edge['symbol'])
        # Authored entity attachment does not determine the command actor.
        # Retail Cmd_Ability accepts an SGroup; the real standard-AI replay
        # submits conscript Molotov 294 with opcode 48 and a squad actor.
        # Retain the member origin, and require normal live availability at use.
        self.members = defaultdict(set)
        for edge in self.data['edges']:
            if edge['relation']=='member': self.members[edge['actor']].add(edge['target'])
        self.inherited_abilities = {}
        for squad,members in self.members.items():
            for member in members:
                for symbol in self.options[(member,'ability')]:
                    self.options[(squad,'ability')].add(symbol)
                    self.inherited_abilities.setdefault((squad,symbol),set()).add(member)
    def permits(self, actor_blueprint, relation, symbol):
        return symbol in self.options[(actor_blueprint, relation)]

if __name__ == '__main__': build()
