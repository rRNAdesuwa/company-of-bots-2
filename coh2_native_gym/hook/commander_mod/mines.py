"""Verify the four sapper operations against both pinned attribute archives."""
from pathlib import Path
import hashlib
import json
import re

from sga import ARCH, ROOT, HERE, RULES, Sga, require, save

# Source row IDs are checked by name, hash and builder linkage, never sent as commands.
SPEC = {
    "tm35": (8280, 5681, 30, "soviet_mine_mp"),
    "demo": (8280, 5107, 65, "demo_charge_mp"),
    "teller": (8172, 5488, 50, "teller_mine_mp"),
    "field": (8172, 5473, 15, "mine_field_mp"),
}
WEAPONS = {5681: 12164, 5488: 11713, 5471: 11709, 5107: 12157}


def verify():
    ids = {998, 5469, 8172, 8280, 5473, *WEAPONS, *WEAPONS.values()}
    arcs = [Sga(p/'AttribArchive.sga') for p in (ARCH, ROOT/'game/CoH2/Archives')]
    sources, b, names = {}, {}, {}
    with RULES.open('rb') as f:
        for i, line in enumerate(f, 1):
            if i not in ids:
                continue
            row = json.loads(line)
            path = row['blueprint']
            digest = row['source_sha256']
            for arc in arcs:
                require(hashlib.sha256(arc.read('attrib/'+path)).hexdigest() == digest, path)
            names[i] = Path(path).stem
            b[i] = row['rules']
            sources[i] = dict(path=path, sha256=digest, pbgid=b[i]['pbgid'])
    require(set(b) == ids, 'missing mine data')
    script = (HERE/'mines.scar').read_text('utf8')
    definitions = re.findall(r'(\w+)=\{"(\w+)","(\w+)","(\w+)",(\d+)\}', script)
    expected = []
    for key, (builder, obj, price, product) in SPEC.items():
        race = "soviet" if builder == 8280 else "german"
        expected.append((key, race, names[builder], product, str(price)))
        require(names[obj] == product, key)
        if key == "demo":
            a = b[998]['ability_bag']
            require(names[998] == 'engineer_demo_mp' and names[998] in
                    b[builder]['squad_ability_ext']['abilities'].values(), key)
            delayed = a['action_list']['start_target_actions']['delay']
            spawn = delayed['delayed_actions']['spawn_entity']
            require(spawn['entity_blueprint'] == product and spawn['player_owned'] and
                    delayed['delay'] == 10 and a['range'] == 4 and a['recharge_time'] == 30, key)
            cost = a['cost']
        else:
            groups = b[builder]['squad_engineer_ext']['construction_groups']
            require(any(e['ebp'] == product for g in groups.values()
                        for e in g['construction_items'].values()), key)
            cost = b[obj]['cost_ext']['time_cost']['cost']
            require(b[obj]['construction_ext']['cancel_refund_percentage'] == 100, key)
        require({k: v for k, v in cost.items() if v} == {'munition': price}, key)
    require(definitions == expected, "SCAR specs differ from AttribArchive")
    info = b[5473]['construction_ext']['field_placement_info']
    require(info['replace_count'] == 4 and info['replace_entity'] == names[5471] and
            info['border_entity'] == names[5469], "minefield replacements")
    for obj, weapon in WEAPONS.items():
        if obj == 5107:
            w = b[obj]['health_ext']['death_actions']['self_destruction_action']['detonation_weapon_name']
            area = b[weapon]['weapon_bag']['area_effect']
            require(area['area_info']['radius'] == 8 and area['has_friendly_fire'], "demo radius")
        else:
            w = b[obj]['combat_ext']['hardpoints']['hardpoint']['weapon_table']['weapon']['weapon']
            require(b[obj]['mine_ext']['initial_delay_seconds'] == 2.5, "arming")
        require(names[weapon] == w, "weapon link")
    require(b[5488]['mine_ext']['trigger_type'] == 'vehicle', "Teller target")
    return dict(spec=SPEC, verified=sources, field=info, blast_radius=8, activation_delay=2.5)


if __name__ == '__main__':
    result = verify()
    save("mine_catalog.json", result)
    print(len(result["verified"]), "blueprints checked against both archives")
