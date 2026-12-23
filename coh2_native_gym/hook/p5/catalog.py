"""Regenerate the read-only projections from the first audit's checked CSV exports."""
import csv
from pathlib import Path
from collections import Counter

P5 = Path(__file__).resolve().parent
AUDIT = P5.parents[1]/'multi_faction_team_audit'


def role(name, vehicle):
    def has(*terms):
        return any(t in name for t in terms)
    if name=='p47_rockets' or has('plane','typhoon','p_47_','il-2_','stuka_','heinkel'):
        return 'air',-1
    if has('ui_fake','invisi_','glider_','brit_forward_hq','forward_observation','sws_halftrack',
           'wc51_ambulance','searchlight','opel_blitz','zis_6_','brit_medic','usf_medic'):
        return 'support',-1
    if vehicle:
        if has('mortar','priest','sexton','m8a1_hmc'): return 'indirect',3
        if has('wurfr','calliope','panzerwerfer','katyusha'): return 'rocket',9
        if has('tank_destroyer','firefly','jagdtiger','su-','stug_iii','isu-'): return 'td',7
        if has('tiger','kv-','is-2','pershing','churchill','comet','sturmtiger'): return 'heavy',8
        if has('sherman','t_34_','panzer_iv','panther','cromwell','centaur','brummbar','ostwind','hetzer'): return 'medium',6
        return 'light',5
    if has('at_gun','antitank_gun'): return ('fixed_at' if has('17_pounder','pak43') else 'at'),4
    if has('mortar','howitzer','artillery','le_ig_','forward_hq_mp'):
        return ('fixed_indirect' if has('3_inch','forward_hq','25_pounder','artillery') else 'indirect'),3
    if has('bofors','flak_emplacement'): return 'fixed_aa',2
    if has('heavy_machine_gun','hmg','british_machine_gun'): return 'hmg',2
    if has('land_mattress'): return 'rocket',9
    if has('pioneer','engineer','sapper','rear_echelon','assault_engy'): return 'engineer',0
    return 'infantry',1


def read(group):
    with (AUDIT/f'classes_{group}.csv').open(encoding='utf8') as f:
        return list(csv.DictReader(f))


def rows():
    extra = {'flak_emplacement_base','flak_emplacement','paratroopers_plane_paras','cargo_plane',
             'paratroopers_plane_atgun','paratroopers_plane_hmg','p47_rockets',
             'stuka_incendiary_bomb_squad','cargo_plane_supply_drop'}
    attached = set()
    for r in read('squads'):
        name = r['name']
        if not (name.endswith('_mp') or name in extra):
            continue
        veh = int(r['tag_vehicle'])
        kind,idx = role(name,veh)
        attached.update(r['loadout'].split())
        yield ('SBP',name,r['race'],kind,idx,veh,r['ebp_armor'] or '?',r['loadout'],r['line'])
    deploy = {'heavy_armor_support_mp':'sws_medical','light_armor_support_mp':'sws_repair',
              'infantry_support_mp':'sws_flak'}
    for r in read('buildings'):
        name = r['name']
        if name in attached:
            kind = 'mounted'  # counted only via the associated SBP
        elif name in deploy:
            kind = deploy[name]
        elif name in ('hq_mp','german_hq_mp','west_german_hq_mp','british_hq_truck_mp','rifle_command_mp'):
            kind = 'hq'
        elif name.endswith('_mp') and not any(k in name for k in ('construction','wreck','repair')) and any(
                k in name for k in ('bunker','fighting_position','machine_gun_nest','mg_nest','base_flak_gun')):
            kind = 'fixed_defence'
        else:
            continue
        yield ('EBP',name,r['race'],kind,2 if kind in ('fixed_defence','sws_flak') else -1,0,'?','',r['line'])


if __name__=='__main__':
    table = list(rows())
    assert sum(t[0]=='SBP' and t[1].endswith('_mp') for t in table)==269
    assert max(Counter(t[:2] for t in table).values())==1
    with (P5/'catalog.csv').open('w',encoding='utf8',newline='') as stream:
        out=csv.writer(stream,lineterminator='\n')
        out.writerow('type name race kind role veh armor loadout line'.split())
        out.writerows(table)

