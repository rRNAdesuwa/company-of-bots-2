"""Facts independently checked against both retail and staged AttribArchive; no RGD writes."""
from sga import RULES, ARCH, ROOT, HERE, Sga, require, save, sha
import hashlib,json,re
from pathlib import Path

# (commander_ability, marker, CP, execution, squad, member EBPs)
ROWS = {
    'S1':(2629,11187,2,1215,8332,[5756]),
    'S2':(2631,11188,2,1209,8291,[5812,5818]),
    'S3':(2610,11152,8,1096,None,[]),
    'S4':(2653,11215,0,5880,8403,[5880]),
    'S5':(2657,11218,7,1251,None,[]),
    'G1':(2533,10359,0,5588,8203,[5588]),
    'G2':(2569,10416,8,5562,8195,[5562,5547]),
    'G3':(2567,10414,0,5574,8185,[5574]),
    'G4':(2585,10433,5,10497,None,[]),
    'G5':(2592,10443,4,759,None,[])
}


def compact(obj):
    if not isinstance(obj,dict):
        return obj
    return {k:compact(v) for k,v in obj.items() if k not in ('$REF','id','ui_name','reason')
            and (v or k=='is_present')}


def verify():
    result={}
    prices={5644:(160,10),5646:(200,75),5649:(280,100),5448:(140,0),10500:(100,40),10502:(200,105)}
    ids = set(prices)|{1091,567,10484,8218,8393,11666,2377,2405,5452,5654,8172,2280,2289,629,593,594,758,8205,5590,8400,8381,5866,10033,
           9836,6295,6305,6485,6507,6533,6539,10536,10544,10775,10799,10826,10832}
    for entry,tech,_,exec_id,sq,members in ROWS.values():
        ids.update([entry,tech,exec_id,*members])
        if sq:
            ids.add(sq)
    archives = [Sga(p/'AttribArchive.sga') for p in (ARCH,ROOT/'game/CoH2/Archives')]
    b,names,sources={},{},{}
    with RULES.open('rb') as f:
        for i,line in enumerate(f,1):
            if i not in ids:
                continue
            raw=json.loads(line)
            path=raw['blueprint']
            for arc in archives:
                require(hashlib.sha256(arc.read('attrib/'+path)).hexdigest()==raw['source_sha256'],path)
            names[i]=Path(path).stem
            b[i]=raw['rules']
            sources[i]=dict(path=path,sha256=raw['source_sha256'],pbgid=b[i].get('pbgid'))
    require(ids==set(b),'missing blueprints')
    src=(HERE/'pair.scar').read_text('utf8')
    prod=(HERE/'production.scar').read_text('utf8')
    for i,values in prices.items():
        cost=b[i].get('cost_ext',b[i].get('upgrade_bag'))['time_cost']['cost']
        require((cost['manpower'],cost['fuel'])==values and not cost['munition'],names[i]+' price')
        if 'cost_ext' in b[i]:
            require(names[i]+'={%d,%d}'%values in prod,names[i]+' settlement')
    # Player_RemoveUpgrade alone leaves the permanent sub-actions in place.
    counters = {}
    for i, target, scale in [(10536,'su-76m_mp',.90), (10799,'grenadier_panzerfaust_mp',.96),
                             (10826,'sdkfz_251_halftrack_flammpanzerwagen_upgrade_mp',.95)]:
        sub=b[i]['upgrade_bag']['actions']['player_target_action']['subactions']['apply_modifiers_action']
        mod,=[m for m in sub['modifiers'].values() if m['target_type_name']==target]
        require(sub['permanent']==1 and mod['usage_type']=='multiplication' and
                abs(mod['value']-scale)<1e-6 and target in names.values(), 'bulletin multiplier')
        counters[names[i]]=dict(target=target,multiplier=scale)
    require(b[567]['ability_bag']['cost']['munition']==25 and
            b[10484]['upgrade_bag']['time_cost']['cost']['munition']==90 and
            b[1091]['pbgid']==3472 and b[1091]['ability_bag']['cost']['munition']==100 and
            names[1091]=='il-2_sturmovik_attack_advanced','fairness guard definitions')
    require(b[5562]['construction_ext']['cancel_refund_percentage']==100 and
            names[593] in b[5562]['ability_ext']['abilities'].values() and
            b[593]['ability_bag']['target']=='tp_position' and
            b[593]['ability_bag']['recharge_time']==70 and
            b[593]['ability_bag']['action_list']['start_target_actions']['artillery_attack']['num_salvo']==10,
            'battery')
    require(b[1096]['ability_bag']['action_list']['start_target_actions']['air_strike_action']['aircraft_squad_name']
            =='il-2_sturmovik_mark_vehicle_squad_mp', 'mark aircraft')
    require(b[1251]['ability_bag']['toggled_recharge_time_on']==0 and
            b[1251]['ability_bag']['toggled_recharge_time_off']==0,'toggle timers')
    pair=[]
    for slot,(entry,tech,cp,exec_id,sq,members) in ROWS.items():
        cmd,server=(2405,5575) if slot[0]=='S' else (2377,6117)
        commander=b[cmd]['commander_bag']
        require(commander['server_item']['server_id']==server and
                list(commander['commander_abilities'].values())[int(slot[1])-1]==names[entry] and
                b[entry]['commander_ability_bag']['upgrade']==names[tech],slot+' mapping')
        marker=b[tech]['upgrade_bag']
        req=compact(marker['requirements'])
        expect={'required_resource':{'resource':{'command':cp}}} if cp else {}
        require(req==expect and marker['owner_type']=='player' and not marker['actions'] and
                not marker['time_cost']['time_seconds'] and not any(marker['time_cost']['cost'].values()),
                slot+' not an empty, zero-time, zero-cost marker')
        pair.append((names[tech],str(cp)))
        obj=b[exec_id]
        ability=obj.get('ability_bag')
        purchase=obj.get('upgrade_bag',obj.get('cost_ext',{})).get('time_cost')
        cost=dict((ability or purchase)['cost'])
        pop=0
        if sq:
            squad=b[sq]
            pop=squad.get('squad_population_ext',{}).get('personnel_pop',0)
            for part in squad['squad_loadout_ext']['unit_list'].values():
                index,=[m for m in members if names[m]==part['type']]
                pop+=part['num']*b[index]['population_ext']['personnel_pop']
                if slot=='G2' and index!=exec_id:
                    for k,v in b[index]['cost_ext']['time_cost']['cost'].items():
                        cost[k]+=part['num']*v
            if ability:
                action=ability['action_list']['start_target_actions']['reinforcements_action']
                require(names[sq] in action['squad_table'].values() and not action['ignore_requirements']
                        and pop==action['minimum_pop_used'],slot+' spawn')
        gate=(ability or obj.get('upgrade_bag') or obj.get('requirement_ext',{}))
        result[slot]=dict(server=server,card=names[entry],marker=names[tech],cp=cp,execution=names[exec_id],
            cost=cost,pop=pop,unit=names.get(sq),cooldown=ability['recharge_time'] if ability else None,
            shared_timer=ability['shared_timer'] if ability else None,
            target=ability['target'] if ability else None, time=purchase['time_seconds'] if purchase else None,
            requires=compact(gate.get('requirements',gate.get('requirement_table',{}))),
            squad_requires=compact(b.get(sq,{}).get('squad_requirement_ext',{})),refs=[entry,tech,exec_id,sq,*members])
    require(re.findall(r'\{"([\w-]+)",(\d+)\}',src)==pair,'SCAR marker whitelist or CP mismatch')
    for k,amt,timer in [('S3',80,105),('S5',35,60),('G5',35,60)]:
        require(result[k]['cost']['munition']==amt and result[k]['cooldown']==timer,k+' cost or timer')
    return dict(trees=dict(result),verified=sources,counters=counters)


if __name__=='__main__':
    report=verify()
    save('catalog.json', report)
    print(len(report['verified']),'verified on both archives')
    for k,v in report['trees'].items():
        print(k,v['execution'],v['cp'],v['pop'],compact(v['cost']),v['cooldown'],v['time'])
