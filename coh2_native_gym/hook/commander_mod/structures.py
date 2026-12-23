"""Report aggregate relationships in selected v7 subscriptions. No RGD/script export."""
from sga import Sga, DOC, RULES, ARCH, require, save
from pathlib import Path
import struct, json, re
from collections import Counter

KEYS = {int(k,16):v[0] for k,v in json.loads((RULES.parent/'field_names.json').read_text('utf8')).items() if v}


def fields(data):
    require(data[:12]==b'Relic Chunky' and data[36:44]==b'DATAAEGD' and len(data)==72+struct.unpack_from('<I',data,68)[0], 'RGD header')
    def walk(pos,path):
        n,=struct.unpack_from('<I',data,pos)
        require(n<=8192 and len(path)<34, 'table bound')
        for i in range(n):
            code,t,rel=struct.unpack_from('<3I',data,pos+4+i*12)
            at=pos+4+n*12+rel
            label=path+(KEYS.get(code,'?'),)
            if t in (100,101):
                yield from walk(at,label)
            elif t in (0,1,2):
                yield label,struct.unpack_from({0:'<f',1:'<i',2:'B'}[t],data,at)[0]
            elif t==3:
                yield label,data[at:data.index(b'\0',at)].decode('utf8','replace')
    yield from walk(72,())


def links(n):
    a=Sga(DOC/f'mods/tuning/subscriptions/{n}.sga')
    result={}
    if n=='2143957436':
        techs=set()
        with RULES.open('rb') as f:
            for i,line in enumerate(f,1):
                if i in (2377,2405):
                    t=json.loads(line)['rules']
                    techs.update(t['commander_bag']['commander_abilities'].values())
        techs.remove('vehicle_crew_repairs')
        techs.add('vehicle_repair_german')
        for race,faction,skill in [('soviet','combat_engineer_squad_mp','guard_motor_coordination_tactics'),
                                   ('german','pioneer_squad_mp','1941_tow_german_mechanized')]:
            def find(stem):
                k,=[k for k in a.index if Path(k).stem==stem]
                return list(fields(a.read(k)))
            names={v.split(':')[-1] for _,v in find(faction) if isinstance(v,str) and 'rosters' in v}
            items={v.split(':')[-1] for eb in names for path,v in find(eb)
                   if isinstance(v,str) and ':unlock' in v}
            paired=[item for item in items if item.endswith(skill)]
            result[race]=dict(build_choices=len(names),roster_techs=len(items),linked_to_requested=bool(paired))
            link,=[Path(k).stem for k in a.index if k.startswith('attrib/upgrade/') and k.endswith(skill+'.rgd')]
            row=find(link)
            result[race].update(add_actions=sum(v=='action\\upgrade_add.lua' for _,v in row),
                current_marker_overlap=sum(v in techs for _,v in row),nonzero_cost_fields=sum(
                    1 for path,v in row if 'time_cost' in path and isinstance(v,(int,float)) and v),
                resource_requirement_refs=sum(isinstance(v,str) and 'required_resource' in v for _,v in row))
        result['upgrade_add_total']=sum(a.read(k).count(b'action\\upgrade_add.lua\x00') for k in a.index if k.startswith('attrib/upgrade/'))
    if n=='339354805':
        base=Sga(ARCH/'AttribArchive.sga')
        identical=changed=missing=empty=0
        for key in a.index:
            if not key.startswith('attrib/commander/'):
                continue
            if key not in base.index:
                missing+=1
                continue
            def slots(arc):
                return [v for path,v in fields(arc.read(key)) if 'commander_abilities' in path and isinstance(v,str)]
            local=slots(a)
            if local==slots(base): identical+=1
            else: changed+=1
            if not any(local): empty+=1
        result=dict(same_slots=identical,different_slots=changed,missing=missing,empty=empty)
    if n=='536953701':
        doctrines=[k for k in a.index if '/doctrine' in k]
        result['doctrine_directories']=dict(Counter(k.split('/')[1] for k in doctrines))
        result['doctrine_ai']=sum('/ai/' in key for key in doctrines)
        result['all_upgrades_with_command_cost']=sum(any(path[-2:]==('cost','command') and v>0 for path,v in fields(a.read(k))) for k in a.index if k.startswith('attrib/upgrade/'))
        result['doctrine_upgrades_with_command_cost']=sum(any(path[-2:]==('cost','command') and v>0 for path,v in fields(a.read(k))) for k in doctrines if k.startswith('attrib/upgrade/'))
    return result


if __name__=='__main__':
    report={n:links(n) for n in ('2143957436','339354805','536953701')}
    save('structures.json',report)
    print(report)
