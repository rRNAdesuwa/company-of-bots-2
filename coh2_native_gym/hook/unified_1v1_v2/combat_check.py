"""Validate the same squads, ordering and measured state, not invocation counts."""
import re
from policy import require

def check_combat(data):
    records={}
    for line in data['fight']:
        kind=line.split()[0]
        row=dict(re.findall(r'(\w+)=([^ ]*)',line))
        records.setdefault(kind,[]).append(row)
    def hits(kind,**attrs):
        return [r for r in records.get('V2_'+kind,[]) if all(r.get(k)==v for k,v in attrs.items())]
    def first(rows,why):
        r=next(iter(rows),None)
        require(r is not None,why)
        return r
    def active(r):
        return hits('ATTACK_READ',sid=r['sid'],id=r['id'],target=r['target'],changed='1')
    contact=first((r for r in hits('CONTACT',cap='1',op='ATK') if 'engineer' in r['bp'] and active(r)),'CAP attack not observed')
    changed=first(hits('CHANGE',id=contact['id'],sid=contact['sid'],beforeCapture='1',afterCapture='0'),
                  'no live exit from capture')
    require(0<=float(changed['at'])-float(contact['at'])<1.5,'missed contact event')
    finish=first((r for r in hits('FINISH',reverse='1',op='ATK') if float(r['hp'])<=.3 and active(r)),'no confirmed reverse to attack')
    require(any('REVERSE_SENT sid='+finish['sid']+' target='+finish['target'] in x for x in data['events']),'no live reverse order')
    service=hits('SERVICE')
    full=hits('SERVICE_END',reason='full')
    for r in full:
        require(float(r['hp'])>=.995 and r['criticalClear']=='1','premature release')
    def protected(r):
        same=dict(sid=r['sid'],helper=r['helper'])
        return any(float(s['t'])<=float(x['t'])<float(r['t']) and
                   any(float(s['t'])<=float(h['t'])<float(r['t']) and float(s['hp'])<float(h['hp'])<.995
                       for h in hits('REPAIR_HP',**same))
                   for s in hits('REP',**same) for x in hits('CAP_DENIED',**same))
    repaired=first(filter(protected,full),'repair + CAP conflict not exercised')
    home=first(hits('SERVICE',home='1'),'no extreme vehicle')
    divert=first((r for r in hits('HQ_DIVERT',occupied=home['sid']) if r['sid']!=home['sid'] and float(r['dest'])>40),'no field diversion')
    first((a for a in hits("ASSIGN",sid=divert["sid"]) if float(a["walk"])>20 and float(a["hqDistance"])>40),
          "no forward engineer")
    require(float(home['hp'])<=.26 and all(int(r['quota'])<=1 for r in service),'HQ admission')
    require(len({r['sid'] for r in full if protected(r)})>=2,'both simultaneous repairs must finish')
    fire=hits('SHOT',sid=finish['sid'])
    at=float(finish['at'])
    pair=first(([a,b] for a,b in zip(fire,fire[1:]) if a['eid']==b['eid'] and a['bp']==b['bp']
                and float(a['at'])<=at<float(b['at']) and at-float(a['at'])<=float(a['reload'])),
               'no matching projectile events across the attack')
    pick=first((x for x in data['joint'] if x.startswith('TTC2_PICK ') and
                'id='+finish['id']+' sid='+finish['sid']+' act=24 ' in x and 'readyKnown=1' in x),'no clock on finish')
    return dict(contact=contact,attack_read=active(contact),repair=repaired,home=home,divert=divert,
                finish=finish,finish_read=active(finish),shots=pair,finish_pick=pick,all_releases=full)
