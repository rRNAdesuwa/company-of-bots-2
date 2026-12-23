"""Counts from private session logs. Requests, material effects and unresolved checks stay distinct."""
import re

FAIRNESS=dict(mode='bridgeB',tracks={'soviet':5575,'german':6117},native_selection=False,
              global_equivalence=False,server_entitlement_checked=False,
              known_bulletins={'soviet':[14,83,129],'german':[119,20,100]},
              unverified_effects=['arpen_hmgs','dmg_t70','arpen_stug','grenadier_actual_cost','su76_build_time'],
              autonomous_ai_cooldown_verified=False)

def collect(text):
    events={}
    for line in text.splitlines():
        m=re.search(r'(?:CM \d+\.\d+ |V2_)([A-Z][A-Z0-9_]+)\s+(.*)',line)
        if m:
            events.setdefault(m[1],[]).append(dict(re.findall(r'(\w+)=([^ ]*)',m[2])))
    def entries(key): return events.get(key,[])
    rates=entries('RATE251')
    probes=entries('LOCK3472')
    known=entries('INIT')
    audit=dict(FAIRNESS,seats=known,revoked=entries('REVOKE'),applied=entries('COUNTER'),
        normalized=entries('NORMALIZED'),unknown_seats=entries('UNVERIFIED'),
        price_251_after=sorted({v['price'] for v in rates if v.get('stage')=='after'}),
        samples_3472=len(probes),casts_allowed=sum(v.get('can')=='true' for v in probes),
        eligible_samples=sum(float(v['cp'])>=8 and float(v['mu'])>=100 for v in probes),
        executions_3472=sum(v.get('bp')=='il-2_sturmovik_attack_advanced' for v in entries('EXECUTED')),
        markers_cleared=len(known)==2 and all(not v.get('intel_now') for v in known) and
                        all(v.get('remains')=='false' for v in entries('REVOKE')),
        controller_errors=len(entries('FAULT')))
    seen={r.get('id') for r in entries('ATTACK_READ')}
    cap=[v for v in entries('CONTACT') if v.get('cap')=='1']
    full=[v for v in entries('SERVICE_END') if v.get('reason')=='full']
    finish=[v for v in entries('FINISH') if v.get('reverse')=='1' and v.get('op')=='ATK']
    combat=dict(contacts=len(entries('CONTACT')),cap_reconsidered=len(cap),
        cap_to_attack_read=sum(v.get('id') in seen for v in cap),
        engineer_contacts=sum('engineer' in v.get('bp','') or 'pioneer' in v.get('bp','') for v in cap),
        repairs=len(entries('SERVICE')),full_release=full,
        early_release=sum(float(r['hp'])<.995 or r['criticalClear']!='1' for r in full),
        cap_denied=len(entries('CAP_DENIED')),engineer_assignments=len(entries('ASSIGN')),
        hq_diverted=len(entries('HQ_DIVERT')),peak_hq_reservations=max([0]+[int(v['quota']) for v in entries('SERVICE')]),
        finish_decisions=len(entries('FINISH')),reverse_to_attack=len(finish),
        reverse_to_attack_read=sum(v.get('id') in seen for v in finish),
        main_gun_events=len(entries('SHOT')),ready_is_estimate=True)
    return dict(fairness=audit,combat=combat,ordnance=dict(built=entries('BUILT'),
        detonation_requests=entries('DETONATE'),removed=entries('CHARGE_GONE')),
        purchases=entries('PURCHASE'),accounting_deferrals=len(entries('SERIALIZE')))
