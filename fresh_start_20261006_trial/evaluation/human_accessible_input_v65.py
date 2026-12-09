"""Unreleased structured input contract for normally accessible player facts.

This layer does not claim native capture completeness. A caller supplies an
independent evidence verifier; unverified raw getters cannot enter the model.
Accessibility includes ordinary selection, hover and menus, not just controls
open at the current instant. Pixel arrays and engine diagnostic objects have
no input route. Historical facts retain their observation age.
"""
from __future__ import annotations
import hashlib
import json
import math
import numpy as np

SCHEMA='human_accessible_semantic_input_v65_candidate'
REQUIRED_DOMAINS=(
    'unit_identity_body','unit_health','unit_members','unit_equipment',
    'unit_veterancy','unit_status','unit_orders','production_reinforcement',
    'abilities_upgrades','economy_population','technology_commander',
    'objectives_supply','terrain_cover','world_visibility_events',
    'selection_tooltips','camera_minimap','history')
ACCESS=('on_screen','normal_selection','normal_hover','normal_menu','public_static','last_seen')
PRECISION=('display_integer','display_decimal','display_fraction','display_text',
           'render_geometry','display_category')
FORBIDDEN=('rendered_pixels','player_pixels','screen_pixels','rgb','rgba','ocr',
           'raw_engine_state','enemy_resources','enemy_queue','enemy_orders')

def require(value,message):
    if not value:raise ValueError(message)

def canonical(value):
    return json.dumps(value,ensure_ascii=False,sort_keys=True,separators=(',',':'),allow_nan=False).encode('utf8')

def scalar(value):
    require(value is None or type(value) in (str,bool,int,float),'structured scalar required')
    if type(value) in (int,float):require(math.isfinite(value),'nonfinite fact')

def admit(snapshot,*,episode,observer,decision_time,verify_evidence):
    """Validate facts and coverage without silently filling missing fields.

verify_evidence(record, snapshot) must independently bind the value, subject,
field, display precision, permitted UI path, episode and observation time to
retained native/render evidence. A JSON boolean supplied by the producer is
not an evidence verifier. The returned coverage is for QA, never a feature.
"""
    require(callable(verify_evidence),'independent evidence verifier required')
    require(snapshot.get('schema')==SCHEMA,'wrong structured input schema')
    require(snapshot.get('episode')==episode and snapshot.get('observer')==observer,'episode/owner mismatch')
    require(type(decision_time) in (int,float) and math.isfinite(decision_time),'decision clock')
    require(not any(k in snapshot for k in FORBIDDEN),'pixel or internal-state input forbidden')
    facts=[];seen=set();counts={d:0 for d in REQUIRED_DOMAINS}
    for r in snapshot['facts']:
        require(set(r)=={'domain','subject','field','value','unit','precision','access',
                         'knowledge','observed_at','evidence'},'fact contract fields')
        require(r['domain'] in counts and r['access'] in ACCESS and r['precision'] in PRECISION,'fact domain/access/precision')
        require(isinstance(r['subject'],str) and r['subject'] and isinstance(r['field'],str) and r['field'],'subject/field required')
        require(r['field'] not in FORBIDDEN,'hidden internal fact')
        require(r['knowledge'] in ('current','public_static','last_seen','unknown'),'knowledge state')
        scalar(r['value']);scalar(r['unit'])
        at=r['observed_at']
        require(type(at) in (int,float) and math.isfinite(at) and 0<=at<=decision_time,'future or invalid observation')
        if r['knowledge']=='unknown':require(r['value'] is None,'unknown fact has a guessed value')
        if r['knowledge']=='last_seen':require(r['access']=='last_seen','history presented as current')
        if r['access']=='last_seen':require(r['knowledge']=='last_seen','last-seen permission presented as current')
        if r['access']=='public_static':require(r['knowledge']=='public_static','static catalog asserts dynamic state')
        if r['precision']=='display_integer' and r['value'] is not None:
            require(type(r['value']) is int,'internal fractional value bypasses integer display')
        if r['precision']=='display_fraction' and r['value'] is not None:
            require(type(r['value']) in (int,float) and 0<=r['value']<=1,'invalid displayed fraction')
        if r['domain']=='unit_members' and r['field']=='remaining_models' and r['value'] is not None:
            require(type(r['value']) is int and r['value']>=0,'invalid soldier count')
        require(verify_evidence(r,snapshot) is True,'native/UI evidence not verified')
        key=(r['domain'],r['subject'],r['field'],r['knowledge'])
        require(key not in seen,'duplicate or conflicting fact');seen.add(key)
        # Provenance and runtime handles stay in the journal. Only semantic
        # fields, object grouping and the real observed age enter the policy.
        facts.append({k:r[k] for k in ('domain','subject','field','value','unit','precision','access','knowledge')}|
                     {'age_seconds':decision_time-at})
        counts[r['domain']]+=1
    coverage=snapshot.get('coverage',{})
    require(set(coverage)==set(REQUIRED_DOMAINS),'coverage domains omitted')
    missing=[]
    for domain in REQUIRED_DOMAINS:
        c=coverage[domain]
        require(set(c)=={'status','missing_fields','evidence'},'coverage fields')
        require(c['status'] in ('verified','unavailable','incomplete'),'coverage status')
        require(isinstance(c['missing_fields'],list),'missing fields must be explicit')
        if c['status']=='verified':
            require(not c['missing_fields'] and counts[domain]>0,'empty domain cannot be certified complete')
            require(verify_evidence({'coverage_domain':domain,**c},snapshot) is True,'domain completeness unverified')
        else:missing.append(domain)
    receipt=dict(schema=SCHEMA,domain_counts=counts,missing_domains=missing,
        input_complete=not missing,formal_training_allowed=False,
        native_evidence_and_learning_integration_still_required=True,
        admitted_sha256=hashlib.sha256(canonical(facts)).hexdigest())
    return facts,receipt

def compile_facts(facts):
    """Lossless scalar/text decomposition before SE; no whole-string hash.

Object IDs are only grouping keys and are not numeric semantic features.
Every codepoint has an explicit channel, including field names and text.
There is no top-k, mean, truncation or post-SE cache in this compiler.
"""
    from .player_view_features_v23 import feature
    grouped={d:{} for d in REQUIRED_DOMAINS}
    for fact in facts:
        grouped[fact['domain']].setdefault(fact['subject'],[]).append(fact)
    result={};counts={};bindings={}
    for domain,objects in grouped.items():
        encoded=[];object_ranges=[];start=0;subjects=[]
        for obj_index,(subject,rows) in enumerate(objects.items()):
            subjects.append(subject)
            for fact_index,r in enumerate(rows):
                path=(domain,'object',str(obj_index),'fact',str(fact_index))
                for name in ('field','value','unit','precision','access','knowledge','age_seconds'):
                    v=r[name]
                    if isinstance(v,str):
                        encoded.append(feature((*path,name,'length'),len(v)))
                        encoded.extend(feature((*path,name,'codepoint',str(i)),ord(c)) for i,c in enumerate(v))
                    else:encoded.append(feature((*path,name),v))
            object_ranges.append([start,len(encoded)]);start=len(encoded)
        f=np.stack([a for a,b in encoded]) if encoded else np.empty((0,24),np.float32)
        bp=np.asarray([b for a,b in encoded],np.int64)
        result[domain]=dict(features=f,blueprints=bp,object_ranges=np.asarray(object_ranges,dtype=np.int64).reshape(-1,2))
        bindings[domain]=subjects
        counts[domain]=len(encoded)
    return result,dict(token_counts=counts,dropped_tokens=0,subject_bindings=bindings,
                       cache_stage='before_trainable_SE',production_connected=False)
