"""Same-owned-lifetime readonly handoff evidence, never model input."""
from pathlib import Path
import hashlib
import json
import subprocess
import sys
import psutil

T=Path(__file__).resolve().parents[1]
def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def capture(session,ctime,target,out,label):
    assert label in ('PRE_MATCH','POST_BOOTSTRAP','POST_FAILURE')
    process=psutil.Process(session.pid);assert process.create_time()==ctime
    out=Path(out);target=Path(target)
    assert Path(process.exe()).resolve()==(out/'physical_instance/engine/Coh2Battle.exe').resolve()
    assert out.is_relative_to(T.parent/'audit/player_view_20261011/provider_span_runtime_v64')
    registration=out/f'{label}_FRONTEND_REGISTRATION.json'
    with registration.open('x',encoding='utf8') as stream:json.dump(dict(pid=session.pid,create_time=ctime,
        exe=process.exe(),command=process.cmdline(),userdata_path=str(target)),stream,indent=2)
    snapshot=out/f'{label}_FRONTEND.json';log=out/f'{label}_FRONTEND.log'
    reader=T/'ops/read_frontend_inventory_v11.py'
    with log.open('xb') as stream:
        run=subprocess.run([sys.executable,'-B',str(reader),'--read-only','--registration',str(registration),
            '--registration-sha256',sha(registration),'--output',str(snapshot)],stdout=stream,
            stderr=subprocess.STDOUT,timeout=15,creationflags=subprocess.CREATE_NO_WINDOW)
    receipt=dict(label=label,original_reader_return=run.returncode,registration=str(registration),
        registration_sha256=sha(registration),log=str(log),log_sha256=sha(log),
        snapshot=str(snapshot),snapshot_sha256=sha(snapshot) if snapshot.exists() else None,
        same_original_private_lifetime=True,model_input=False,selected_or_transferred=False)
    if run.returncode!=0:return receipt
    d=json.loads(snapshot.read_bytes());assert d['target_memory_bytes_read']<=65536
    inventory=next(m for m in d['inventory_managers'] if 'server_items' in m)
    loadouts=next(m for m in d['inventory_managers'] if 'cached_loadouts' in m)
    assert inventory['native_functions_invoked']==0 and inventory['server_item_vector_stable']
    assert loadouts['map_header_stable']
    current=[r for r in loadouts['cached_loadouts'] if r['active_key_match']]
    assert len(current)==1
    owned={}
    for item in inventory['server_items']:
        assert item['embedded_definition']['matches_registry_key']
        key=(1,item['definition']['native_type'],item['instance_value'])
        assert key not in owned;owned[key]=item['definition']['registry_key_i64']
    commanders=[]
    for identifier in current[0]['identifiers_raw']:
        if identifier['kind_raw']==1 and identifier['item_type_raw']==2:
            key=(1,2,identifier['value_raw'])
            commanders.append(dict(slot=identifier['slot'],identifier=list(key),definition=owned.get(key)))
    receipt.update(target_memory_bytes_read=d['target_memory_bytes_read'],
        active_key=loadouts['active_loadout_key_raw'],current_frontend_commander_lookups=commanders,
        current_cached_5575_ready=loadouts['active_loadout_key_raw']==[0,1] and len(commanders)==3
            and all(r['definition'] is not None for r in commanders)
            and sum(r['definition']==5575 for r in commanders)==1,
        actual_native_roster_or_activation_proved=False,account_identity_equivalence_proved=False)
    return receipt
