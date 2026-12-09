"""Read live finite-batch state without inferring life from old progress."""
import json,time
from pathlib import Path
import psutil
from .batch_fixed import ROOT
from .compact import W,write_json

def run():
    p=json.loads((W/'combat_rebuild/batch_fixed/PROGRESS.json').read_bytes());rows=[]
    for lane,raw in p['raw'].items():
        root=ROOT/f'lane_{int(lane):02d}/episode_001';r=dict(lane=int(lane),worker_pid=raw['pid'],worker_alive=False)
        try:
            proc=psutil.Process(raw['pid']);r.update(worker_alive='combat_rebuild.collect_base_epoch' in proc.cmdline(),worker_created=proc.create_time())
        except psutil.NoSuchProcess:pass
        for name in ('COLLECTION_PROGRESS.json','RAW_COLLECTION_RESULT.json'):
            f=root/name
            if f.exists():
                v=json.loads(f.read_bytes());r[name]={k:v[k] for k in ('phase','pid','native_pid','native_create_time','journal_count','callback_count','game_time','terminal','cleanup','completed','failure') if k in v}
        life=root/'LIFECYCLE.jsonl'
        if not life.exists():life=root/'LIFECYCLE_V90.jsonl'
        if life.exists():r['lifecycle_tail']=[json.loads(x) for x in life.read_bytes().splitlines()[-3:]]
        callback=root/'CALLBACKS_V90.jsonl'
        if callback.exists():
            with callback.open('rb') as stream:
                stream.seek(max(0,callback.stat().st_size-16*1024*1024));lines=stream.read().splitlines()
            v=None
            for line in reversed(lines):
                try:v=json.loads(line);break
                except (json.JSONDecodeError,UnicodeDecodeError):continue
            if v:
                row=v['row'];aux=row['own_auxiliary'];r['last_sample']={k:aux.get(k) for k in ('game_time','resources')}
                r['entity_blueprints']=sorted({e.get('blueprint','').split('/')[-1] for e in row['entities'] if e.get('blueprint','').startswith('races/soviet/')})
                r['vp']=aux['player_information']['domains'].get('public_vp')
        rows.append(r)
    result=dict(at=time.time(),lanes=rows,batch=p);write_json(W/'combat_rebuild/batch_fixed/CURRENT_STATE.json',result)
    print(json.dumps(dict(at=result['at'],lanes=rows,done=p['done'],failed=p['failed'],offline=p['offline']),ensure_ascii=False))

if __name__=='__main__':run()
