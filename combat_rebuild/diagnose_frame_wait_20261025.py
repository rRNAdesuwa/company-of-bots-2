"""Read every frame/callback in failed attempts; retain small timing evidence."""
import hashlib
import json
import time
from pathlib import Path
from .compact import write_json

OUT=Path(__file__).parent/'target_2000_20261025'

def run():
    state=json.loads((OUT/'PROGRESS.json').read_bytes()); records={}
    for row in state['blocked_lanes'].values():
        p=Path(row['episode']); result=p/'COLLECTION_RESULT.json'
        if row['failure']!='TimeoutError: selection UI unavailable beyond bounded recovery or simulation not advancing':continue
        callbacks=[]
        for line in (p/'CALLBACKS_V90.jsonl').open('rb'):
            v=json.loads(line)
            callbacks.append(dict(label=v['label'],before=v['before'],after=v['after'],seq=v['row']['seq']))
        frames=[]
        for trace in (p/'native_logs').glob('coh2_player_render_semantic_*.jsonl'):
            for line in trace.open('rb'):
                v=json.loads(line);live=v.get('ui_live_players_v88') or {}
                valid=(v['schema']=='native_display_tree_semantic_v88_candidate' and v.get('tree_complete') is True and
                       v.get('binding_cycle_complete') is True and live.get('complete') is True and
                       live.get('replay') is False and live.get('is_in_game') is True)
                if valid:frames.append(dict(sequence=v['sequence'],at=(v['filetime']-116444736000000000)/1e7))
        evidence=[]
        for i,c in enumerate(callbacks):
            if c['label']!='frame_wait_boundary' or c['after']-c['before']<20 or i==0:continue
            prior=callbacks[i-1]
            if not prior['label'].endswith(':before'):continue
            candidates=[f for f in frames if prior['after']<f['at']<=c['after']]
            if candidates:evidence.append(dict(callback=c,prior=prior,authentic_available_frames=candidates[-8:]))
        records[str(p)]=dict(result_sha256=hashlib.sha256(result.read_bytes()).hexdigest(),
            callback_count=len(callbacks),valid_frame_count=len(frames),lost_buffer_cases=evidence,
            retry_new_directory_only=True,native_delay_root_cause_confirmed=False)
    write_json(OUT/'FRAME_WAIT_ACTUAL_QA.json',dict(at=time.time(),records=records))
    print(json.dumps({p:len(v['lost_buffer_cases']) for p,v in records.items()}))

if __name__=='__main__':run()
