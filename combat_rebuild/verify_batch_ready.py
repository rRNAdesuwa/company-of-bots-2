"""Verify current role/speed/pins by actual process identity, not target count."""
import json,time
import psutil
from .batch_fixed import ROOT
from .compact import W,sha,write_json

def run():
    rows=[]
    for lane in range(8):
        root=ROOT/f'lane_{lane:02d}/episode_001';r=dict(lane=lane)
        progress=json.loads((root/'COLLECTION_PROGRESS.json').read_bytes());life=json.loads((root/'LIVE_AI_LIFECYCLE_V90.json').read_bytes())
        session=progress['session'];proc=psutil.Process(session['pid']);assert proc.create_time()==session['create_time']
        start=json.loads((root/'JOURNAL_START_V94.json').read_bytes());pins=start['source_pins']
        assert all(sha(p)==h for p,h in pins.items())
        roles=start['binding']['roles']
        assert all(roles[k]['ai_difficulty']==1 and roles[k]['ai_enabled'] and roles[k]['difficulty_applied'] for k in ('own_role','enemy_role'))
        speed=life['native_speed_proof'];assert speed['verified'] and speed['requested_native_multiplier']==16
        assert all(c['request']['value']==16 and c['ack']['pid']==session['pid'] and c['ack']['applied']
            and c['request']['control_receipt_token']==c['ack']['token'] for c in speed['matched_controls'])
        r.update(native=session,roles=roles,source_pins_unchanged=True,phase=progress['phase'],
            requested_speed=progress['requested_speed'],actual_speed=progress.get('actual_achieved_game_seconds_per_wall_second'),
            speed_receipt=speed)
        rows.append(r)
    result=dict(at=time.time(),rows=rows,actual_native_count=len(rows),all_standard_vs_standard=True)
    write_json(W/'combat_rebuild/batch_fixed/ACTUAL_READY.json',result)
    print(json.dumps(dict(native_count=len(rows),all_standard=True,all_native_16x=True,all_pins_unchanged=True,
        measured_game_seconds_per_wall_second=[r['actual_speed'] for r in rows]),ensure_ascii=False))

if __name__=='__main__':run()
