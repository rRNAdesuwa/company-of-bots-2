"""Observe PROF2 only from the named run's private workers before scratch cleanup."""
from pathlib import Path
from policy import RUNS,BUILD,require
import sys,json,time,re,psutil
from collections import Counter
def monitor(root):
    require(root.parent==RUNS and root.resolve()==root,'run path')
    pid=int(root.name.rsplit('_',1)[1])
    offsets={}
    with (root/'timing.jsonl').open('x',encoding='utf8') as f:
        while psutil.pid_exists(pid) and not (root/'summary.json').exists() and not (root/'failure.json').exists():
            for p in BUILD.glob('.gym_pool_p5_u1_*/*/scratch.json'):
                try:
                    task=json.loads(p.with_name('task.json').read_text('utf8'))
                    if not Path(task['model']).is_relative_to(root):continue
                    d=Path(json.loads(p.read_text('utf8'))['job'])
                    require(d.parent==BUILD and d.resolve()==d and d.name.startswith('.gym_pool_p5_u1_'),'private stage')
                    for log in d.glob('coh2_frame_bridge_*.log'):
                        with log.open('rb') as fp:
                            fp.seek(offsets.get(log,0))
                            data=fp.read()
                            size=data.rfind(b'\n')+1
                            offsets[log]=fp.tell()-len(data)+size
                        for line in data[:size].splitlines():
                            if b'[PROF2] tps=' not in line:continue
                            row=dict(key=p.parent.name,ms=int(line.split(b']')[0][1:]))
                            row.update({k:float(v) for k,v in re.findall(r'(\w+)=([\d.]+)',line.decode())})
                            f.write(json.dumps(row)+'\n')
                except (OSError,ValueError,KeyError):
                    continue
            f.flush()
            time.sleep(1)
if __name__=='__main__':monitor(RUNS/sys.argv[1])
