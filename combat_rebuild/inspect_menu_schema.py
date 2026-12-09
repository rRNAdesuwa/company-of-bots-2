import json
from pathlib import Path
from .compact import read_frame

root=Path('F:/Programs/Promoter_Game_training/coh2training/fresh_start_20261006_trial/human_input_v68/diagnostics/combat_rebuild_20261016/compact_pilot')
index=[json.loads(x) for x in (root/'INDEX.jsonl').read_bytes().splitlines()]
f=read_frame(root,index[100]);menus=f['bindings']['menus']
print(json.dumps(dict(menus=menus[:3],domains=sorted({x['domain'] for x in f['facts']}))))
subjects={x['subject'] for x in f['facts'] if x['subject'].startswith('ui_command:')}
first=sorted(subjects)[:2]
print(json.dumps([x for x in f['facts'] if x['subject'] in first]))
