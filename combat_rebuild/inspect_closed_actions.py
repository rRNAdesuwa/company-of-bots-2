"""Whole closed REC census; does not claim input alignment or learnability."""
import json,time
from collections import Counter
from .compact import W,write_json,sha
from .batch_fixed import ROOT
from ai_collect_data_v84 import load_wire_parser
from promoter_coh2.replay_decoder import decode_replay

def run():
    validate,_,_=load_wire_parser(W);games=[];total=Counter()
    for lane in range(8):
        root=ROOT/f'lane_{lane:02d}/episode_001';f=root/'RAW_COLLECTION_RESULT.json'
        if not f.exists():continue
        result=json.loads(f.read_bytes());roles=result['runtime_report']['roles'];owner=roles['model_player_id']
        path=result['terminal_replay'];path=(path.get('path') or path.get('replay_path')) if isinstance(path,dict) else path
        replay=decode_replay(path,command_bytes=True);assert not replay.error and replay.payload_error_count==0 and replay.unknown_record_count==0
        counts=Counter();errors=Counter();own=0
        for i,c in enumerate(replay.commands):
            if c.player_id+1000!=owner:continue
            own+=1;command=dict(ordinal=i,tick=c.tick,player_id=c.player_id,cmd_type=c.cmd_type,cmd_sub_id=c.cmd_sub_id,
                subject_kind=c.subject_kind,subject_id=c.subject_id,raw_command_hex=c.bytes.hex())
            try:
                parsed=validate(command,owner)
                if parsed:
                    op,kind,actor,p=parsed;counts[str(op)+':'+str(p.get('argument_symbol') or '')]+=1
            except (ValueError,KeyError,TypeError) as e:errors[str(e)]+=1
        games.append(dict(lane=lane,replay=path,replay_sha256=sha(path),own_commands=own,decision_counts=dict(counts),
            typed_decode_errors=dict(errors),natural_terminal=result['terminal'],roles=roles,cleanup=result['cleanup'],
            input_alignment_still_required=True))
        total.update(counts)
    out=dict(at=time.time(),natural_games=len(games),games=games,typed_counts=dict(total),input_eligibility_not_inferred=True)
    write_json(W/'combat_rebuild/batch_fixed/CLOSED_RAW_ACTION_CENSUS.json',out)
    print(json.dumps(dict(natural_games=len(games),core={k:v for k,v in total.items() if k.split(':')[0] in ('3','13','15','45','48','79')})))

if __name__=='__main__':run()
