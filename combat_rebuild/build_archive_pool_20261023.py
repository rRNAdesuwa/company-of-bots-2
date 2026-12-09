"""Verified immutable archive sharing; deduplicate only failed staging copies."""
from pathlib import Path
import json,os,shutil,time
from .compact import W,TC,write_json
from .reclaim_closed_raw_20261023 import sha
from fresh_start_20261006_trial.evaluation.private_stage_player_view_v23 import runtime_files
from promoter_coh2.battle_runtime import REMOVED_ARCHIVES

POOL=Path(r'F:\Programs\Promoter_Game_training\coh2training\immutable_archive_pool_20261023')
FAILED=Path(r'F:\Programs\Promoter_Game_training\coh2training\fresh_start_20261006_trial\human_input_v68\diagnostics\combat_rebuild_20261023\standard_continuous_001')
OUT=W/'combat_rebuild/archive_pool_20261023'

def run():
    assert not OUT.exists() or not any(OUT.iterdir()), 'used pool output must not be retried'
    assert not POOL.exists() or not any(POOL.iterdir()), 'used archive pool must not be retried'
    OUT.mkdir(exist_ok=True);POOL.mkdir(exist_ok=True)
    source=Path(json.loads((TC/'config/local_authorization.json').read_bytes())['game_executable']).parent.resolve()
    episodes=sorted(FAILED.glob('lane_*/episode_001'))
    assert len(episodes)==8
    for episode in episodes:
        result=json.loads((episode/'COLLECTION_RESULT.json').read_bytes())
        life=json.loads((episode/'LIVE_AI_LIFECYCLE_V90.json').read_bytes())
        assert 'WinError 112' in result['failure'] and not life.get('session')
        assert result.get('journal_records',0)==0 and result.get('raw_read_records',0)==0
        # Staging failed before make_backend returned an adapter/session, so
        # native cleanup flags were never initialized. Do not call them true.
        assert not life.get('authorization') and not life.get('bootstrap')
        assert not (episode/'BRACKET_JOURNAL_V94.jsonl').exists()
    progress=json.loads((W/'combat_rebuild/standard_continuous_20261023/RESULT.json').read_bytes())
    assert all(v['exit_code']==1 for v in progress['raw'].values())
    state=dict(started=time.time(),phase='building_verified_pool',source_root=str(source),pool_root=str(POOL),archives={},deduplicated=[],
        training_data_deleted=False,source_game_unchanged=True,failed_pre_world_root=str(FAILED))
    write_json(OUT/'PROGRESS.json',state)
    for original in sorted(runtime_files(source)):
        if original.suffix.lower()!='.sga' or original.stem.lower() in REMOVED_ARCHIVES:continue
        relative=original.relative_to(source);parts={s.lower() for s in relative.parts[:-1]}
        if parts&{'tools','worldbuilder','movies','promotersession','promoter_runtime','promoter_capability_runtime'}:continue
        before=original.stat();digest=sha(original);cache=POOL/(digest+'.sga')
        duplicates=[]
        for episode in episodes:
            candidate=episode/'physical_instance/engine'/relative
            if candidate.exists() and candidate.stat().st_size==before.st_size and sha(candidate)==digest:
                assert candidate.resolve().is_relative_to(FAILED.resolve())
                duplicates.append(candidate)
        if not cache.exists():
            if duplicates and duplicates[0].stat().st_nlink<900:
                os.link(duplicates[0],cache)
            else:
                while shutil.disk_usage(POOL).free<before.st_size+24*1024**3:
                    state.update(phase='awaiting_compression_capacity',current_archive=str(relative),updated=time.time())
                    write_json(OUT/'PROGRESS.json',state);time.sleep(10.)
                shutil.copy2(original,cache)
        assert sha(cache)==digest and original.stat().st_size==before.st_size and original.stat().st_mtime_ns==before.st_mtime_ns
        for duplicate in duplicates:
            if duplicate.samefile(cache):continue
            temporary=duplicate.with_name(duplicate.name+'.verified_link_tmp')
            assert not temporary.exists() and duplicate.resolve().is_relative_to(FAILED.resolve())
            os.link(cache,temporary)
            assert temporary.samefile(cache)
            os.replace(temporary,duplicate)
            assert duplicate.samefile(cache) and duplicate.stat().st_size==before.st_size
            state['deduplicated'].append(dict(path=str(duplicate),sha256=digest,logical_bytes=before.st_size,logical_content_preserved=True))
        state['archives'][relative.as_posix()]=dict(cache=str(cache),sha256=digest,bytes=before.st_size,
            source_mtime_ns=before.st_mtime_ns,source_file_id=before.st_ino,cache_mtime_ns=cache.stat().st_mtime_ns)
        state.update(phase='building_verified_pool',updated=time.time(),free_bytes=shutil.disk_usage(POOL).free)
        write_json(OUT/'PROGRESS.json',state)
    state.update(phase='completed',completed=True,finished=time.time())
    write_json(OUT/'MANIFEST.json',state);write_json(OUT/'PROGRESS.json',state)
    print(json.dumps(dict(completed=True,archives=len(state['archives']),deduplicated=len(state['deduplicated']),free_gib=shutil.disk_usage(POOL).free/1024**3)))

if __name__=='__main__':run()
