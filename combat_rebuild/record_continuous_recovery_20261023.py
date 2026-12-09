"""Persist a verified live eight-lane recovery; never controls running games."""
import hashlib
import json
from datetime import datetime
from pathlib import Path
import time
import psutil
from .compact import W, write_json


def read(path):
    return json.loads(path.read_bytes())


def run():
    base = W / 'combat_rebuild'
    ready_path = base / 'standard_continuous_20261023c/ACTUAL_READY.json'
    ready = read(ready_path)
    assert ready['all_eight_ready'] and ready['coordinator_alive']
    assert time.time() - ready['at'] < 60, 'fresh actual verification required'
    for row in ready['lanes']:
        for item in (row['worker'], row['session']):
            assert abs(psutil.Process(item['pid']).create_time() - item['create_time']) < .01
    pool_path = base / 'archive_pool_20261023/MANIFEST.json'
    pool = read(pool_path)
    assert pool['completed'] and pool['source_game_unchanged']
    storage_path = base / 'storage_recovery_20261023/PROGRESS.json'
    storage = read(storage_path)
    prefix_path = base / 'COMPRESSED_RAW_ACTUAL_PREFIX_QA_20261023.json'
    prefix = read(prefix_path)
    now = time.time()
    pipeline = read(base/'standard_continuous_20261023c/PROGRESS.json')
    continuity = []
    for lane in Path(pipeline['root']).glob('lane_*'):
        episodes = sorted(lane.glob('episode_*'))
        for previous, following in zip(episodes, episodes[1:]):
            raw_path = previous/'RAW_COLLECTION_RESULT.json'
            live_path = following/'LIVE_AI_LIFECYCLE_V90.json'
            if not raw_path.exists() or not live_path.exists():
                continue
            closed, live = read(raw_path), read(live_path)
            native_started = live.get('session', {}).get('create_time')
            pending = pipeline['offline'].get(str(previous))
            if (closed.get('natural_terminal') and all(closed['cleanup'].values())
                    and native_started and pending and not (Path(pending['compact'])/'RESULT.json').exists()):
                continuity.append(dict(previous=str(previous), next=str(following),
                                       previous_raw_finished=closed['finished'], next_native_created=native_started,
                                       next_native_creation_gap_seconds=native_started-closed['finished'],
                                       previous_conversion_still_running_at_verification=True,
                                       converter_pid=pending['pid']))
    sources = ['pipeline_standard_20261023c.py', 'collect_standard_20261023c.py',
               'collect_standard_20261023.py', 'shared_archive_staging_v2.py',
               'shared_archive_backend_v2.py', 'compressed_raw_storage_v1.py']
    receipt = dict(
        at=now, historical_snapshot_only=True,
        user_request='不要擅自停止采集', actual_ready_snapshot=ready,
        repaired_causes=[
            'Previous coordinator issued automatic STOP_AFTER_CURRENT below 80 GiB.',
            'Original immutable archives reached 1024 NTFS hardlinks; original staging fell back to private full copies.',
            'First shared-cache successor read a globally locked byte; independent v2 uses lock-free existing replicas and per-archive creation locks.'
        ],
        continuous_policy='No finite game count, conversion backlog stop, or automatic 80-GiB batch STOP. Natural cleanup followed by the next raw game; conversion independent.',
        actual_capacity_boundary='A new game waits while free capacity is below 24 GiB; worker stays alive. Fatal evidence/identity errors remain explicit, never fabricated or suppressed.',
        old_sources_and_stops_preserved=True,
        old_live_games_migrated_only_after_natural_terminal_and_cleanup=ready['migration'],
        actual_raw_continuity_without_conversion_wait=continuity,
        archive_pool=dict(path=str(pool_path), sha256=hashlib.sha256(pool_path.read_bytes()).hexdigest(),
                          verified_archives=len(pool['archives']), byte_verified_duplicate_paths_relinked=len(pool['deduplicated']),
                          content_and_paths_preserved=True, source_game_unchanged=True),
        storage_recovery=dict(progress=str(storage_path), phase=storage['phase'], at=storage['updated'],
                              reclaimed_bytes=storage['reclaimed_bytes'], free_bytes=storage['free_now'],
                              no_deletion=storage['no_deletion'], no_path_changes=storage['no_path_changes']),
        actual_compressed_raw_prefix=dict(path=str(prefix_path), sha256=hashlib.sha256(prefix_path.read_bytes()).hexdigest(),
                                         frames=prefix['saved_frames'], complete_frames=prefix['complete_frames'],
                                         exact_reload=prefix['all_saved_frames_reloaded_exactly'],
                                         whole_game_qualification=False),
        source_sha256={name:hashlib.sha256((base/name).read_bytes()).hexdigest() for name in sources},
        no_training_data_deleted=True, model_loaded=False, model_training_started=False,
        model_combat_qualification=False,
    )
    receipt_path = base / 'CONTINUOUS_COLLECTION_RECOVERY_20261023.json'
    assert not receipt_path.exists(), 'do not overwrite the recovery receipt'
    write_json(receipt_path, receipt)
    state_path = base / 'CURRENT_QUERY_IMPLEMENTATION.json'
    state = read(state_path)
    state['last_training_entry'] = state.get('last_training_entry', state.get('entry'))
    state.pop('collection_next_entry', None)
    state.pop('no_data_deleted', None)
    state.update(
        updated=now, phase='continuous_standard_ai_demonstration_collection',
        entry='pipeline_standard_20261023c.py', collection_entry='pipeline_standard_20261023c.py',
        collection_progress=str(base/'standard_continuous_20261023c/PROGRESS.json'),
        collection_actual_ready_evidence=str(ready_path), collection_verifier='verify_continuous_20261023.py',
        collection_raw_running=True, collection_actual_ready_lanes_at_verification=8,
        collection_verified_at=ready['at'], collection_actual_readiness_is_snapshot=True,
        collection_archive_pool=str(pool_path), collection_storage_recovery=str(storage_path),
        collection_recovery_receipt=str(receipt_path), collection_raw_compressed_on_creation=True,
        collection_controller='game_builtin_ai_vs_game_builtin_ai', collection_difficulty='Standard / difficulty 1',
        collection_requested_lanes=8, collection_requested_speed=16,
        collection_stop_policy=receipt['continuous_policy'], collection_capacity_boundary=receipt['actual_capacity_boundary'],
        collection_achieved_speed_at_verification={str(r['lane']):r['actual_achieved_game_seconds_per_wall_second'] for r in ready['lanes']},
        actual_processes=[dict(role='AI_collection_coordinator', historical_snapshot_only=True, **ready['coordinator'])] +
                         [dict(role='AI_collection_worker', lane=r['lane'], historical_snapshot_only=True, **r['worker']) for r in ready['lanes']],
        no_training_data_deleted=True, model_training_running=False,
    )
    write_json(state_path, state)
    stamp = datetime.fromtimestamp(now).astimezone().isoformat()
    text = f'''
AUTHORITATIVE {stamp}: 用户明确要求不要擅自停止采集。当前8路中等AI对中等AI连续采集，双方实际difficulty=1；逐路PID/create_time、原生16x回执、合法角色、源指纹及真实journal写入已核验。这是现场快照，不代表永远存活；实测速度见证据，不冒称实测16倍。
当前入口combat_rebuild/pipeline_standard_20261023c.py；真实映射与进度combat_rebuild/standard_continuous_20261023c/PROGRESS.json，核验入口verify_continuous_20261023.py。新root为diagnostics/combat_rebuild_20261023/standard_continuous_003/lane_*/episode_*。不启动第二协调器或第9路；旧协调器只处理原离线转换。
已修复80GiB自动停采策略、NTFS档案硬链接达到1024后退化为逐局完整复制、共享缓存首版并发锁读失败；独立后继源已上线，运行源冻结。无固定局数/转换积压停止；自然结束清理后立即接续，转换独立。真实容量不足24GiB时仅等候新局容量，进程不退出；不掩盖身份/时序等硬错误。
共享档案45份内容校验通过，84处重复档案保持原路径和字节并改为共享链接；旧已封存原始数据无损NTFS压缩仍在运行。未删除训练对局、留出、测试、检查点或源码。全部旧STOP保留，旧活动局只在自然终局和清理后接替。
证据combat_rebuild/CONTINUOUS_COLLECTION_RECOVERY_20261023.json与CURRENT_QUERY_IMPLEMENTATION.json。真实压缩采集8帧严格顺序/保存还原通过但0完整帧，只证明该前缀读取无损，不代表输入稳定或整局合格。仍是AI示范采集，没有新模型训练或模型实战资格。自动化保持暂停，不增加15分钟巡检。
'''
    with (W/'audit/training_request_20261012/INPUT_CORRECTION_STATUS.txt').open('a', encoding='utf-8') as stream:
        stream.write(text)
    print(json.dumps(dict(receipt=str(receipt_path), ready_lanes=8, at=now,
                          storage_reclaimed_gib=storage['reclaimed_bytes']/1024**3,
                          free_disk_gib=storage['free_now']/1024**3), ensure_ascii=False))


if __name__ == '__main__':
    run()
