"""Retained formal workers, independent replay and one immutable eligibility proof.

Original trajectory metadata remains unchanged: it records that cleanup/replay
were still required when the recorder wrote it. This separate certificate can
only qualify newly dispatched formal V46 jobs, never old private or failed data.
"""
from pathlib import Path
import hashlib,json,subprocess,sys,time,os,uuid

T=Path(__file__).resolve().parents[1]
R=Path('F:/Programs/Promoter_Game_training/coh2training/fresh_start_20261006_trial/recovery_v13')
from .player_formal_paths_v46 import FORMAL as E


def sha(p):
    h=hashlib.sha256()
    with Path(p).open('rb') as f:
        for b in iter(lambda:f.read(4*2**20),b''):h.update(b)
    return h.hexdigest()


def binding(p):return dict(path=str(Path(p).resolve()),sha256=sha(p))


def read_live(p):
    from .run_reward_cohort_v1 import shared_json
    deadline=time.monotonic()+2
    while True:
        try:return shared_json(Path(p))[0]
        except PermissionError:
            if time.monotonic()>=deadline:raise
            time.sleep(.005)


def save(p,v,exclusive=False):
    p=Path(p)
    if exclusive:
        with p.open('x',encoding='utf8') as f:json.dump(v,f,indent=2,allow_nan=False);f.flush();os.fsync(f.fileno())
    else:
        temp=p.with_name(p.name+'.tmp.'+uuid.uuid4().hex)
        with temp.open('w',encoding='utf8') as f:json.dump(v,f,indent=2,allow_nan=False);f.flush();os.fsync(f.fileno())
        deadline=time.monotonic()+2
        while True:
            try:os.replace(temp,p);break
            except PermissionError:
                if time.monotonic()>=deadline:raise
                time.sleep(.005)


def certify(root_path):
    root_path=Path(root_path);root=json.loads(root_path.read_bytes())
    assert not (root_path.parent/'QUALIFICATION_FAILED.json').exists(),'failed jobs cannot be adopted'
    assert root['schema']=='retained_formal_natural_player_decision_root_v46'
    assert root_path.parent.name in [f'match_{i:02d}' for i in range(1,9)]
    assert root_path.parent.parent.parent==R/'rollouts'
    assert root['formal_trajectory'] and root['retained_return'] and root['returncode']==0
    assert root['private_natural_qualified'] and root['exact_private_cleanup_complete']
    out=Path(root['output']);assert out.parent==E
    dispatch_path=Path(root['dispatch']);assert dispatch_path==root_path.parent/'DISPATCH.json'
    dispatch=json.loads(dispatch_path.read_bytes());assert sha(dispatch_path)==root['dispatch_sha256']
    assert dispatch['born_for_formal_sampling'] and dispatch['retries']==0
    assert dispatch['output']==str(out) and dispatch['checkpoint_sha256']==root['checkpoint_sha256']
    assert dispatch['schema']=='formal_player_view_v46_job_dispatch'
    report_path=out/'REPORT.json';report=json.loads(report_path.read_bytes())
    assert report['formal_dispatch']==str(dispatch_path) and report['formal_dispatch_sha256']==sha(dispatch_path)
    assert report['schema']=='formal_player_decision_v46_worker'
    assert report['lane']==dispatch['lane'] and report['seed']==dispatch['seed']
    assert report['formal_natural_sampling_completed'] and not report.get('private_qualification_only')
    from .player_text_admission_v41 import validate_text_cleanup
    validate_text_cleanup(report['screen_text_worker_cleanup'],report['player_observation_journal']['observations'])
    from .player_UI_admission_v46 import validate_UI_cleanup
    validate_UI_cleanup(report['normal_UI_readback'],report['player_observation_journal']['observations'],out)
    assert root['started_at']>=dispatch['at'] and report['started_at']>=dispatch['at']
    assert not (out/'TRAJECTORY_FAILED.json').exists()
    replay=out/'COMPLETE_DECISION_REPLAY_V46.json'
    source=Path(root['source_closure'])
    command=[sys.executable,'-B',str(T/'ops/replay_player_UI_readback_v43.py'),
        '--journal',str(out/'player_observations/observations.jsonl'),'--raw-states',str(out/'episode_0001/states.jsonl'),
        '--checkpoint',str(report['checkpoint']),'--qa',str(source),'--qa-sha256',root['source_closure_sha256'],
        '--locale',str(out/'DISPLAY_LOCALE_VERIFIED.json'),'--output',str(replay)]
    with (out/'REPLAY_V46.log').open('x',encoding='utf8') as f:
        completed=subprocess.run(command,stdout=f,stderr=subprocess.STDOUT,creationflags=subprocess.CREATE_NO_WINDOW)
    assert completed.returncode==0,'complete observation replay failed; no training'
    UI_replay=json.loads(replay.read_bytes())
    from .player_replay_contract_v46 import validate_replay_contract
    validate_replay_contract(UI_replay)
    for gate in ('all_issued_UI_steps_bound_to_consumed_frames','all_actual_postdwell_frames_verified',
        'every_rejected_previous_frame_independently_excluded','causal_cutoff_not_relaxed'):
        assert UI_replay[gate] is True,gate
    transport=out/'NATURAL_TRANSPORT_REPLAY_V46.json'
    command=[sys.executable,'-B',str(T/'ops/audit_formal_player_decision_v46.py'),
        '--root',str(root_path),'--replay',str(replay),'--output',str(transport)]
    with (out/'TRANSPORT_V46.log').open('x',encoding='utf8') as f:
        completed=subprocess.run(command,stdout=f,stderr=subprocess.STDOUT,creationflags=subprocess.CREATE_NO_WINDOW)
    assert completed.returncode==0,'natural trajectory/reward/58-state audit failed'
    a=json.loads(transport.read_bytes());meta_path=out/'trajectory.json';meta=json.loads(meta_path.read_bytes())
    assert a['schema']=='formal_natural_per_decision_transport_replay_v46' and a['formal_trajectory'] is True
    assert a['status']=='PASS' and a['count']==meta['count']
    from .audit_player_rewards_v46 import audit as audit_rewards
    rewards=out/'REWARD_RAW_REPLAY_V46.json';save(rewards,audit_rewards(out),exclusive=True)
    certificate=dict(schema='formal_player_decision_eligibility_v46',status='PASS',at=time.time(),
        training_eligible=True,born_for_formal_sampling=True,private_or_old_data_adopted=False,
        trajectory=str(out/'trajectory.npz'),trajectory_sha256=meta['trajectory_sha256'],
        metadata_sha256=sha(meta_path),checkpoint_sha256=meta['checkpoint_sha256'],count=meta['count'],
        natural_return_zero=True,cleanup_complete=True,
        all_actual_UI_steps_replayed=True,all_UI_frames_postdwell=True,causal_UI_cutoff_not_relaxed=True,
        all_raw_pixels_contexts_recomputed=True,all_screen_text_independently_recognized=True,screen_text_original_worker_return_zero=True,attention_fastpath_enabled=False,all_live_source_logprobs_match=True,
        full_source_pin_closure_verified=True,controlled_player_normal_fog_verified=True,
        all_observations_sampling_RNG_byte_identical=True,
        missing_observations=0,missing_journal_observation_frames=0,continuous_video_coverage=False,
        all_player_visible_information_certified=False,
        bindings=[binding(p) for p in (root_path,dispatch_path,report_path,source,replay,transport,
            rewards,out/'NORMAL_UI_READBACK_V42.jsonl',out/'player_observations/observations.jsonl',out/'episode_0001/states.jsonl',out/'reward_events_complete.jsonl')])
    save(out/'FORMAL_ELIGIBILITY_V46.json',certificate,exclusive=True)
    return certificate


def qualify_cohort(cohort,checkpoint,checkpoint_sha,version,*,expected_reward_config):
    cohort=Path(cohort).resolve();assert cohort.parent==(R/'rollouts').resolve() and cohort.name.startswith('round_')
    summary_path=cohort/'SUMMARY.json';summary_sha=sha(summary_path);summary=json.loads(summary_path.read_bytes())
    assert summary['schema']=='formal_player_decision_cohort_v46' and summary['status']=='CLOSED'
    assert summary['checkpoint_sha256']==checkpoint_sha and summary['policy_version']==version
    assert len(summary['jobs'])==8 and {j['lane'] for j in summary['jobs']}==set(range(8))
    trajectories=[];wins=losses=0;references=[]
    from fresh_start_20261006_trial.learner.recovery_v46.player_view_cache_v46 import verify_replay_proof
    for job in summary['jobs']:
        root_path=Path(job['root']).resolve();assert root_path==cohort/f"match_{job['lane']+1:02d}"/'ROOT.json'
        root=json.loads(root_path.read_bytes())
        assert sha(root_path)==job['root_sha256']
        assert root['retained_return'] and root['exact_private_cleanup_complete']
        assert root['formal_trajectory'] and root['checkpoint_sha256']==checkpoint_sha and root['lane']==job['lane']
        if not job['eligible']:
            references.append(dict(root=str(root_path),sha256=sha(root_path),eligible=False,returncode=root['returncode']))
            continue
        trajectory=Path(root['output'])/'trajectory.npz';meta=json.loads(trajectory.with_suffix('.json').read_bytes())
        proof=verify_replay_proof(meta,trajectory)
        assert proof['checkpoint_sha256']==checkpoint_sha and meta['policy_version']==version
        assert meta['reward_config']==expected_reward_config
        winner=meta['terminal']['winner_team'];model=meta['roles']['model_team'];enemy=meta['roles']['enemy_team']
        assert winner in (model,enemy)
        wins+=winner==model;losses+=winner==enemy;trajectories.append(trajectory)
        references.append(dict(root=str(root_path),sha256=sha(root_path),certificate=binding(trajectory.parent/'FORMAL_ELIGIBILITY_V46.json')))
    assert trajectories,'no eligible new formal natural games'
    assert sha(summary_path)==summary_sha,'closed summary changed during qualification'
    return dict(trajectories=trajectories,wins=wins,losses=losses,summary=str(summary_path),
        summary_sha256=summary_sha,references=references)
