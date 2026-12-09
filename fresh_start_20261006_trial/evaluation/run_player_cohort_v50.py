"""Eight new formal ordinary-player games; no time limit, retries or old data."""
from pathlib import Path
import argparse,hashlib,json,os,subprocess,sys,time,uuid
import psutil

T=Path(__file__).resolve().parents[1];sys.path.insert(0,str(T.parent))
R=Path('F:/Programs/Promoter_Game_training/coh2training/fresh_start_20261006_trial/recovery_v13')
from fresh_start_20261006_trial.evaluation.player_formal_paths_v50 import FORMAL as E
from fresh_start_20261006_trial.evaluation.formal_player_cohort_v50 import sha,save,certify,read_live


def main():
    p=argparse.ArgumentParser(description=__doc__)
    for name in ('checkpoint','reward-config','output'):p.add_argument('--'+name,type=Path,required=True)
    for name in ('checkpoint-sha256','reward-config-sha256'):p.add_argument('--'+name,required=True)
    p.add_argument('--seed',type=int,required=True);p.add_argument('--device',default='cpu')
    p.add_argument('--execute',action='store_true');a=p.parse_args()
    if not a.execute:print(json.dumps(dict(plan_only=True,lanes=8)));return 0
    assert a.device=='cpu' and a.seed>=0
    ready=T/'learner/recovery_v50/SOURCE_READY.json';release=json.loads(ready.read_bytes());ready_sha=sha(ready)
    assert release['status']=='PLAYER_RENDER_SEMANTIC_SE_V50_SOURCE_VERIFIED'
    for path,h in release['source_pins'].items():assert sha(path)==h,path
    assert sha(a.checkpoint)==a.checkpoint_sha256 and sha(a.reward_config)==a.reward_config_sha256
    cohort=a.output.resolve();assert cohort.parent==R/'rollouts' and cohort.name.startswith('round_') and not cohort.exists()
    status=read_live(R/'SERVICE_STATUS.json')
    assert status['schema']=='new_reward_training_service_player_v50' and Path(status['cohort'])==cohort
    owner=psutil.Process(status['pid']);assert owner.create_time()==status['create_time']
    assert str(T/'ops/train_reward_service_player_v50.py') in owner.cmdline()
    cohort.mkdir();E.mkdir(parents=True,exist_ok=True)
    # Read the full original checkpoint once, without any update or migration.
    import torch
    checkpoint=torch.load(a.checkpoint,map_location='cpu',weights_only=False)
    version=checkpoint['policy_version'];del checkpoint
    state=dict(schema='formal_player_decision_cohort_v50',status='RUNNING',at=time.time(),
        checkpoint=str(a.checkpoint),checkpoint_sha256=a.checkpoint_sha256,policy_version=version,
        reward_config_sha256=a.reward_config_sha256,source_ready_sha256=ready_sha,
        service_identity=dict(pid=owner.pid,create_time=owner.create_time(),argv=owner.cmdline()),
        natural_time_limit_seconds=None,retries=0,jobs=[])
    processes=[]
    def publish():save(cohort/'PROGRESS_JOBS.json',state)
    def finish(job,process):
        if job['retained_return']:return
        code=process.wait();out=Path(job['output']);report_path=out/'REPORT.json'
        report=read_live(report_path) if report_path.exists() else {}
        residual=[p.pid for p in psutil.process_iter(['exe']) if p.info['exe'] and
            Path(p.info['exe']).resolve().is_relative_to(out)]
        shutdown=report.get('shutdown') or {}
        cleanup=not residual and (not report.get('session') or (
            report.get('private_native_gone') is True and all(shutdown.get(k) is True
            for k in ('process_exited','ports_released','loose_files_restored')) and
            all(shutdown.get(k)==[] for k in ('residual_pids','residual_ports','residual_files'))))
        job.update(retained_return=True,returncode=code,finished_at=time.time(),
            exact_private_cleanup_complete=bool(cleanup),report=str(report_path),
            report_sha256=sha(report_path) if report_path.exists() else None,
            worker_stage=report.get('stage'),source_closure_unchanged=all(sha(path)==h for path,h in release['source_pins'].items()))
        job['private_natural_qualified']=bool(code==0 and cleanup and job['source_closure_unchanged'] and
            report.get('stage')=='natural_terminal' and report.get('checkpoint_unchanged') and
            report.get('formal_natural_sampling_completed') and not (out/'TRAJECTORY_FAILED.json').exists())
        save(Path(job['root']),job)
    try:
        for lane in range(8):
            folder=cohort/f'match_{lane+1:02d}';folder.mkdir();out=E/('player_view_v23_'+uuid.uuid4().hex)
            dispatch=folder/'DISPATCH.json'
            save(dispatch,dict(schema='formal_player_view_v50_job_dispatch',at=time.time(),lane=lane,
                seed=a.seed+lane,output=str(out),checkpoint_sha256=a.checkpoint_sha256,
                source_ready_sha256=ready_sha,born_for_formal_sampling=True,retries=0,
                service=state['service_identity']),exclusive=True)
            entry=T/'ops/player_decision_entry_v50.py'
            command=[sys.executable,'-B',str(entry),'--qa-sha256',ready_sha,
                '--checkpoint',str(a.checkpoint),'--checkpoint-sha256',a.checkpoint_sha256,
                '--reward-config',str(a.reward_config),'--reward-config-sha256',a.reward_config_sha256,
                '--output',str(out),'--source-qa',str(ready),'--source-qa-sha256',ready_sha,
                '--lane',str(lane),'--seed',str(a.seed+lane),'--dispatch',str(dispatch),'--dispatch-sha256',sha(dispatch)]
            log=(folder/'worker.log').open('xb')
            child=subprocess.Popen(command,cwd=T.parent,stdout=log,stderr=subprocess.STDOUT,creationflags=subprocess.CREATE_NO_WINDOW)
            process=psutil.Process(child.pid)
            job=dict(schema='retained_formal_natural_player_decision_root_v50',root=str(folder/'ROOT.json'),
                started_at=time.time(),worker_pid=child.pid,worker_create_time=process.create_time(),argv=process.cmdline(),
                entry_sha256=sha(entry),source_closure=str(ready),source_closure_sha256=ready_sha,
                output=str(out),worker_log=str(folder/'worker.log'),checkpoint_sha256=a.checkpoint_sha256,
                reward_config_sha256=a.reward_config_sha256,retained_return=False,returncode=None,
                training_eligible=False,formal_trajectory=True,natural_time_limit_seconds=None,retries=0,
                dispatch=str(dispatch),dispatch_sha256=sha(dispatch),lane=lane)
            state['jobs'].append(job);processes.append((job,child,log));save(folder/'ROOT.json',job);publish()
            # Serialized account/bootstrap entry retains the established A
            # account gate. Already sampling natural games keep running.
            while child.poll() is None:
                report_path=out/'REPORT.json'
                report=read_live(report_path) if report_path.exists() else {}
                if report.get('stage') in ('native_player_view_natural_qualification','natural_terminal','failed'):break
                for previous,proc,_ in processes:
                    if proc.poll() is not None:finish(previous,proc)
                publish();time.sleep(2)
        while any(proc.poll() is None for _,proc,_ in processes):
            for job,proc,_ in processes:
                if proc.poll() is not None:finish(job,proc)
            publish();time.sleep(3)
    finally:
        # Never leave retained workers behind or release their service lock.
        for job,proc,log in processes:
            try:finish(job,proc)
            finally:log.close()
        publish()
    qualified=[]
    for job in state['jobs']:
        eligible=False;reason=None
        if job['private_natural_qualified']:
            try:certify(job['root']);eligible=True
            except Exception as error:
                reason=type(error).__name__+': '+str(error)
                save(Path(job['root']).parent/'QUALIFICATION_FAILED.json',dict(at=time.time(),error=reason,training_eligible=False),exclusive=True)
        qualified.append(dict(lane=job['lane'],root=job['root'],root_sha256=sha(job['root']),eligible=eligible,qualification_error=reason))
    summary={**state,'status':'CLOSED','finished_at':time.time(),'jobs':qualified}
    save(cohort/'SUMMARY.json',summary,exclusive=True)
    print(json.dumps(dict(summary=str(cohort/'SUMMARY.json'),eligible=sum(j['eligible'] for j in qualified))),flush=True)
    return 0 if len(qualified)==8 and any(j['eligible'] for j in qualified) else 2


if __name__=='__main__':raise SystemExit(main())
