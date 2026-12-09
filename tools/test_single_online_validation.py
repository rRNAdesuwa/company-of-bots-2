"""Mock-only wrapper tests. No game, EXE, learner or child process is launched."""
import json
from pathlib import Path
from types import SimpleNamespace
import pytest
import run_single_online_validation as runner


@pytest.fixture
def setup_case(tmp_path,monkeypatch):
    inputs=tmp_path/'inputs';inputs.mkdir()
    paths={name:inputs/name for name in ('exe','checkpoint','catalogue','wrapper.py','shared.py')}
    for name,path in paths.items():path.write_bytes(('original '+name).encode())
    out=tmp_path/'evidence'/'case';out.parent.mkdir()
    instance=tmp_path/'instances'/'case';instance.parent.mkdir()
    workspace=tmp_path/'workspace';workspace.mkdir()
    monkeypatch.setattr(runner,'__file__',str(paths['wrapper.py']))
    monkeypatch.setattr(runner.shared,'__file__',str(paths['shared.py']))
    monkeypatch.setattr(runner.shared,'WS',workspace)
    monkeypatch.setattr(runner.shared,'certificate_preflight',lambda:{'certificate_sha256':'verified-test-certificate'})
    monkeypatch.setattr(runner.shutil,'disk_usage',lambda _:SimpleNamespace(free=13*1024**3))
    calls=[]
    settings={'exit_code':0,'report_ok':True,'valid':True,'natural':True,'terminal':True,
              'report_sha':None,'rollout_sha':None,'mutate':None,'launch_error':False,'missing_report':False,
              'terminal_reason':'natural','bad_shutdown':None}

    class FakeProcess:
        pid=987654
        done=False
        def __init__(self,command,**kwargs):
            calls.append(dict(command=command,kwargs=kwargs))
            if settings['launch_error']:raise OSError('mock launch failed')
            self.output=Path(command[command.index('--out')+1])
            self.checkpoint_sha=runner.shared.sha(paths['checkpoint'])
            kwargs['stdout'].write(b'mock stdout evidence\n')
            kwargs['stderr'].write(b'mock stderr evidence\n')

        def wait(self):
            if not self.done:
                self.output.mkdir(parents=True,exist_ok=False)
                shutdown={k:True for k in ('process_exited','ports_released','loose_files_restored')}
                if settings['bad_shutdown']:shutdown[settings['bad_shutdown']]=False
                report=dict(ok=settings['report_ok'],checkpoint_sha256=settings['report_sha'] or self.checkpoint_sha,original_evidence='retain report',
                    terminal=dict(terminal_reason=settings['terminal_reason']),shutdown=shutdown)
                rollout=dict(valid_for_update=settings['valid'],completed_naturally=settings['natural'],terminal_observed=settings['terminal'],
                    behavior_checkpoint_sha256=settings['rollout_sha'] or self.checkpoint_sha,reward_total=170,original_evidence='retain rollout')
                if not settings['missing_report']:
                    (self.output/'report.json').write_text(json.dumps(report),encoding='utf8')
                (self.output/'online_rollout.json').write_text(json.dumps(rollout),encoding='utf8')
                if settings['mutate']:paths[settings['mutate']].write_bytes(b'changed during process')
                self.done=True
            return settings['exit_code']

    monkeypatch.setattr(runner.subprocess,'Popen',FakeProcess)
    argv=['run_single_online_validation.py','--exe',str(paths['exe']),'--checkpoint',str(paths['checkpoint']),
        '--catalogue',str(paths['catalogue']),'--out',str(out),'--instance-root',str(instance)]
    monkeypatch.setattr(runner.sys,'argv',argv)
    return SimpleNamespace(out=out,instance=instance,settings=settings,calls=calls,paths=paths,argv=argv)


def read_status(case):return json.loads((case.out/'status.json').read_text(encoding='utf8'))


def test_one_fresh_game_and_no_learner_command(setup_case):
    case=setup_case;runner.main();status=read_status(case)
    assert len(case.calls)==1
    command=case.calls[0]['command']
    assert command[0]==str(case.paths['exe']) and '--evaluate-model' in command
    assert '--online-rollout' in command and command[command.index('--online-worker-id')+1]=='0'
    assert command[command.index('--device')+1]=='cuda'
    assert not any('update_online_policy' in arg or 'train_' in arg or arg=='--rollouts' for arg in command)
    assert status['phase']=='completed' and status['training_performed'] is False
    assert status['workers']==1 and status['maximum_policy_updates']==0 and status['updates']==[]
    assert status['casualty_weight']==0 and status['spectator_collection_resumed'] is False
    assert (case.out/'stdout.log').read_bytes()==b'mock stdout evidence\n'
    assert (case.out/'stderr.log').read_bytes()==b'mock stderr evidence\n'


@pytest.mark.parametrize('existing',['out','instance'])
@pytest.mark.parametrize('with_sentinel',[False,True])
def test_existing_even_empty_directory_is_rejected_without_overwrite(setup_case,existing,with_sentinel):
    case=setup_case;directory=getattr(case,existing);directory.mkdir()
    sentinel=directory/'keep.txt'
    if with_sentinel:sentinel.write_text('keep',encoding='utf8')
    with pytest.raises(FileExistsError):runner.main()
    assert not case.calls
    if with_sentinel:assert sentinel.read_text(encoding='utf8')=='keep'
    else:assert not list(directory.iterdir())
    assert not (case.out/'status.json').exists()


@pytest.mark.parametrize('case_key,value',[('exit_code',7),('report_ok',False),('valid',False),
    ('report_sha','0'*64),('rollout_sha','1'*64),('natural',False),('terminal',False),
    ('terminal_reason','timeout'),('bad_shutdown','process_exited'),('bad_shutdown','ports_released'),('bad_shutdown','loose_files_restored')])
def test_exit_report_validity_and_checkpoint_failures_preserve_original_evidence(setup_case,case_key,value):
    case=setup_case;case.settings[case_key]=value
    with pytest.raises(RuntimeError):runner.main()
    status=read_status(case)
    assert status['phase']=='failed' and status['finished_at']>=status['started_at']
    assert status['maximum_policy_updates']==0 and status['updates']==[]
    output=case.out/'validation/worker_00'
    assert json.loads((output/'report.json').read_text())['original_evidence']=='retain report'
    assert json.loads((output/'online_rollout.json').read_text())['original_evidence']=='retain rollout'
    assert len(case.calls)==1 and (case.out/'stderr.log').exists()


@pytest.mark.parametrize('mutated',['exe','checkpoint','catalogue','wrapper.py','shared.py'])
def test_all_frozen_inputs_are_rehashed_and_change_fails_closed(setup_case,mutated):
    case=setup_case;case.settings['mutate']=mutated
    with pytest.raises(ValueError,match='changed'):runner.main()
    assert read_status(case)['phase']=='failed'
    assert (case.out/'validation/worker_00/online_rollout.json').exists()
    assert len(case.calls)==1


def test_launch_failure_records_failed_status_without_retry(setup_case):
    case=setup_case;case.settings['launch_error']=True
    with pytest.raises(OSError,match='mock launch failed'):runner.main()
    assert read_status(case)['phase']=='failed' and len(case.calls)==1
    assert (case.out/'stdout.log').exists() and (case.out/'stderr.log').exists()


def test_missing_report_preserves_available_rollout(setup_case):
    case=setup_case;case.settings['missing_report']=True
    with pytest.raises(FileNotFoundError):runner.main()
    assert read_status(case)['phase']=='failed'
    assert (case.out/'validation/worker_00/online_rollout.json').exists()


def test_disk_reserve_rejects_before_launch_or_output_creation(setup_case,monkeypatch):
    case=setup_case
    monkeypatch.setattr(runner.shutil,'disk_usage',lambda _:SimpleNamespace(free=12*1024**3-1))
    with pytest.raises(OSError,match='reserve'):runner.main()
    assert not case.calls and not case.out.exists() and not case.instance.exists()


def test_nested_output_instance_directories_rejected(setup_case,monkeypatch):
    case=setup_case
    argv=list(case.argv);argv[-1]=str(case.out/'nested_instance')
    monkeypatch.setattr(runner.sys,'argv',argv)
    with pytest.raises(ValueError,match='disjoint'):runner.main()
    assert not case.calls and not case.out.exists()
