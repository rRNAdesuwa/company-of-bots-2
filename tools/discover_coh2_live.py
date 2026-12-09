"""Bounded read-only model live inventory; only --out is written.
Saved report success and replay presence are not retrospective outcome/playback proof.
"""
import argparse, collections, datetime, hashlib, json, os
from pathlib import Path
WS=Path(__file__).resolve().parents[1]
REPO=WS/'moved/C/Users/rRNA/Documents/ChatGPT/Promoter'
MATCH={'typed-policy-human-vs-standard-ai-v1','coh2-bound-policy-human-vs-ai-v1'}
SMOKE='promoter-model-live-smoke-v1'
SKIP={'battle','game','Data','data','CoH2','dataset','cache','tensor_cache','checkpoints','policy','vendor','__pycache__','analysis_pydeps','action_audit','jobs'}
PREFIX=('spectator_collection','raw_collection','pytest','test_','verify_','verification_','binding_','run_','session','episode_')

def identity(p,hash_file=False):
    p=Path(p);v={'path':str(p.resolve()),'exists':p.is_file()}
    if v['exists']:
        a=p.stat();v.update(size_bytes=a.st_size,mtime_ns=a.st_mtime_ns)
        if hash_file:
            with p.open('rb') as f:v['sha256']=hashlib.file_digest(f,'sha256').hexdigest()
            b=p.stat();v['stable_during_read']=(a.st_size,a.st_mtime_ns)==(b.st_size,b.st_mtime_ns)
    return v

def read_json(p):
    a=p.stat();raw=p.read_bytes();b=p.stat()
    return json.loads(raw.decode('utf-8-sig')),{'path':str(p.resolve()),'exists':True,'size_bytes':len(raw),'mtime_ns':b.st_mtime_ns,'sha256':hashlib.sha256(raw).hexdigest(),'stable_during_read':(a.st_size,a.st_mtime_ns)==(b.st_size,b.st_mtime_ns)}

def top_allowed(name,label):
    if label=='experimental':return name.startswith(('model_','bound_policy_live','manual_live'))
    return name.startswith(('model','train','retrain','live','bound','full_action_recovery')) or name in {'ai_command_imitation','doubling_supervisor','analysis'}

def scan(scope,label):
    found=[];prepared=[];scanned=[];excluded=[];errors=[]
    if not scope.is_dir():return found,prepared,scanned,excluded,errors
    for top in sorted(p for p in scope.iterdir() if p.is_dir() and top_allowed(p.name,label)):
        if top.name.startswith(('train','retrain')) and (top/'live').is_dir():prepared.append(top/'live')
        for base,dirs,files in os.walk(top,followlinks=False):
            here=Path(base);scanned.append(str(here.resolve()))
            if len(scanned)>4096:raise ValueError('Directory scan bound exceeded')
            depth=len(here.relative_to(top).parts)
            dirs[:]=[n for n in sorted(dirs) if depth<5 and n not in SKIP and not n.startswith(PREFIX) and not (here/n).is_symlink() and not getattr(os.path,'isjunction',lambda _:False)(here/n)]
            for name in sorted(files):
                if not(name.endswith('.json') and ('report' in name or name.startswith('live_'))):continue
                p=here/name
                try:
                    if p.stat().st_size>8*1024*1024:raise ValueError('Report exceeds 8MiB bound')
                    data,source=read_json(p)
                except Exception as exc:errors.append({'path':str(p),'error':str(exc)});continue
                schema=data.get('schema') if isinstance(data,dict) else None
                if schema in MATCH or schema==SMOKE:found.append((p,data,source))
                else:excluded.append({'path':str(p.resolve()),'schema':schema,'reason':'Not a model evaluation/diagnostic report schema'})
    return found,prepared,scanned,excluded,errors

def extent(path,embedded=None):
    if embedded is not None:rows=embedded
    elif path.is_file():
        rows=[]
        for line in path.open(encoding='utf-8-sig'):
            if line.strip():
                try:rows.append(json.loads(line))
                except ValueError:return {'records':len(rows),'truncated_or_invalid_record':True}
    else:return None
    return {'records':len(rows),'first_tick':rows[0].get('tick') if rows else None,'last_tick':rows[-1].get('tick') if rows else None,'truncated_or_invalid_record':False}

def discover(roots,recovery_path):
    recovery=json.loads(recovery_path.read_text(encoding='utf-8-sig')) if recovery_path.is_file() else {}
    recovery_map=recovery.get('expected_sha_to_sources',{})
    runs=[];scanned=[];excluded=[];errors=[];waiting=[];aliases=[];seen=set()
    for label,requested in roots:
        scope=requested.resolve()
        if requested!=scope:aliases.append({'alias':str(requested),'canonical':str(scope)})
        if str(scope).casefold() in seen:continue
        seen.add(str(scope).casefold())
        found,prepared,paths,rejects,failures=scan(scope,label)
        scanned+=paths;excluded+=rejects;errors+=failures;waiting.extend((label,scope,p) for p in prepared)
        for p,d,source in found:
            root=p.parent;t=d.get('terminal') or {};sd=d.get('shutdown') or {};smoke=d['schema']==SMOKE
            status='diagnostic_partial' if smoke else 'prepared_or_active' if d.get('finished_at') is None else 'completed' if d.get('ok') is True and t else 'failed'
            cp=d.get('checkpoint');sha=d.get('checkpoint_sha256');recorded=t.get('replay')
            replays={str(q.resolve()) for run in root.glob('run_*') for q in run.glob('episode_*/*.rec') if q.is_file()}
            if recorded and Path(recorded).is_file():replays.add(str(Path(recorded).resolve()))
            job=(d.get('stop') or {}).get('job_id') if smoke else None
            linked=root/'jobs'/job if job and Path(job).name==job else None
            if linked:replays.update(str(q.resolve()) for q in linked.glob('episode_*/*.rec') if q.is_file())
            cleanup=(all(sd.get(k) is True for k in ['process_exited','ports_released','loose_files_restored']) and all(not sd.get(k) for k in ['residual_pids','residual_ports','residual_files']) and not sd.get('details',{}).get('failures')) if sd else None
            evidence=extent(root/'model_actions.jsonl',d.get('events',[]) if smoke else None) if status in ('failed','diagnostic_partial') else None
            last_tick=evidence.get('last_tick') if evidence else None
            outcome='no_terminal_record' if not t else 'legacy_inferred_winner_unverified' if t.get('winner_source')=='scar_surviving_squads' else 'reported_native_winner_not_revalidated' if t.get('winner_source')=='scar_ccm_winning_team' else 'terminal_outcome_unknown_or_unverified'
            row={'run_id':label+'__'+str(root.relative_to(scope)).replace('\\','__').replace('/','__'),'root':str(root.resolve()),'report_path':str(p.resolve()),'schema':d['schema'],'started_at':d.get('started_at'),'finished_at':d.get('finished_at'),'run_status':status,'experiment_kind':'model_live_smoke' if smoke else 'model_live_whole_game','report_ok':d.get('ok'),'report_phase':d.get('phase'),'not_training_data':d.get('not_training_data'),
                'checkpoint_path':cp,'checkpoint_resolved_path':str(Path(cp).resolve()) if cp else None,'checkpoint_sha256':sha,'checkpoint_hash_status':'reported_expected_sha256' if sha else 'original_report_did_not_record_hash','checkpoint_recovered_paths':recovery_map.get(sha,[]),'checkpoint_recovery_verified_by':str(recovery_path) if recovery_path.is_file() else None,
                'replay_paths':sorted(replays),'replay_details':[identity(q,True) for q in sorted(replays)],'reported_replay_path':recorded,'reported_replay_exists':Path(recorded).is_file() if recorded else None,'replay_status':'present' if replays else 'reported_path_missing' if recorded else 'not_exported_or_not_recorded','replay_playback_verified':False,'availability_scope':('rec file present; playback and external-SCAR command reproduction not tested' if replays else 'No recorded rec file; playback unavailable'),'video_replay_available':bool(replays),
                'failure':d.get('failure'),'terminal_tickers':t.get('team_tickers'),'terminal_reason':t.get('terminal_reason'),'winner_team':t.get('winner_team'),'winner_source':t.get('winner_source'),'terminal_world_ticks':t.get('world_ticks'),'terminal_recorded':bool(t),'reported_outcome_category':t.get('terminal_reason') or 'unknown','outcome_evidence':outcome,'historical_outcome_revalidated':False,'cleanup_complete':cleanup,'shutdown':sd,'strict_roster_verified':d.get('strict_roster_verified'),'sampling':d.get('sampling'),'runtime':d.get('runtime'),'full_game_action_space_supported':d.get('full_game_action_space_supported'),
                'failed_before_recorded_terminal':status=='failed' and not t,'early_failure':status=='failed' and isinstance(last_tick,(int,float)) and 0<=last_tick<480,'early_failure_definition':'Failed and last model action before tick480 (first60 simulation seconds), not an engine outcome.','failure_action_extent':evidence,'last_verified_observer_tickers':(d.get('last_verified_observer') or {}).get('tickers'),'run_directories':[str(q.resolve()) for q in sorted(root.glob('run_*')) if q.is_dir()],'report_identity':source,'model_actions':identity(root/'model_actions.jsonl'),'archive_eligible':status!='prepared_or_active' and source['stable_during_read'],'archive_skip_directories':['battle'],'preflight_failure_logs':[str(q.resolve()) for q in root.glob('preflight*.stderr.log') if q.stat().st_size>0]}
            if not cp and sha:row['checkpoint_path_note']='Report omitted path; recover only by exact expected SHA256.'
            if status=='failed':row['classification_note']='Finished evaluation failed; cleanup success does not imply a completed natural game.'
            if smoke:
                row.update(embedded_model_action_records=len(d.get('events',[])),linked_job_id=job,linked_job_directory=str(linked.resolve()) if linked and linked.is_dir() else None,unlinked_job_directories=[str(q.resolve()) for q in sorted((root/'jobs').glob('*')) if q.is_dir() and q!=linked],evidence_paths=[str(p.resolve())]+([str(linked.resolve())] if linked and linked.is_dir() else []),classification_note='Partial model diagnostic stopped while in_match; not natural-game completion. Absent historical checkpoint SHA is not replaced with a current file hash.')
                if linked and (linked/'status.json').is_file():
                    js=json.loads((linked/'status.json').read_text(encoding='utf-8-sig'));row['linked_job_status']={k:js.get(k) for k in ['phase','running','message','job_id']}
                    if js.get('running') is True:row['archive_eligible']=False
                row['reported_checkpoint_exists']=bool(cp and Path(cp).is_file())
            runs.append(row)
    for label,scope,p in waiting:
        if any(Path(r['root'])==p.resolve() for r in runs):continue
        runs.append({'run_id':label+'__'+str(p.relative_to(scope)).replace('\\','__').replace('/','__'),'root':str(p.resolve()),'report_path':str(p/'report.json'),'schema':None,'started_at':None,'finished_at':None,'run_status':'prepared_or_active','experiment_kind':'prepared_model_live_path','report_ok':None,'checkpoint_path':None,'checkpoint_sha256':None,'replay_paths':[],'replay_details':[],'replay_playback_verified':False,'availability_scope':'No historical replay evidence yet','failure':None,'terminal_tickers':None,'archive_eligible':False,'observed_children':[q.name for q in p.iterdir()],'note':'No qualified finished report; must not archive mutable future work.'})
    for row in runs:
        if row.get('report_identity'):
            current=identity(row['report_path'],True);stable=current.get('sha256')==row['report_identity']['sha256'] and current.get('stable_during_read');row['report_stable_during_inventory']=bool(stable)
            if not stable:row['archive_eligible']=False
    runs.sort(key=lambda r:(r.get('started_at') or float('inf'),r['run_id']))
    summary={'total_entries':len(runs),'reported_model_evaluations':sum(r.get('schema') in MATCH for r in runs),'diagnostic_partial_reports':sum(r['run_status']=='diagnostic_partial' for r in runs),'run_status_counts':dict(collections.Counter(r['run_status'] for r in runs)),'schema_counts':dict(collections.Counter(r['schema'] for r in runs if r.get('schema'))),'entries_with_replays':sum(bool(r['replay_paths']) for r in runs),'replay_files':sum(len(r['replay_paths']) for r in runs),'replay_bytes':sum(i['size_bytes'] for r in runs for i in r['replay_details']),'completed_missing_replay':sum(r['run_status']=='completed' and not r['replay_paths'] for r in runs),'failed_without_replay':sum(r['run_status']=='failed' and not r['replay_paths'] for r in runs),'reported_cleanup_complete':sum(r.get('cleanup_complete') is True for r in runs),'early_failed_first_game_minute':sum(r.get('early_failure') is True for r in runs),'expected_checkpoint_hashes':len({r['checkpoint_sha256'] for r in runs if r.get('checkpoint_sha256')}),'outcome_evidence_counts':dict(collections.Counter(r.get('outcome_evidence','not_started') for r in runs))}
    return {'schema':'coh2-model-live-archive-inventory-v1','created_at':datetime.datetime.now().astimezone().isoformat(),'archive_destination_planned':str(WS/'archives/coh2_live'),'scan_roots':[str(p.resolve()) for _,p in roots],'scan_limits':{'depth_below_selected_root':5,'directories_per_scope':4096,'report_bytes':8*1024*1024},'aliases_deduplicated':aliases,'read_only_original_evidence':True,'summary':summary,'runs':runs,'scanned_directories':scanned,'excluded_report_files':excluded,'scan_errors':errors,'caveats':['Completed is saved report status, not a new acceptance audit or verified win.','Historical expected SHA identifies a model; absent SHA is not replaced with current file hash.','A rec file does not prove complete playback or external-SCAR reproduction. Playback is untested.','Legacy inferred winners remain unverified; reports are not retrospectively promoted.','Prepared/active or changing evidence is not archive eligible. Diagnostic smoke is separate.','Teacher collection and capability probes are excluded. Original evidence is not moved, copied or rewritten.']}

def main():
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('--out',type=Path,default=WS/'experimental/live_archive_inventory_20260922.json');args=parser.parse_args()
    roots=[('runtime',WS/'runtime'),('experimental',WS/'experimental'),('source_runtime',REPO/'runtime')]
    result=discover(roots,WS/'experimental/live_checkpoint_inventory_20260922.json');args.out.parent.mkdir(parents=True,exist_ok=True);args.out.write_text(json.dumps(result,ensure_ascii=False,indent=2)+'\n',encoding='utf-8');print(json.dumps({'out':str(args.out),'summary':result['summary']},ensure_ascii=False))
if __name__=='__main__':main()
