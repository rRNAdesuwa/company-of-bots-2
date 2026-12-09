"""Rebuild a Chinese archive catalogue using archived manifests/reports only.

Writes CATALOG.md, never manifests, reports, models, or replay files.
"""
from __future__ import annotations
import argparse
import collections
import datetime
import hashlib
import json
from pathlib import Path, PurePosixPath

WS=Path(__file__).resolve().parents[1]
CST=datetime.timezone(datetime.timedelta(hours=8))


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def within(root,relative):
    if not isinstance(relative,str) or '\\' in relative or ':' in relative:
        raise ValueError(f'Unsafe archive-relative path: {relative!r}')
    rel=PurePosixPath(relative)
    if rel.is_absolute() or any(part in ('..','.') for part in rel.parts):
        raise ValueError(f'Unsafe archive-relative path: {relative!r}')
    path=root.joinpath(*rel.parts).resolve()
    path.relative_to(root)
    if not path.is_file():raise FileNotFoundError(f'Archived link target missing: {path}')
    return path


def escape(value):
    return str(value).replace('|','\\|').replace('\n',' ').replace('\r',' ')


def build_catalog(root):
    root=Path(root).resolve()
    if (root/'.archive.lock').exists():raise RuntimeError('Archive copy is active; rebuild the catalogue after it finishes')
    manifests=sorted((root/'runs').glob('*/manifest.json'))
    if not manifests:raise ValueError('No frozen run manifests found; no catalogue was written')
    rows=[];immutable={};links=[]
    def link(label,path):
        path=path.resolve();rel=path.relative_to(root).as_posix()
        if not path.is_file():raise FileNotFoundError(path)
        links.append(path)
        return f'[{escape(label)}](<{rel}>)'
    for manifest_path in manifests:
        immutable[manifest_path]=digest(manifest_path)
        manifest=json.loads(manifest_path.read_text(encoding='utf-8-sig'))
        if manifest.get('schema')!='coh2-live-evidence-manifest-v1':raise ValueError(f'Unexpected manifest schema: {manifest_path}')
        report_path=manifest_path.parent/'report.json'
        if not report_path.is_file():raise FileNotFoundError(f'Archived report missing: {report_path}')
        immutable[report_path]=digest(report_path)
        report=json.loads(report_path.read_text(encoding='utf-8-sig'))
        report_records=[f for f in manifest.get('files',[]) if f.get('role')=='report']
        if len(report_records)!=1 or within(root,report_records[0]['destination'])!=report_path.resolve():raise ValueError('Manifest report identity does not match adjacent archived report')
        if report_records[0].get('sha256')!=immutable[report_path]:raise ValueError(f'Archived report hash differs from manifest: {report_path}')
        timestamp=report.get('started_at');time_basis='开始'
        if not isinstance(timestamp,(int,float)):
            timestamp=next((e.get('t',e.get('wall_time')) for e in report.get('events',[]) if isinstance(e.get('t',e.get('wall_time')),(int,float))),None)
            time_basis='首条动作'
        if not isinstance(timestamp,(int,float)):
            timestamp=manifest.get('finished_at');time_basis='完成'
        when=(datetime.datetime.fromtimestamp(timestamp,CST).strftime('%Y-%m-%d %H:%M:%S')+('（'+time_basis+'）' if time_basis!='开始' else '')) if isinstance(timestamp,(int,float)) else '未记录'
        original=Path(manifest.get('source_root',''));short=original.name
        if short=='live':short=original.parent.name+'/live'
        status=manifest.get('run_status','unknown')
        status_label={'completed':'完成（原报告）','failed':'失败','diagnostic_partial':'部分诊断','prepared_or_active':'准备中或运行中'}.get(status,status)
        terminal=report.get('terminal') or {};tickers=terminal.get('team_tickers',manifest.get('terminal_tickers'))
        score=':'.join(str(t) for t in tickers[:2]) if isinstance(tickers,list) and len(tickers)>=2 else '未记录'
        winner=terminal.get('winner_team');source=terminal.get('winner_source')
        if status=='failed':outcome='未记录终局；保留失败原因'
        elif status=='diagnostic_partial':outcome=f'{len(report.get("events",[]))} 条模型动作；提前停止，无终局'
        else:
            provenance='旧启发式，未核验' if source=='scar_surviving_squads' or manifest.get('outcome_evidence')=='legacy_inferred_winner_unverified' else '原生标记，未重验' if source=='scar_ccm_winning_team' else '来源未核验'
            outcome=f'VP {score}；队 {winner if winner is not None else "未知"}（{provenance}）'
        model_files=[f for f in manifest.get('files',[]) if f.get('role')=='checkpoint']
        checkpoint=manifest.get('checkpoint') or {}
        if model_files:
            model_links=[]
            for f in model_files:
                model_links.append(link(f['sha256'][:12],within(root,f['destination'])))
            model='、'.join(model_links)
            if checkpoint.get('status')!='confirmed':model+='（历史身份未确认）'
        else:
            expected=checkpoint.get('expected_sha256')
            model=f'缺失；预期 {escape(expected[:12])}' if expected else '原模型缺失；历史 SHA 未记录'
        replay_files=[f for f in manifest.get('files',[]) if f.get('role')=='replay']
        replay='、'.join(link('rec' if len(replay_files)==1 else f'rec {i}',within(root,f['destination'])) for i,f in enumerate(replay_files,1)) if replay_files else '缺失'
        evidence=link('manifest',manifest_path)+' · '+link('报告',report_path)
        rows.append({'sort_time':timestamp if isinstance(timestamp,(int,float)) else 0,'name':short,'when':when,'status':status,'cells':[when,escape(short),escape(status_label),escape(outcome),model,replay,evidence],'models':[f['destination'] for f in model_files],'replays':[f['destination'] for f in replay_files],'legacy_winner':source=='scar_surviving_squads'})
    rows.sort(key=lambda r:(r['sort_time'],r['name']),reverse=True)
    counts=collections.Counter(r['status'] for r in rows)
    model_count=len({v for r in rows for v in r['models']});replay_count=sum(len(r['replays']) for r in rows)
    lines=['# CoH2 历次模型实机归档目录','',
        f'共 {len(rows)} 场归档：{counts.get("completed",0)} 份完成报告、{counts.get("failed",0)} 次失败、{counts.get("diagnostic_partial",0)} 次部分诊断；保存 {model_count} 个不同模型、{replay_count} 份回放。准备中或运行中的场次未归档。',
        '', '本页只读取本归档中的冻结 manifest 和报告，可随时重建。下表按开始时间倒序排列，时间为北京时间；未记录开始时间的诊断使用首条动作时间。最新完整六轮场次为 `train_refresh_20260922/live`，对照为中间 epoch2 场次 `model_user_check_v0326_20260922_2056` 与旧模型场次 `model_packaged_v0325_20260922`，可按目录名定位。',
        '', '**回放文件均未在游戏中验证完整播放，也未验证外部 SCAR 指令能完整重现；有 rec 文件不等于已可用作完整行为复现。** 比分和胜者照录原报告，未重新验收战果。`model_typed_target_hold_20260921` 的队 2 胜者来自旧 `scar_surviving_squads` 启发式，不能据此追认胜负。',
        '', '“完成”仅指原实验报告状态；失败和部分诊断照常保留。模型链接以 SHA-256 前 12 位标识，完整身份与证据哈希见各场 manifest。9 月 19 日部分诊断的模型文件缺失且原报告未记录模型哈希。',
        '', '| 时间（北京时间） | 原场次目录 | 原实验状态 | 比分 / 胜者证据 | 模型 SHA / 文件 | 回放 | 冻结证据 |',
        '|---|---|---|---|---|---|---|']
    lines.extend('| '+' | '.join(row['cells'])+' |' for row in rows)
    for path,expected in immutable.items():
        if digest(path)!=expected:raise RuntimeError(f'Frozen evidence changed during catalogue generation: {path}')
    return '\n'.join(lines)+'\n',{'runs':len(rows),'status_counts':dict(counts),'models':model_count,'replay_files':replay_count,'link_references':len(links),'unique_link_targets':len(set(links)),'missing_link_targets':0,'immutable_manifest_report_files_checked':len(immutable),'first_runs':[r['name'] for r in rows[:2]],'replay_playback_verified':False}


def main():
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('--archive',type=Path,default=WS/'archives/coh2_live');args=parser.parse_args()
    root=args.archive.resolve();text,validation=build_catalog(root)
    target=root/'CATALOG.md'
    if target.is_symlink():raise ValueError('Refusing to overwrite a symlink catalogue')
    target.write_text(text,encoding='utf-8')
    print(json.dumps({'catalog':str(target),'validation':validation},ensure_ascii=False))
if __name__=='__main__':main()
