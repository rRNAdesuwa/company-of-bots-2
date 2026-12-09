"""One real AI match: live raw/normal UI journal, then exact offline input/CAS."""
from pathlib import Path
from types import SimpleNamespace
import argparse
import json
import sys
import time

O = Path(__file__).resolve().parents[1]/'audit/training_request_20261012'
W = O.parents[1]
sys.path[:0] = [str(O), str(W)]
from combat_rebuild import ai_runtime as runtime
from ai_live_ui_capture_v102 import NaturalTerminal
from ai_live_ui_replayer_v106 import JournalCapture
from ai_live_ui_replayer_v102 import postprocess_closed
from ai_live_ui_collect_v90 import source_paths as previous_sources
from ai_live_ui_closed_trace_v90 import verify as verify_closed
from ai_collect_data_v84 import ContentStore, require, sha, write_json
from ai_collect_v86 import CATALOGUE, CATALOGUE_SHA
from ai_io_v98 import write_json


def candidate(path, expected):
    path=Path(path).resolve()
    require(path.parent.parent==runtime.CODE.resolve() and path.parent.name in (
        'native_live_ui_candidate_v89','native_live_ui_candidate_v91',
        'native_live_ui_candidate_v92','native_live_ui_candidate_v95','native_live_ui_candidate_v102'),
        'explicit frozen LIVE 2AI candidate required')
    require(sha(path)==expected,'native ready pin differs')
    value=json.loads(path.read_bytes())
    require(value.get('trace_schema')=='native_display_tree_semantic_v88_candidate' and
        value.get('raster_model_input') is False,'explicit actual LIVE semantic contract required')
    require(Path(value['hook_dll']).resolve().is_relative_to(path.parent) and
        sha(value['hook_dll'])==value['hook_sha256'],'candidate private DLL/pin differs')
    require(all(sha(p)==h for p,h in value['source_pins'].items()),'native source pins differ')
    return value


def source_paths():
    return list(dict.fromkeys([Path(__file__).resolve(), W/'combat_rebuild/ai_runtime.py'] + previous_sources() + [W/'fresh_start_20261006_trial/evaluation/human_command_facts_v98.py'] + [O/n for n in (
        'ai_live_ui_collect_v106.py', 'ai_live_ui_runtime_v106.py', 'ai_live_ui_replayer_v106.py', 'pipeline_contract_v105.py', 'ai_live_ui_collect_v105.py', 'ai_live_ui_runtime_v105.py', 'ai_live_ui_offline_v105.py', 'startup_recovery_v104.py', 'ai_live_ui_collect_v104.py', 'ai_live_ui_runtime_v104.py', 'ai_live_ui_collect_v103.py', 'ai_live_ui_runtime_v103.py', 'ai_live_ui_collect_v102.py', 'ai_live_ui_runtime_v102.py', 'ai_live_ui_replayer_v102.py', 'ai_live_ui_capture_v102.py', 'ai_live_ui_facts_v101.py', 'ai_live_ui_data_v101.py', 'live_speed_receipt_v97.py', 'ai_live_ui_decode_v98.py', 'ai_io_v98.py')]))


def collect(options, index, store, native):
    from ai_live_ui_scar_v90 import compose_scar
    from fresh_start_20261006_trial.learner.human_input_v68.native_transport import set_private_ui_trace
    output = options.output/f'episode_{index:03d}'
    require(not output.exists(), 'fresh independent episode required')
    pins = {str(p):sha(p) for p in source_paths()}
    _, scar = compose_scar(); pins.update(scar['source_pins'])
    report = dict(schema='real_ai_live_journal_collection_v94', started=time.time(), phase='raw_capture',
        native_ready=str(options.ready), native_ready_sha256=options.ready_sha256, source_pins=pins,
        requested_speed=16, native_UI_capture_hz=1.0, model_loaded=False, weights_loaded=[], optimizer_steps=0,
        input_complete=None, training_eligible=False, natural_terminal=False, raw_collection_complete=False,
        raw_read_records=0, journal_records=0, processed_input_count=0, observations=0,
        journal_is_not_complete_input=True)
    bound = capture = writer = None; traced = False; terminal = None
    def progress():
        write_json(output/'COLLECTION_PROGRESS.json', dict(report, source_pins=None))
    try:
        with runtime.open_ai_match(SimpleNamespace(output=output, speed=16, lane=options.lane, candidate=native)) as bound:
            capture = JournalCapture(bound); session = bound['session']
            report['session'] = dict(pid=session.pid, create_time=session.create_time)
            report['trace_start'] = set_private_ui_trace(session.pid, session.create_time, output,
                enabled=True, pipe_prefix=bound['adapter'].configuration.control_pipe_prefix)
            traced = True
            try:
                view = capture.switch_view_once()
                binding = dict(episode=bound['episode_token'], observer=bound['observer'], pid=session.pid,
                    process_create_time=session.create_time, roles=bound['roles'], view_evidence=view)
                def raw_progress(current):
                    report.update(phase=current.journal.phase, raw_read_records=current.tail.sequence,
                        journal_records=current.journal.count, latest_journal_native_sequence=current.journal.last_sequence,
                        epoch_first_native_sequence=current.journal.first_sequence,
                        # consume has committed this frame, but base drain pops
                        # it immediately after this callback returns.
                        journal_pending_read_frames=len(current.pending_frames), processed_input_count=0,
                        latest_callback_tick=current.last_sample['row']['sample_completed_world_ticks'],
                        latest_actual_game_time=current.last_sample['auxiliary']['game_time'])
                    if 'first_capture_clock' not in report:
                        report['first_capture_clock'] = dict(wall=current.last_sample['after'], game=report['latest_actual_game_time'])
                    first = report['first_capture_clock']; elapsed = current.last_sample['after']-first['wall']
                    report['actual_achieved_game_seconds_per_wall_second'] = (
                        (report['latest_actual_game_time']-first['game'])/elapsed if elapsed>0 else None)
                    # This small, advisory read includes disk records not yet
                    # seen by tail. Strict IO failures still belong to tail.
                    try:
                        status = json.loads((output/'native_logs/TRACE_IO_STATUS_V80.json').read_bytes())
                        require(status['pid'] == session.pid, 'native IO status PID differs')
                        report['native_committed_records'] = status['committed_records']
                        report['native_unread_records'] = max(0,status['committed_records']-current.tail.sequence)
                    except (OSError,ValueError,KeyError):
                        report['native_committed_records'] = report['native_unread_records'] = None
                    progress()
                capture.activate(binding, pins, raw_progress)
                next_sweep = 0.
                while True:
                    sample = capture.sample('ordinary_collection')
                    if sample['auxiliary']['game_time'] >= next_sweep:
                        receipt = capture.sweep(None)
                        report['last_sweep'] = receipt
                        next_sweep = receipt['completed_game_time'] + options.menu_refresh_game_seconds
                        progress()
            except NaturalTerminal as ended:
                terminal = ended.observation
                require(terminal.get('terminal_reason') == 'natural' and terminal.get('winner_team') in (1,2),
                    'actual natural winner missing')
                report.update(natural_terminal=True, terminal=terminal, terminal_replay=terminal['replay'])
                write_json(output/'NATURAL_TERMINAL.json', dict(observation=terminal, runtime_report=bound['report']))
            finally:
                if traced:
                    report['trace_stop'] = set_private_ui_trace(session.pid, session.create_time, output,
                        enabled=False, pipe_prefix=bound['adapter'].configuration.control_pipe_prefix)
                    traced = False
            require(terminal is not None, 'collection did not reach a natural terminal')
        report['cleanup'] = dict(bound['cleanup'])
        report['closed_native_trace'] = verify_closed(output, bound['session'], bound['cleanup'])
        closed = capture.close_journal(report['closed_native_trace'], bound['cleanup'])
        report.update(phase='postprocess', raw_read_records=closed['raw_frame_count'],
            journal_records=closed['journal_records'], excluded_raw_tail=closed['excluded_raw_tail'],
            raw_journal_closed=True, processed_input_count=0)
        progress()
        require(all(sha(p) == h for p,h in pins.items()), 'source changed during raw collection')
        report.update(phase='awaiting_conversion', raw_capture_closed=True,
            raw_collection_complete=False, input_complete=None, training_eligible=False,
            raw_finished=time.time(), conversion_deferred=True)
    except BaseException as error:
        report.update(failed_phase=report['phase'], phase='failed', failure=type(error).__name__+': '+str(error),
            partial_evidence_preserved=True)
    finally:
        report.update(finished=time.time(), cleanup=None if bound is None else dict(bound['cleanup']),
            runtime_report=None if bound is None else bound['report'], training_eligible=False)
        if bound is None and report.get('failure'):
            from startup_recovery_v104 import retain_early_failure
            retain_early_failure(report,output)
        output.mkdir(parents=True,exist_ok=True)
        if report.get('raw_capture_closed') and not report.get('failure'):
            from pipeline_contract_v105 import raw_ready
            raw_ready(report)
            write_json(output/'RAW_COLLECTION_RESULT.json', report)
            progress()
            write_json(output/'CONVERSION_READY.json', dict(schema='closed_raw_to_offline_v105',
                queued_at=time.time(), raw_result_sha256=sha(output/'RAW_COLLECTION_RESULT.json'),
                training_eligible=False))
        else:
            write_json(output/'COLLECTION_RESULT.json', report)
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--lane',type=int,required=True)
    parser.add_argument('--run', action='store_true'); parser.add_argument('--ready',type=Path,required=True)
    parser.add_argument('--ready-sha256',required=True); parser.add_argument('--output',type=Path,default=runtime.ROOT)
    parser.add_argument('--episodes',type=int,default=0); parser.add_argument('--stop-after-current',action='store_true')
    parser.add_argument('--menu-refresh-game-seconds',type=float,default=0.125)
    parser.add_argument('--max-age-ticks',type=int,default=128)
    options=parser.parse_args()
    require(options.lane in range(8),'lane must be0..7')
    if options.output==runtime.ROOT: options.output=runtime.ROOT/f'lane_{options.lane:02d}'
    require(options.output.resolve()==(runtime.ROOT/f'lane_{options.lane:02d}').resolve(),'exact independent lane root required')
    require(options.episodes>=0 and options.menu_refresh_game_seconds>0 and options.max_age_ticks>0,'positive bounds required')
    native=candidate(options.ready,options.ready_sha256)
    if not options.run:
        print(json.dumps(dict(preflight=True,native_launches=0,model_loads=0,output=str(options.output),
            requested_speed=16,native_UI_capture_hz=1.0,missing_sources=[str(p) for p in source_paths() if not p.is_file()],
            live_phase='raw_capture',full_source_phase='independent_offline_queue_after_owned_cleanup',training_eligible=False)))
        return 0
    require(all(p.is_file() for p in source_paths()),'required frozen sources missing')
    require(not options.output.exists(),'fresh independent V94 collection required')
    store=ContentStore(options.output/'content')
    index=0
    while options.episodes==0 or index<options.episodes:
        index+=1
        if any((p/n).exists() for p in (options.output,runtime.ROOT,runtime.DATA) for n in ('STOP','STOP_AFTER_CURRENT')):break
        report=collect(options,index,store,native)
        if not report.get('raw_capture_closed') or report.get('failure'):return 1
        if options.stop_after_current or (options.output/'STOP_AFTER_CURRENT').exists():
            write_json(options.output/'NATURAL_BATCH_BOUNDARY_V94.json',dict(completed_episodes=index,
                natural_terminal=True,cleanup=report['cleanup'],no_next_launch=True,at=time.time()))
            break
        from pipeline_contract_v105 import raw_ready
        raw_ready(report)
        # User explicitly requested uninterrupted capture. Conversion/admission
        # is independently queued, never claimed complete at this boundary.
    return 0


if __name__=='__main__':raise SystemExit(main())


