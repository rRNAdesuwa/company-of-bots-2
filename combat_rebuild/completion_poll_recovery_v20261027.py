"""Discard an unfinished sample and read once more through unchanged runtime checks."""
import json
import time
from .rich_poll_recovery_20261025 import PREFIX


def completion_gap(error, bound):
    if type(error) is not ValueError or not str(error).startswith(PREFIX):return None
    try:detail=json.loads(str(error)[len(PREFIX):])
    except (TypeError,ValueError):return None
    if not isinstance(detail,dict):return None
    if (detail.get('visibility_query_error')!='' or detail.get('last_game_state')!=0 or
        detail.get('last_event')!='state_sample' or 'observer_error' in detail or
        any(type(detail.get(k)) is not int or detail[k]<=0 for k in ('sequence','world_ticks','ack_sequence'))):return None
    sampler=bound['sampler'];aux=getattr(sampler,'own_auxiliary',{}) or {}
    if (getattr(sampler,'last_completed_state_row',None) is not None or
        getattr(sampler,'_sequence',None)!=detail['sequence'] or
        getattr(sampler,'last_game_state',None)!=0 or getattr(sampler,'_native_clock_reset_seen',False) or
        any(getattr(sampler,k,None) is not True for k in
            ('visibility_usable','visibility_query_success','visibility_exact_evidence')) or
        aux.get('available') is not True or aux.get('observer_player_id')!=bound['observer'] or
        aux.get('player_information',{}).get('observer_player_id')!=bound['observer']):return None
    return detail


def install(bound):
    original=bound['poll'];sampler=bound['sampler']
    log=bound['output']/'COMPLETION_BOUNDARY_RECOVERY_V20261027.jsonl'
    def record(event,**details):
        with log.open('a',encoding='utf-8') as stream:
            stream.write(json.dumps(dict(at=time.time(),event=event,discarded_sample_training_admitted=False,**details))+'\n')
    def poll(timeout=.5):
        try:return original(timeout)
        except ValueError as error:
            detail=completion_gap(error,bound)
            if detail is None:raise
            record('unfinished_completed_boundary',detail=detail,original_raw_preserved=True)
        # Read a new callback. No game command, synthetic after-frame, terminal
        # inference from VP, or modification of the incomplete persisted row.
        try:result=original(timeout)
        except BaseException as error:
            record('fresh_read_failed',error=repr(error));raise
        if result.terminal:
            record('original_runtime_verified_natural_terminal');return result
        row=getattr(sampler,'last_completed_state_row',None)
        if (not row or type(row.get('seq')) is not int or row['seq']<=detail['sequence'] or
            type(row.get('world_ticks')) is not int or row['world_ticks']<detail['world_ticks'] or
            type(row.get('sample_completed_world_ticks')) is not int or
            row['sample_completed_world_ticks']<row['world_ticks']):
            raise ValueError('fresh completion-boundary read has no new completed chronological callback')
        record('fresh_valid_callback',sequence=row['seq'],completed_tick=row['sample_completed_world_ticks'])
        return result
    bound['poll']=poll
