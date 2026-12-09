"""One fresh complete sample after an exact read-only visibility ACK timeout.

The failed native state remains raw/unusable. Never reuse its partial FOW or
previous rich row; all normal callback, role and chronological checks remain.
"""
import json
import time

PREFIX='active sample missing completed rich callback: '
ACK_TIMEOUT='ScarCommandError: GET_VISIBILITY failed: timeout: capability SCAR agent did not acknowledge command'


def timeout_detail(error):
    if type(error) is not ValueError or not str(error).startswith(PREFIX):return None
    try:detail=json.loads(str(error)[len(PREFIX):])
    except (ValueError,TypeError):return None
    if (not isinstance(detail,dict) or detail.get('visibility_query_error')!=ACK_TIMEOUT or
        detail.get('last_game_state')!=0 or detail.get('last_event')!='state_sample' or
        type(detail.get('sequence')) is not int or type(detail.get('world_ticks')) is not int or
        detail['sequence']<1 or detail['world_ticks']<1 or
        'observer_error' in detail or 'ack_sequence' in detail):return None
    return detail


def install(bound):
    original=bound['poll'];sampler=bound['sampler']
    path=bound['output']/'RICH_READ_TIMEOUT_RECOVERY_20261025.jsonl'
    def record(value):
        with path.open('a',encoding='utf-8') as stream:
            stream.write(json.dumps(dict(at=time.time(),**value),ensure_ascii=False)+'\n')
    def poll(timeout=.5):
        try:return original(timeout)
        except ValueError as error:
            detail=timeout_detail(error)
            if detail is None:raise
            if getattr(sampler,'last_completed_state_row',None) is not None:raise
            record(dict(event='discarded_incomplete_read',detail=detail,training_admitted=False,
                next_action='one_new_full_native_sample',failed_state_retained=True))
        # This is a new adapter sample, not an ACK retry or a tactical command.
        # A second failure propagates without a loop; terminal handling is original.
        try:
            result=original(timeout)
        except BaseException as error:
            record(dict(event='fresh_sample_failed',error=repr(error),training_admitted=False))
            raise
        if result.terminal:
            record(dict(event='fresh_sample_natural_terminal',training_admitted=False))
            return result
        row=getattr(sampler,'last_completed_state_row',None)
        if (not row or type(row.get('seq')) is not int or row['seq']<=detail['sequence'] or
            type(row.get('world_ticks')) is not int or row['world_ticks']<detail['world_ticks'] or
            type(row.get('sample_completed_world_ticks')) is not int or
            row['sample_completed_world_ticks']<row['world_ticks']):
            raise ValueError('fresh rich read recovery has no new chronological completed callback')
        record(dict(event='fresh_completed_sample_returned',sequence=row['seq'],
            completed_tick=row['sample_completed_world_ticks'],original_capture_validation_still_required=True))
        return result
    bound['poll']=poll
