"""Retry only native-proven non-dispatch, with fresh UI evidence each time."""
import json
import time


def expired_without_dispatch(value, request, pid):
    return (value.get('schema') == 'normal_live_ui_request_result_v88'
            and value.get('token') == request['control_receipt_token']
            and value.get('pid') == pid
            and value.get('requested_source_sequence') == request['source_sequence']
            and value.get('action') == 'switch_live_player'
            and value.get('reason') == 'request_expired_or_source_stale'
            and all(value.get(k) is False for k in ('dispatch_attempted','native_fault','invoked','applied')))


def dispatch(capture, build_request, send_request):
    sequence = -1
    for attempt in range(3):
        before = capture.sample('view_before')
        frame = capture.frame(after_sequence=sequence)
        request = build_request(frame)
        queue = send_request(capture.bound['session'], capture.output, request,
                             capture.bound['adapter'].configuration.control_pipe_prefix)
        log = capture.output / 'native_logs/LIVE_UI_REQUESTS_V88.jsonl'
        native = None
        # This extends receipt observation only. Native expiry remains 10 s,
        # its sequence bound remains eight, and its one-shot guard is unchanged.
        until = time.monotonic() + 30
        while time.monotonic() < until:
            try:
                lines = log.read_bytes().splitlines()
            except (FileNotFoundError, PermissionError):
                lines = []
            for line in lines:
                value = json.loads(line)
                if value.get('token') == request['control_receipt_token'] and 'result' in value.get('schema', ''):
                    native = value
            if native is not None:
                break
            time.sleep(.05)
        capture.record('VIEW_DISPATCH_ATTEMPTS_20261025.jsonl', dict(attempt=attempt,
            request=request, queue_receipt=queue, native_result=native,
            tactical_label=False, native_expiry_or_identity_gates_changed=False))
        if native and native.get('invoked') is True and native.get('native_fault') is False and native.get('pid') == capture.pid:
            return before, frame, request, queue, native
        if not native or not expired_without_dispatch(native,request,capture.pid) or attempt == 2:
            raise ValueError('ordinary LIVE view dispatch failed')
        sequence = max(frame['sequence'], native['pre_action_sequence'])
    raise AssertionError('bounded view dispatch loop exhausted')


def install(previous):
    """Keep the existing post-dispatch identity, FOW and callback checks verbatim."""
    import ast
    import inspect
    from . import view_epoch
    # Reuse the existing AST compiler, replacing only the pre-dispatch prefix.
    source = inspect.getsource(view_epoch._switch)
    tree = ast.parse(source)
    node = tree.body[0]
    anchor = next(i for i,n in enumerate(node.body) if isinstance(n,ast.Assign)
                  and any(isinstance(t,ast.Name) and t.id=='original' for t in n.targets))
    splice = """
    boundary = next(i for i,n in enumerate(node.body) if isinstance(n,ast.FunctionDef) and n.name=='selected')
    node.body[:boundary] = ast.parse('before, fbefore, request, queue, native = dispatch(self, build_request, send_request)').body
    """
    node.body[anchor:anchor] = ast.parse(inspect.cleandoc(splice)).body
    # The generated switch gets the helper in its own globals.
    for statement in ast.walk(node):
        if isinstance(statement,ast.Call) and isinstance(statement.func,ast.Name) and statement.func.id=='dict':
            if any(k.arg=='validate_new_view' for k in statement.keywords):
                statement.keywords.append(ast.keyword(arg='dispatch',value=ast.Name(id='dispatch',ctx=ast.Load())))
    scope=dict(view_epoch.__dict__,dispatch=dispatch)
    exec(compile(ast.fix_missing_locations(tree),__file__,'exec'),scope)
    class Capture(previous):
        pass
    Capture.switch_view_once=scope['_switch']()
    return Capture
