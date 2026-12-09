"""One trace command, longer bounded ACK read, and intact primary failures."""
import ast
import inspect
import sys
from contextlib import contextmanager


def receipt_wait_function(original):
    tree=ast.parse(inspect.getsource(original))
    node=tree.body[0]
    block=next(n for n in node.body if isinstance(n,ast.Try))
    assert ast.unparse(block.body[0].test).startswith('os.write(fd, payload)')
    block.body.insert(1,ast.parse('deadline = time.monotonic() + 30').body[0])
    scope=dict(original.__globals__)
    exec(compile(ast.fix_missing_locations(tree),__file__,'exec'),scope)
    return scope[original.__name__]


@contextmanager
def preserve_primary(report):
    primary=sys.exception()
    try:
        yield
    except BaseException as error:
        if primary is None:
            raise
        report['trace_stop_failure']=type(error).__name__+': '+str(error)
        report['trace_stop_completion_unknown']=True


def install(collection):
    from fresh_start_20261006_trial.learner.human_input_v68 import native_transport
    function=receipt_wait_function(native_transport.set_private_ui_trace)
    tree=ast.parse(inspect.getsource(collection.collect));node=tree.body[0]
    imports=0;finals=0
    class Rewrite(ast.NodeTransformer):
        def visit_ImportFrom(self,n):
            nonlocal imports
            if n.module=='fresh_start_20261006_trial.learner.human_input_v68.native_transport':
                imports+=1;return None
            return n
        def visit_If(self,n):
            nonlocal finals
            if isinstance(n.test,ast.Name) and n.test.id=='traced':
                finals+=1
                n.body=[ast.With(items=[ast.withitem(context_expr=ast.Call(func=ast.Name(id='preserve_primary',ctx=ast.Load()),args=[ast.Name(id='report',ctx=ast.Load())],keywords=[]))],body=n.body)]
            return self.generic_visit(n)
    tree=Rewrite().visit(tree);assert imports==finals==1
    scope=dict(collection.collect.__globals__,set_private_ui_trace=function,preserve_primary=preserve_primary)
    exec(compile(ast.fix_missing_locations(tree),__file__,'exec'),scope)
    collection.collect=scope['collect']
