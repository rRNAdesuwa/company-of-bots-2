"""Do not issue restore selections after an already-fatal capture error."""
import ast
import inspect
import textwrap


def guarded_sweep(original):
    node=ast.parse(textwrap.dedent(inspect.getsource(original))).body[0]
    primary=next(n for n in node.body if isinstance(n,ast.Try) and n.finalbody)
    node.body.insert(node.body.index(primary),ast.parse('primary_failure = None').body[0])
    primary.handlers.append(ast.ExceptHandler(type=ast.Name(id='BaseException',ctx=ast.Load()),name='error',body=ast.parse(
        "primary_failure = type(error).__name__ + ': ' + str(error)\nraise").body))
    restore=primary.finalbody[0]
    assert isinstance(restore,ast.Try)
    conditional=restore.body[0]
    assert isinstance(conditional,ast.If) and ast.unparse(conditional.test)=='terminal'
    otherwise=conditional.orelse
    conditional.orelse=[ast.If(test=ast.Compare(left=ast.Name(id='primary_failure',ctx=ast.Load()),ops=[ast.IsNot()],comparators=[ast.Constant(None)]),
        body=ast.parse("receipt['restore_skipped_after_primary_failure'] = primary_failure").body,orelse=otherwise)]
    scope=dict(original.__globals__)
    exec(compile(ast.fix_missing_locations(ast.Module(body=[node],type_ignores=[])),__file__,'exec'),scope)
    return scope[node.name]
