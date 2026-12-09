"""Use the same disclosed availability and typed targets in loss and inference."""
import inspect
from . import learning_query_v2 as previous
from .learning_query_v3 import target_mask
from .learning_query_v4 import actor_mask, argument_mask


def target_index(x, opcode, target_kind, identity):
    # Capture's wire type is "entity", but its legal model pointer is the public
    # strategic point. A simultaneously visible entity alias must not win.
    kind = "point" if opcode == 42 else target_kind
    return x["keys"].index((kind, identity))


def _consistent_loss():
    source = inspect.getsource(previous.loss)
    old = "kindmask=(x['kind']==2) if tk=='squad' else ((x['kind']==1)|(x['kind']==3))"
    assert source.count(old) == 1, "joint-loss target boundary changed"
    source = source.replace(old, "kindmask=target_mask(x,op,tk)")
    old = "target=pointer_index(x,tk,decision['target_id'])"
    assert source.count(old) == 1, "joint-loss pointer boundary changed"
    source = source.replace(old, "target=target_index(x,op,tk,decision['target_id'])")
    scope = dict(previous.__dict__, target_mask=target_mask,
                 target_index=target_index, actor_mask=actor_mask,
                 argument_mask=argument_mask)
    exec(compile(source, __file__, "exec"), scope)
    return scope["loss"]


loss = _consistent_loss()
