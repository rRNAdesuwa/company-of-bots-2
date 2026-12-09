"""Compact-only copy optimization; preserve all facts and verification rules.

The legacy CAS writer consumes ledger_before. CompactWriter does not: its
random reads use saved admitted frames and reconstruction uses the raw journal.
Avoid exporting that unused full ledger per frame. Reuse the existing
alias-preserving semantic clone instead of generic deepcopy in the UI layer.
No owner/FOW, evidence, admission, temporal or output checks are removed.
"""
from types import FunctionType
from . import compact_fast, compact_epoch
from .facts_fast import FactSource as ReferenceSource
from fresh_start_20261006_trial.evaluation.human_semantic_copy_v80 import clone


def copy_function(function):
    result = FunctionType(function.__code__, dict(function.__globals__, deepcopy=clone),
                          function.__name__, function.__defaults__, function.__closure__)
    result.__kwdefaults__ = function.__kwdefaults__
    return result


class FactSource(ReferenceSource):
    pass


for _name in ('__init__', '_collect_ui', '_commander_closure',
              '_mask_uninspected_menus', 'snapshot'):
    setattr(FactSource, _name, copy_function(getattr(ReferenceSource, _name)))


class CompactLedger(compact_epoch.LiveAIUILedger):
    def export_state(self):
        # Intentionally unavailable only to CompactWriter's unused legacy
        # ledger_before member. The live ledger itself remains fully updated.
        return None


_replay = compact_fast.replay
replay = FunctionType(_replay.__code__, dict(_replay.__globals__,
                      FactSource=FactSource, LiveAIUILedger=CompactLedger),
                      _replay.__name__, _replay.__defaults__, _replay.__closure__)
_convert = compact_fast.convert
convert = FunctionType(_convert.__code__, dict(_convert.__globals__,
                       replay_to_writer=replay, __file__=__file__),
                       _convert.__name__, _convert.__defaults__, _convert.__closure__)


if __name__ == '__main__':
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument('raw')
    parser.add_argument('output')
    args = parser.parse_args()
    convert(args.raw, args.output)
