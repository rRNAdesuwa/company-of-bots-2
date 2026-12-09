import copy
import unittest
from pathlib import Path
import json
from .commander_handoff_v66 import inspect, prebootstrap_diagnostic, diagnose_report

ROOT=Path(__file__).resolve().parents[2]/'audit/player_view_20261011/provider_span_runtime_v64/recovery_v13/diagnostics/player_view_v23_06c1672f5bfe47998c2497351655877b'

class CommanderHandoffTests(unittest.TestCase):
    def test_retained_failure_precedes_selection(self):
        result=diagnose_report(ROOT/'REPORT.json')
        self.assertTrue(result['handoff_gap_before_selection'])
        pre=result['phases']['pre_match_frontend']
        self.assertTrue(pre['current_cached_5575_present'])
        self.assertFalse(pre['prebootstrap_cached_identifiers_match_static_export_predicate'])
        self.assertEqual(len(pre['conditional_filter_rejection_slots']),3)
        self.assertFalse(result['phases']['post_bootstrap_frontend']['native_OWN_activation_proved'])

    def test_precondition_is_diagnostic_and_does_not_block_normal_refresh(self):
        snapshot=json.loads((ROOT/'PRE_MATCH_FRONTEND.json').read_bytes())
        result=prebootstrap_diagnostic(snapshot)
        self.assertFalse(result['prebootstrap_cached_identifiers_match_static_export_predicate'])
        self.assertTrue(result['pre_match_predicate_is_not_a_bootstrap_or_ownership_gate'])
        inventory=next(m for m in snapshot['inventory_managers'] if 'server_items' in m)
        inventory['server_item_vector_stable']=False
        with self.assertRaisesRegex(ValueError,'unstable'):inspect(snapshot)

if __name__=='__main__':unittest.main()
