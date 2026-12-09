import json,tempfile,unittest
from pathlib import Path
from .compact import write_json
from .rts_timeline_v1 import Timeline
from .review_rts_match_v1 import review
from .test_rts_timeline_v1 import row


class MatchReviewTests(unittest.TestCase):
    def test_bootstrap_failure_is_not_a_model_match(self):
        with tempfile.TemporaryDirectory() as directory:
            root=Path(directory);Timeline(root).finish(None)
            write_json(root/'RESULT.json',dict(phase='failed',learned_policy=True))
            report=review(root)
            self.assertFalse(report['actual_model_match'])
            self.assertIsNone(report['infantry_exchange_ratio'])
            self.assertEqual(report['decisions_reviewed'],0)

    def test_all_actions_reviewed_and_ack_has_no_exclusive_effect(self):
        with tempfile.TemporaryDirectory() as directory:
            root=Path(directory);t=Timeline(root);t.callback(row())
            d=dict(opcode=38,actor_id=5,position=[10.,0.,0.])
            t.decision(0,d,row(),status='acknowledged',details={})
            t.decision(1,d,row(),status='stale_input_rejected',details={})
            after=row(2);after['own_auxiliary']['squads'][0]['position']=[3.,0.,0.]
            t.callback(after);t.finish(None)
            write_json(root/'RESULT.json',dict(roles={'model_player_id':1},learned_policy=True,censored=True))
            report=review(root)
            self.assertEqual(report['decisions_reviewed'],2)
            self.assertEqual(report['observations_reviewed'],2)
            records=[json.loads(v) for v in (root/'EVERY_MODEL_DECISION_REVIEW.jsonl').read_bytes().splitlines()]
            self.assertEqual(records[1]['effect_classification'],'not_executed')
            self.assertFalse(records[0]['exclusive_causal_effect_confirmed'])
            self.assertIsNone(report['terminal'])


if __name__=='__main__':unittest.main()
