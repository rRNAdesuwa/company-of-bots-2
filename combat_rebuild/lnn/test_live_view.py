import unittest

from .live_view import normalize_point_view
from .rollout import public_scores


class PublicPointProjection(unittest.TestCase):
    def test_personal_and_team_sources_share_capture_features(self):
        roles = dict(model_player_id=1003,enemy_player_id=1001,model_team=1,enemy_team=2)
        examples = [
            ("neutral",dict(current_ownership_available=True),"neutral"),
            ("own",dict(current_ownership_available=True,current_owner_id=1003),"own_team"),
            ("foreign",dict(current_ownership_available=True,current_owner_id=1001),"opposing_team"),
            ("foreign",dict(current_ownership_available=True,current_owner_id=999),None),
            ("neutral",dict(current_ownership_available=False),None),
            ("neutral",dict(current_ownership_available=True,current_player_owner_available=False),None),
        ]
        for personal,properties,expected in examples:
            with self.subTest(properties=properties):
                source = dict(subject="p",domain="objectives_supply",knowledge="current")
                facts = [dict(source,field="kind",value="victory"),dict(source,field="owner_relation",value=personal)]
                frame = dict(completed_tick=8,facts=facts,bindings=dict(candidates=[
                    dict(kind="point",subject="p",known_relation="public_point",runtime_id=21)]))
                point = dict(properties,key="p",runtime_entity_id=21)
                row = dict(sample_completed_world_ticks=8,own_auxiliary=dict(observer_player_id=1003,
                           player_information=dict(domains=dict(player_view_v23=dict(public_points=[point])))))
                normalized,coverage = normalize_point_view(frame,row,roles)
                self.assertEqual(len(frame["facts"]),2)
                self.assertEqual(coverage,{expected or "unknown":1})
                relations = [f["value"] for f in normalized["facts"] if f["field"]=="owner_team_relation"]
                self.assertEqual(relations,[expected] if expected else [])
                if expected:
                    self.assertEqual(public_scores(normalized)[1],{"own_team":1,"opposing_team":-1,"neutral":0}[expected])
                if expected=="own_team":
                    second,_ = normalize_point_view(normalized,row,roles)
                    self.assertEqual(second["facts"],normalized["facts"])
