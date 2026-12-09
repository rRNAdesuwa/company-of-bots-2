"""Actual role validator and None-to-current startup integration, no native launch."""
import ast,importlib.util,sys,types,unittest
from pathlib import Path
from unittest.mock import patch
T=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(T.parent))
from fresh_start_20261006_trial.evaluation.startup_roles_v1 import initial_roles
from fresh_start_20261006_trial.evaluation.native_match_bc_v2_sampling import fresh_observer
from fresh_start_20261006_trial.evaluation.predicted_commands_bc_v2 import verify_roles

class IntegrationTests(unittest.TestCase):
 def roster(self):return [dict(player_id=1003,index=0,race='soviet',human=True,ai_is_ai_player=False,ai_enabled=False,team_zero_based=0),dict(player_id=1004,index=1,race='german',human=False,ai_is_ai_player=True,ai_enabled=True,ai_difficulty=0,difficulty_applied=True,team_zero_based=1)]
 def run_roster(self,players):
  clock=types.SimpleNamespace(tick=0.,time=lambda:100.)
  clock.monotonic=lambda:clock.tick
  clock.sleep=lambda d:setattr(clock,'tick',clock.tick+d)
  values=iter([None,types.SimpleNamespace(token='job:E1',mtime=100.,players=players)])
  adapter=types.SimpleNamespace(_state=lambda s:object(),_observer_token=lambda s:'job:E1',observer_status=lambda s:next(values))
  bootstrap=types.SimpleNamespace(accepted={'session_observer':{'token':'job:E1'}})
  with patch('fresh_start_20261006_trial.evaluation.native_match_bc_v2_sampling.time',clock):
   return initial_roles(adapter,object(),bootstrap)
 def test_actual_roster_accepts_after_missing(self):self.assertEqual(self.run_roster(self.roster())['model_player_id'],1003)
 def test_own_ai_rejected(self):
  players=self.roster();players[0]['ai_enabled']=True
  with self.assertRaises(ValueError):self.run_roster(players)
 def test_enemy_hard_rejected(self):
  players=self.roster();players[1]['ai_difficulty']=2
  with self.assertRaises(ValueError):self.run_roster(players)
 def test_duplicate_identity_rejected(self):
  players=self.roster();players[1]['player_id']=1003
  with self.assertRaises(ValueError):self.run_roster(players)
 def test_enemy_unproven_rejected(self):
  players=self.roster();players[1]['difficulty_applied']=False
  with self.assertRaises(ValueError):self.run_roster(players)
if __name__=='__main__':unittest.main()
