import unittest
from pathlib import Path
from unittest.mock import patch
from types import SimpleNamespace
from . import production_cost_isolated_runtime_v12 as r

class SnapshotTests(unittest.TestCase):
 def run_snapshot(self,errors,info=None,clock=0):
  base=dict(volume_serial=1,file_id='original',creation_filetime=3,final_path='original',links=1,standard_links=1,reparse=False,delete_pending=False)
  m=SimpleNamespace(safe_path=lambda *x:None,open_shared=lambda *x:7,file_info=lambda *x:dict(base),checked=lambda x:x)
  closed=[];k=SimpleNamespace(CloseHandle=lambda h:closed.append(h)or True)
  outcomes=list(errors)+[(b'roster',dict(file=info or base))]
  self.calls=0
  def reader(*x):
   self.calls+=1;o=outcomes.pop(0)
   if isinstance(o,Exception):raise o
   return o
  with patch.object(r,'raw_file',reader),patch.object(r.time,'monotonic',return_value=clock):
   try:return r.mutable_roster_snapshot(m,k,r.DATA/'diagnostics/production_cost_native_v1'/('a'*32)/'instance/user/__promoter_session_observer.txt',10)
   finally:self.assertTrue(closed and all(x==7 for x in closed))
 def test_single_consistent_original_snapshot(self):self.assertEqual(self.run_snapshot([])[0],b'roster');self.assertEqual(self.calls,1)
 def test_content_race_may_reread_same_original_three_total(self):self.assertEqual(self.run_snapshot([ValueError('held original file changed')]*2)[0],b'roster');self.assertEqual(self.calls,3)
 def test_third_content_race_stays_failed(self):
  with self.assertRaisesRegex(ValueError,'held original file changed'):self.run_snapshot([ValueError('held original file changed')]*3)
  self.assertEqual(self.calls,3)
 def test_path_replacement_or_bounds_not_retried(self):
  for reason in ('original file byte/object bound',):
   with self.subTest(reason=reason),self.assertRaisesRegex(ValueError,reason):self.run_snapshot([ValueError(reason)])
   self.assertEqual(self.calls,1)
 def test_path_full_metadata_race_same_original_identity_may_reread(self):
  self.assertEqual(self.run_snapshot([ValueError('original file path replaced')])[0],b'roster');self.assertEqual(self.calls,2)
 def test_expired_original_budget_no_read(self):
  with self.assertRaisesRegex(ValueError,'budget expired'):self.run_snapshot([],clock=11)
  self.assertEqual(self.calls,0)
 def test_foreign_file_identity_not_accepted(self):
  info=dict(volume_serial=1,file_id='replacement',creation_filetime=3,final_path='original',links=1,standard_links=1,reparse=False,delete_pending=False)
  with self.assertRaisesRegex(ValueError,'path replaced'):self.run_snapshot([],info=info)

if __name__=='__main__':unittest.main()
