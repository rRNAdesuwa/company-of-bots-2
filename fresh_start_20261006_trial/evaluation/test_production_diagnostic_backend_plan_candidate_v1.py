import copy
import unittest
from pathlib import PureWindowsPath
from evaluation.production_diagnostic_bundle_candidate_v2 import private_layout
from evaluation.production_diagnostic_backend_plan_candidate_v1 import PRIVATE_FILES, prepare_backend_plan


class PlanTests(unittest.TestCase):
    def setUp(self):
        layout = private_layout('a'*32)
        self.bundle = dict(schema='production_cost_diagnostic_bundle_candidate_v2',diagnostic_id='a'*32,
            paths=layout,staged_scar_sha256='b'*64,diagnostic_sources_sha256='c'*64)
        files = [dict(path=(PureWindowsPath(layout['instance'])/rel).as_posix(),sha256='b'*64,
                      file=dict(volume_serial=7,file_id=str(i),links=1,standard_links=1,reparse=False,delete_pending=False))
                 for i,rel in enumerate(PRIVATE_FILES)]
        self.staging = dict(stage='STAGED_NOT_LAUNCHED_NOT_READY_NOT_DEPLOYED',native_launch_count=0,
            SOURCE_READY=False,availability_proven=False,training_eligible=False,
            private_manifest=dict(engine=layout['engine'],user_data=layout['user_data'],scar=layout['scar'],
                authorization=layout['authorization'],scar_sha256='b'*64,battle_sha256='b'*64),private_mutable_files=files)

    def rejects(self, staging=None, bundle=None):
        with self.assertRaises(ValueError): prepare_backend_plan(bundle or self.bundle, staging or self.staging)

    def test_explicit_private_channel_and_no_launch_claim(self):
        p = prepare_backend_plan(self.bundle,self.staging)
        self.assertEqual(p['channel_configuration']['ack_path'],self.bundle['paths']['ack'])
        self.assertFalse(p['availability_proven'])
        self.assertFalse(p['current_OS_identity_or_isolation_authenticated_by_plan'])
        self.assertEqual(p['native_launch_count'],0)
        self.assertFalse(p['lifetime']['production_orders_allowed'])
        self.assertEqual(p['lifetime']['max_callback_queries'],3)

    def test_failed_stage_never_resumed(self):
        s=copy.deepcopy(self.staging);s['stage']='FAILED_NO_NATIVE_LAUNCH';self.rejects(staging=s)

    def test_prior_native_lifetime_not_reused(self):
        s=copy.deepcopy(self.staging);s['native_launch_count']=1;self.rejects(staging=s)

    def test_path_alias_to_current_lane_rejected(self):
        s=copy.deepcopy(self.staging);s['private_manifest']['engine']='F:/Programs/Promoter_Game_training/coh2training/fresh_start_20261006_trial/instances/lane_00/engine';self.rejects(staging=s)

    def test_FileID_alias_rejected(self):
        s=copy.deepcopy(self.staging);s['private_mutable_files'][1]['file']['file_id']='0';self.rejects(staging=s)

    def test_mutable_hardlink_rejected(self):
        s=copy.deepcopy(self.staging);s['private_mutable_files'][0]['file']['links']=2;self.rejects(staging=s)

    def test_missing_or_repeated_receipt_rejected(self):
        for f in (self.staging['private_mutable_files'][:-1],self.staging['private_mutable_files'][:-1]+[self.staging['private_mutable_files'][0]]):
            s=copy.deepcopy(self.staging);s['private_mutable_files']=copy.deepcopy(f);self.rejects(staging=s)

    def test_serialized_sha_not_raw_source_sha(self):
        s=copy.deepcopy(self.staging);s['private_manifest']['scar_sha256']='e'*64;self.rejects(staging=s)

    def test_request_two_actual_controlled_slots(self):
        p=prepare_backend_plan(self.bundle,self.staging)
        slots=p['request']['slots']
        self.assertTrue(slots[0]['human_control_enabled'])
        self.assertEqual(slots[1]['difficulty'],'easy')
        self.assertTrue(all(s['kind']=='empty' for s in slots[2:]))
        self.assertFalse(p['request']['actual_roles_verified'])

    def test_no_asserted_READY_or_learning(self):
        for key in ('SOURCE_READY','training_eligible','availability_proven'):
            s=copy.deepcopy(self.staging);s[key]=True;self.rejects(staging=s)


if __name__ == '__main__': unittest.main()
