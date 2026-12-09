import json
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch
from .view_dispatch_wait_20261025 import dispatch


class Checks(unittest.TestCase):
    def run_case(self, results):
        temp=tempfile.TemporaryDirectory();self.addCleanup(temp.cleanup)
        output=Path(temp.name);(output/'native_logs').mkdir()
        sent=[];frames=[];records=[]
        def frame(**kw):
            frames.append(kw['after_sequence'])
            return {'sequence':max(1,kw['after_sequence']+1)}
        capture=SimpleNamespace(output=output,pid=13,sample=lambda _: {},frame=frame,
            record=lambda *args:records.append(args),bound={'session':object(),
            'adapter':SimpleNamespace(configuration=SimpleNamespace(control_pipe_prefix='test'))})
        def build(f):return {'source_sequence':f['sequence'],'control_receipt_token':str(len(sent))}
        def send(session,path,request,prefix):
            index=len(sent);sent.append(request)
            native=dict(schema='normal_live_ui_request_result_v88',pid=13,
                token=request['control_receipt_token'],requested_source_sequence=request['source_sequence'],
                pre_action_sequence=request['source_sequence']+1,action='switch_live_player',
                dispatch_attempted=False,native_fault=False,invoked=False,applied=False,
                reason='request_expired_or_source_stale')
            native.update(results[index]);(output/'native_logs/LIVE_UI_REQUESTS_V88.jsonl').write_text(json.dumps(native)+'\n')
            return {'queued':True}
        return lambda:dispatch(capture,build,send),sent,frames,records

    def test_expired_not_invoked_uses_new_frame_then_verified_result(self):
        run,sent,frames,records=self.run_case([{},dict(invoked=True,dispatch_attempted=True,reason='returned')])
        result=run();self.assertTrue(result[-1]['invoked']);self.assertEqual(len(sent),2)
        self.assertEqual(frames,[-1,2]);self.assertEqual(len(records),2)

    def test_attempted_or_faulted_or_wrong_identity_never_retried(self):
        for changed in [dict(dispatch_attempted=True),dict(native_fault=True),dict(pid=14),dict(reason='one_shot_already_used'),dict(requested_source_sequence=999)]:
            with self.subTest(changed=changed):
                run,sent,_,_=self.run_case([changed])
                with self.assertRaisesRegex(ValueError,'dispatch failed'):run()
                self.assertEqual(len(sent),1)

    def test_three_rejections_still_fail(self):
        run,sent,_,_=self.run_case([{}, {}, {}])
        with self.assertRaises(ValueError):run()
        self.assertEqual(len(sent),3)

    def test_missing_completion_never_redispatched(self):
        run,sent,_,_=self.run_case([{}])
        with patch('combat_rebuild.view_dispatch_wait_20261025.time.monotonic',side_effect=[0,31]):
            with self.assertRaises(ValueError):run()
        self.assertEqual(len(sent),1)

if __name__=='__main__':unittest.main()
