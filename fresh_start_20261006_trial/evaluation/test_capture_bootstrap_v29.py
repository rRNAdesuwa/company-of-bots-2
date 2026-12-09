import unittest
from .player_capture_bootstrap_v29 import wrap_loader

class BootstrapCapture(unittest.TestCase):
    def test_exact_capture_rewrite_preserves_other_commands(self):
        sent=[];guards=[];receipts=[]
        commands=[dict(cmd='session_bootstrap',loader_rva=123),dict(cmd='capture',enabled=False),
            dict(cmd='suppress_present',enabled=True),dict(cmd='speed',value=16)]
        def loader(pid,*,send_command):
            for command in commands:send_command(pid,command)
            return 'original-result'
        actual=wrap_loader(loader,guards.append,receipts.append)(42,send_command=lambda pid,c:sent.append((pid,c)))
        self.assertEqual(actual,'original-result');self.assertEqual(guards,[42])
        self.assertEqual(sent,[ (42,dict(c,enabled=True) if c['cmd']=='capture' else c) for c in commands])
        self.assertFalse(commands[1]['enabled']);self.assertEqual(len(receipts),1)
        self.assertFalse(receipts[0]['simulation_command_changed'])

    def test_identity_failure_and_unknown_capture_shape_fail_closed(self):
        sent=[]
        def loader(pid,*,send_command):send_command(pid,dict(cmd='capture',enabled=False))
        def reject(pid):raise ValueError('wrong owned process')
        with self.assertRaisesRegex(ValueError,'wrong owned process'):
            wrap_loader(loader,reject,lambda v:None)(99,send_command=lambda p,c:sent.append(c))
        self.assertEqual(sent,[])
        def modified(pid,*,send_command):send_command(pid,dict(cmd='capture',enabled=False,prepare_only=True))
        with self.assertRaisesRegex(ValueError,'unreviewed bootstrap capture'):
            wrap_loader(modified,lambda p:None,lambda v:None)(42,send_command=lambda p,c:sent.append(c))
        self.assertEqual(sent,[])

if __name__=='__main__':unittest.main()
