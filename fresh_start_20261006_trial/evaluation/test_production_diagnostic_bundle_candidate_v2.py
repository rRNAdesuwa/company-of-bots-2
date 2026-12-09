import unittest
from evaluation.production_diagnostic_bundle_candidate_v2 import (
    GAME_ALIAS, ORDER, compile_bundle, private_layout, sha,
)


class BundleTests(unittest.TestCase):
    def setUp(self):
        self.ident = 'a'*32
        base = ('PROMOTER_CAPABILITY_COMMAND_PATH = "'+GAME_ALIAS+'promoter_capability_runtime/command.txt"\n'
                'PROMOTER_CAPABILITY_SESSION_CONFIG_PATH = "'+GAME_ALIAS+'promoter_capability_runtime/session_config.lua"\n')
        self.payloads = {key: ('-- fixture '+key).encode() for key in ORDER}
        self.payloads['controlled_base'] = base.encode()
        self.pins = {key: sha(raw) for key, raw in self.payloads.items()}

    def compile(self, **kw):
        args = dict(diagnostic_id=self.ident, blueprints=['t34_76_squad_mp'],
                    payloads=self.payloads, expected_pins=self.pins)
        args.update(kw)
        return compile_bundle(**args)

    def test_private_namespace(self):
        paths = private_layout(self.ident)
        self.assertTrue(all('/production_diagnostics/diag_'+self.ident+'/' in p or p.endswith('diag_'+self.ident) for p in paths.values()))
        self.assertNotEqual(paths['ack'], paths['command'])
        self.assertTrue(paths['ack'].startswith(paths['user_data']+'/'))
        self.assertTrue(paths['command'].startswith(paths['engine']+'/'))

    def test_two_ids_disjoint(self):
        self.assertTrue(set(private_layout(self.ident).values()).isdisjoint(private_layout('b'*32).values()))

    def test_bad_namespace(self):
        for ident in ('../lane_00', 'A'*32, 'a'*31, 'a'*32+'/x', True):
            with self.assertRaises(ValueError): private_layout(ident)

    def test_only_planned_engine_alias(self):
        scar, manifest = self.compile()
        self.assertNotIn(GAME_ALIAS.encode(), scar)
        self.assertIn(manifest['paths']['command'].encode(), scar)
        self.assertEqual(sha(scar), manifest['combined_scar_sha256'])
        self.assertIn(manifest['diagnostic_sources_sha256'].encode(), scar)

    def test_no_availability_or_launch_proof(self):
        _, m = self.compile()
        for key in ('actual_engine_staged', 'actual_native_query', 'OS_isolation_verified', 'production_availability_proven', 'training_eligible'):
            self.assertIs(m[key], False)
        self.assertEqual(m['availability_mask'], 'UNAVAILABLE')
        self.assertFalse(m['channel_requirements']['distinct_pipe_prefix_verified'])

    def test_blueprint_injection_and_duplicate(self):
        for bps in ([], ['t34','t34'], ['x"});bad()'], ['../x'], ['x']*9, [True]):
            with self.assertRaises(ValueError): self.compile(blueprints=bps)

    def test_changed_source_pin(self):
        changed = dict(self.payloads, cost_probe=b'changed')
        with self.assertRaises(ValueError): self.compile(payloads=changed)

    def test_missing_or_extra_source(self):
        for p in ({k:v for k,v in self.payloads.items() if k!='cost_probe'}, dict(self.payloads, extra=b'')):
            with self.assertRaises(ValueError): self.compile(payloads=p)

    def test_unknown_path_alias(self):
        p = dict(self.payloads, controlled_base=self.payloads['controlled_base']+GAME_ALIAS.encode())
        with self.assertRaises(ValueError): self.compile(payloads=p, expected_pins={k:sha(v) for k,v in p.items()})

    def test_changed_channel_assignment(self):
        p = dict(self.payloads, controlled_base=self.payloads['controlled_base'].replace(b'command.txt', b'changed.txt'))
        with self.assertRaises(ValueError): self.compile(payloads=p, expected_pins={k:sha(v) for k,v in p.items()})

    def test_source_order_and_determinism(self):
        a, ma = self.compile()
        b, mb = self.compile(payloads=dict(reversed(list(self.payloads.items()))))
        self.assertEqual((a,ma), (b,mb))
        positions = [a.index(('fixture '+k).encode()) for k in ORDER[1:]]
        self.assertEqual(positions, sorted(positions))

    def test_source_size_bound(self):
        p = dict(self.payloads, cost_probe=b'a'*(2*1024*1024+1))
        with self.assertRaises(ValueError): self.compile(payloads=p, expected_pins={k:sha(v) for k,v in p.items()})

    def test_mixed_newlines_have_explicit_staging_hash(self):
        p = dict(self.payloads, controlled_base=self.payloads['controlled_base'].replace(b'\n', b'\r\n'))
        scar, manifest = self.compile(payloads=p, expected_pins={k:sha(v) for k,v in p.items()})
        self.assertNotIn(b'\r', scar)
        staged = scar.decode().replace('\n', '\r\n').encode()
        self.assertEqual(sha(staged), manifest['staged_scar_sha256'])
        self.assertNotEqual(sha(scar), manifest['staged_scar_sha256'])

    def test_raw_source_pins_still_bind_original_newlines(self):
        p = dict(self.payloads, controlled_base=self.payloads['controlled_base'].replace(b'\n', b'\r\n'))
        with self.assertRaises(ValueError): self.compile(payloads=p)


if __name__ == '__main__': unittest.main()
