"""Offline isolation tests; no game, staging or command is executed."""
from pathlib import Path
from types import SimpleNamespace
import tempfile
import unittest
from . import production_diagnostic_isolation_v1 as isolation
from . import trial_backend_cost_diagnostic_v1 as backend

class IsolationTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.data = Path(self.tmp.name)
        self.ident = "1"*32
        self.output = self.data/"diagnostics/production_cost_native_v1"/self.ident/"run"
    def paths(self, **changes):
        return isolation.diagnostic_paths(changes.pop("identifier",self.ident),
            changes.pop("output",self.output),data=self.data,**changes)
    def config(self, paths):
        return SimpleNamespace(user_data_root=paths["user"],
            policy_path=paths["instance"]/"authorization.json",
            session_scar_path=paths["instance"]/"battle_observer.scar")
    def test_no_writes_and_separate_private_paths(self):
        paths=self.paths()
        self.assertFalse(paths["root"].exists())
        self.assertFalse(paths["instance"].is_relative_to(self.data/"instances"))
        self.assertTrue(paths["command"].is_relative_to(paths["engine"]))
        self.assertTrue(paths["ack"].is_relative_to(paths["user"]))
    def test_canonical_lane_rejected_before_io(self):
        for dest in (self.data/"instances/lane_00",self.data/"instances/lane_07/run"):
            with self.subTest(dest=dest),self.assertRaises(ValueError):self.paths(output=dest)
    def test_identifier_not_valid_uuid(self):
        for ident in ("", "lane_00", "../"+"1"*32, "A"*32, "1"*31, 123):
            with self.subTest(ident=ident),self.assertRaises(ValueError):self.paths(identifier=ident)
    def test_foreign_run_rejected(self):
        with self.assertRaises(ValueError):self.paths(output=self.output.parent/"other")
    def test_existing_instance_even_empty_is_not_reused(self):
        p=self.paths();p["instance"].mkdir(parents=True)
        with self.assertRaisesRegex(ValueError,"cannot be reused"):self.paths()
    def test_nonempty_output_rejected(self):
        self.output.mkdir(parents=True);(self.output/"receipt").write_text("old")
        with self.assertRaisesRegex(ValueError,"not fresh"):self.paths()
    def test_existing_empty_output_permitted(self):
        self.output.mkdir(parents=True)
        self.assertEqual(self.paths()["run"],self.output)
    def test_symlink_ancestor_fails_closed(self):
        target=self.data/"other";target.mkdir()
        diagnostic=self.data/"diagnostics"
        try:diagnostic.symlink_to(target,target_is_directory=True)
        except OSError:self.skipTest("OS symlink privilege not available; no synthetic claim")
        with self.assertRaisesRegex(ValueError,"reparse/symlink"):self.paths()
    def test_private_staged_configuration_only(self):
        paths=self.paths();receipt=isolation.verify_staged_paths(paths,self.config(paths))
        self.assertTrue(receipt["default_global_ack_forbidden"])
        self.assertFalse(receipt["training_eligible"])
        self.assertFalse(receipt["production_availability_proven"])
    def test_any_staged_configuration_alias_rejected(self):
        paths=self.paths()
        for key in ("user_data_root","policy_path","session_scar_path"):
            conf=self.config(paths);setattr(conf,key,self.data/"instances/lane_00")
            with self.subTest(key=key),self.assertRaises(ValueError):
                isolation.verify_staged_paths(paths,conf)
    def test_source_sha_required_before_staging(self):
        for value in ("", "a"*63, "A"*64, None, 10):
            with self.subTest(value=value),self.assertRaises(ValueError):
                backend.make_backend(self.ident,self.output,source_sha256=value)
    def test_invalid_id_refused_before_native_imports(self):
        with self.assertRaises(ValueError):
            backend.make_backend("lane_00",self.output,source_sha256="a"*64)
if __name__ == "__main__":
    unittest.main()

