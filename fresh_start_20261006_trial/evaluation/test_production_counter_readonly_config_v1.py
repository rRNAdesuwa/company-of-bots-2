"""Actual retained renderer regression; no native/process/config writes."""
import importlib.util
from pathlib import Path
import unittest
from .production_counter_readonly_config_v1 import render_counter_readonly_config


class PrivateReadonlyConfigTests(unittest.TestCase):
    def renderer(self):
        path=Path(__file__).resolve().parents[1]/'scar/render_trial_config.py'
        spec=importlib.util.spec_from_file_location('private_config_actual_original_renderer',path)
        module=importlib.util.module_from_spec(spec);spec.loader.exec_module(module)
        return module.render_trial_session_config_lua

    def test_actual_trial_renderer_only_private_readonly_field_changes(self):
        original=self.renderer();base='return { token="fixture-token", read_only_observer=true }'
        before=original(base);after=render_counter_readonly_config(base,trial_renderer=original)
        self.assertEqual(after,before.replace('config.read_only_observer = false\n','config.read_only_observer = true\n',1))
        self.assertIn('config.trial_resource_owner_mode = "trial_model_controlled"',after)
        self.assertEqual(original(base),before)

    def test_unknown_or_duplicate_trial_renderer_contract_refused(self):
        for value in ('return config\n','config.read_only_observer = false\n'*2+'return config\n'):
            with self.assertRaises(ValueError):render_counter_readonly_config('fixture',trial_renderer=lambda base:value)
