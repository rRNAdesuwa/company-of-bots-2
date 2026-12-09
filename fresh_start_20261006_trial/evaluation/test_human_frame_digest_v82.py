import copy
import unittest
from unittest.mock import patch

from .human_frame_digest_v82 import FrameDigestContext, frame_digest
from .human_native_facts_v68 import NativeFactSource


class FrameDigestIntegrityTests(unittest.TestCase):
    def test_context_requires_same_owned_object_and_expires(self):
        frame = {'nodes': [{'value': 1.0}]}
        context = FrameDigestContext(frame)
        with self.assertRaises(ValueError):
            frame_digest(frame, context)
        with context:
            self.assertEqual(frame_digest(frame, context), frame_digest(frame))
            with self.assertRaises(ValueError):
                frame_digest(copy.deepcopy(frame), context)
        with self.assertRaises(ValueError):
            frame_digest(frame, context)
        with self.assertRaises(ValueError):
            context.__enter__()

    def test_exit_checks_canonical_types_not_python_equality(self):
        for before, after in ((True, 1), (1.0, 1), (-0.0, 0.0)):
            with self.subTest(before=repr(before), after=repr(after)):
                frame = {'value': before}
                with self.assertRaisesRegex(ValueError, 'mutated'):
                    with FrameDigestContext(frame) as context:
                        frame_digest(frame, context)
                        frame['value'] = after

    def test_standalone_default_rehashes_every_call(self):
        frame = {'nodes': []}
        prior = frame_digest(frame)
        frame['unrelated_metadata'] = 'changed'
        self.assertNotEqual(frame_digest(frame), prior)
        with self.assertRaisesRegex(ValueError, 'unrecognized'):
            frame_digest(frame, prior)

    def test_failed_helper_expires_context_without_swallowing_error(self):
        frame = {'nodes': []}
        context = FrameDigestContext(frame)
        with self.assertRaisesRegex(RuntimeError, 'mapper failed'):
            with context:
                raise RuntimeError('mapper failed')
        with self.assertRaises(ValueError):
            frame_digest(frame, context)

    def test_constructor_mutation_prevents_source_return_and_preserves_caller(self):
        original = {'nodes': [{'value': True}]}
        retained = []
        def mutate(source, frame, correlation, **kwargs):
            retained.append(kwargs['_frame_context'])
            frame['nodes'][0]['value'] = 1
        with patch.object(NativeFactSource, '_initialize_owned_frame', mutate):
            with self.assertRaisesRegex(ValueError, 'mutated'):
                NativeFactSource(original, {}, episode='e', observer=1)
        self.assertIs(original['nodes'][0]['value'], True)
        with self.assertRaises(ValueError):
            frame_digest(original, retained[0])

    def test_constructor_uses_private_clone_despite_caller_mutation(self):
        original = {'nodes': [{'value': True}]}
        def initialize(source, frame, correlation, **kwargs):
            original['nodes'][0]['value'] = False
            source.frame = frame
            source.frame_sha256 = frame_digest(frame, kwargs['_frame_context'])
        with patch.object(NativeFactSource, '_initialize_owned_frame', initialize):
            source = NativeFactSource(original, {}, episode='e', observer=1)
        self.assertIs(source.frame['nodes'][0]['value'], True)
        self.assertIs(original['nodes'][0]['value'], False)
        self.assertEqual(source.frame_sha256, frame_digest(source.frame))
        self.assertNotEqual(source.frame_sha256, frame_digest(original))
