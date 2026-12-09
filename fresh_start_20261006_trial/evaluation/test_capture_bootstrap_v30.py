import unittest
from types import MethodType
from .player_capture_bootstrap_v30 import clone_with_globals
from .test_capture_bootstrap_v29 import BootstrapCapture


def request_scripted_session(value):
    return ('original', value)


class Adapter:
    def bootstrap(self, value=3, *, minimum_mtime=None, maximum_status_sequence=None):
        return request_scripted_session((value, minimum_mtime, maximum_status_sequence))


class BootstrapDefaults(unittest.TestCase):
    def test_instance_clone_preserves_optional_keyword_defaults_and_other_instances(self):
        first, second = Adapter(), Adapter()
        original = first.bootstrap.__func__
        cloned = clone_with_globals(original, request_scripted_session=lambda v: ('private', v))
        first.bootstrap = MethodType(cloned, first)
        self.assertEqual(first.bootstrap(), ('private', (3, None, None)))
        self.assertEqual(first.bootstrap(7, minimum_mtime=10, maximum_status_sequence=20),
                         ('private', (7, 10, 20)))
        self.assertEqual(second.bootstrap(), ('original', (3, None, None)))
        self.assertEqual(original.__kwdefaults__, dict(minimum_mtime=None, maximum_status_sequence=None))
        cloned.__kwdefaults__['minimum_mtime'] = 99
        self.assertIsNone(original.__kwdefaults__['minimum_mtime'])


if __name__ == '__main__':
    unittest.main()
