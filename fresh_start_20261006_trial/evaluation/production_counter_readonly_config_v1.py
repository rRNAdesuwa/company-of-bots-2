"""Pure private diagnostic config transform; formal trial renderer unchanged."""
from .production_cost_diagnostic_receipt_v4 import require


def render_counter_readonly_config(base_lua, *, trial_renderer):
    source = trial_renderer(base_lua)
    old = 'config.read_only_observer = false\n'
    require(type(source) is str and source.count(old) == 1 and
            source.endswith('return config\n'), 'exact original trial config contract required')
    # One explicit private replacement before publication, never a write to
    # formal config or a change to renderer/module globals or role selection.
    result = source.replace(old, 'config.read_only_observer = true\n', 1)
    require(old not in result, 'private diagnostic must be read-only')
    return result
