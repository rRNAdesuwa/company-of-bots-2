"""Prepare one fixed-seed query sampling candidate, not a seed search."""
from pathlib import Path

root = Path(__file__).parent
source = (root / "audit_runtime_sampling_v7.py").read_text(encoding="utf8")
source = source.replace("from .information_selector_v6 import", "from .information_selector_v7 import")
source = source.replace("selector.load_state_dict(state['information'])",
                        "selector.load_state_dict(state['information']);selector.configure_sampling(temperature=1.,seed=20261020)")
source = source.replace("RUNTIME_POLICY_AUDIT", "QUERY_SAMPLED_POLICY_AUDIT")
source = source.replace("independent_query_model=True,", 
                        "independent_query_model=True,query_temperature=1.,query_sampling_seed=20261020,query_sampling_candidate=True,")
target = root / "audit_query_sampling_v8.py"
assert not target.exists()
compile(source, str(target), "exec")
target.write_text(source, encoding="utf8")
print(target)
