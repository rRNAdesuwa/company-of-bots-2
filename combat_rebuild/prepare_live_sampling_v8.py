"""Create the next immutable diagnostic entry; no runtime is started here."""
from pathlib import Path


root = Path(__file__).parent
source = (root / "live_diagnostic_information_v4.py").read_text(encoding="utf8")
start = source.index("    # This gate allows one bounded failure-analysis run")
end = source.index("    best=result['checkpoint'];", start)
source = source[:start] + "    sampling_evidence=validate_sampling_audit(training)\n" + source[end:]
source = source.replace("from .compact import W,O,canonical,encode,sha,write_json",
                        "from .compact import W,O,canonical,encode,sha,write_json\n"
                        "from .runtime_sampling_gate_v8 import validate as validate_sampling_audit")
source = source.replace("    output=Path(options.output);", 
                        "    sampling_evidence=validate_sampling_audit(options.training,temperature=options.temperature,"
                        "actor_temperature=options.actor_temperature,seed=options.seed)\n"
                        "    output=Path(options.output);", 1)
source = source.replace("schema='current_query_bounded_model_easy_diagnostic_v3'",
                        "schema='audited_sampled_query_bounded_model_easy_diagnostic_v8',sampling_audit=sampling_evidence")
source = source.replace("default=20261019", "default=20261020")
target = root / "live_diagnostic_information_v8.py"
assert not target.exists()
compile(source, str(target), "exec")
target.write_text(source, encoding="utf8")
print(target)
