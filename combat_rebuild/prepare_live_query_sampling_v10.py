from pathlib import Path

root = Path(__file__).parent
gate = (root / "runtime_sampling_gate_v8.py").read_text(encoding="utf8")
gate = gate.replace("def validate(training, *, temperature=None, actor_temperature=None, seed=None):",
                    "def validate(training, *, temperature=None, actor_temperature=None, seed=None,"
                    " query_temperature=1., query_seed=20261020):")
gate = gate.replace("RUNTIME_POLICY_AUDIT.json", "QUERY_SAMPLED_POLICY_AUDIT.json")
gate = gate.replace("audit_runtime_sampling_v7.py", "audit_query_sampling_v8.py")
gate = gate.replace('    assert audit["completed"] and audit["bounded_diagnostic_only"]',
                    '    assert audit["completed"] and audit["bounded_diagnostic_only"]\n'
                    '    assert audit["query_sampling_candidate"]\n'
                    '    assert audit["query_temperature"] == query_temperature\n'
                    '    assert audit["query_sampling_seed"] == query_seed')
gate = gate.replace('"emitted_action_families": audit["emitted_action_families"],',
                    '"emitted_action_families": audit["emitted_action_families"],\n'
                    '            "query_temperature": audit["query_temperature"],'
                    '"query_sampling_seed": audit["query_sampling_seed"],')
runtime = (root / "live_diagnostic_information_v9.py").read_text(encoding="utf8")
runtime = runtime.replace("runtime_sampling_gate_v8", "runtime_sampling_gate_v9")
runtime = runtime.replace("from .information_selector_v6 import", "from .information_selector_v7 import")
runtime = runtime.replace("verify_parameter_separation(selector,model)",
                          "selector.configure_sampling(temperature=1.,seed=20261020)\n"
                          "    verify_parameter_separation(selector,model)", 1)
runtime = runtime.replace("actor_temperature=options.actor_temperature,seed=options.seed)",
                          "actor_temperature=options.actor_temperature,seed=options.seed,"
                          "query_temperature=options.query_temperature,query_seed=options.query_seed)", 1)
runtime = runtime.replace("audited_sampled_query_bounded_model_easy_diagnostic_v9",
                          "audited_dual_sampled_query_bounded_model_easy_diagnostic_v10")
runtime = runtime.replace("inference_actor_selected_by_model=True,",
                          "query_temperature=options.query_temperature,query_sampling_seed=options.query_seed,"
                          "inference_actor_selected_by_model=True,")
runtime = runtime.replace("    run(p.parse_args())",
                          "    p.add_argument('--query-temperature',type=float,default=1.);"
                          "p.add_argument('--query-seed',type=int,default=20261020)\n"
                          "    run(p.parse_args())")
for name, value in (("runtime_sampling_gate_v9.py", gate),
                    ("live_diagnostic_information_v10.py", runtime)):
    target = root / name
    assert not target.exists()
    compile(value, str(target), "exec")
    target.write_text(value, encoding="utf8")
    print(target)
