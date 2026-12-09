from pathlib import Path

root = Path(__file__).parent
audit = (root / "audit_query_sampling_v8.py").read_text(encoding="utf8")
audit = audit.replace("evaluate_information_v7", "evaluate_information_v8")
audit = audit.replace("QUERY_SAMPLED_POLICY_AUDIT", "TEMPORAL_POLICY_AUDIT")
audit = audit.replace("query_sampling_candidate=True,", "query_sampling_candidate=True,query_handler_version=3,")
gate = (root / "runtime_sampling_gate_v9.py").read_text(encoding="utf8")
gate = gate.replace("QUERY_SAMPLED_POLICY_AUDIT", "TEMPORAL_POLICY_AUDIT")
gate = gate.replace("audit_query_sampling_v8.py", "audit_temporal_sampling_v9.py")
gate = gate.replace('    assert audit["query_sampling_candidate"]',
                    '    assert audit["query_sampling_candidate"]\n    assert audit["query_handler_version"] == 3')
runtime = (root / "live_diagnostic_information_v10.py").read_text(encoding="utf8")
runtime = runtime.replace("query_online_v3", "query_online_v5")
runtime = runtime.replace("runtime_sampling_gate_v9", "runtime_sampling_gate_v10")
runtime = runtime.replace("audited_dual_sampled_query_bounded_model_easy_diagnostic_v10",
                          "stable_menu_identity_sampled_model_easy_diagnostic_v11")
for name, text in (("audit_temporal_sampling_v9.py", audit), ("runtime_sampling_gate_v10.py", gate),
                   ("live_diagnostic_information_v11.py", runtime)):
    path = root / name
    assert not path.exists()
    compile(text, str(path), "exec")
    path.write_text(text, encoding="utf8")
    print(path)
