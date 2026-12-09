"""Unreleased front door: V65 evidence contract plus exact V66 transport.

Native/UI admission and completeness use the unchanged independent-verifier
contract. No boolean receipt or successful transport grants SOURCE_READY or
formal learning eligibility. The old V65 compiler is retained for audit.
"""
from .human_accessible_input_v65 import SCHEMA, REQUIRED_DOMAINS, admit
from .human_accessible_exact_tokens_v66 import compile_exact_facts, decode_exact_facts


def compile_facts(facts):
    domains, receipt = compile_exact_facts(facts)
    # Preserve the candidate caller's receipt accessors, while binding the
    # different byte protocol and full per-object packet metadata explicitly.
    receipt['token_counts'] = {name: row['tokens'] for name, row in receipt['domains'].items()}
    receipt['subject_bindings'] = {name: row['subject_bindings'] for name, row in receipt['domains'].items()}
    return domains, receipt


def prepare(snapshot, *, episode, observer, decision_time, verify_evidence):
    facts, admission = admit(snapshot, episode=episode, observer=observer,
        decision_time=decision_time, verify_evidence=verify_evidence)
    domains, transport = compile_facts(facts)
    return domains, dict(admission=admission, transport=transport,
        source_ready=False, production_connected=False, formal_training_allowed=False)
