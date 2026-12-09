"""V65 fact contract with independently proven empty/not-applicable domains.

An empty native provider or a new episode's empty observation history does not
need a fabricated feature. Missing capture still remains incomplete. This does
not by itself release a policy: formal training also needs native collection,
learning integration and source-pin checks outside observation admission.
"""
from __future__ import annotations
import copy

from .human_accessible_input_v65 import REQUIRED_DOMAINS, admit as _admit_v65, require

EMPTY_PROOFS = {'native_complete_empty_provider_v69', 'episode_history_empty_v69'}
NOT_APPLICABLE_PROOFS = {'game_mode_not_applicable_v69', 'episode_history_empty_v69'}


def admit(snapshot, *, episode, observer, decision_time, verify_evidence):
    """Same API/fact validation as V65; no dummy facts or permissive fallback."""
    require(callable(verify_evidence), 'independent evidence verifier required')
    coverage = snapshot.get('coverage', {})
    require(set(coverage) == set(REQUIRED_DOMAINS), 'coverage domains omitted')
    # Reuse every strict scalar/source/time/access check while handling domain
    # coverage separately. The verifier still receives the original snapshot.
    validation = copy.copy(snapshot)
    validation['coverage'] = {d: dict(status='incomplete', missing_fields=['checked_by_v69'], evidence=None)
                              for d in REQUIRED_DOMAINS}
    facts, receipt = _admit_v65(validation, episode=episode, observer=observer, decision_time=decision_time,
                               verify_evidence=lambda fact, _: verify_evidence(fact, snapshot))
    counts = receipt['domain_counts']; missing = []; empty = []; not_applicable = []; statuses = {}
    for domain in REQUIRED_DOMAINS:
        item = coverage[domain]
        require(set(item) == {'status', 'missing_fields', 'evidence'}, 'coverage fields')
        status = item['status']; statuses[domain] = status
        require(status in ('verified', 'verified_empty', 'not_applicable', 'unavailable', 'incomplete'), 'coverage status')
        require(isinstance(item['missing_fields'], list), 'missing fields must be explicit')
        if status in ('unavailable', 'incomplete'):
            missing.append(domain)
            continue
        require(not item['missing_fields'], 'certified domain still lists missing fields')
        if status == 'verified':
            require(counts[domain] > 0, 'empty domain needs verified_empty evidence')
        else:
            require(counts[domain] == 0, 'nonempty domain cannot be certified empty/not-applicable')
            proof = item['evidence']
            require(isinstance(proof, dict), 'structured native empty/applicability evidence required')
            allowed = EMPTY_PROOFS if status == 'verified_empty' else NOT_APPLICABLE_PROOFS
            require(proof.get('kind') in allowed, 'empty/applicability proof kind')
            require(proof.get('episode') == episode and proof.get('observer') == observer,
                    'empty/applicability proof episode/owner mismatch')
            if status == 'verified_empty':
                empty.append(domain)
            else:
                not_applicable.append(domain)
        require(verify_evidence({'coverage_domain': domain, **item}, snapshot) is True,
                'native domain completeness/empty/applicability evidence unverified')
    receipt.update(admission_schema='human_accessible_admission_v69', missing_domains=missing,
                   verified_empty_domains=empty, not_applicable_domains=not_applicable,
                   coverage_statuses=statuses, input_complete=not missing,
                   formal_training_allowed=False,
                   native_evidence_and_learning_integration_still_required=True)
    return facts, receipt
