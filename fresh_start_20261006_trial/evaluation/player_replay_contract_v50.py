"""Strict successor replay gate; pixel/private/predecessor proofs cannot pass."""
def validate_replay_contract(value):
    assert value['schema']=='complete_per_decision_render_semantic_replay_v50' and value['status']=='PASS'
    for name in ('all_actual_render_admissions_and_contexts_recomputed','no_RGB_or_OCR',
        'binding_cycle_complete_required','all_canonical_input_arrays_byte_identical',
        'all_live_source_logprobs_match','full_source_pin_closure_verified',
        'all_observations_sampling_RNG_byte_identical','SE_recomputed_from_pre_SE_cache',
        'all_issued_UI_steps_bound_to_consumed_frames','all_actual_postdwell_frames_verified',
        'causal_cutoff_not_relaxed'):
        assert value[name] is True,name
    assert value['attention_fastpath_enabled'] is False
    assert value['missing_observations']==value['missing_journal_observation_frames']==0
    assert value['observations']==value['decisions']+value['waits']>0
    assert value['optimizer_steps_executed']==0 and value['training_eligible'] is False
    assert value['continuous_video_coverage'] is False
    return True
