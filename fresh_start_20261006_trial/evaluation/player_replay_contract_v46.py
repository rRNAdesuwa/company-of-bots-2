"""Exact causal UI/RGB/OCR replay contract shared by transport and certifier."""
TRUE_FLAGS=('all_actual_semantic_pixel_contexts_recomputed','all_actual_screen_text_independently_recognized',
    'all_canonical_input_arrays_byte_identical','all_live_source_logprobs_match',
    'full_source_pin_closure_verified','all_observations_sampling_RNG_byte_identical',
    'all_issued_UI_steps_bound_to_consumed_frames','all_actual_postdwell_frames_verified',
    'every_rejected_previous_frame_independently_excluded','causal_cutoff_not_relaxed')

def validate_replay_contract(replay):
    assert replay['schema']=='complete_per_decision_normal_UI_readback_replay_v43'
    assert replay['status']=='PASS'
    assert replay['training_eligible'] is False and replay['optimizer_steps_executed']==0
    for flag in TRUE_FLAGS:assert replay[flag] is True,flag
    for flag in ('attention_fastpath_enabled','continuous_video_coverage','all_player_visible_information_certified','all_selectable_UI_certified'):
        assert replay[flag] is False,flag
    assert replay['missing_observations']==replay['missing_journal_observation_frames']==0
    assert type(replay['observations']) is int and replay['observations']>=2
    assert type(replay['decisions']) is int and replay['decisions']>=1
    assert replay['decisions']+replay['waits']==replay['observations']
    assert replay['log_probability_max_error']==replay['value_max_error']==0
    assert replay['UI_buttons_or_build_ability_commands_sent']==0
    assert replay['RGB_channels_roundtrip']==replay['observations']*2560*1440*3
    assert replay['screen_text_worker_cleanup']['normal_close'] is True
    assert replay['screen_text_worker_cleanup']['returncode']==0
    return True
