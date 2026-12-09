"""Wait for a genuinely post-dwell frame; never admit a rejected predecessor."""
import time


def read_after_UI(reader,step,*,started_at,timeout=2,max_age_seconds=3):
    cutoff=step['render_not_before_unix_ns']
    assert type(cutoff) is int and cutoff>=step['issued_at_unix_ns']+550000000
    assert 0<timeout<=2
    end=time.monotonic()+timeout;rejections=[]
    while True:
        try:
            rgb,binding=reader.read(not_before_unix=started_at,not_before_unix_ns=cutoff,max_age_seconds=max_age_seconds)
        except ValueError:
            rejected=reader.last_rejection or {}
            # Only the ordinary wait-for-next-render condition is retryable.
            # Torn, malformed, future-clock and stale frames remain failures.
            if (rejected.get('reason')!='before_causal_cutoff' or
                rejected.get('admitted_to_neural_input') is not False or
                rejected.get('not_before_unix_ns')!=cutoff or
                not 0<=rejected.get('age_seconds',-1)<=max_age_seconds or
                not rejected.get('captured_at_unix_ns',cutoff)<cutoff):raise
            rejections.append(dict(rejected))
            if time.monotonic()>=end:raise ValueError('no actual post-dwell player frame before UI observation deadline')
            time.sleep(.005);continue
        assert binding['captured_at_unix_ns']>=cutoff
        binding['normal_UI_readback']=step
        binding['causal_UI_wait_receipt']=dict(rejected_previous_frames=rejections,
            rejected_frames_admitted=False,causal_cutoff_unix_ns=cutoff,actual_postdwell_frame_verified=True)
        return rgb,binding
