"""Trial-only channel and sampler adaptation; production v4 globals are untouched."""
from __future__ import annotations

from types import FunctionType

from .collection_resources_v84 import parse_auxiliary, parse_fields, validate_binding, require


def channel_type(base_channel, parse_census):
    class ControlledChannel(base_channel):
        def visibility(self, points, *, observer_player_id, timeout=30.0):
            self.last_auxiliary, self.last_census = {}, {}
            require(bool(self.expected_session_token), "registered episode token missing")
            require(bool(points), "exact visibility requires query points")
            payload = ";".join(f"{float(x):.1f},{float(y):.1f},{float(z):.1f}" for x, y, z in points)
            ack = self.checked("GET_VISIBILITY", target_id=observer_player_id, blueprint=payload,
                               timeout=timeout, cancelled=self.visibility_cancelled)
            fields = parse_fields(ack.message)
            self.last_census = parse_census(fields.get("census", ""))
            self.last_auxiliary = parse_auxiliary(
                ack.message, owner=observer_player_id, expected_token=self.expected_session_token,
                ack_sequence=ack.sequence, ack_status=ack.status,
                request_points_payload=payload, command_path=self.command_path, ack_path=self.ack_path)
            bits = fields["visible"]
            require(all(value in "01" for value in bits) and len(bits) == len(points)
                    and int(fields["requested"]) == len(points), "visibility point response mismatch")
            return [value == "1" for value in bits]
    return ControlledChannel


def sampler_type(original):
    """Keep original census/raw/REC/completion logic; replace only local resource predicate."""
    exact = original._exact_auxiliary_error
    exact_globals = dict(exact.__globals__, validate_ai_resource_binding=validate_binding)
    exact_copy = FunctionType(exact.__code__, exact_globals, exact.__name__, exact.__defaults__, exact.__closure__)
    binder = original.sample.__globals__["bind_observer_scalar_state"]
    binder_copy = FunctionType(binder.__code__, dict(binder.__globals__, validate_ai_resource_binding=validate_binding),
                               binder.__name__, binder.__defaults__, binder.__closure__)
    sample = original.sample
    sample_copy = FunctionType(sample.__code__, dict(sample.__globals__, bind_observer_scalar_state=binder_copy),
                               sample.__name__, sample.__defaults__, sample.__closure__)
    return type("ControlledEventStateSampler", (original,), {
        "_exact_auxiliary_error": staticmethod(exact_copy), "sample": sample_copy})


def attach_controlled_probe(adapter, session, *, owner, episode=0):
    """Root calls after bootstrap/roster proof and before the first sampler poll.

    The native process is supplied by root; this function launches/stops nothing.
    The bootstrap must have visibility disabled until this explicit v5 attachment.
    """
    from promoter_coh2.scar_channel import CapabilityScarChannel, parse_census
    state = adapter._state(session)
    sampler = state.samplers[int(episode)]
    require(getattr(sampler, "_sequence", 0) == 0 and not getattr(sampler, "_previous", {}),
            "cannot change observer after sampling began")
    require(type(owner) is int and owner > 0, "controlled world player missing")
    sampler.__class__ = sampler_type(type(sampler))
    sampler.observer_player_id = owner
    options = {"session_token": adapter._observer_token(state)}
    if adapter.configuration.user_data_root is not None:
        options["ack_path"] = adapter.configuration.user_data_root / "__promoter_capability_ack.txt"
    channel = channel_type(CapabilityScarChannel, parse_census)(state.executable.parent, **options)
    def world_ended():
        try:
            return sampler.completion_probe()[0] != 0
        except (OSError, ValueError):
            return True
    channel.visibility_cancelled = world_ended
    def visibility_probe(points):
        flags = channel.visibility(points, observer_player_id=owner)
        return flags, dict(channel.last_census), dict(channel.last_auxiliary)
    sampler.visibility_probe = visibility_probe
    return {"sampler": sampler, "channel": channel, "observer_player_id": owner,
            "episode_token": options["session_token"], "schema": "controlled_probe_attachment_v1"}
