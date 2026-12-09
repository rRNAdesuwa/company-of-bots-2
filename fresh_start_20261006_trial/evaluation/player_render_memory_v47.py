"""Causal memory of every displayed RGB frame, using inherited frozen weights.

This module has no game handle, callback, event feed or hidden state. Unchanged
seven-pixel groups reuse their previous encoding; changed groups replace it.
Every frame contributes its complete display context and a visible time stamp.
The cache is an implementation detail, not a sampled subset of the image.
"""
import hashlib
import numpy as np
import torch


class RenderMemory:
    def __init__(self, model, *, baseline_sequence=0):
        if baseline_sequence != 0:
            raise ValueError('capture must begin at its explicit zero baseline')
        self.model = model
        self.device = next(model.parameters()).device
        self.sequence = 0
        self.previous = self.encoded = self.ids = self.embedding = None
        self.total = torch.zeros(192, dtype=torch.float64, device=self.device)
        self.frame_sum = None
        self.first_time = self.last_time = None
        self.channels = self.changed_groups = 0

    @torch.inference_mode()
    def consume(self, rgb, metadata):
        sequence = metadata['sequence']; when = metadata['captured_at_unix_ns']
        if sequence != self.sequence + 1 or not isinstance(when, int) or when <= 0:
            raise ValueError('missing, repeated or invalid rendered frame')
        if self.last_time is not None and when < self.last_time:
            raise ValueError('render time moved backwards')
        if rgb.dtype != np.uint8 or rgb.ndim != 3 or rgb.shape[2] != 3:
            raise ValueError('complete RGB8 frame required')
        h, w, _ = rgb.shape
        if (metadata['width'], metadata['height']) != (w, h):
            raise ValueError('source dimensions differ')
        flat = torch.from_numpy(np.ascontiguousarray(rgb)).to(self.device).reshape(-1)
        n = (flat.numel()+20)//21
        padded = torch.zeros(n*21, dtype=torch.uint8, device=self.device)
        padded[:flat.numel()] = flat
        groups = padded.reshape(n, 21)
        if self.previous is None:
            selected = torch.arange(n, device=self.device)
            self.encoded = torch.empty((n, 192), dtype=torch.float32, device=self.device)
            index = torch.arange(n, device=self.device, dtype=torch.int64)
            self.ids = 1+(index*2654435761+h*65537+w) % 65535
            self.embedding = self.model.blueprint.weight @ self.model.token_projection.weight[:, 24:].T
            self.frame_sum = torch.zeros(192, dtype=torch.float64, device=self.device)
            self.first_time = when
            self.shape = rgb.shape
        else:
            if rgb.shape != self.shape:
                raise ValueError('display geometry changed inside one lifetime')
            selected = (groups != self.previous).any(-1).nonzero().reshape(-1)
        count = selected.numel()
        # A batch memory bound, never an information/count cutoff. Float64
        # accumulation limits drift from repeated replacing of cached groups.
        for start in range(0, count, 65536):
            chosen = selected[start:start+65536]
            features = torch.zeros((len(chosen), 24), dtype=torch.float32, device=self.device)
            features[:, :21] = groups[chosen].float()/255
            pos = chosen*7
            features[:, 21] = (pos % w).float()/w
            features[:, 22] = (pos//w).float()/h
            features[:, 23] = 1
            projected = torch.nn.functional.linear(features, self.model.token_projection.weight[:, :24], self.model.token_projection.bias)
            projected += self.embedding[self.ids[chosen]]
            encoded = self.model.context_norm(torch.nn.functional.gelu(projected))
            if self.previous is not None:
                self.frame_sum -= self.encoded[chosen].double().sum(0)
            self.encoded[chosen] = encoded
            self.frame_sum += encoded.double().sum(0)
        stamp = torch.zeros((1, 24), dtype=torch.float32, device=self.device)
        stamp[0, 21:] = torch.tensor([w/16384, h/16384, (when-self.first_time)/1e9], device=self.device)
        projected = torch.nn.functional.linear(stamp, self.model.token_projection.weight[:, :24], self.model.token_projection.bias)
        projected += self.embedding[65535]
        time_context = self.model.context_norm(torch.nn.functional.gelu(projected))[0]
        self.total += (self.frame_sum/n + time_context.double())*.5
        self.previous = groups; self.sequence = sequence; self.last_time = when
        self.channels += rgb.size; self.changed_groups += count
        context = (self.total/sequence).float().cpu().numpy().copy()
        if not np.isfinite(context).all():
            raise ValueError('nonfinite display memory')
        return context, dict(schema='complete_rendered_prefix_memory_v47',
            baseline_sequence=0, end_sequence=sequence, frames=sequence,
            first_capture_unix_ns=self.first_time, captured_through_unix_ns=when,
            source_rgb_channels=self.channels, encoded_initial_or_changed_groups=self.changed_groups,
            context_sha256=hashlib.sha256(context.tobytes()).hexdigest(),
            every_rendered_frame_encoded=True, every_changed_RGB_channel_encoded=True,
            unchanged_group_cache_exact=True, no_crop=True, no_resize=True,
            no_frame_or_changed_group_cutoff=True, timestamp_source='display_capture_wall_clock_only',
            historical_display_is_not_current_game_state=True, hidden_game_state_read=False,
            visual_understanding_proved=False)
