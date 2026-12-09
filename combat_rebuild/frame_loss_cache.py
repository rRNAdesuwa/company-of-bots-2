"""Reuse one differentiable encoding for multiple labels on the same frame."""
from .learning_query_v2 import loss as original_loss


class FrameLossCache:
    def __init__(self, model, x, public_x):
        self.model = model
        self.x = x
        self.public_x = public_x
        self.encoded = model.encode(x)
        self.public_encoded = model.public(public_x)

    def __getattr__(self, name):
        return getattr(self.model, name)

    def encode(self, x):
        assert x is self.x, "cannot reuse graph for another information state"
        return self.encoded

    def public(self, public_x):
        assert public_x is self.public_x, "cannot reuse queried rules across frames"
        return self.public_encoded

    def loss(self, decision):
        # No detach or frozen embedding: every label backpropagates into both
        # encoders and the independent information model's SE gates.
        return original_loss(self, self.x, self.public_x, decision)
