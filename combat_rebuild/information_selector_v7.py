"""Seeded policy sampling for the independently learned acquisition model.

Sampling uses its learned distribution, the existing disclosure boundary and
the existing budget. It adds no expert action, forced query or rule-based skill.
"""
import torch
from .information_selector_v6 import InformationSelector as Previous, needed_request, relevant_requests
from .query_input_v2 import KINDS

SCHEMA = "sampled_current_evidence_query_routing_se_v7"


class InformationSelector(Previous):
    def configure_sampling(self, *, temperature=1., seed=20261020):
        if temperature <= 0:
            raise ValueError("sampling temperature must be positive")
        self.query_temperature = float(temperature)
        self.query_generator = torch.Generator(device=self.device).manual_seed(seed)

    @torch.no_grad()
    def choose(self, observation):
        if not hasattr(self, "query_generator"):
            return super().choose(observation)
        t = self.tensors(observation)
        if not bool(t["valid"].any()):
            return None, dict(reason="no_fresh_legal_query_or_budget")
        kind, pointers = self.hierarchical_scores(t)
        probability = (kind / self.query_temperature).softmax(-1)
        k = int(torch.multinomial(probability, 1, generator=self.query_generator))
        trace = dict(selected_by="independent_information_model_probability",
                     kind_probability=float(probability[k]), temperature=self.query_temperature)
        if k == len(KINDS):
            return None, dict(trace, reason="learned_stop")
        mask = (t["kind"] == k) & t["valid"]
        assert bool(mask.any())
        probability = (pointers.masked_fill(~mask, -1e9) / self.query_temperature).softmax(-1)
        i = int(torch.multinomial(probability, 1, generator=self.query_generator))
        return t["requests"][i], dict(trace, target_probability=float(probability[i]))
