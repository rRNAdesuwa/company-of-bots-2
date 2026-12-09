"""One combat model, all admitted player information, no learned query gate.

The upstream source still authenticates owner/FOW/time and normal menu reads.
Public option identities describe potential commands, never current availability.
The query_options key is retained only for the existing typed action decoder.
"""
from copy import deepcopy
from collections import OrderedDict
from dataclasses import asdict
import torch
from torch import nn
from .policy_v4 import EncoderContract as NumericContract, CombatPolicy as NumericPolicy, Vocabulary
from .alignment import RELATION
from .query_input_v3 import bind_response_to_original_actor
from .queried_option_availability_v1 import current_option_states
from .sparse_experts_v1 import MoEConfig, SparseContext
from .policy import flatten_facts

SCHEMA = 'direct_admitted_player_information_sparse_combat_v1'


def player_view(frame, catalogue):
    """No missing fields filled; no historical UI handle rebound to a new actor."""
    if frame.get('schema') != 'compact_admitted_facts_v1':
        raise ValueError('direct input requires an admitted player fact frame')
    bindings = deepcopy(frame['bindings'])
    options = {}
    for candidate in bindings['candidates']:
        if candidate['known_relation'] != 'own':
            continue
        subject = candidate['subject']
        bp = bindings['static_blueprints'].get(subject, {}).get(
            'canonical_blueprint', candidate.get('blueprint'))
        options[subject] = {relation: sorted(catalogue.options[(bp, relation)])
                            for relation in set(RELATION.values())}
    response = bind_response_to_original_actor(dict(
        facts=frame['facts'], menus=bindings['menus'], options=options, public={},
        completed_tick=frame['completed_tick']))
    # Keep admission/coverage and proof for audit, but the neural encoder never
    # embeds proof IDs, callback hashes, process IDs or raw engine structures.
    return dict(schema=SCHEMA, facts=response['facts'], bindings=bindings,
        completed_tick=frame['completed_tick'], input_complete=frame['input_complete'],
        admission=frame['admission'], query_options=options,
        option_identity_source='public_authored_menu_relations_for_authenticated_own_units',
        dynamic_availability_inferred_from_static_rules=False,
        independent_query_model=False, learned_information_filter=False,
        original_fact_count=len(frame['facts']), all_admitted_facts_retained=True,
        observer_row_sha256=frame['observer_row_sha256'])


class EncoderContract(NumericContract):
    def public_tensors(self, device='cpu', *, observation=None):
        if observation is None:return super().public_tensors(device)
        # The public branch feeds only the argument heads. Symbols excluded by
        # every current actor's potential-menu mask cannot affect any legal
        # decision or its gradient. Avoid evaluating those disconnected rows.
        # All admitted state facts still enter encode(), unchanged.
        symbols=tuple(sorted({s for relations in observation['query_options'].values()
                              for names in relations.values() for s in names if s in self.symbol_index}))
        if not hasattr(self,'_public_tensor_cache'):self._public_tensor_cache=OrderedDict()
        if symbols not in self._public_tensor_cache:
            facts=[];segments=[]
            for symbol in symbols:
                index=self.symbol_index[symbol];items=self.public[index]
                facts.extend(items);segments.extend([index]*sum(1 for _ in flatten_facts(items)))
            x=self.tensors(facts,'cpu');x.pop('items')
            # Empty menus still have a valid zero-row feature matrix.
            x['numeric']=x['numeric'].reshape(-1,11)
            x['segments']=torch.tensor(segments,dtype=torch.long)
            self._public_tensor_cache[symbols]=x
            if len(self._public_tensor_cache)>32:self._public_tensor_cache.popitem(last=False)
        self._public_tensor_cache.move_to_end(symbols)
        return {k:v.to(device) for k,v in self._public_tensor_cache[symbols].items()}

    def encode(self, frame, terrain, device='cpu'):
        if frame.get('schema') != SCHEMA:
            raise ValueError('wrong direct player input schema')
        x = super().encode(frame, terrain, device)
        x['subjects'] = [c['subject'] for c in frame['bindings']['candidates']] + ['own_commander']
        x['query_options'] = frame['query_options']
        for op, relation in RELATION.items():
            x['public_actor_options'][op] = torch.tensor([
                bool(frame['query_options'].get(s, {}).get(relation, ())) for s in x['subjects']
            ], device=device, dtype=torch.bool)
        x['_current_option_states'] = current_option_states(frame, self.catalogue)
        return x


class CombatPolicy(NumericPolicy):
    schema = SCHEMA

    def __init__(self, contract, width=128, moe=None):
        super().__init__(contract, width)
        self.moe_config = moe or MoEConfig(experts=32, top_k=2, hidden=1024, layers=2)
        self.context = SparseContext(width, self.moe_config)
        self.option_name = nn.Embedding(len(contract.symbols), width)

    def public(self, x):
        return super().public(x) + self.option_name.weight

    def specification(self):
        return dict(schema=SCHEMA, width=self.width, moe=asdict(self.moe_config),
                    independent_query_model=False, context_passes_per_decision=1,
                    all_parameters_trainable=all(p.requires_grad for p in self.parameters()))
