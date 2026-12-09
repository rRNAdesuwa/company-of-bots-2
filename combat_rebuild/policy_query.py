"""Learned query/act choice, query target, and all existing tactical heads."""
import torch
from torch import nn
from .policy_v4 import EncoderContract as NumericContract, CombatPolicy as NumericPolicy
from .policy import Vocabulary
from .catalogue import leaves
from .alignment import RELATION
from .query_input import SCHEMA, KINDS, fact


class EncoderContract(NumericContract):
    def __init__(self, catalogue=None):
        super().__init__(catalogue)
        for symbol in self.symbols:self.categories.fit(symbol)

    def encode(self, frame, terrain, device='cpu'):
        assert frame.get('schema') == SCHEMA, 'full evidence cannot bypass query disclosure'
        x = super().encode(frame, terrain, device)
        x['query_options'] = frame['query_options']
        x['subjects'] = [c['subject'] for c in frame['bindings']['candidates']] + ['own_commander']
        # Replace the old implicit public-rule capability mask with requested
        # option lists. This describes potential commands, not current legality.
        for op, relation in RELATION.items():
            x['public_actor_options'][op] = torch.tensor([
                bool(set(frame['query_options'].get(s, {}).get(relation, ())) & set(frame['queried_public'])) for s in x['subjects']
            ], device=device)
        x['queried_symbols'] = frozenset(frame['queried_public'])
        x['queries_remaining'] = frame['queries_remaining']
        x['query_budget'] = torch.tensor([frame['queries_remaining']/3.], device=device)
        return x

    def public_tensors(self, device='cpu', *, observation=None):
        if observation is None:
            raise ValueError('explicit query observation required; automatic catalogue input disabled')
        facts, segments = [], []
        for symbol, entry in observation['queried_public'].items():
            index = self.symbol_index[symbol]
            for path, value in leaves(entry['authored_rules']):
                facts.append(fact('unit_identity_body', symbol, 'catalogue/'+'/'.join(path), value, 'public_static'))
                segments.append(index)
        if not facts:
            facts = [fact('history', 'query_memory', 'no_public_query_yet', None, 'unknown')]
            segments = [0]
        x = self.tensors(facts, device); x.pop('items')
        x['segments'] = torch.tensor(segments, dtype=torch.long, device=device)
        x['revealed'] = torch.tensor([s in observation['queried_public'] for s in self.symbols], device=device)
        return x


class CombatPolicy(NumericPolicy):
    def __init__(self, contract, width=64):
        super().__init__(contract, width)
        self.query_gate = nn.Linear(width, 2)
        self.query_kind = nn.Linear(width, len(KINDS))
        self.query_target = nn.Linear(width*2, width)
        self.query_kind_embedding = nn.Embedding(len(KINDS), width)
        self.query_symbols = nn.Embedding(len(contract.symbols), width)
        self.query_budget = nn.Linear(1, width)

    def encode(self, x):
        g, c = super().encode(x)
        return g+self.query_budget(x['query_budget']), c

    def public(self, x):
        # Symbol identities may be learned; unretrieved rule contents never
        # enter this path, including for target-type or argument features.
        return super().public(x)*x['revealed'][:, None]

    def query_scores(self, g, c, kind):
        k = self.query_kind_embedding(torch.tensor(kind, device=g.device))
        q = self.query_target(torch.cat((g, k)))
        if KINDS[kind] == 'catalogue':
            names = torch.tensor([self.contract.categories.get(s) for s in self.contract.symbols], device=g.device)
            targets = self.query_symbols.weight+self.category(names)
        else: targets = c
        return targets @ q


def query_mask(x, kind):
    name = KINDS[kind]
    if name == 'catalogue': return None
    if name == 'commander': return x['kind'] == 0
    if name == 'unit_details': return (x['kind'] == 1) | (x['kind'] == 2)
    return x['own'] & ((x['kind'] == 1) | (x['kind'] == 2))


def argument_mask(contract, x, opcode, actor_index):
    from .policy import argument_mask as original
    available = original(contract, x, opcode, actor_index)
    if available is None: return None
    relation = RELATION.get(opcode)
    options = x['query_options'].get(x['subjects'][actor_index], {}).get(relation, ())
    return available & torch.tensor([s in options and s in x['queried_symbols'] for s in contract.symbols],
                                    device=x['kind'].device)
