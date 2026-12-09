"""One barracks order per match; failed pre-command checks do not consume it.

This is an explicit user constraint, not a learned choice or a frozen head.
The lifetime limit survives completion, retreat, timeout and disappearance.
An ambiguous native submission blocks another order without claiming success.
"""
from pathlib import PurePosixPath
from .construction_tasks_v1 import ConstructionTasks as PreviousTasks


class ConstructionTasks(PreviousTasks):
    def __init__(self, symbols, **kwargs):
        super().__init__(symbols, **kwargs)
        self.barracks_symbols = frozenset(s for s, bp in symbols.items()
            if '/base_building/' in bp and PurePosixPath(bp).stem == 'barracks_mp')
        self.barracks_limit = None

    @property
    def forbidden_construct_symbols(self):
        return self.barracks_symbols if self.barracks_limit is not None else frozenset()

    def _remember(self, reason, row, **evidence):
        if self.barracks_limit is None:
            self.barracks_limit = dict(reason=reason,
                tick=row['sample_completed_world_ticks'], **evidence)
            return dict(reason='barracks_match_limit_set', limit=dict(self.barracks_limit),
                        construction_completion_claimed=False)
        return None

    def observe(self, row):
        events = super().observe(row)
        tech = row['own_auxiliary']['player_information']['domains'].get('own_technology', {})
        buildings = [b for b in tech.get('buildings', [])
                     if PurePosixPath(b.get('blueprint', '')).stem == 'barracks_mp']
        if tech.get('available') is True and buildings:
            event = self._remember('actual_owned_barracks_observed', row,
                                   building_ids=[b['id'] for b in buildings])
            if event:
                events.append(event)
        return events

    def prepare(self, decision, row, roles, channel):
        # Use the current callback again: the query may have advanced since the
        # last periodic observation. Existing owned construction is sufficient.
        self.observe(row)
        existing = [e for e in row['entities'] if e.get('owner_id') == roles['model_player_id']
                    and PurePosixPath(e.get('blueprint', '')).stem == 'barracks_mp']
        if existing:
            self._remember('actual_owned_barracks_entity_observed', row,
                           building_ids=[e['id'] for e in existing])
        if (decision['opcode'] == 79 and decision.get('argument_symbol') in self.barracks_symbols
                and self.barracks_limit is not None):
            raise ValueError('barracks_once_per_match: new construction forbidden')
        return super().prepare(decision, row, roles, channel)

    def acknowledged(self, decision, row, proof):
        event = super().acknowledged(decision, row, proof)
        if decision['opcode'] == 79 and decision.get('argument_symbol') in self.barracks_symbols:
            self._remember('native_acknowledged_order_not_completion', row,
                           actor_id=decision['actor_id'])
        if event is not None:
            event['barracks_match_limit'] = self.barracks_limit
        return event

    def unconfirmed(self, decision, row, proof, error):
        if (proof is None or decision['opcode'] != 79
                or decision.get('argument_symbol') not in self.barracks_symbols):
            return None
        message = str(error)
        # Exact current bridge rejections occur before
        # Command_PlayerSquadConstructBuilding. Generic timeout/error is unknown.
        before_command = (
            message.startswith('CONSTRUCT_PAID failed: error: insufficient_resources;')
            or message == 'CONSTRUCT_PAID failed: error: placement_invalid'
            or message == 'CONSTRUCT_PAID failed: error: paid_construction_blueprint_not_reviewed')
        if before_command:
            return dict(reason='barracks_precommand_rejected_limit_not_consumed',
                        native_error=message, construction_completion_claimed=False)
        return self._remember('native_submission_unknown_do_not_issue_duplicate', row,
                              actor_id=decision['actor_id'], native_error=message)
