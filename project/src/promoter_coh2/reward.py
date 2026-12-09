from dataclasses import dataclass


@dataclass(slots=True)
class RewardWeights:
    win: float = 10.0
    loss: float = -10.0
    capture: float = 0.35
    manpower_delta: float = 0.0002
    munitions_delta: float = 0.001
    fuel_delta: float = 0.002
    damage_dealt: float = 0.002
    unit_lost: float = -0.15
    invalid_action: float = -0.25
    step_penalty: float = -0.001


def calculate_reward(events: dict, weights: RewardWeights) -> tuple[float, dict[str, float]]:
    parts = {
        "terminal": weights.win if events.get("won") else weights.loss if events.get("lost") else 0.0,
        "capture": weights.capture * events.get("captures", 0),
        "resources": weights.manpower_delta * events.get("manpower_delta", 0)
        + weights.munitions_delta * events.get("munitions_delta", 0)
        + weights.fuel_delta * events.get("fuel_delta", 0),
        "combat": weights.damage_dealt * events.get("damage_dealt", 0),
        "losses": weights.unit_lost * events.get("units_lost", 0),
        "invalid": weights.invalid_action if events.get("invalid_action") else 0.0,
        "time": weights.step_penalty,
    }
    return float(sum(parts.values())), parts
