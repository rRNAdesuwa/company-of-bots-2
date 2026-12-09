"""Exact installed-archive costs for every catalogued construction option.

This only extends the existing transport cost lookup. Placement, affordability,
the paid construction command and its debit/readback remain unchanged.
"""
import hashlib
import json
import math
import re
from pathlib import Path
from .catalogue import ArmyCatalogue


def extension(catalogue=None):
    catalogue = catalogue or ArmyCatalogue()
    symbols = sorted({symbol for (_, relation), options in catalogue.options.items()
                      if relation == "construct" for symbol in options})
    table, evidence = {}, []
    for symbol in symbols:
        blueprint = catalogue.symbols[symbol]
        entry = catalogue.data["entries"][blueprint]
        source = Path(entry["source_file"])
        if hashlib.sha256(source.read_bytes()).hexdigest() != entry["source_sha256"]:
            raise ValueError("installed construction archive evidence changed: " + symbol)
        name = Path(blueprint).stem
        if not re.fullmatch(r"[a-zA-Z0-9_-]+", name) or name in table:
            raise ValueError("ambiguous construction shortname")
        cost = entry["authored_rules"]["cost_ext"]["time_cost"]["cost"]
        values = [cost[k] for k in ("manpower", "fuel", "munition")]
        if not all(type(x) in (int, float) and math.isfinite(x) and x >= 0 for x in values):
            raise ValueError("unknown construction cost")
        if any(cost.get(k) != 0 for k in ("popcap", "action", "command")):
            raise ValueError("unsupported additional construction cost")
        table[name] = values
        evidence.append(dict(symbol=symbol, blueprint=blueprint, shortname=name, cost=cost,
                             source_file=str(source), source_sha256=entry["source_sha256"]))
    lines = ["-- Exact installed RGD construction costs; no tactical choice.",
             "local CombatCostPrevious = PromoterCapability_StrategicConstructionCost",
             "local CombatConstructionCosts = {"]
    lines += ["  [" + json.dumps(name) + "] = {" + ",".join(format(v, ".17g") for v in values) + "},"
              for name, values in sorted(table.items())]
    lines += ["}", "function PromoterCapability_StrategicConstructionCost(blueprint)",
              "  local cost = CombatConstructionCosts[blueprint]",
              "  if cost ~= nil then return cost[1], cost[2], cost[3] end",
              "  return CombatCostPrevious(blueprint)", "end", ""]
    return "\n".join(lines), dict(entries=evidence, old_execution_checks_unchanged=True,
                                  unknown_costs_not_authorized=True,
                                  dynamic_cost_modifiers_not_claimed=True)
