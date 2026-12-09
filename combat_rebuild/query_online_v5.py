"""Reuse the currently admitted selected panel when it already proves a query.

This never uses the query-memory cache as current evidence. Changing target or
lacking a current matching normal menu follows the existing real readback path.
"""
import time
from .query_online_v4 import QueryCapture as PreviousCapture

DOMAINS = {"production": {"production_reinforcement"},
           "technology": {"technology_commander", "abilities_upgrades", "production_reinforcement", "unit_orders"},
           "skills": {"abilities_upgrades"}}


def current_menu_proof(frame, request):
    if request.kind not in DOMAINS:
        return None
    candidate = next((c for c in frame["bindings"]["candidates"]
                      if c["subject"] == request.target and c["known_relation"] == "own"), None)
    if candidate is None:
        return None
    for menu in frame["bindings"]["menus"]:
        if menu.get("actor_subject") != request.target:
            continue
        if menu.get("association") != "current_ui_selection":
            continue
        if menu.get("actor_binding_requires") != "stable_authenticated_normal_selection_bracket":
            continue
        if len(menu.get("callback_sha256") or []) != 2 or not menu.get("frame_sha256"):
            continue
        prefix = f"ui_command:{menu['node']}:{menu['route']}:"
        if any(f["subject"].startswith(prefix) and f["domain"] in DOMAINS[request.kind]
               and f["knowledge"] == "current" for f in frame["facts"]):
            return {"actor_subject": request.target, "node": menu["node"], "route": menu["route"],
                    "completed_tick": frame["completed_tick"], "frame_sha256": menu["frame_sha256"],
                    "callback_sha256": menu["callback_sha256"]}
    return None


class QueryCapture(PreviousCapture):
    def request_information(self, request):
        proof = current_menu_proof(self.queries.frame, request)
        if proof is None:
            return super().request_information(request)
        if request not in self.queries.requests():
            raise ValueError("query target no longer player accessible")
        started = time.monotonic()
        response = self.queries.answer(request, wall_seconds=time.monotonic() - started, game_seconds=0.)
        response.update(normal_selection_pending=None, acquisition="already_admitted_current_selected_panel",
                        selection_dispatched=False, reused_current_menu_proof=proof)
        self.record("MODEL_INFORMATION_QUERIES.jsonl", response)
        return self.queries.observation(), response
