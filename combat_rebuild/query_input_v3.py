"""Keep queried menu facts attached to their authenticated original actor.

UI node paths are reused when selection changes. They cannot be a persistent
actor identity. The original UI subject and binding proof remain in the fact;
its model-facing subject is the actor proved at acquisition time.
"""
from copy import deepcopy
import hashlib
from .compact import canonical
from .query_input_v2 import *
from .query_input_v2 import QuerySession as PreviousSession


def bind_response_to_original_actor(response):
    value = deepcopy(response)
    prefixes = {}
    for menu in value.get("menus", []):
        actor = menu.get("actor_subject")
        if actor is None:
            continue
        prefix = f"ui_command:{menu['node']}:{menu['route']}:"
        previous = prefixes.get(prefix)
        if previous is not None and previous["actor_subject"] != actor:
            raise ValueError("conflicting actors in one acquired menu response")
        prefixes[prefix] = menu
    for fact in value["facts"]:
        if not fact["subject"].startswith("ui_command:"):
            continue
        matches = [(prefix, menu) for prefix, menu in prefixes.items()
                   if fact["subject"].startswith(prefix)]
        if not matches:
            continue  # Unknown or global HUD facts remain unassigned.
        if len(matches) != 1:
            raise ValueError("ambiguous acquired menu identity")
        _, menu = matches[0]
        fact["query_ui_original_subject"] = fact["subject"]
        fact["query_ui_actor_binding"] = dict(actor_subject=menu["actor_subject"],
            node=menu["node"], route=menu["route"], acquisition_tick=value["completed_tick"],
            callback_sha256=deepcopy(menu.get("callback_sha256")),
            frame_sha256=menu.get("frame_sha256"))
        fact["subject"] = menu["actor_subject"]
    # Repeated-value detection excludes changing acquisition proof metadata.
    payload = dict(facts=[{k: v for k, v in fact.items() if not k.startswith("query_ui_")}
                         for fact in value["facts"]], options=value["options"], public=value["public"])
    value["content_sha256"] = hashlib.sha256(canonical(payload)).hexdigest()
    value["menu_identity"] = "authenticated_actor_at_acquisition"
    return value


class QuerySession(PreviousSession):
    def observation(self):
        result = super().observation()
        result["query_handler_version"] = 3
        result["menu_memory_identity"] = "authenticated_actor_at_acquisition"
        return result

    def answer(self, request, *, wall_seconds=0., game_seconds=0.):
        previous = self.memory.get((request.kind, request.target))
        previous_digest = previous["content_sha256"] if previous else None
        response = super().answer(request, wall_seconds=wall_seconds, game_seconds=game_seconds)
        result = bind_response_to_original_actor(response)
        result["repeated_unchanged"] = previous_digest == result["content_sha256"]
        # Parent memory and log share this object. Preserve their bounded order.
        stored = self.memory[(request.kind, request.target)]
        stored.clear()
        stored.update(result)
        return deepcopy(result)
