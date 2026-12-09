"""Prepare a bounded resume using real earlier-frame acquired information."""
from pathlib import Path

root = Path(__file__).parent
curriculum = (root / "query_curriculum_v4.py").read_text(encoding="utf8").replace(
    "from .query_input_v2 import", "from .query_input_v3 import")
evaluation = (root / "evaluate_information_v7.py").read_text(encoding="utf8").replace(
    "from .train_information_v4 import *",
    "from .train_information_v4 import *\nfrom .query_input_v3 import QuerySession")
source = (root / "train_information_resume_v7.py").read_text(encoding="utf8")
source = source.replace("from .information_selector_v6 import", "from .information_selector_v7 import")
source = source.replace("from .evaluate_information_v7 import", "from .evaluate_information_v8 import")
source = source.replace("from .query_input_v2 import", "from .query_input_v3 import")
source = source.replace("from .query_curriculum_v4 import", "from .query_curriculum_v5 import")
source = source.replace("information_run_006", "information_run_007")
source = source.replace("source['combat_steps']==1200", "source['combat_steps']==800")
source = source.replace("selector.load_state_dict(query['information']);combat.load_state_dict(source['combat'])",
    "selector.load_state_dict(query['information']);combat.load_state_dict(source['combat'])\n"
    "    selector.configure_sampling(temperature=1.,seed=20261020)")
source = source.replace("features['source_sha256']==original['current_rebuild_resume']['sha256']",
    "features['source_sha256']==__import__('json').loads((W/'combat_rebuild/information_run_006/MANIFEST.json').read_bytes())['current_rebuild_resume']['sha256']")
source = source.replace("    initial={f:", "    temporal_contexts=Counter()\n    initial={f:")
source = source.replace("                attempted[key]+=1\n",
    "                attempted[key]+=1\n"
    "                previous=None\n"
    "                if row['index']>0:\n"
    "                    previous=inputs.frame(dict(game=row['game'],index=row['index']-1))\n"
    "                    assert previous['completed_tick']<=inputs.frame(row)['completed_tick']\n"
    "                    temporal_contexts['real_prior_frame']+=1\n")
source = source.replace("obs=trajectory(row,inputs.frame(row),c.catalogue)[-1][0];",
                        "obs=trajectory(row,inputs.frame(row),c.catalogue,previous=previous)[-1][0];", 1)
source = source.replace("q=QuerySession(c.catalogue);q.advance(inputs.frame(row),episode=row['game']);acquire(selector,q)",
    "q=QuerySession(c.catalogue)\n"
    "                    if previous is not None:\n"
    "                        q.advance(previous,episode=row['game']);acquire(selector,q)\n"
    "                    q.advance(inputs.frame(row),episode=row['game']);q.begin_decision();acquire(selector,q)")
source = source.replace("parameter_auxiliary_groups=parameter_auxiliary,validation=",
                        "parameter_auxiliary_groups=parameter_auxiliary,temporal_contexts=temporal_contexts,validation=")
source = source.replace("if step in (300,600):", "if step in (200,400):")
source = source.replace("validation='Whole heldout game",
    "query_policy=dict(temperature=1.,seed=20261020,menu_memory_identity='original_actor',past_frame_memory=True),\n"
    "        validation='Whole heldout game")
source = source.replace("Equal mixture of legal query curriculum and autonomous queries.",
    "Equal mixture of legal query curriculum and sampled autonomous queries, both with real earlier-frame history and stable acquired-menu actor identity.")
for name, text in (("query_curriculum_v5.py", curriculum), ("evaluate_information_v8.py", evaluation),
                   ("train_information_resume_v8.py", source)):
    path = root / name
    assert not path.exists()
    compile(text, str(path), "exec")
    path.write_text(text, encoding="utf8")
    print(path)
