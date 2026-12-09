"""Ordered human-owner structured input; one menu inspection per decision.

Selection is input collection, never a tactical policy output. Unknown menu
fields remain unknown; the policy receives the entire seventeen-domain schema.
"""
import ast,time
from pathlib import Path
from .compact import canonical,require
from .bindings import augment
from .alignment import relevant_input_gaps
from model_online_v112 import OnlineCapture as OriginalCapture
from model_selection_base_v109 import own_actors,SelectionChanged,SelectionPending
import model_live_ui_facts_v109 as original

class FastSource(original.ModelLiveUIFactSource):pass

def cached_digest_method(name):
    tree=ast.parse(Path(original.__file__).read_bytes());cls=next(n for n in tree.body if isinstance(n,ast.ClassDef) and n.name=='ModelLiveUIFactSource')
    node=next(n for n in cls.body if isinstance(n,ast.FunctionDef) and n.name==name)
    class Reuse(ast.NodeTransformer):
        changes=0
        def visit_Call(self,node):
            if ast.unparse(node)=='digest(self.view_evidence)':
                self.changes+=1;return ast.copy_location(ast.parse("self.view_binding['view_evidence_sha256']",mode='eval').body,node)
            return self.generic_visit(node)
    rewrite=Reuse();node=rewrite.visit(node);require(rewrite.changes>0,'expected model proof digest missing')
    scope=dict(original.__dict__);exec(compile(ast.fix_missing_locations(ast.Module(body=[node],type_ignores=[])),__file__,'exec'),scope)
    return scope[name]

FastSource._collect_ui=cached_digest_method('_collect_ui')
FastSource.snapshot=cached_digest_method('snapshot')

class OnlineCapture(OriginalCapture):
    def _journal(self,frame,before,after):
        # Preserve the original append-only journal before interpreting it.
        from model_capture_v109 import ModelCapture
        ModelCapture._journal(self,frame,before,after);started=time.monotonic()
        self.latest=FastSource(frame,before,after,episode=self.episode,observer=self.observer,pid=self.pid,
            view_evidence=self.view,static_catalogue=self.catalogue,ledger=self.ledger)
        self.source_count+=1;self.source_seconds+=time.monotonic()-started

    def inspect_one(self):
        actors=own_actors(self.last_sample)
        if not actors:return
        actor=min(actors,key=lambda a:self.verified_menu_visits.get(a,-1))
        try:
            self.dispatch_selection(actor)
            frame,before,after=self.bracket('single_actor:'+str(actor),expected=(actor,))
            self.drain();self.verified_menu_visits[actor]=after['auxiliary']['game_time']
            self.record('MODEL_MENU_INSPECTIONS.jsonl',dict(actor=actor,native_sequence=frame['sequence'],
                before_tick=before['row']['sample_completed_world_ticks'],after_tick=after['row']['sample_completed_world_ticks'],
                tactical_label=False,normal_selection_only=True))
        except (SelectionPending,SelectionChanged) as error:
            self.record('MODEL_MENU_INSPECTIONS.jsonl',dict(actor=actor,unknown=True,reason=str(error),tactical_label=False))

    def input(self):
        import hashlib
        source=self.latest
        if source is None:return None
        snapshot,receipt,facts,admission=source.admitted()
        bindings=dict(candidates=source.candidate_bindings(),menus=source.menu_bindings(),
            static_blueprints=source.static_blueprint_bindings(),production_blueprints=source.production_blueprint_bindings(),
            ui_identities=source.ui_identity_bindings())
        frame=dict(facts=facts,bindings=bindings,admission=admission,receipt=receipt,
            input_complete=admission['input_complete'],completed_tick=receipt['completed_tick'],
            observer_row_sha256=hashlib.sha256(canonical(source.observer_row)).hexdigest())
        frame=augment(frame,source.observer_row)
        gaps=relevant_input_gaps(frame,None)
        self.record('MODEL_INPUT_RECEIPTS.jsonl',dict(receipt=receipt,admission=admission,
            minimal_input_gaps=gaps,global_complete=admission['input_complete'],unknowns_preserved=True))
        if gaps:return None
        if self.terrain is None:
            self.terrain,terrain_receipt=source.terrain_tokens();require(terrain_receipt['dropped_source_samples']==0,'terrain dropped')
            self.record('MODEL_TERRAIN_RECEIPTS.jsonl',terrain_receipt)
        return frame,self.terrain,source
