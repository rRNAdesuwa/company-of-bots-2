"""Materialize a bounded-memory trainer and periodic verified checkpoints."""
from pathlib import Path

def build():
    root=Path(__file__).parent;out=root/'train_information_v2.py';assert not out.exists()
    s=(root/'train_information_v1.py').read_text(encoding='utf8')
    s=s.replace('from .train_query_v4 import Inputs','from .information_training_io_v1 import Inputs')
    s=s.replace("device='cuda' if torch.cuda.is_available() else 'cpu';inputs.device=device", "device='cpu';inputs.device=device # Small models; bounded host usage instead of GPU reservation")
    s=s.replace("query_cost=.02,unlabelled_weight=.15,all_parameters_trainable=True,", "query_cost=.02,unlabelled_weight=.15,all_parameters_trainable=True,frame_cache_limit=4,device=device,")
    anchor="    def qexample():"
    code='''    def periodic_checkpoint(phase):
        name=f'progress_{phase}_{sstep:06d}_{cstep:06d}.pt';target=output/name
        temporary=target.with_suffix('.tmp')
        state=dict(schema=SCHEMA,information=selector.state_dict(),combat=combat.state_dict(),
            information_optimizer=so.state_dict(),combat_optimizer=co.state_dict(),
            selector_steps=sstep,combat_steps=cstep,fields=c.fields.values,categories=c.categories.values,
            symbols=c.symbols,blueprints=selector.blueprints,width=64,selector_width=32,
            manifest_sha256=sha(output/'MANIFEST.json'),from_scratch=True,old_weights_loaded=[],
            catalogue_sha256=manifest['catalogue_sha256'],partial=True,not_deployment_qualified=True,
            used=sorted(used),combat_used=sorted(combat_used),python_rng=rng.getstate(),torch_rng=torch.get_rng_state())
        torch.save(state,temporary);restored=torch.load(temporary,map_location='cpu',weights_only=False)
        assert all(torch.equal(v.detach().cpu(),restored[family][k]) for family,m in [('information',selector),('combat',combat)] for k,v in m.state_dict().items())
        temporary.replace(target)
        write_json(output/'LATEST_PARTIAL_CHECKPOINT.json',dict(path=str(target),sha256=sha(target),reloaded_exact=True,
            selector_steps=sstep,combat_steps=cstep,partial=True,not_deployment_qualified=True))

'''
    s=s.replace(anchor,code+anchor)
    s=s.replace("if step%25==0:progress(phase='independent_query_pretraining'", "if step%100==0:periodic_checkpoint('selector')\n            if step%25==0:progress(phase='independent_query_pretraining'")
    s=s.replace("if step%25==0:progress(phase='selected_input_combat_and_se_training'", "if step%100==0:periodic_checkpoint('combat')\n            if step%25==0:progress(phase='selected_input_combat_and_se_training'")
    s=s.replace("    finally:\n        write_json(output/'ACTUALLY_USED_COMMAND_ROLES.json'", "    finally:\n        if sstep or cstep:periodic_checkpoint('final_or_interrupted')\n        write_json(output/'ACTUALLY_USED_COMMAND_ROLES.json'")
    with out.open('x',encoding='utf8',newline='\n') as stream:stream.write(s)
    return out

if __name__=='__main__':print(build())
