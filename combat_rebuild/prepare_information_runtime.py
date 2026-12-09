"""Create the independent model runtime from the proven transport loop."""
from pathlib import Path

def build():
    root=Path(__file__).parent;out=root/'live_test_information_v1.py'
    assert not out.exists(),'do not overwrite an existing runtime'
    source=(root/'live_test_query_v5.py').read_text(encoding='utf8')
    source=source.replace('from .policy_query_v3 import EncoderContract,CombatPolicy,Vocabulary,SCHEMA',
        'from .policy_information_v1 import EncoderContract,CombatPolicy,Vocabulary,SCHEMA,encode_inputs,verify_parameter_separation\nfrom .information_selector_v1 import InformationSelector')
    source=source.replace('from .learning_query_v2 import predict,choose_query','from .learning_query_v2 import predict')
    start=source.index('def load_checkpoint(');end=source.index('\n\ndef run(',start)
    loader='''def load_checkpoint(training):
    training=Path(training);result=json.loads((training/'RESULT.json').read_bytes())
    assert result['completed'] and result['from_scratch'] and not result['old_weights_loaded']
    assert result['independent_models'] and result['short_test_eligible'], 'separate-model capability check has not passed'
    best=result['checkpoint'];path=Path(best['path']);assert sha(path)==best['sha256'] and best['reloaded_exact']
    state=torch.load(path,map_location='cpu',weights_only=False)
    assert state['schema']==SCHEMA and state['manifest_sha256']==sha(training/'MANIFEST.json')
    assert state['catalogue_sha256']==sha(Path(__file__).with_name('PUBLIC_ARMY_CATALOGUE.json'))
    manifest=json.loads((training/'MANIFEST.json').read_bytes())
    for source,expected in manifest['source_pins'].items():assert sha(source)==expected
    contract=EncoderContract();contract.fields=Vocabulary(state['fields']);contract.categories=Vocabulary(state['categories'])
    assert contract.symbols==state['symbols']
    selector=InformationSelector(state['symbols'],state['blueprints'],width=state['selector_width'],content_width=state['width'])
    model=CombatPolicy(contract,state['width']);selector.load_state_dict(state['information'],strict=True);model.load_state_dict(state['combat'],strict=True)
    verify_parameter_separation(selector,model)
    assert all(torch.isfinite(p).all() for m in (selector,model) for p in m.parameters())
    device='cuda' if torch.cuda.is_available() else 'cpu'
    if device=='cuda':torch.cuda.set_per_process_memory_fraction(.20)
    return model.to(device).eval(),selector.to(device).eval(),contract,None,device,best
'''
    source=source[:start]+loader+source[end:]
    source=source.replace('model,contract,public,device,best=load_checkpoint(options.training)',
                          'model,selector,contract,public,device,best=load_checkpoint(options.training)')
    source=source.replace("schema='explicit_query_actual_model_easy_test_v1'","schema='independent_information_model_actual_easy_test_v1'")
    source=source.replace("learned_policy=True,scripted_tactics=False", "learned_policy=True,independent_information_model=True,scripted_tactics=False")
    source=source.replace('frame=c.queries.observation();x=contract.encode(frame,terrain,device)\n                        request,query_trace=choose_query(model,x,temperature=options.temperature,generator=generator)',
                          'frame=c.queries.observation()\n                        request,query_trace=selector.choose(frame)')
    source=source.replace('public=contract.public_tensors(device,observation=frame)',
                          'x,public=encode_inputs(contract,selector,frame,terrain,device)')
    source=source.replace('begin=time.time();x=contract.encode(frame,terrain,device);decision,head_trace=predict(',
                          'begin=time.time();decision,head_trace=predict(')
    assert 'choose_query' not in source and 'state[\'information\']' in source
    with out.open('x',encoding='utf8',newline='\n') as stream:stream.write(source)
    return out

if __name__=='__main__':print(build())
