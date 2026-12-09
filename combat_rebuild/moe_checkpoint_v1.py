"""Strict deployment loader for the separately trained sparse combat model."""
import json
from pathlib import Path
import torch
from .compact import sha
from .policy_moe_v1 import EncoderContract,Vocabulary,CombatPolicy,SCHEMA,verify_parameter_separation
from .information_selector_v7 import InformationSelector
from .sparse_experts_v1 import MoEConfig


def load(training, *, device='cpu', query_seed=20261026):
    training=Path(training)
    result=json.loads((training/'RESULT.json').read_bytes())
    manifest=json.loads((training/'MANIFEST.json').read_bytes())
    assert result['completed'] and result['from_scratch'] and result['independent_models']
    assert not result['old_prereset_weights_loaded']
    receipt=result['checkpoint'];assert receipt['reloaded_exact'] and not receipt['partial']
    assert sha(receipt['path'])==receipt['sha256']
    state=torch.load(receipt['path'],map_location='cpu',weights_only=False)
    assert state['schema']==manifest['schema']==SCHEMA and not state['partial']
    assert state['manifest_sha256']==sha(training/'MANIFEST.json')
    assert state['catalogue_sha256']==sha(Path(__file__).with_name('PUBLIC_ARMY_CATALOGUE.json'))
    assert state['width']==manifest['width'] and state['moe']==manifest['moe']
    for source,expected in manifest['source_pins'].items():
        assert sha(source)==expected,source
    assert all(p['requires_grad'] for model in result['parameters'].values() for p in model.values())
    assert {'production','technology_construction','skills','direct_combat','movement'}<=set(result['family_admitted'])
    assert all(result['family_admitted'][k]>0 for k in ('production','technology_construction','skills','direct_combat','movement'))
    contract=EncoderContract();contract.fields=Vocabulary(state['fields']);contract.categories=Vocabulary(state['categories'])
    assert contract.symbols==state['symbols']
    selector=InformationSelector(state['symbols'],state['blueprints'],width=state['selector_width'],content_width=state['width'])
    combat=CombatPolicy(contract,state['width'],MoEConfig(**state['moe']))
    selector.load_state_dict(state['information'],strict=True);combat.load_state_dict(state['combat'],strict=True)
    verify_parameter_separation(selector,combat)
    assert all(bool(torch.isfinite(p).all()) for m in (selector,combat) for p in m.parameters())
    selector.to(device).eval();combat.to(device).eval()
    selector.configure_sampling(temperature=1.,seed=query_seed)
    return combat,selector,contract,receipt
