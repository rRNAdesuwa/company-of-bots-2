"""Another lawful-data training pass after an actual model no-kill failure.

The failed model game is evidence only, never a training example or a defeat.
Continue the same model and AdamW on retained AI demonstrations. This is a new
explicit epoch, not new game coverage, and it does not claim combat improvement.
"""
import argparse, ast, json
from pathlib import Path
from . import train_direct_continue_v2 as previous
from .compact import sha
from .stall_control_v1.policy import excluded


def select_recovery_games(audit,covered):
    if audit.get('all_sealed_natural_sources_accounted_for') is not True:
        raise ValueError('verified whole-source inventory required')
    games=[g for g in audit['games'] if g['passed_current_loader_record_checks']]
    keys=[g['whole_game_split_key'] for g in games]
    if len(keys)!=len(set(keys)) or not set(covered).issubset(keys):
        raise ValueError('invalid whole-game identity/parent coverage')
    return games


def run(inventory,output,*,parent,trigger,device='cuda'):
    trigger=Path(trigger);result=json.loads((trigger/'RESULT.json').read_bytes())
    prior=json.loads((Path(parent)/'RESULT.json').read_bytes())
    if (not excluded(result,trigger) or result.get('learned_policy') is not True
            or result.get('reason')!='verified_no_kill_stall'
            or result.get('checkpoint',{}).get('sha256')!=prior['checkpoint']['sha256']):
        raise ValueError('actual verified model inactivity at this checkpoint required')
    proof=json.loads((trigger/'EXCLUDED_NO_KILL_STALL.json').read_bytes())
    if proof.get('controller')!='model' or not proof.get('excluded_from_training'):
        raise ValueError('AI collection inactivity cannot trigger this model recovery')
    if not all((result.get('cleanup')or{}).get(k) is True for k in
        ('private_native_gone','ports_released','loose_files_restored')):
        raise ValueError('model test cleanup not proved')
    evidence=dict(actual_model_game=str(trigger),result_sha256=sha(trigger/'RESULT.json'),
        exclusion_sha256=sha(trigger/'EXCLUDED_NO_KILL_STALL.json'),
        failed_game_used_for_training=False,failed_game_counted_as_defeat=False,
        same_weights_not_retested_before_training=True,training_pass='explicit_additional_epoch_on_retained_demonstrations')
    tree=ast.parse(Path(previous.__file__).read_bytes())
    node=next(n for n in tree.body if isinstance(n,ast.FunctionDef) and n.name=='run')
    changed=0
    for n in ast.walk(node):
        if isinstance(n,ast.Call) and isinstance(n.func,ast.Name) and n.func.id=='dict':
            keys={k.arg for k in n.keywords}
            if 'source_scope' in keys and 'all_parameters_trainable' in keys:
                n.keywords.extend([ast.keyword(arg='actual_failure_recovery',value=ast.Name(id='RECOVERY_EVIDENCE',ctx=ast.Load())),
                    ast.keyword(arg='previously_trained_data_repeated_explicitly',value=ast.Constant(value=True))])
                for k in n.keywords:
                    if k.arg=='source_scope':k.value=ast.Constant(value='all retained legal demonstration sources; explicit additional pass after actual model inactivity')
                changed+=1
    if changed!=1:raise ValueError('training manifest boundary changed')
    scope=dict(previous.__dict__,__file__=__file__,select_untrained_games=select_recovery_games,RECOVERY_EVIDENCE=evidence)
    exec(compile(ast.fix_missing_locations(ast.Module(body=[node],type_ignores=[])),__file__,'exec'),scope)
    return scope['run'](inventory,output,parent=parent,device=device)


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--inventory',required=True);p.add_argument('--output',required=True)
    p.add_argument('--parent',required=True);p.add_argument('--trigger',required=True);p.add_argument('--device',default='cuda')
    a=p.parse_args();run(a.inventory,a.output,parent=a.parent,trigger=a.trigger,device=a.device)
