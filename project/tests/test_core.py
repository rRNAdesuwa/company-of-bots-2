from pathlib import Path
from promoter_coh2.bridge import emit_command
from promoter_coh2.env import PromoterCOH2Env
from promoter_coh2.reward import RewardWeights, calculate_reward

def test_env():
    env=PromoterCOH2Env(max_steps=2); obs,_=env.reset(seed=1); assert obs["spatial"].shape==(10,64,64)
    assert len(env.step(env.action_space.sample()))==5

def test_reward():
    total,parts=calculate_reward({"won":True,"captures":1},RewardWeights()); assert total>10 and sum(parts.values())==total

def test_bridge(tmp_path: Path):
    path=emit_command(tmp_path/"command.json",{"action":"move","target":[1,2]}); assert path.read_text().startswith('{"version":1')
