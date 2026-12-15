import math

import cpu4
import numpy as np
import pytest
import torch
from torch.nn import functional as F

import data
import trajectory as tr
from audit import inspect_source, no_embedding
from export import export, load_model
from legacy import BASE, CHECKPOINTS, HEADER, read_bin, mix2
from model import Unified, intents, pack, planes, signals
from native import build, legacy_parity, runtime_parity, stress_observations
from sadl import excitation, geometry, moment, sadl
from train import OUT, action_features, actor_args, distributions, fit, log_probs, objective, ppo, prepare
from reply import Anchored, calibrate
from real_probe import replay_contrast


@pytest.fixture(autouse=True)
def seed():
    torch.set_num_threads(4)
    torch.manual_seed(123)


@pytest.fixture
def setup():
    net = Unified()
    d = prepare(net, data.synthetic(24, 91))
    return net, d


def test_no_embedding(setup):
    net, _ = setup
    assert no_embedding(net)["embedding_layers"] == 0
    for source in ("nn.Embedding(5, 4)", "from torch.nn import Embedding as E",
                   "torch.nn.functional.embedding(x, w)", "v[x]", "F.one_hot(b)", "{1: 4}"):
        with pytest.raises(AssertionError):
            inspect_source(source)


def test_bytes_padding_nul_and_causality(setup):
    net, d = setup
    tokens = pack(["A\0水", "", "B"])
    assert tokens[0].tolist() == list("A\0水".encode())
    assert tokens[1].eq(-1).all()
    assert planes(torch.tensor([255])).sum() == 8
    x = pack(["aB", "aC"])
    assert torch.equal(signals(x)[0, 0], signals(x)[1, 0])
    s = net.online.observe(d["field"][:3, 0], d["dt"][:3, 0])
    h = net.online.listen(s, tokens)
    assert torch.equal(h.h[1], s.h[1])
    single = net.online.listen(type(s)(*(v[2:] for v in s)), pack(["B"]))
    torch.testing.assert_close(single.h[0], h.h[2])
    assert torch.equal(net.online.listen(s, pack([""]*3)).h, s.h)
    a = net.teacher(s, tokens, pack(["xyz"]*3))
    b = net.teacher(s, tokens, pack(["xya"]*3))
    torch.testing.assert_close(a[:, :3], b[:, :3])


def test_same_cfc_gradients_and_history(setup):
    net, d = setup
    with torch.no_grad():
        net.actor.motor.weight.normal_(std=.1)
    s = net.online.observe(d["field"][:, 0], d["dt"][:, 0])
    text = net.online.listen(s, d["command"])
    out = net.actor(s.z, text.z-s.z, *actor_args(net, d))
    assert (s.z-text.z).abs().mean() > .01
    for value in (out.point, out.macro, out.micro, net.byte_logits(text)):
        grads = torch.autograd.grad(value.square().mean(),
                                    (net.online.loop.weight, net.online.sensory.weight,
                                     net.online.field.weight, net.online.project.weight),
                                    retain_graph=True)
        assert all(g.norm() > 0 for g in grads)
    seq = net.online.sequence(d["field"], d["dt"])
    for j in (1, 2):
        s = net.online.observe(d["field"][:, j], d["dt"][:, j], s.h)
        torch.testing.assert_close(seq.z[:, j], s.z)
    assert not torch.allclose(net.predict(s.z, d["action"]), net.predict(s.z, -d["action"]))


def test_asymmetric_gradients_shared_operator(setup):
    net, d = setup
    with torch.no_grad():
        net.actor.motor.weight.normal_(std=.1)
    z, successor, goal = [torch.randn(24, 32, requires_grad=True) for _ in range(3)]
    local, future = intents(z, successor, goal)
    for i, delta in enumerate((local, future)):
        net.zero_grad()
        z.grad = successor.grad = None
        net.actor(z, delta, *actor_args(net, d)).macro.sum().backward()
        assert z.grad.norm() > 0 and net.actor.motor.weight.grad.norm() > 0
        assert (successor.grad is not None) == (i == 0)
        assert goal.grad is None


def test_ema_and_training(setup):
    net, d = setup
    orig = net.target.loop.weight.clone()
    with torch.no_grad():
        net.online.loop.weight.add_(1)
    net.update_target(.75)
    torch.testing.assert_close(orig+.25, net.target.loop.weight)
    assert not net.target.loop.weight.requires_grad
    with pytest.raises(ValueError):
        net.update_target(2)
    before = net.base.macro.w1.clone()
    h = fit(net, d, 3, 32, batch=16, verbose=False)
    assert math.isfinite(h[-1]["loss"])
    assert torch.equal(before, net.base.macro.w1)
    assert all(p.grad is None for p in net.target.parameters())
    assert net.predictor[0].weight.grad.norm() > 0
    assert net.readout[0].weight.grad.norm() > 0


def test_sadl_deficit_grad_and_scale():
    h = (torch.randn(120, 16)*.005+1).requires_grad_()
    z = (.5*torch.randn(120, 8)).requires_grad_()
    loss, s, m = sadl(h, z)
    assert m["demand"] > m["supply"] and s.item() > 0
    gh, gz = torch.autograd.grad(s, (h, z), allow_unused=True)
    assert gz is None and torch.isfinite(gh).all() and gh.norm() > 0
    assert torch.autograd.grad(loss, z)[0].norm() > 0
    _, scaled, _ = sadl(h*5, z)
    torch.testing.assert_close(s, scaled)
    _, s0, _ = sadl(h, torch.zeros_like(z))
    assert s0.item() == 0
    assert geometry(torch.zeros_like(h))["effective_rank"] == 0
    with pytest.raises(ValueError):
        sadl(h[:1], z[:1])


def test_transmission_deficit_and_spectrum():
    # Centered, orthogonal columns are maximum-excitation at the permitted rank.
    q, _ = torch.linalg.qr(torch.cat((torch.ones(51, 1), torch.randn(51, 12)), 1).double())
    h = q[:, 1:7].clone().requires_grad_()
    z = (q[:, 7:]*3+.1*h.detach()).requires_grad_()
    _, s, metrics = sadl(h, z)
    assert abs(excitation(h, moment(h)[1], 10).item()-1) < 1e-6
    assert metrics["k_tr"] < metrics["k_exc"] and s > 0
    s.backward()
    assert h.grad.norm() > 0 and z.grad is None
    assert abs((h.grad*h).sum()) < 1e-6
    assert abs(geometry(h)["effective_rank"]-6) < 1e-6
    _, ok, _ = sadl(h, h.detach()*.15)
    assert ok == 0


def test_softmax_gates_and_ppo(setup):
    net, d = setup
    s = net.online.observe(d["field"][:, 0], d["dt"][:, 0])
    pol = net.actor(s.z, s.z*0, *actor_args(net, d))
    d["temp"][:] = torch.tensor([.5, .25, .3, .25])
    d["mbias"][:, 4] = -.35
    d["gmask"][:, 1:] = 1
    d["gates"][:, 1] = 1
    d["mmask"][0] = False
    d["choice"][0, 0] = -1
    d["pmask"][1] = False
    d["choice"][1, 2] = -1
    cats, gates = distributions(pol, d)
    assert cats[0][0].exp().sum() == 0
    torch.testing.assert_close(cats[0][1, 4:6], F.log_softmax(
        (pol.macro[1, 4:6] + torch.tensor([-.35, 0.]))/.5, -1))
    torch.testing.assert_close(gates[:, 1], ((pol.macro[:, 20]-.6)/.25).clamp(-20, 20))
    lp, mask = log_probs(pol, d)
    assert not mask[0, 0] and not mask[1, 2] and lp[1, 2] == 0
    assert torch.isfinite(lp).all()
    d["old_logp"] = lp.detach()-math.log(2)
    adv = torch.ones(len(lp))
    loss = ppo(pol, d, adv, pol.value)
    assert loss.item() == pytest.approx(-1.2)
    d["old_logp"] = lp.detach()-math.log(5)
    assert ppo(pol, d, -adv, pol.value).item() == pytest.approx(3)
    d["old_logp"] = lp.detach()
    ppo(pol, d, adv, pol.value+1).backward()
    assert net.actor.value[-1].weight.grad.norm() > 0
    assert net.actor.motor.weight.grad.norm() > 0
    assert action_features(d)[1, 31:47].abs().sum() == 0


def test_matched_control_ignores_text(setup):
    net, d = setup
    loss, _ = objective(net, d, multimodal=False)
    loss.backward()
    assert net.online.sensory.weight.grad.abs().sum() == 0
    assert net.readout[-1].weight.grad.abs().sum() == 0
    assert net.actor.motor.weight.grad.norm() > 0


def test_v1_bad_headers_and_values(tmp_path):
    raw = (CHECKPOINTS/"soviet_lnn_moe.bin").read_bytes()
    p = tmp_path/"broken.bin"
    for bad in (raw[:24], raw[:-1], raw+b"!", b"X"+raw[1:],
                raw[:16]+b"\xff"*4+raw[20:], raw[:-4]+b"\xff"*4):
        p.write_bytes(bad)
        with pytest.raises(ValueError):
            read_bin(p)


def test_c_oracle_upgrade_and_export(tmp_path):
    lib, _ = build()
    inputs = stress_observations(32)
    for faction in (0, 1):
        p = tmp_path/"v7.bin"
        src = CHECKPOINTS / ("soviet_lnn_moe.bin" if faction == 0 else "ostheer_lnn_moe.bin")
        p.write_bytes(HEADER.pack(b"COH2LNNMOE_V1", faction, 1, 2, BASE, 0., 0., 0., 0.) +
                      src.read_bytes()[48:48+4*BASE])
        assert legacy_parity(lib, p, inputs)["point"] == 0
    net = Unified(CHECKPOINTS/"soviet_lnn_moe.bin")
    with torch.no_grad():
        net.actor.motor.weight.normal_(std=.1)
    result = runtime_parity(lib, net, inputs, "test.mja")
    assert result["reply_matches"] == result["n"]
    raw = (OUT/"test.mja").read_bytes()
    corrupt = tmp_path/"bad.mja"
    for bad in (raw[:-1], raw+b"!", raw[:567]+bytes([raw[567]^1])+raw[568:]):
        corrupt.write_bytes(bad)
        assert lib.probe_load(bytes(corrupt)) == 0
    with pytest.raises(ValueError):
        export(net, 0, "../bad.mja")


def fixture(path, ambiguous=False):
    hdr = np.zeros(1, tr.HEADER)
    ma, mi, pt = np.zeros(4, tr.MAC), np.zeros(8, tr.MIC), np.zeros(2, tr.PT)
    hdr["magic"], hdr["n_mac"], hdr["n_mic"], hdr["n_pt"] = 0x47594d32, 4, 8, 2
    ma["dt"], mi["dt"] = 1, 1
    ma["t_sec"] = [1, 2, 3, 4]
    ma["n_cands"], ma["cand_idx"][:, 0] = 1, 7
    mi["t_sec"] = np.repeat(ma["t_sec"], 2)
    mi["sq_id"] = np.tile([5, 9], 4)
    mi["ord_mask"], mi["chosen_ord"] = 2, 1
    mi["h_in"][:, 0] = np.arange(8)
    pt["pf"][:, :, 14] = -1
    pt["t_sec"], pt["n_cands"] = 1, 2
    pt["sq_h"] = mi["h_in"][[3, 2]]
    pt["chosen_ci"] = [1, 0]
    if ambiguous:
        mi["h_in"][3] = mi["h_in"][2]
    path.write_bytes(b"".join(part.tobytes() for part in (hdr, ma, mi, pt)))


def test_gym2_association_and_damaged_input(tmp_path):
    path = tmp_path/"fixture.traj"
    fixture(path)
    hdr, ma, mi, pt = tr.load(path)
    windows, pairs = tr.join(ma, mi, pt)
    assert len(windows) == 4 and pairs == {0: 1, 1: 0}
    batch, info = data.real(path, 16)
    assert info["matched"] == 2 and batch["choice"][:, 0].eq(7).all()
    fixture(path, True)
    assert tr.join(*tr.load(path)[1:])[1] == {}
    raw = path.read_bytes()
    for bad in (raw[:-1], raw+b"!", b"GYM2"+raw[4:], raw[:28]+b"\xff"*4+raw[32:],
                raw[:128]+b"\xff"*4+raw[132:]):
        path.write_bytes(bad)
        with pytest.raises(ValueError):
            tr.load(path)
    mi["ord_mask"][0] = 0
    path.write_bytes(b"".join(part.tobytes() for part in (hdr, ma, mi, pt)))
    with pytest.raises(ValueError):
        tr.load(path)


def test_ties_and_permutation(setup):
    experts = torch.arange(8.).view(1, 8, 1)
    assert mix2(torch.zeros(1, 8), experts).item() == pytest.approx(.5, abs=1e-6)
    net, d = setup
    s = net.online.observe(d["field"][:, 0], d["dt"][:, 0])
    with torch.no_grad():
        net.actor.motor.weight.normal_(std=.1)
    a = net.actor(s.z, -s.z, *actor_args(net, d))
    d["pf"], d["point_prior"] = d["pf"].flip(1), d["point_prior"].flip(1)
    b = net.actor(s.z, -s.z, *actor_args(net, d))
    torch.testing.assert_close(a.point, b.point.flip(1))
    torch.testing.assert_close(a.micro, b.micro)


def test_anchor_round_trip(setup, tmp_path):
    net, d = setup
    tuned = calibrate(net, d, steps=3)
    assert not torch.equal(net.readout[-1].weight, tuned.readout[-1].weight)
    path = tmp_path/"inference.pt"
    torch.save({"format": "MJA2", "weights": tuned.state_dict()}, path)
    loaded = load_model(path)
    assert isinstance(loaded, Anchored)
    assert no_embedding(loaded)["embedding_layers"] == 0
    s = loaded.online.observe(d["field"][:, 0], d["dt"][:, 0])
    a = loaded.teacher(s, d["command"], d["reply"])
    prompt = loaded.online.listen(s, d["command"])
    torch.testing.assert_close(a[:, 0], loaded.byte_logits(prompt))
    assert tuned.generate(s, d["command"], 8) == loaded.generate(s, d["command"], 8)
    assert export(loaded, 0, "test_anchor.mja").read_bytes()[:4] == b"MJA2"


def test_no_command_effect_before_residual_training(setup):
    net, d = setup
    probe = replay_contrast(net, d)
    for head in ("macro", "micro", "point"):
        assert probe[head]["eligible"] == 24
        for lang in ("zh",):
            assert probe[head][lang]["mean_target_delta"] == 0


def test_masked_direct_choice_does_not_see_future(setup):
    net, d = setup
    with torch.no_grad():
        net.actor.motor.weight.normal_(std=.1)
    def policy(batch):
        prepare(net, batch)
        state = net.online.observe(batch["field"][:, 0], batch["dt"][:, 0])
        return net.control(state, batch["previous"], batch["prior"], batch["pf"],
                           batch["point_prior"], data=batch["command"])
    a = policy(d)
    d["mx"][:, 1:] += 7
    d["sx"][:, 1:] *= -3
    d["choice"][:, 1] = 10
    d["pf"][:, :, 14:] = -1
    b = policy(d)
    torch.testing.assert_close(a.macro, b.macro)
    torch.testing.assert_close(a.micro, b.micro)
    torch.testing.assert_close(a.value, b.value)
