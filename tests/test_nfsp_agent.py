import numpy as np
import pyspiel
import pytest
import torch

from eval.exploitability import exploitability
from eval.policy import to_tabular
from nfsp_deepcfr.nfsp.agent import NFSPAgent, NFSPConfig
from nfsp_deepcfr.nfsp.policy import NetworkPolicy

OBS = np.ones(4, dtype=np.float32)
MASK = np.ones(2, dtype=np.float32)


def make(**kw):
    base = dict(hidden=[16], replay_capacity=1000, reservoir_capacity=1000, min_buffer_to_learn=32,
                batch_size=32, learn_every=10**9, optimizer="adam", rl_lr=0.01, sl_lr=0.01)
    torch.manual_seed(0)
    return NFSPAgent(4, 2, NFSPConfig(**{**base, **kw}), np.random.default_rng(0))


@pytest.mark.parametrize("eta,expected", [(0.0, 0), (1.0, 50)])
def test_reservoir_only_stores_best_response_actions(eta, expected):
    ag = make(anticipatory=eta)
    for _ in range(50):
        ag.start_episode()
        ag.act(OBS, MASK)
    assert len(ag.reservoir) == expected


def test_acting_triggers_learning_of_both_networks():
    ag = make(anticipatory=1.0, learn_every=4, min_buffer_to_learn=8, batch_size=8)
    q0 = [p.clone() for p in ag.q.parameters()]
    pi0 = [p.clone() for p in ag.pi.parameters()]
    for _ in range(40):
        ag.start_episode()
        a = ag.act(OBS, MASK)
        ag.add_transition(OBS, a, 1.0, OBS, np.zeros(2, np.float32), True)
    assert ag.learn_steps > 0 and not any(np.isnan(ag.last_losses))
    assert any(not torch.equal(a, b) for a, b in zip(q0, ag.q.parameters()))
    assert any(not torch.equal(a, b) for a, b in zip(pi0, ag.pi.parameters()))


def test_epsilon_decays_linearly():
    ag = make(eps_start=0.1, eps_end=0.0, eps_decay_steps=100)
    assert ag.epsilon == pytest.approx(0.1)
    ag.steps = 50
    assert ag.epsilon == pytest.approx(0.05)
    ag.steps = 500
    assert ag.epsilon == pytest.approx(0.0)


def test_q_learns_one_step_bandit():
    ag = make(target_update_every=10)
    for _ in range(300):
        for a in (0, 1):
            ag.add_transition(OBS, a, float(a), np.zeros(4, np.float32), np.zeros(2, np.float32), True)
    for _ in range(300):
        ag._learn_q()
    with torch.no_grad():
        q = ag.q(torch.from_numpy(OBS)[None])[0].tolist()
    assert q[1] == pytest.approx(1.0, abs=0.1) and q[0] == pytest.approx(0.0, abs=0.1)


def test_q_target_respects_next_state_mask():
    # Next state's only legal action is 0; target must ignore action 1 even if it has a higher Q.
    ag = make(target_update_every=1)
    with torch.no_grad():
        ag.q_target[-1].bias.copy_(torch.tensor([0.0, 100.0]))
        ag.q_target[-1].weight.zero_()
    ag.add_transition(OBS, 0, 0.5, OBS, np.array([1, 0], np.float32), False)   # only action 0 legal
    ag.add_transition(OBS, 0, 0.5, OBS, np.array([1, 1], np.float32), False)   # both legal
    ag.add_transition(OBS, 0, -1.0, OBS, np.array([0, 0], np.float32), True)   # terminal
    b = {k: torch.from_numpy(v) for k, v in ag.replay.all().items()}
    assert ag.td_target(b).tolist() == pytest.approx([0.5, 100.5, -1.0])


def test_average_policy_fits_reservoir():
    ag = make(anticipatory=1.0, eps_start=0.0, eps_end=0.0)
    for i in range(200):
        ag.reservoir.add(obs=OBS, action=int(i % 10 < 7), mask=MASK)  # exactly 70% action 1
    for _ in range(500):
        ag._learn_pi()
    with torch.no_grad():
        p = torch.softmax(ag.pi(torch.from_numpy(OBS)[None]), -1)[0].tolist()
    assert p[1] == pytest.approx(0.7, abs=0.07)


def test_network_policy_is_valid_on_leduc():
    game = pyspiel.load_game("leduc_poker")
    torch.manual_seed(0)
    nets = [torch.nn.Linear(30, 3) for _ in range(2)]
    tab = to_tabular(game, NetworkPolicy(nets, 3))
    probs = tab.action_probability_array
    assert np.allclose(probs.sum(1), 1) and np.all(probs[tab.legal_actions_mask == 0] == 0)
    assert 0 < exploitability(game, NetworkPolicy(nets, 3)) < 5
    s = tab.states[0]
    single = NetworkPolicy(nets, 3).action_probabilities(s)
    assert set(single) == set(s.legal_actions())
