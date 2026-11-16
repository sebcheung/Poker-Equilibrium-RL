import numpy as np
import pyspiel
import pytest
import torch

from eval.exploitability import expected_values, exploitability
from eval.policy import UniformRandom
from nfsp_deepcfr.deep_cfr.solver import DeepCFRConfig, DeepCFRSolver, regret_matching, weighted_mse
from nfsp_deepcfr.nfsp.policy import NetworkPolicy

KUHN = pyspiel.load_game("kuhn_poker")
LEDUC = pyspiel.load_game("leduc_poker")


def test_regret_matching_normalises_positive_regret():
    assert regret_matching(np.array([2.0, -1.0, 1.0]), np.ones(3)).tolist() == pytest.approx([2 / 3, 0, 1 / 3])


def test_regret_matching_falls_back_to_best_legal_action():
    # Action 0 is illegal despite the highest advantage.
    out = regret_matching(np.array([5.0, -2.0, -1.0]), np.array([0.0, 1.0, 1.0]))
    assert out.tolist() == [0.0, 0.0, 1.0]


def test_weighted_mse_ignores_illegal_actions_and_weights_by_t():
    pred = torch.tensor([[1.0, 9.0], [0.0, 0.0]])
    target = torch.zeros(2, 2)
    mask = torch.tensor([[1.0, 0.0], [1.0, 1.0]])
    # Row 0 error 1 (illegal error ignored), row 1 error 0; weights 3 and 1 -> normalised 1.5, 0.5.
    assert weighted_mse(pred, target, mask, torch.tensor([3.0, 1.0])).item() == pytest.approx(0.75)


@pytest.mark.parametrize("game", [KUHN, LEDUC])
def test_traversal_value_is_unbiased_under_uniform_play(game):
    """At iteration 1 both strategies are uniform, so E[traverse] = uniform-vs-uniform game value."""
    solver = DeepCFRSolver(game, DeepCFRConfig(), np.random.default_rng(0))
    solver.iteration = 1
    root = game.new_initial_state()
    n = 3000 if game is KUHN else 1500
    for p in range(2):
        vals = np.array([solver.traverse(root.clone(), p) for _ in range(n)])
        exact = expected_values(game, UniformRandom(), UniformRandom())[p]
        assert abs(vals.mean() - exact) < 4 * vals.std() / np.sqrt(n)
        stored = solver.adv_mem[p].all()
        # Regret targets are zero on illegal actions and sigma-weighted to zero (uniform sigma).
        assert np.all(stored["target"][stored["mask"] == 0] == 0)
        sig = stored["mask"] / stored["mask"].sum(1, keepdims=True)
        assert np.allclose((sig * stored["target"]).sum(1), 0, atol=1e-4)
    s = solver.strat_mem.all()
    assert np.allclose(s["target"].sum(1), 1) and np.all(s["t"] == 1)


def test_few_iterations_beat_uniform_on_kuhn():
    torch.manual_seed(0)
    cfg = DeepCFRConfig(traversals=200, advantage_train_steps=200, strategy_train_steps=1000)
    solver = DeepCFRSolver(KUHN, cfg, np.random.default_rng(0))
    for _ in range(20):
        solver.iterate()
    solver.train_strategy_network()
    e = exploitability(KUHN, NetworkPolicy([solver.strategy_net] * 2, 2))
    assert e < 0.25 < 11 / 24


def test_traversal_uses_sigma_weighted_baseline_and_linear_weights():
    """With a fixed non-uniform strategy, stored regrets must be v(a) - sigma.v, tagged with t."""
    solver = DeepCFRSolver(KUHN, DeepCFRConfig(), np.random.default_rng(0))
    solver.iteration = 3
    for p in range(2):
        net = torch.nn.Linear(KUHN.information_state_tensor_size(), 2)
        with torch.no_grad():
            net.weight.zero_()
            net.bias.copy_(torch.tensor([3.0, 1.0]))  # regret matching -> sigma = [0.75, 0.25] everywhere
        solver.adv_nets[p] = net
    root = KUHN.new_initial_state()
    for _ in range(300):
        solver.traverse(root.clone(), 0)
    sigma = np.array([0.75, 0.25])
    adv = solver.adv_mem[0].all()
    assert len(adv["t"]) > 0 and np.all(adv["t"] == 3)
    assert np.allclose(adv["target"] @ sigma, 0, atol=1e-5)  # a uniform baseline would not cancel
    assert np.abs(adv["target"]).max() > 0.1
    strat = solver.strat_mem.all()
    assert np.allclose(strat["target"], sigma) and np.all(strat["t"] == 3)


def test_layer_norm_switch_is_off_by_default_and_sits_before_the_output_layer():
    from torch import nn
    from nfsp_deepcfr.networks import MLP
    assert not any(isinstance(m, nn.LayerNorm) for m in MLP(4, [8, 8], 2))
    net = MLP(4, [8, 8], 2, layer_norm=True)
    assert isinstance(net[-2], nn.LayerNorm) and net[-2].normalized_shape == (8,) and isinstance(net[-1], nn.Linear)
    solver = DeepCFRSolver(KUHN, DeepCFRConfig(traversals=5, advantage_train_steps=2, strategy_train_steps=2,
                                               layer_norm=True), np.random.default_rng(0))
    solver.iterate()
    solver.train_strategy_network()
    for net in (*solver.adv_nets, solver.strategy_net):
        assert any(isinstance(m, nn.LayerNorm) for m in net)
