import pytest
import torch

from bridge_restore.bridge import VEBridge
from bridge_restore.sampling import SDESampler
from bridge_soc.adjoint_matching import _propagate_adjoint
from bridge_soc.sampling import SOCSampler


class Denoiser(torch.nn.Module):
    def forward(self, x, t, observation):
        assert (t > 0).all()
        return .4 * x + t[:, None, None, None] * observation


def test_legacy_and_soc_stochastic_steps():
    bridge = VEBridge(sigma_min=.07)
    baseline = SDESampler(bridge, num_steps=3, clip_output=False)
    soc = SOCSampler(bridge, num_steps=3, clip_output=False)
    xT = torch.randn(4, 3, 4, 4)
    model = Denoiser()
    grid = baseline.make_time_grid("cpu")
    reference = xT
    generator = torch.Generator().manual_seed(5)
    for t, next_t in zip(grid, grid[1:]):
        dt = next_t - t
        predicted = model(reference, t.expand(len(reference)), xT)
        drift = 2 * (reference - predicted) / t
        noise = torch.randn(reference.shape, generator=generator)
        reference = reference + drift * dt + (2*t).sqrt() * (-dt).sqrt() * noise

    denoised = model(reference, grid[-1].expand(len(reference)), xT)
    generator = torch.Generator().manual_seed(5)
    legacy = baseline.sample(model, xT, generator)
    torch.testing.assert_close(legacy.reconstruction, denoised, atol=0, rtol=0)

    generator = torch.Generator().manual_seed(5)
    rollout = soc.rollout(model, xT, torch.tensor([3, 0, 2, 0]), generator)
    torch.testing.assert_close(rollout.terminal, 2 * denoised - reference)
    generator = torch.Generator().manual_seed(5)
    sample = soc.sample(model, xT, generator, clip_output=True)
    torch.testing.assert_close(sample.reconstruction, rollout.terminal.clamp(-1, 1))
    torch.testing.assert_close(sample.raw_reconstruction, rollout.terminal)
    torch.testing.assert_close(legacy.raw_reconstruction, denoised)
    assert sample.nfe == legacy.nfe == 4
    assert model.training


@pytest.mark.parametrize("solver", ["euler", "heun"])
def test_active_adjoint_matches_single_images(solver):
    bridge = VEBridge(sigma_min=.07)
    soc = SOCSampler(bridge, num_steps=3)
    model = Denoiser().eval()
    xT = torch.randn(5, 3, 4, 4)
    a_N = torch.randn_like(xT)
    for indices in (torch.tensor([3, 0, 2, 0, 3]), torch.full((5,), 3)):
        rollout = soc.rollout(model, xT, indices, torch.Generator().manual_seed(5),
                              save_left_states=solver == "heun")
        actual = _propagate_adjoint(model, bridge, xT, rollout, a_N, solver)
        expected = []
        for k, adjoint in zip(indices.tolist(), a_N):
            for i in range(soc.num_steps - 1, k - 1, -1):
                t = rollout.grid[i + 1]
                dt = t - rollout.grid[i]
                k1 = 2 * .6 / t * adjoint
                if solver == "heun":
                    k2 = 2 * .6 / rollout.grid[i] * (adjoint + dt * k1)
                    adjoint = adjoint + .5 * dt * (k1 + k2)
                else:
                    adjoint = adjoint + dt * k1
            expected.append(adjoint)
        torch.testing.assert_close(actual, torch.stack(expected))


def test_heun_rollout_stores_matching_left_states():
    bridge = VEBridge(sigma_min=.07)
    soc = SOCSampler(bridge, num_steps=3)
    model = Denoiser()
    xT = torch.randn(5, 3, 4, 4)
    indices = torch.tensor([3, 0, 2, 0, 1])
    generator = torch.Generator().manual_seed(5)
    euler = soc.rollout(model, xT, indices, generator)
    rng = generator.get_state()
    generator.manual_seed(5)
    heun = soc.rollout(model, xT, indices, generator, save_left_states=True)
    assert euler.left_states is None
    torch.testing.assert_close(heun.terminal, euler.terminal, atol=0, rtol=0)
    torch.testing.assert_close(generator.get_state(), rng, atol=0, rtol=0)
    for i, count in enumerate(heun.active_counts):
        order = heun.order[:count]
        selected = indices[order] == i
        torch.testing.assert_close(heun.left_states[i][selected], heun.selected[order[selected]])
        if i > 0:
            previous_count = heun.active_counts[i - 1]
            torch.testing.assert_close(heun.left_states[i][:previous_count], heun.right_states[i - 1])


@pytest.mark.parametrize("solver,minimum_ratio", [("euler", 1.8), ("heun", 3.5)])
def test_adjoint_convergence(solver, minimum_ratio):
    bridge = VEBridge(sigma_min=.5)
    model = Denoiser().eval()
    xT = torch.ones(1, 1, 1, 1, dtype=torch.float64)
    terminal = torch.ones_like(xT)
    errors = []
    # For this teacher, da/dt = -1.2 a/t on the positive-time interval.
    for steps in (32, 64):
        sampler = SOCSampler(bridge, num_steps=steps)
        rollout = sampler.rollout(model, xT, torch.tensor([0]),
                                  torch.Generator().manual_seed(5),
                                  save_left_states=solver == "heun")
        actual = _propagate_adjoint(model, bridge, xT, rollout, terminal, solver)
        expected = (rollout.grid[-2].double() / rollout.grid[0].double()).pow(1.2)
        errors.append(abs(actual.item() - expected.item()))
    assert errors[0] / errors[1] > minimum_ratio


@pytest.mark.parametrize("interpolation", ["linear", "brownian_bridge"])
def test_rk4_midpoint_and_active_targets(interpolation):
    class QuadraticTeacher(torch.nn.Module):
        def forward(self, x, t, observation):
            return x.square()

    bridge = VEBridge(sigma_min=.5)
    sampler = SOCSampler(bridge, num_steps=1)
    model = QuadraticTeacher()
    observation = torch.tensor([.1, .2, .3]).reshape(3, 1, 1, 1)
    rollout = sampler.rollout(model, observation, torch.tensor([1, 0, 0]),
                              torch.Generator().manual_seed(7), save_left_states=True)
    terminal = torch.ones_like(observation)
    generator = torch.Generator().manual_seed(12)
    before = torch.get_rng_state()
    actual = _propagate_adjoint(model, bridge, observation, rollout, terminal, "rk4",
                                interpolation, generator)
    assert torch.equal(before, torch.get_rng_state())
    left, right = rollout.left_states[0], rollout.right_states[0]
    t0, t1 = rollout.grid[:2]
    h = t1 - t0
    mid = (left + right) / 2
    reference = torch.Generator().manual_seed(12)
    if interpolation == "brownian_bridge":
        mid += (t0 * (-h) / 2).sqrt() * torch.randn(mid.shape, generator=reference)
    assert torch.equal(reference.get_state(), generator.get_state())
    jac_mid = 2 * (1 - 2 * mid) / ((t0 + t1) / 2)
    k1 = 2 * (1 - 2 * right) / t1
    k2 = jac_mid * (1 + h * k1 / 2)
    k3 = jac_mid * (1 + h * k2 / 2)
    k4 = 2 * (1 - 2 * left) / t0 * (1 + h * k3)
    expected = 1 + h * (k1 + 2 * k2 + 2 * k3 + k4) / 6
    torch.testing.assert_close(actual[1:], expected)
    torch.testing.assert_close(actual[:1], terminal[:1])
