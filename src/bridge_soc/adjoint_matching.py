"""One Adjoint Matching regression on trajectories of the current student."""
from dataclasses import dataclass
import math

import torch

from bridge_restore.bridge import broadcast


@dataclass
class AMResult:
    loss: torch.Tensor
    reward_values: torch.Tensor


def reward_image(terminal, mode):
    if mode == "raw":
        return terminal
    if mode == "clipped":
        return terminal.clamp(-1, 1)
    raise ValueError("reward input must be raw or clipped")


def _terminal_adjoint(terminal, reward, batch, beta, reward_input):
    with torch.enable_grad():
        terminal = terminal.detach().requires_grad_(True)
        values = reward(reward_image(terminal, reward_input), batch)
        if values.shape != (terminal.shape[0],):
            raise ValueError("Reward must return one scalar per image")
        adjoint, = torch.autograd.grad(-values.sum() / beta, terminal)
    return adjoint.detach(), values.detach()


def _drift_vjp(teacher, bridge, x, t, observation, adjoint):
    with torch.enable_grad():
        x = x.detach().requires_grad_(True)
        drift = bridge.reverse_drift(teacher, x, t, observation)
        vjp, = torch.autograd.grad(drift, x, grad_outputs=adjoint)
    return vjp.detach()


def _propagate_adjoint(teacher, bridge, observation, rollout, terminal_adjoint, solver="euler"):
    if solver not in ("euler", "heun"):
        raise ValueError("adjoint solver must be euler or heun")
    order = rollout.order
    observation = observation[order]
    # Identity transport on the last interval ending at zero.
    adjoint = terminal_adjoint[order]
    targets = torch.empty_like(adjoint)
    for i in range(len(rollout.active_counts) - 1, -1, -1):
        count = rollout.active_counts[i]
        targets[order[count:len(adjoint)]] = adjoint[count:]
        adjoint = adjoint[:count]
        if count == 0:
            break

        right_time = rollout.grid[i + 1].expand(count)
        dt = rollout.grid[i + 1] - rollout.grid[i]
        k1 = _drift_vjp(teacher, bridge, rollout.right_states[i], right_time,
                        observation[:count], adjoint)
        if solver == "heun":
            predicted_adjoint = (adjoint + dt * k1).detach()
            left_time = rollout.grid[i].expand(count)
            k2 = _drift_vjp(teacher, bridge, rollout.left_states[i], left_time,
                            observation[:count], predicted_adjoint)
            adjoint = (adjoint + 0.5 * dt * (k1 + k2)).detach()
        else:
            adjoint = (adjoint + dt * k1).detach()
    targets[order[:len(adjoint)]] = adjoint
    return targets


def adjoint_matching_loss(
    teacher, student, sampler, reward, batch, *, beta, reward_input, generator=None,
    adjoint_solver="euler",
):
    if not math.isfinite(beta) or beta <= 0:
        raise ValueError("beta must be finite and positive")
    observation = batch["xT"]
    indices = torch.randint(
        sampler.num_intervals, (len(observation),),
        device=observation.device, generator=generator,
    )
    with torch.no_grad():
        rollout = sampler.rollout(student, observation, indices, generator=generator,
                                  save_left_states=adjoint_solver == "heun")
    return _loss_on_rollout(teacher, student, sampler.bridge, reward, batch, rollout,
                            indices, beta, reward_input, adjoint_solver)


def _loss_on_rollout(teacher, student, bridge, reward, batch, rollout,
                     indices, beta, reward_input, adjoint_solver="euler"):
    observation = batch["xT"]
    adjoint, values = _terminal_adjoint(rollout.terminal, reward, batch, beta, reward_input)
    targets = _propagate_adjoint(teacher, bridge, observation, rollout, adjoint, adjoint_solver)
    times = rollout.grid[indices]
    with torch.no_grad():
        base = teacher(rollout.selected, times, observation=observation)
    prediction = student(rollout.selected, times, observation=observation)
    residual = prediction.float() - base.float() + broadcast(times.square(), prediction) * targets.float()
    weights = (len(rollout.grid) - 1) * (times - rollout.grid[indices + 1]) / times.pow(3)
    return AMResult((weights * residual.square().flatten(1).sum(1)).mean(), values)
