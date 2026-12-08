"""Euler integration in normalized action space, shared by all archived policies."""
import torch


@torch.inference_mode()
def sample_euler(policy, states, steps=40, generator=None):
    if steps < 1:
        raise ValueError('Euler sampling requires at least one step.')
    x = torch.randn((states.shape[0], policy.horizon, 2), device=states.device,
                    dtype=states.dtype, generator=generator)
    dt = 1.0 / steps
    for step in range(steps):
        t = states.new_full((states.shape[0], 1), step * dt)
        x = x + dt * policy(states, x, t)
    return x * policy.action_std + policy.action_mean
