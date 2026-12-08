"""CPU PushT evaluation on the frozen development protocol."""
from pathlib import Path

import numpy as np
import torch

from .config import ROOT, read_json, write_json
from .models import load_checkpoint
from .statistics import validate_records


@torch.inference_mode()
def rollout(env, policy, seed, generator, spec, expected, video=None):
    observation, _ = env.reset(seed=seed)
    initial = observation.tolist()
    if initial != expected:
        raise ValueError(f'PushT reset differs from the frozen initial state: {seed}')
    writer = None
    if video is not None:
        import cv2

        frame = env.render()
        height, width = frame.shape[:2]
        writer = cv2.VideoWriter(str(video), cv2.VideoWriter_fourcc(*'mp4v'), env.metadata['render_fps'], (width, height))
        if not writer.isOpened():
            writer.release()
            raise RuntimeError(f'Could not open video writer: {video.name}')
    step, peak, peak_step = 0, -1.0, 0
    terminated = truncated = False
    try:
        if writer is not None:
            writer.write(cv2.cvtColor(frame, cv2.COLOR_RGB2BGR))
        while not (terminated or truncated):
            state = torch.as_tensor(observation, dtype=policy.state_mean.dtype).unsqueeze(0)
            block = policy.sample(state, steps=spec['euler'], generator=generator)[0]
            actions = np.clip(block[:spec['execute']].numpy(), env.action_space.low, env.action_space.high)
            for action in actions:
                observation, _, terminated, truncated, info = env.step(action)
                step += 1
                coverage = float(info['coverage'])
                if coverage > peak:
                    peak, peak_step, peak_pose = coverage, step, info['block_pose'].tolist()
                if writer is not None:
                    writer.write(cv2.cvtColor(env.render(), cv2.COLOR_RGB2BGR))
                if terminated or truncated:
                    break
    finally:
        if writer is not None:
            writer.release()
    success = peak > spec['success_coverage_strictly_above']
    if success != bool(info['is_success']) or not 0 < step <= spec['max_episode_steps']:
        raise RuntimeError('Environment success or stopping rule differs from the archived protocol.')
    return dict(seed=seed, success=success, steps=step, peak_coverage=peak, peak_step=peak_step,
                peak_block_pose=peak_pose, final_coverage=coverage, final_block_pose=info['block_pose'].tolist(),
                goal_pose=info['goal_pose'].tolist(), initial_observation=initial, peak_to_final_drop=peak - coverage)


def evaluate(config, checkpoint_path, output, expected_sha256=None, record_video=False):
    import gymnasium as gym
    import gym_pusht  # noqa: F401  Imported for environment registration.

    torch.set_num_threads(1)
    settings = config['evaluation']
    protocol = read_json(ROOT / settings['protocol'])
    spec = protocol['environment']
    if any(spec[k] != settings[k] for k in ('horizon', 'execute', 'euler')):
        raise ValueError('Sampling configuration differs from the frozen protocol.')
    if spec['max_episode_steps'] != settings['max_steps'] or spec['success_coverage_strictly_above'] != settings['threshold']:
        raise ValueError('Evaluation settings differ from the frozen protocol.')
    sealed_start, sealed_end = protocol['sealed_environment_bounds']
    if any(sealed_start <= seed <= sealed_end for group in protocol['pairs'].values() for seed, _ in group):
        raise ValueError('The frozen development protocol cannot include the reserved test starts.')
    policy, checkpoint = load_checkpoint(config, checkpoint_path, expected_sha256)
    if (checkpoint['epoch'], checkpoint['weight_type']) != (protocol['checkpoint_epoch'], protocol['primary_weights']):
        raise ValueError('The frozen comparison expects epoch-80 EMA weights.')
    output = Path(output)
    output.mkdir(parents=True, exist_ok=False)
    if record_video:
        import cv2

        cv2.setNumThreads(1)
    env = gym.make(spec['id'], **{k: spec[k] for k in ('obs_type', 'render_mode', 'visualization_width',
                                                     'visualization_height', 'max_episode_steps')})
    generator = torch.Generator(device='cpu')
    selected = {tuple(k) for k in protocol['replay_pairs']} if record_video else set()
    rows = []
    try:
        for batch, cases in protocol['pairs'].items():
            for seed, noise in cases:
                video = output / f'{batch}_{seed}_{noise}.mp4' if (seed, noise) in selected else None
                row = rollout(env, policy, seed, generator.manual_seed(noise), spec,
                              protocol['initial_observations'][str(seed)], video)
                rows.append(dict(row, batch=batch, noise_seed=noise, checkpoint_epoch=checkpoint['epoch'],
                                 replay=video.name if video else None))
    finally:
        env.close()
    result = {config['name']: rows}
    validate_records(result, protocol)
    write_json(output / 'episodes.json', result)
