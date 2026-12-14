"""Headless evaluation of Meta-World policies that use the 39-D state."""

from collections.abc import Callable
from contextlib import contextmanager
from dataclasses import dataclass

import metaworld
import mujoco
import numpy as np
from numpy.typing import ArrayLike


@dataclass(frozen=True)
class Rollout:
    reset_seed: int
    steps: int
    success: bool


@contextmanager
def evaluation_environment(task_name: str):
    benchmark = metaworld.MT1(task_name, seed=42)
    env = benchmark.train_classes[task_name](render_mode=None)
    try:
        env.set_task(benchmark.train_tasks[0])
        env.reset()
        # Match the LeRobot 0.7.0 Meta-World wrapper's reset protocol.
        env._freeze_rand_vec = False
        env.seeded_rand_vec = True
        yield env
    finally:
        env.close()


def check_observation(observation: np.ndarray) -> None:
    if observation.shape != (39,) or not np.isfinite(observation).all():
        raise RuntimeError(f"Expected a finite 39-D observation, got {observation!r}")


def reset_episode(env, reset_seed, *, fresh_frame=False):
    env.seed(reset_seed)
    observation, _ = env.reset(seed=reset_seed)
    if fresh_frame:
        # Match train_vla/s5_eval_frame0_fixed.py without taking a simulator step.
        mujoco.mj_forward(env.model, env.data)
        env._prev_obs = env._get_curr_obs_combined_no_goal().copy()
        observation = env._get_obs()
    check_observation(observation)
    return observation


def evaluate_rollouts(
    env,
    predict_action: Callable[[np.ndarray], ArrayLike],
    *,
    n_episodes: int = 20,
    max_steps: int = 500,
    seed: int = 1000,
    fresh_frame: bool = False,
) -> list[Rollout]:
    """Evaluate one policy on a new seeded reset for each episode."""
    if n_episodes < 1 or not 1 <= max_steps <= 500:
        raise ValueError("Require at least one episode and a step limit between 1 and 500")

    action_space = env.action_space
    rollouts = []
    for reset_seed in range(seed, seed + n_episodes):
        observation = reset_episode(env, reset_seed, fresh_frame=fresh_frame)
        for step in range(1, max_steps + 1):
            action = np.asarray(predict_action(observation), dtype=action_space.dtype)
            if action.shape != (4,) or not np.isfinite(action).all():
                raise ValueError(f"Expected one finite 4-D action, got {action!r}")
            action = np.clip(action, action_space.low, action_space.high)
            observation, _, terminated, truncated, info = env.step(action)
            check_observation(observation)
            success = info["success"]
            if success not in (0, 1):
                raise RuntimeError(f"Unexpected success signal at step {step}: {success!r}")
            if success or terminated or truncated:
                break
        rollouts.append(Rollout(reset_seed, step, bool(success)))
    return rollouts


def evaluate_policy(
    predict_action: Callable[[np.ndarray], ArrayLike],
    *,
    task_name: str = "reach-v3",
    n_episodes: int = 20,
    max_steps: int = 500,
    seed: int = 1000,
) -> list[bool]:
    """Return one success flag per episode for a 39-D state to 4-D action callable."""
    with evaluation_environment(task_name) as env:
        return [
            episode.success
            for episode in evaluate_rollouts(
                env, predict_action, n_episodes=n_episodes, max_steps=max_steps, seed=seed
            )
        ]


if __name__ == "__main__":
    from metaworld.policies.sawyer_reach_v3_policy import SawyerReachV3Policy

    successes = evaluate_policy(SawyerReachV3Policy().get_action)
    n_success = sum(successes)
    print(f"reach-v3: {n_success}/{len(successes)} ({n_success / len(successes):.1%})")
