"""Single-agent Gymnasium tasks built on FootballEnv."""
from typing import Optional

import gymnasium
import numpy as np

from env.environment import FootballEnv
from env.opponents import make_keeper_opponent

DEFAULT_REWARDS = {"goal": 10.0, "ball_proximity": 1.0, "ball_progress": 5.0, "gamma": 1.0}


def spawn_attack(rng: np.random.Generator, env: FootballEnv):
    """Striker anywhere in the left 60% with a random heading, ball at rest in the middle-attacking zone,
    and (if present) the keeper in front of the right goal."""
    w, r = env.world, env.dimensions.player_radius
    ball = rng.uniform([0.3 * w.L, 0.2 * w.W], [0.8 * w.L, 0.8 * w.W])
    while True:
        striker = rng.uniform([r, r], [0.6 * w.L, w.W - r])
        if np.linalg.norm(striker - ball) > 3.0:
            break
    pos, ori = [striker], [rng.uniform(-np.pi, np.pi)]
    if env.num_players == 2:
        pos.append([w.L - 2.5, w.W / 2])
        ori.append(np.pi)
    return np.array(pos), np.array(ori), ball, np.zeros(2)


class SingleAgentFootball(gymnasium.Env):
    """One controlled striker (team 0) attacking the right goal; the episode ends at the first goal."""

    metadata = FootballEnv.metadata

    def __init__(self, keeper: bool = True, max_game_time: float = 30.0, reward_weights: Optional[dict] = None,
                 render_mode: Optional[str] = None, keeper_kwargs: Optional[dict] = None):
        self.render_mode = render_mode
        probe = FootballEnv(team_size=1, opponent=None, pitch_players=2)
        opponent = make_keeper_opponent(probe.diagonal, probe.physics.player_max_speed,
                                        **(keeper_kwargs or {})) if keeper else None
        self.env = FootballEnv(
            team_size=1, opponent=opponent, render_mode=render_mode, spawn=spawn_attack,
            max_game_time=max_game_time, terminate_on_goal=True, pitch_players=2,
            reward_weights={**DEFAULT_REWARDS, **(reward_weights or {})},
        )
        self.agent = self.env.possible_agents[0]
        self.observation_space = self.env.observation_space(self.agent)
        self.action_space = self.env.action_space(self.agent)

    def reset(self, seed=None, options=None):
        super().reset(seed=seed)
        obs, infos = self.env.reset(seed=None if seed is None else int(seed), options=options)
        return obs[self.agent], infos[self.agent]

    def step(self, action):
        obs, rewards, terms, truncs, infos = self.env.step({self.agent: action})
        raw = infos[self.agent]
        info = {"is_success": raw["goal_for"], "own_goal": raw["goal_against"], "kicked": raw["kicked"],
                "game_time": raw["game_time"], **{f"reward_{k}": v for k, v in raw["reward_components"].items()}}
        return obs[self.agent], rewards[self.agent], terms[self.agent], truncs[self.agent], info

    def render(self):
        return self.env.render()

    def close(self):
        self.env.close()


TASKS = {
    "open_goal": lambda **kw: SingleAgentFootball(keeper=False, **kw),
    "keeper": lambda **kw: SingleAgentFootball(keeper=True, **kw),
}


def make(name: str, **kwargs) -> gymnasium.Env:
    return TASKS[name](**kwargs)
