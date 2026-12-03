from typing import Callable, Dict, Optional

import numpy as np

from env.environment import ACTION_DIM

Policy = Callable[[Dict[str, np.ndarray]], Dict[str, np.ndarray]]

# observation tail layout (see FootballEnv._agent_obs), indexed from the end of the vector
EGO_BALL = slice(-13, -8)  # bearing cos, bearing sin, distance / diagonal, relative velocity (2)
EGO_OWN_GOAL = slice(-5, -2)  # bearing cos, bearing sin, distance / diagonal
CAN_KICK = -2


def make_random_opponent(seed: Optional[int] = None) -> Policy:
    rng = np.random.default_rng(seed)
    return lambda observations: {a: rng.uniform(-1, 1, ACTION_DIM).astype(np.float32) for a in observations}


def make_noop_opponent() -> Policy:
    return lambda observations: {a: np.zeros(ACTION_DIM, dtype=np.float32) for a in observations}


def make_keeper_opponent(diagonal: float, max_speed: float, stand_off: float = 2.5, rush_radius: float = 6.0,
                         gain: float = 1.5, damping: float = 1.0) -> Policy:
    """Scripted goalkeeper acting through the standard observation/action interface.

    Stays on the segment between its goal center and the ball, `stand_off` meters out, facing the
    ball; rushes the ball when it is within `rush_radius` of the goal, and clears it away from goal.
    `diagonal` and `max_speed` convert normalized observations back to meters.
    """
    def act(obs: np.ndarray) -> np.ndarray:
        ball = obs[EGO_BALL][:2] * obs[EGO_BALL][2] * diagonal  # ego frame, meters
        own_goal = obs[EGO_OWN_GOAL][:2] * obs[EGO_OWN_GOAL][2] * diagonal
        goal_to_ball = ball - own_goal
        reach = np.linalg.norm(goal_to_ball)
        if reach < rush_radius:
            target = ball
        else:
            target = own_goal + goal_to_ball / max(reach, 1e-6) * min(stand_off, 0.5 * reach)

        cos, sin = obs[4], obs[5]
        vel_body = np.array([[cos, sin], [-sin, cos]]) @ (obs[2:4] * max_speed)
        move = np.clip(gain * target - damping * vel_body, -1.0, 1.0)

        heading_error = np.arctan2(obs[EGO_BALL][1], obs[EGO_BALL][0])
        turn = np.clip(2.0 * heading_error - 0.5 * obs[6] * np.pi, -1.0, 1.0)

        away = -obs[EGO_OWN_GOAL][:2]
        kick_angle = np.clip(np.arctan2(away[1], away[0]) / (np.pi / 2), -1.0, 1.0)
        kick_power = 1.0 if obs[CAN_KICK] > 0.5 else -1.0
        return np.array([move[0], move[1], turn, kick_power, kick_angle], dtype=np.float32)

    return lambda observations: {a: act(o) for a, o in observations.items()}
