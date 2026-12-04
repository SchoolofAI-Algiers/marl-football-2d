# marl-football-2d

A 2D football simulator for multi-agent reinforcement learning research. The environment follows the [PettingZoo](https://pettingzoo.farama.org/) Parallel API, exposes single-agent [Gymnasium](https://gymnasium.farama.org/) tasks, and ships with compact PyTorch trainers for PPO, SAC and DDPG.

## Components

- [env/](env/) — the continuous-physics football environment.
  - [environment.py](env/environment.py): `FootballEnv`, the PettingZoo `ParallelEnv`. Supports single-team rollouts (`opponent=None`), self-play (`opponent="agents"`), and play against a fixed policy (`opponent=callable`).
  - [engine.py](env/engine.py): rigid-body player and ball dynamics with collisions, friction, kicks, and goal detection.
  - [tasks.py](env/tasks.py): single-agent Gymnasium tasks `open_goal`, `keeper` and `defender` (keeper + a goal-side defender that tackles and clears; SAC warm-started from its `keeper` policy reaches ~69% held-out vs 28% for the scripted corner-shooter).
  - [opponents.py](env/opponents.py): scripted opponents (`make_random_opponent`, `make_noop_opponent`, `make_keeper_opponent`).
  - [config.py](env/config.py): stadium dimensions, physics constants, and default reward weights.
  - [schema.py](env/schema.py), [simulation.py](env/simulation.py), [utils.py](env/utils.py): pydantic models and scaling helpers.

- [rl/](rl/) — single-agent training and analysis in plain PyTorch.
  - [rl/ppo/](rl/ppo/), [rl/sac/](rl/sac/), [rl/ddpg/](rl/ddpg/): one `train.py` per algorithm.
  - [rl/common/](rl/common/): env factory, vectorized envs, logger, evaluation, policy loading, GPU replay buffer, CUDA-graph helper.
  - [rl/analysis/](rl/analysis/): `final_eval`, `curves`, `trajectories`.
  - The earlier RLlib-based PPO/SAC scripts were replaced; they remain in git history.

- [tests/](tests/) — pytest suite for the environment ([test_env.py](tests/test_env.py)) plus a CUDA availability check.

- [paper/](paper/) — 2-page report ([main.pdf](paper/main.pdf)): environment audit and DDPG/PPO/SAC on `keeper`. Held-out success: SAC 96%, PPO 88%, DDPG 36% (54% with validation-selected checkpoints). Rebuild with `python paper/figures.py && python paper/fill.py`, then pdflatex/bibtex in `paper/`; `fill.py` writes `main.tex`/`body.tex` from the `*.in.tex` templates and `runs/final_eval_*.csv`.

- [playground/](playground/) — Jupyter notebooks for manual scripting, physics tuning, and stadium-size scaling experiments.

- [gridenv/](gridenv/) — earlier grid-based prototype, kept for reference.

- [marl/](marl/), [gameai/](gameai/) — placeholders for upcoming multi-agent algorithms and scripted bots.

## Environment at a glance

`FootballEnv(team_size, opponent, spawn, max_game_time, terminate_on_goal, reward_weights, pitch_players, render_mode)`

- **Agents.** `team{0,1}_player{i}` (PettingZoo IDs). Set `team_size` for `NvN` matches. `opponent` is `None`, `"agents"` or a callable policy controlling team 1.
- **Spawn.** `spawn` is `"kickoff"`, `"random"` or a callable `(rng, env) -> (positions, orientations, ball_pos, ball_vel)`; it is also used to restart play after a goal. `pitch_players` sizes the pitch for a given number of players.
- **Team frame.** Each team observes the pitch in its own frame: team 1 sees the world rotated by 180 degrees, so every team sees itself attacking right and one policy can play either side. Actions are body-relative and need no mirroring.
- **Observation.** `Box(-1, 1)` float32 vector per agent: 7 features per player (position, velocity, cos, sin of heading, angular velocity; self first, then teammates, then opponents), ball (position, velocity; 4), ego-frame ball (bearing cos/sin, distance, relative velocity; 5), ego opponent goal (bearing cos/sin, distance; 3), ego own goal (3), can-kick flag (1), time left (1).
- **Action.** `Box(-1, 1, (5,))` = `[forward, lateral, turn, kick_power, kick_angle]`. `kick_power <= 0` means no kick; `kick_angle` is relative to the heading. Limits come from [env/config.py](env/config.py).
- **Rewards.** Sparse goal reward (`+goal` scored, `-goal` conceded) plus potential-based shaping (ball proximity, ball progress toward the opponent goal) with configurable `gamma`. Shaping is zero by default in `FootballEnv`; set it via `reward_weights`. Per-component breakdowns are in `info["reward_components"]`.
- **Termination.** The time limit is truncation, not termination. With `terminate_on_goal=True` a goal terminates the episode; otherwise play restarts.

### Single-agent tasks

[env/tasks.py](env/tasks.py) wraps `FootballEnv` as a Gymnasium env: one Striker (team 0) attacks the right goal, 30 s limit, the episode terminates on the first goal.

- `open_goal`: Striker alone.
- `keeper`: Striker vs a scripted Keeper standing in front of the goal.

Spawn: the Striker anywhere in the left 60% of the pitch with a random heading, the ball at rest in the middle-attacking zone (at least 3 m from the Striker). Default rewards (`DEFAULT_REWARDS`): goal 10, ball proximity 1, ball progress 5, gamma 1. `info["is_success"]` is true when the Striker scores.

### Scripted opponents

`random` (uniform actions), `noop` (does nothing), and `keeper` (tracks the ball between its goal and the ball, rushes and clears when the ball is close).

## Quick start

Install everything as described in [SETUP.md](SETUP.md), then a PettingZoo rollout:

```python
from env import FootballEnv, make_random_opponent

env = FootballEnv(team_size=2, opponent=make_random_opponent(), render_mode="human")
obs, info = env.reset(seed=0)
while env.agents:
    actions = {a: env.action_space(a).sample() for a in env.agents}  # 5-d actions
    obs, rewards, terminations, truncations, info = env.step(actions)
env.close()
```

Or a single-agent task:

```python
from env.tasks import make

env = make("keeper")
obs, info = env.reset(seed=0)
done = False
while not done:
    obs, reward, terminated, truncated, info = env.step(env.action_space.sample())
    done = terminated or truncated
print(info["is_success"])
```

## Training

```sh
python -m rl.ppo.train --env-id keeper --device cpu --hidden 64 64 --run-name ppo_s0
python -m rl.sac.train --env-id keeper --n-step 3 --utd 0.5 --batch-size 512 --run-name sac_s0
python -m rl.ddpg.train --env-id keeper --invert-gradients --run-name ddpg_s0
tensorboard --logdir runs
```

- Outputs go to `runs/<algo>/<run>/`: `progress.csv` (long format: `step,tag,value`), TensorBoard events, `config.json`, and `model.pt` / `model_best.pt`.
- `--env-id gym:<id>` (e.g. `gym:Pendulum-v1`) runs any Gymnasium env, rescaled to `[-1, 1]`, for sanity checks.
- `--init <run>/model.pt` warm-starts a 1v1 policy on a task with more players (zero-weight inputs for the new players, see [rl/common/transfer.py](rl/common/transfer.py)); `--eval-env-kwargs` separates evaluation from training env settings.
- SAC and DDPG share [rl/common/offpolicy.py](rl/common/offpolicy.py): GPU replay buffer and CUDA-graph-captured updates (`--no-cudagraph` to disable). Run `--help` on each trainer for all flags.

### Analysis

```sh
python -m rl.analysis.final_eval --runs runs/sac/final_* runs/ppo/final_* --episodes 500   # runs/final_eval.csv
python -m rl.analysis.curves --groups "PPO=runs/ppo/final_s*" "SAC=runs/sac/final_s*" --tag eval/success_rate --out fig.pdf
python -m rl.analysis.trajectories --run runs/sac/final_s0 --episodes 4 --out paper/fig_traj.pdf
```

## Tests

```sh
python -m pytest tests/
```

## Setup and contributing

- Setup instructions: [SETUP.md](SETUP.md).
- Contribution workflow and branching rules: [CONTRIBUTION.md](CONTRIBUTION.md).
