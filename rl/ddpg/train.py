"""Deep Deterministic Policy Gradient (Lillicrap et al., 2016): one critic, deterministic actor, Gaussian exploration."""
import torch
import torch.nn as nn
import torch.nn.functional as F

from rl.common.nets import mlp
from rl.common.offpolicy import base_parser, train


class Actor(nn.Module):
    def __init__(self, obs_dim, act_dim, hidden):
        super().__init__()
        self.net = mlp(obs_dim, hidden, act_dim)

    def forward(self, obs):
        return torch.tanh(self.net(obs))


class Critic(nn.Module):
    def __init__(self, obs_dim, act_dim, hidden, layernorm):
        super().__init__()
        self.net = mlp(obs_dim + act_dim, hidden, 1, layernorm)

    def forward(self, obs, act):
        return self.net(torch.cat([obs, act], -1)).squeeze(-1)


class DDPG:
    def __init__(self, obs_dim, act_dim, dev, buf, args):
        self.args, self.buf = args, buf
        self.actor, self.actor_target = Actor(obs_dim, act_dim, args.hidden).to(dev), Actor(obs_dim, act_dim, args.hidden).to(dev)
        self.qf = Critic(obs_dim, act_dim, args.hidden, args.critic_layernorm).to(dev)
        self.qf_target = Critic(obs_dim, act_dim, args.hidden, args.critic_layernorm).to(dev)
        self.actor_target.load_state_dict(self.actor.state_dict())
        self.qf_target.load_state_dict(self.qf.state_dict())
        self.q_opt = torch.optim.Adam(self.qf.parameters(), lr=args.critic_lr, capturable=True)
        self.a_opt = torch.optim.Adam(self.actor.parameters(), lr=args.actor_lr, capturable=True)
        self.meta = {"obs_dim": obs_dim, "act_dim": act_dim, "hidden": args.hidden}

    def explore(self, obs):
        a = self.actor(obs)
        return (a + self.args.exploration_noise * torch.randn_like(a)).clamp(-1, 1)

    def act(self, obs):
        return self.actor(obs)

    def _step(self, opt, loss, params):
        opt.zero_grad(set_to_none=False)
        loss.backward()
        if self.args.grad_clip > 0:
            torch.nn.utils.clip_grad_norm_(params, self.args.grad_clip, foreach=True)
        opt.step()

    def update(self, policy_update):
        a = self.args
        o, act, r, no, d, disc = self.buf.sample(a.batch_size)
        with torch.no_grad():
            target = r + (1 - d) * disc * self.qf_target(no, self.actor_target(no))
        q = self.qf(o, act)
        qf_loss = F.mse_loss(q, target)
        self._step(self.q_opt, qf_loss, list(self.qf.parameters()))
        out = {"loss/qf": qf_loss.detach(), "q/mean": q.detach().mean(), "q/max": q.detach().max(), "q/target_mean": target.mean()}
        if policy_update:
            pa = self.actor(o)
            actor_loss = -self.qf(o, pa).mean()
            self._step(self.a_opt, actor_loss, list(self.actor.parameters()))
            out.update({"loss/actor": actor_loss.detach(), "policy/saturation": (pa.detach().abs() > 0.99).float().mean()})
        with torch.no_grad():
            torch._foreach_lerp_(list(self.qf_target.parameters()), list(self.qf.parameters()), a.tau)
            if policy_update:
                torch._foreach_lerp_(list(self.actor_target.parameters()), list(self.actor.parameters()), a.tau)
        return out

    def checkpoint(self):
        return {"actor": self.actor.state_dict(), **self.meta}


def parse():
    p = base_parser()
    p.add_argument("--actor-lr", type=float, default=3e-4)
    p.add_argument("--critic-lr", type=float, default=3e-4)
    p.add_argument("--exploration-noise", type=float, default=0.1, help="Gaussian std in [-1, 1] action units")
    p.add_argument("--grad-clip", type=float, default=0.0, help="max grad norm, 0 = off")
    return p.parse_args()


if __name__ == "__main__":
    train(parse(), "ddpg", DDPG)
