"""Actor-Critic with replay memory (Sec. V-C-2, Fig. 4, Algorithm 2).

Paper: the actor maps the state to vehicle-selection probability and the
continuous action parameters (amplification, transmission schedule,
bandwidth); the critic takes state + action through its own Mamba layers and
outputs a state-action value; both are trained from a replay memory, the
critic guiding the actor.

The paper does not name the exact AC variant. A critic Q(s, a) trained from
replay with a continuous actor is the DDPG family, which we use:
    critic:  minimise (Q(s,a) − [r + γ (1−done) Q'(s', μ'(s'))])²
    actor:   maximise Q(s, μ(s))
    targets: soft update with rate τ.

State = (context vector, sequence of vehicle tokens). Each part is embedded to
EMBED_DIM (32, Sec. VI-A), projected to the model width and fed to the
encoder (Mamba / LSTM / Transformer). The output at the last position is used.
"""

import copy

import numpy as np
import torch
import torch.nn as nn

from .encoders import build_encoder

ACTION_DIM = 4      # [select, upload slot, bandwidth, amplification], each in [0, 1]


class StateEncoder(nn.Module):
    def __init__(self, cfg, kind, d_model, n_layers, ctx_dim, veh_dim, with_action=False):
        super().__init__()
        e = cfg.EMBED_DIM
        self.ctx_embed = nn.Linear(ctx_dim, e)
        self.veh_embed = nn.Linear(veh_dim, e)
        self.act_embed = nn.Linear(ACTION_DIM, e) if with_action else None
        self.proj = nn.Linear(e, d_model)
        self.encoder = build_encoder(kind, d_model, n_layers, cfg)

    def forward(self, ctx, veh, action=None):
        # sequence = [context token, vehicle tokens ..., (action token)]
        tokens = [self.ctx_embed(ctx).unsqueeze(1), self.veh_embed(veh)]
        if self.act_embed is not None:
            tokens.append(self.act_embed(action).unsqueeze(1))
        h = self.encoder(self.proj(torch.cat(tokens, dim=1)))
        return h[:, -1]


class Actor(nn.Module):
    def __init__(self, cfg, kind, ctx_dim, veh_dim):
        super().__init__()
        d = cfg.ACTOR_DIM
        self.body = StateEncoder(cfg, kind, d, cfg.ACTOR_LAYERS, ctx_dim, veh_dim)
        self.head = nn.Sequential(nn.Linear(d, d), nn.ReLU(), nn.Linear(d, ACTION_DIM))

    def logits(self, ctx, veh):
        return self.head(self.body(ctx, veh))

    def forward(self, ctx, veh):
        return torch.sigmoid(self.logits(ctx, veh))


class Critic(nn.Module):
    def __init__(self, cfg, kind, ctx_dim, veh_dim):
        super().__init__()
        d = cfg.CRITIC_DIM
        self.body = StateEncoder(cfg, kind, d, cfg.CRITIC_LAYERS, ctx_dim, veh_dim, with_action=True)
        self.head = nn.Sequential(nn.Linear(d, d), nn.ReLU(), nn.Linear(d, 1))

    def forward(self, ctx, veh, action):
        return self.head(self.body(ctx, veh, action)).squeeze(-1)


class ReplayMemory:
    """Fixed-size ring buffer of (s, a, r, s', done) with fixed-shape states."""

    def __init__(self, size, ctx_dim, veh_shape):
        self.size, self.n, self.i = size, 0, 0
        self.ctx = np.zeros((size, ctx_dim), np.float32)
        self.veh = np.zeros((size, *veh_shape), np.float32)
        self.act = np.zeros((size, ACTION_DIM), np.float32)
        self.rew = np.zeros(size, np.float32)
        self.ctx2 = np.zeros_like(self.ctx)
        self.veh2 = np.zeros_like(self.veh)
        self.done = np.zeros(size, np.float32)

    def push(self, s, a, r, s2, done):
        i = self.i
        self.ctx[i], self.veh[i] = s
        self.ctx2[i], self.veh2[i] = s2
        self.act[i], self.rew[i], self.done[i] = a, r, float(done)
        self.i = (i + 1) % self.size
        self.n = min(self.n + 1, self.size)

    def sample(self, batch, rng):
        idx = rng.integers(0, self.n, batch)
        return (self.ctx[idx], self.veh[idx], self.act[idx], self.rew[idx],
                self.ctx2[idx], self.veh2[idx], self.done[idx])


class ACAgent:
    def __init__(self, cfg, kind, ctx_dim, veh_shape, device, seed=0):
        self.cfg, self.kind, self.device = cfg, kind, device
        torch.manual_seed(seed)
        self.actor = Actor(cfg, kind, ctx_dim, veh_shape[1]).to(device)
        self.critic = Critic(cfg, kind, ctx_dim, veh_shape[1]).to(device)
        self.actor_t, self.critic_t = copy.deepcopy(self.actor), copy.deepcopy(self.critic)
        self.opt_a = torch.optim.Adam(self.actor.parameters(), lr=cfg.ACTOR_LR)
        self.opt_c = torch.optim.Adam(self.critic.parameters(), lr=cfg.CRITIC_LR)
        self.memory = ReplayMemory(cfg.RL_REPLAY_SIZE, ctx_dim, veh_shape)
        self.rng = np.random.default_rng(seed)
        self.dual_lambda = 0.0          # Lagrange multiplier of the fairness constraint (Thm. V.6)
        self.fail_lambda = float(cfg.REWARD_FAIL_PENALTY)   # multiplier of the sojourn constraint (Eq. 12)

    @torch.no_grad()
    def act(self, state, explore: bool) -> np.ndarray:
        ctx, veh = state
        a = self.actor(torch.as_tensor(ctx, device=self.device)[None],
                       torch.as_tensor(veh, device=self.device)[None])[0].cpu().numpy()
        if explore:
            a = np.clip(a + self.rng.normal(0, self.cfg.RL_EXPLORATION_STD, ACTION_DIM), 0, 1)
            if self.rng.random() < self.cfg.RL_SELECT_EPSILON:
                a[0] = 1.0 - a[0]                                  # explore the select decision
        return a.astype(np.float32)

    def update(self, steps: int) -> dict:
        """Algorithm 2 line 23: update actor Θ and critic Φ from the replay memory."""
        if self.memory.n < self.cfg.RL_BATCH_SIZE:
            return {}
        cfg, dev = self.cfg, self.device
        la, lc = [], []
        for _ in range(steps):
            batch = [torch.as_tensor(x, device=dev) for x in self.memory.sample(cfg.RL_BATCH_SIZE, self.rng)]
            ctx, veh, act, rew, ctx2, veh2, done = batch
            with torch.no_grad():
                target = rew + cfg.RL_GAMMA * (1 - done) * self.critic_t(ctx2, veh2, self.actor_t(ctx2, veh2))
            critic_loss = ((self.critic(ctx, veh, act) - target) ** 2).mean()
            self.opt_c.zero_grad()
            critic_loss.backward()
            self.opt_c.step()

            # Maximise Q(s, μ(s)). The small penalty on the pre-sigmoid outputs keeps the actions
            # away from 0/1, where the sigmoid's gradient vanishes and the policy stops learning.
            logits = self.actor.logits(ctx, veh)
            actor_loss = (-self.critic(ctx, veh, torch.sigmoid(logits)).mean()
                          + cfg.ACTOR_LOGIT_REG * logits.pow(2).mean())
            self.opt_a.zero_grad()
            actor_loss.backward()
            self.opt_a.step()

            with torch.no_grad():
                for net, tgt in ((self.actor, self.actor_t), (self.critic, self.critic_t)):
                    for p, pt in zip(net.parameters(), tgt.parameters()):
                        pt.mul_(1 - cfg.RL_TAU).add_(cfg.RL_TAU * p)
            la.append(actor_loss.item())
            lc.append(critic_loss.item())
        return {"actor_loss": float(np.mean(la)), "critic_loss": float(np.mean(lc))}

    def save(self, path):
        torch.save({"actor": self.actor.state_dict(), "critic": self.critic.state_dict(),
                    "kind": self.kind, "dual_lambda": self.dual_lambda, "fail_lambda": self.fail_lambda}, path)

    def load(self, path):
        ckpt = torch.load(path, map_location=self.device)
        self.actor.load_state_dict(ckpt["actor"])
        self.critic.load_state_dict(ckpt["critic"])
        self.actor_t, self.critic_t = copy.deepcopy(self.actor), copy.deepcopy(self.critic)
        self.dual_lambda = ckpt.get("dual_lambda", 0.0)
        self.fail_lambda = ckpt.get("fail_lambda", self.fail_lambda)
