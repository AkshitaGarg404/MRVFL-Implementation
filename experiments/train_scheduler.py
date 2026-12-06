"""Train the MR-VFL actor-critic scheduler (Algorithm 2).

    for each episode:
        initialise the environment (fresh FL model, new mobility seed)
        for each round: schedule arriving vehicles with the actor, run the round,
                        store transitions (state, action, Eq.-34 reward, next state)
        update actor Θ and critic Φ from the replay memory           (line 23)

An episode covers RL_ROUNDS_PER_EPISODE consecutive rounds of one FL run. The
FL run (model, vehicles, traffic) carries over from episode to episode and is
restarted with a new seed after ROUNDS rounds, so the round index in the state
always matches how far the model has actually been trained.

Usage:
    python experiments/train_scheduler.py                         # Mamba, FMNIST
    python experiments/train_scheduler.py --set SCHED_ENCODER=lstm \
        SCHEDULER_CHECKPOINT=./results/scheduler/lstm_fmnist.pt
"""

import os

import numpy as np
import pandas as pd

from common import make_agent, parse_args, with_rounds
from mrvfl.env.vfl_env import VFLEnv
from mrvfl.schedulers.mrvfl import MRVFLScheduler


def main():
    cfg, _ = parse_args(__doc__)
    dataset = "fmnist"
    cfg = with_rounds(cfg, dataset)
    agent = make_agent(cfg)
    log = []
    print(f"training {cfg.SCHED_ENCODER} scheduler on {dataset}: {cfg.RL_EPISODES} episodes "
          f"x {cfg.RL_ROUNDS_PER_EPISODE} rounds")
    env, run_id = None, 0
    for ep in range(cfg.RL_EPISODES):
        if env is None or env.round >= cfg.ROUNDS:                    # line 4: initialise environment
            env = VFLEnv(cfg, dataset, seed=1000 + run_id)
            print(f"  FL run {run_id}: predictor pred/true median = {env.pred_ratio:.2f}", flush=True)
            run_id += 1
        sched = MRVFLScheduler(cfg, agent, selection="macro", macro="sigmoid", learn=True)
        succ = []
        for _ in range(cfg.RL_ROUNDS_PER_EPISODE):                    # lines 5-22
            res = env.run_round(sched)
            succ.append(res["n_success"] / max(1, res["n_required"]))
        total_reward = sched.end_episode()
        losses = agent.update(cfg.RL_UPDATES_PER_EPISODE)             # line 23
        row = {"episode": ep + 1, "reward": total_reward, "success_rate": float(np.mean(succ)),
               "accuracy": res.get("accuracy"), "dual_lambda": agent.dual_lambda,
               "fail_lambda": agent.fail_lambda, **losses,
               **sched.pop_terms()}
        log.append(row)
        print("  " + "  ".join(f"{k}={v:.4f}" if isinstance(v, float) else f"{k}={v}"
                               for k, v in row.items()), flush=True)

    os.makedirs(os.path.dirname(cfg.SCHEDULER_CHECKPOINT), exist_ok=True)
    agent.save(cfg.SCHEDULER_CHECKPOINT)
    pd.DataFrame(log).to_csv(cfg.SCHEDULER_CHECKPOINT.replace(".pt", "_training.csv"), index=False)
    print("saved", cfg.SCHEDULER_CHECKPOINT)


if __name__ == "__main__":
    main()
