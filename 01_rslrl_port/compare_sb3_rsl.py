import glob
import os
import re
import sys

import numpy as np
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
OLD = os.path.join(os.path.dirname(ROOT), "pendulum_rl")       # /mnt/project-files/pendulum_rl
sys.path.insert(0, os.path.join(ROOT, "common"))
sys.path.insert(0, OLD)
from train_rsl import load_policy  # noqa: E402
from viz import CFG, make_env, load_agent  # noqa: E402

TASKS = ["pendulum", "cartpole", "wheel"]
# Which RSL-RL runs to compare. The pendulum needs use_clipped_value_loss=0 (see README): its returns
# are in the thousands, and RSL-RL's default value clipping lets the critic move only 0.2 per update.
RSL_RUN = {"pendulum": "pendulum_noclipv", "cartpole": "cartpole", "wheel": "wheel"}
C_SB3, C_RSL, C_LQR = "#257de0", "#f47230", "#6b7280"


def parse_sb3(path):
    rows, cur = [], {}
    for line in open(path, errors="ignore"):
        m = re.match(r"\|\s+(\w+)\s+\|\s+([-\d.e+]+)\s+\|", line)
        if m:
            cur[m.group(1)] = float(m.group(2))
        elif line.startswith("---") and cur:
            if "total_timesteps" in cur and "ep_rew_mean" in cur:
                rows.append((cur["total_timesteps"], cur["ep_rew_mean"], cur.get("time_elapsed", np.nan)))
            cur = {}
    return np.array(rows)


def parse_rsl(path):
    d = np.genfromtxt(path, delimiter=",", names=True)
    return d["env_steps"], d["mean_return"]


def learning_curves():
    fig, axes = plt.subplots(1, 3, figsize=(15, 4.2))
    for ax, task in zip(axes, TASKS):
        sb3 = parse_sb3(os.path.join(OLD, "logs", f"train_{task}.log"))
        ax.plot(sb3[:, 0] / 1e6, sb3[:, 1], color=C_SB3, lw=1.8, label="Stable-Baselines3 PPO")
        for i, f in enumerate(sorted(glob.glob(os.path.join(HERE, "runs", f"{RSL_RUN[task]}_s*", "progress.csv")))):
            s, r = parse_rsl(f)
            ax.plot(s / 1e6, r, color=C_RSL, lw=1.8, alpha=1.0 if i == 0 else 0.5,
                    label="RSL-RL PPO" if i == 0 else None)
        ax.set_title(task, fontsize=11)
        ax.set_xlabel("environment steps (millions)")
        ax.grid(alpha=0.3)
        for sp in ("top", "right"):
            ax.spines[sp].set_visible(False)
    axes[0].set_ylabel("mean episode return (last 100 episodes)")
    axes[0].legend(frameon=False)
    fig.tight_layout()
    out = os.path.join(HERE, "plots", "learning_curves_sb3_vs_rsl.png")
    fig.savefig(out, dpi=130)
    print("saved", out)


def rsl_agent(task):
    path = os.path.join(HERE, "models", f"rsl_{RSL_RUN[task]}_s0.pt")
    return load_policy(task, path)


def run_episode(env, agent, n=750):
    obs = env._obs()
    th, act, rew = [], [], []
    for _ in range(n):
        a, _ = agent.predict(obs, deterministic=True)
        obs, r, _, _, info = env.step(a)
        th.append(np.degrees(info["theta"]))
        act.append(float(np.clip(a[0], -1, 1)))
        rew.append(r)
    return np.array(th), np.array(act), np.array(rew)


def benchmark(task, agents, n=100, seed=123):
    env = make_env(task)
    env.max_steps = 750
    rows = []
    for title, agent in agents.items():
        rng = np.random.default_rng(seed)
        ok, tup, eff, rew = [], [], [], []
        for _ in range(n):
            env.reset(seed=int(rng.integers(1 << 30)))
            if hasattr(agent, "reset"):
                agent.reset()
            th, act, r = run_episode(env, agent)
            good = bool(np.all(np.abs(th[-100:]) < 10))
            ok.append(good)
            if good:
                bad = np.where(np.abs(th) >= 10)[0]
                tup.append(0.0 if len(bad) == 0 else (bad[-1] + 1) * env.dt)
            eff.append(np.sum(act ** 2) * env.dt / 15.0)
            rew.append(r.sum())
        rows.append(f"{title:26s}{100 * np.mean(ok):8.0f}%{np.median(tup) if tup else np.nan:16.2f}"
                    f"{np.mean(eff):14.3f}{np.mean(rew):14.1f}")
    head = (f"{task}: {n} random starts (seed {seed}), 15 s, no pushes. success = |θ|<10° for the last 2 s\n"
            f"{'':26s}{'success':>9s}{'t upright (s)':>16s}{'effort Σa²/s':>14s}{'mean return':>14s}")
    return head + "\n" + "\n".join(rows)


def rollouts(task, agents):
    cfg = CFG[task]
    env = make_env(task)
    fig, axes = plt.subplots(1, len(agents), figsize=(5 * len(agents), 3.6), sharey=True)
    colors = ["#257de0", "#f47230", "#00b894", "#f2a600", "#ee7fac"]
    for ax, (title, agent) in zip(axes, agents.items()):
        for init, c in zip(cfg["inits"], colors):
            opts = {"init_angle": init[0]}
            if task == "cartpole":
                opts["init_x"] = init[1]
            env.reset(options=opts)
            if hasattr(agent, "reset"):
                agent.reset()
            th, _, _ = run_episode(env, agent, 400)
            t = np.arange(1, len(th) + 1) * env.dt
            cut = np.where(np.abs(np.diff(th)) > 180)[0] + 1
            ax.plot(np.insert(t, cut, np.nan), np.insert(th, cut, np.nan), color=c, lw=1.5,
                    label=f"θ₀ = {np.degrees(init[0]):.0f}°")
        ax.set_title(title, fontsize=10)
        ax.set_xlabel("time (s)")
        ax.set_yticks([-180, -90, 0, 90, 180])
        ax.grid(alpha=0.3)
    axes[0].set_ylabel("pole angle θ (deg)")
    axes[0].legend(frameon=False, fontsize=8)
    fig.suptitle(f"{task}: same starts, three controllers", fontsize=11)
    fig.tight_layout()
    out = os.path.join(HERE, "plots", f"rollouts_sb3_vs_rsl_{task}.png")
    fig.savefig(out, dpi=120)
    print("saved", out)


if __name__ == "__main__":
    n = int(sys.argv[1]) if len(sys.argv) > 1 else 100
    os.makedirs(os.path.join(HERE, "plots"), exist_ok=True)
    learning_curves()
    texts = []
    for task in TASKS:
        env = make_env(task)
        agents = {"SB3 PPO": load_agent(task, "ppo", env), "RSL-RL PPO": rsl_agent(task),
                  "LQR + energy swing-up": load_agent(task, "control", env)}
        rollouts(task, agents)
        txt = benchmark(task, agents, n)
        print(txt)
        texts.append(txt)
    out = os.path.join(HERE, "plots", "benchmark_sb3_vs_rsl.txt")
    open(out, "w").write("\n\n".join(texts) + "\n")
    print("saved", out)
