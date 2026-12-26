# 01: The three PPO tasks, moved from Stable-Baselines3 to RSL-RL

**Result:** RSL-RL's PPO solves all three tasks from `pendulum_rl/` with the same environments, reward and step budget. On 100 random starts it balances the cart-pole 100% of the time, the reaction wheel 99% and the pivot pendulum 100%. SB3 still learns a little faster and ends a little smoother (higher return, less motor effort). The pendulum only worked after one setting change: RSL-RL clips how far the critic can move per update, which breaks when returns are in the thousands.

![learning curves](plots/learning_curves_sb3_vs_rsl.png)

## Benchmark (same 100 random starts as `pendulum_rl/compare.py`, 15 s, no pushes)
| Task | Controller | Success | Time to upright (median) | Effort Σa²/s | Mean return |
|---|---|---|---|---|---|
| Pendulum | SB3 PPO | 100% | 1.86 s | 0.086 | −425 |
| | **RSL-RL PPO** | 100% | 2.39 s | 0.211 | −638 |
| | LQR + energy swing-up | 100% | 1.28 s | 0.052 | −444 |
| Cart-pole | SB3 PPO | 100% | 1.86 s | 0.042 | 692 |
| | **RSL-RL PPO** | 100% | 1.54 s | 0.058 | 688 |
| | LQR + energy swing-up | 100% | 1.81 s | 0.028 | 696 |
| Reaction wheel | SB3 PPO | 100% | 1.15 s | 0.050 | 715 |
| | **RSL-RL PPO** | 99% | 1.52 s | 0.075 | 691 |
| | LQR + energy swing-up | 100% | 1.78 s | 0.036 | 698 |

Success = within 10° of upright for the whole last 2 s. Full text: `plots/benchmark_sb3_vs_rsl.txt`.

![wheel rollouts](plots/rollouts_sb3_vs_rsl_wheel.png)

Same five starting angles, three controllers (also `plots/rollouts_sb3_vs_rsl_cartpole.png` and `_pendulum.png`).

## What is different between the two libraries
| | Stable-Baselines3 (old runs) | RSL-RL 6.1 (these runs) |
|---|---|---|
| Built for | General RL, any Gym env | Thousands of GPU-simulated robots (Isaac Lab, legged_gym) |
| Env interface | Gym env, wrapped by SB3 | Your own `VecEnv` returning torch TensorDicts. `common/rsl_vecenv.py` is the adapter. |
| Envs and steps per update | 8 × 1024 = 8,192 | 16 × 128 = 2,048 |
| Epochs × minibatches | 10 × 32 (batch 256) | 5 × 4 (batch 512) |
| Learning rate | fixed 1e-3 | starts at 1e-3, adapted each update to keep KL ≈ 0.01 |
| Exploration | gSDE (state-dependent noise), std starts at 0.37 | plain Gaussian, std starts at 0.5 |
| Observation normalization | none | running mean/std (on) |
| Value loss | unclipped | clipped to ±0.2 per update (default) |
| Network | 128-128 tanh | 128-128 ELU |
| Speed here (one CPU core) | n/a (ran on your Mac, ~5,700 steps/s) | ~8,000 steps/s; 3M steps in 9 min |

The hyperparameters are RSL-RL's own defaults (the way people use it for legged robots), not tuned to copy SB3. That makes this a fair "out of the box" comparison.

## The pendulum lesson (worth mentioning in the meeting)
With RSL-RL's defaults, the pendulum swung up every time but then **held itself at a steady 13° tilt**, burning a constant torque, and failed the 10° test on all 100 starts. The pendulum's reward is −(θ² + 0.1 θ̇² + 0.01 u²), so episode returns are in the thousands. RSL-RL's clipped value loss only lets the critic's prediction move by 0.2 per update. With returns that large, the critic never catches up, the advantages stay noisy, and the policy cannot resolve the small difference between 0° and 13°.

| Pendulum run (1M steps) | Success on 100 starts |
|---|---|
| Defaults, seed 0 | 0% (holds 13°) |
| Defaults, seed 1 | 75% |
| `use_clipped_value_loss=0`, seed 0 | **100%** |
| `use_clipped_value_loss=0`, seed 1 | **100%** |
| SB3-like batches (10 epochs × 8 minibatches, fixed LR) | 99% |

(`plots/pendulum_variants_benchmark.txt`.) Cart-pole and wheel rewards are at most 1 per step, so their returns stay below ~750 and the default is fine. The fix, in general: scale rewards so returns are O(1 to 100), or turn off value clipping.

## Run it
```
pip install rsl-rl-lib mujoco gymnasium stable-baselines3 matplotlib scipy tensorboard
python common/train_rsl.py cartpole                       # 3M steps, ~9 min
python common/train_rsl.py wheel
python common/train_rsl.py pendulum 1000000 use_clipped_value_loss=0 tag=_noclipv
python 01_rslrl_port/compare_sb3_rsl.py                   # plots + benchmark
tensorboard --logdir 01_rslrl_port/runs                   # RSL-RL's own training curves
```
Run these from `robotics_winter_sims/`. The comparison loads the SB3 models and controllers from `../pendulum_rl/`.
