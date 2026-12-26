# 02: How hard is it for one fixed network to learn a function?

**Result:** with the network and optimizer held fixed, x² takes about 250 Adam steps to reach MSE < 1e-3, x¹⁰ about 560, a log barrier about 2,500, and an inverse barrier never gets there in 30,000 steps (0 of 10 seeds with tanh). Difficulty is set by how steep the function gets near the edge of the domain, not by how "non-linear" its formula looks: x²⁰ is only 3.5x harder than x², but moving a log barrier's sampling edge from 0.99 to 0.997 more than doubles the cost. Shifting the barrier (making it finite at the wall) makes it much easier: s = 0.1 takes 960 steps.

![iterations](plots/iterations_main.png)

## Setup (the notebook assignment)
| | |
|---|---|
| Network | x → Linear(1, 64) → tanh → Linear(64, 64) → tanh → Linear(64, 1). Same for every target. ReLU repeated as a check. |
| Data | 512 evenly spaced points on the domain, full batch |
| Optimizer | Adam, learning rate 1e-3 |
| Stop | training MSE < 1e-3, or give up at 30,000 steps |
| Seeds | 10 (seed changes the network's initial weights) |

## Targets and results (tanh, 10 seeds)
| Target | Domain | Range of f | Reached | Median steps |
|---|---|---|---|---|
| x² | [-1, 1] | 1 | 10/10 | 255 |
| x¹⁰ | [-1, 1] | 1 | 10/10 | 555 |
| Log barrier −log(1 − x²) | [-0.99, 0.99] | 3.9 | 10/10 | 2,482 |
| Inverse barrier 1/(1 − x²) − 1 | [-0.99, 0.99] | 49 | 0/10 | never (final MSE about 2e-3) |
| Shifted log barrier −log(1.1 − x²) + log 1.1 | [-1, 1] | 2.4 | 10/10 | 962 |

ReLU was faster on every target (x² in 95 steps) and got the inverse barrier in 7 of 10 seeds (median 12,100 steps). All numbers: `results/summary.csv`.

![sweeps](plots/sweeps.png)

Left: x^n gets harder slowly as n grows. Middle: the log barrier gets about 2x harder every time the sampled region gets 3x closer to the wall. Right: the shifted barrier gets harder as the shift s shrinks toward a true barrier.

![fits](plots/fits_main.png)

## What to take from it (for the meeting)
1. **A fixed absolute MSE threshold is not scale-free.** The inverse barrier spans 0 to 49, so MSE 1e-3 is a much tighter *relative* target. Normalizing targets (or using a relative error) is worth discussing.
2. **Steep regions dominate.** Almost all the error sits in the last few percent of the domain, where the function shoots up. The network spends thousands of steps on a handful of points.
3. **Why this matters for control:** control barrier functions and log-barrier penalties are exactly this shape. If a network has to represent one (as a value function or a safety filter), expect it to be least accurate right at the constraint boundary, where accuracy matters most. Shifted/relaxed barriers are much easier to learn.
4. **Activation matters:** ReLU learned all of these faster than tanh here. Tanh saturates, which makes sharp corners slow to build.

## Run it
```
python fit_functions.py          # about 20 min on one CPU core; --quick for 3 seeds
python plot_results.py
```
