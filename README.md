# Group 10: M33174-Artificial-Intelligence Coursework Readme

## Contents

1. [How to run](#1-how-to-run)
2. [Intro](#2-intro)
3. [Encoding](#3-encoding)
4. [GA Approach](#4-ga-approach)
   - [Fitness function](#fitness-function)
   - [Mutation and crossover](#mutation-and-crossover)
   - [Generation 0](#generation-0)
   - [Parameters](#parameters)
5. [What we had](#5-what-we-had)
6. [What the runs show](#6-what-the-runs-show)
7. [References](#7-references)
8. [Neural network: how it works](#13-neural-network-how-it-works)
9. [Neural network: how we got here](#14-neural-network-how-we-got-here)



## 1. How to run

Python only. The MATLAB renderer was translated into `GA/kinematics.py` / `GA/plot_spider_pose.py`.
- [Introduction](#1-introduction)
    - [Repository Structure](#repository-structure)
    - [Environment Setup](#environment-setup)
- **[Part 1: Chromosome Optimization using Genetic Algorithms](#part-1-chromosome-optimization-using-genetic-algorithms)**
    1. [How to run the GA](#1-how-to-run-the-ga)
    2. [Encoding](#2-encoding)
    3. [GA Approach](#3-ga-approach)
        - [Fitness function](#fitness-function)
        - [Selection, Mutation, and crossover](#selection-mutation-and-crossover)
        - [Generation 0](#generation-0)
        - [Parameters](#parameters)
    4. [Design History](#4-design-history)
    5. [What the runs show](#5-what-the-runs-show)
    6. [References](#6-references)
- **[Part 2: Predicting Joint Angles Using Neural Networks](#part-2-predicting-joint-angles-using-neural-networks)**
    1. [How to run the NN](#1-how-to-run-the-nn)
    2. [How it works](#2-how-it-works)
        - [What the five inputs mean](#what-the-five-inputs-mean)
        - [Architecture and learning](#architecture-and-learning)
        - [Evaluation and limitations](#evaluation-and-limitations)
        - [Saved outputs and generation](#saved-outputs-and-generation)
    3. [How we got here](#3-how-we-got-here)
    4. [References](#4-references)

## 1. Introduction

This README is the method write-up: what we tried first, what we ruled out, what the first iterations actually did, how we improved, and what we have now.  
Doc strings in the source describe exact functionality of *how* each logical unit works.

### Repository Structure

The repostitory is largely split into 2 directories, `./GA/` and `./NN/`, each containing the source code for part 1 and 2 of the coursework respectively.

### Environment Setup

This project is written entirely in python. Rendering and kinematatics were translated into python from the provided matlab script.
We have provided an initialisation script `./init.sh` to create a virtual environment and install all our dependencies into it for you. To run this script simply type `./init.sh` in the shell. Then call `source venv/bin/activate` to activate the virtual environment.  
See `requirements.txt` for the up-to-date list of requirements.


## Part 1: Chromosome Optimization using Genetic Algorithms

### 1. How to run the GA

Once the virtual environment has been set up and activated:

```bash
python -m GA.GA                                 # Evolve GA; writes recent_run.pkl and NN/data/
python -m GA.render_gait recent_run.pkl         # Animate the best gait

python -m GA.try_all_ga_configs                 # Experiment parameter grid script
```

| File | Role |
| --- | --- |
| `GA/gait_constants.py` | Joint limits, SPREAD/CLOSE, keyframes, couples (shared by GA and fitness) |
| `GA/GA.py` | Seeding, operators, `run_GA`, export of qualifying gaits, live fitness plot |
| `GA/fitness_function.py` | Rewards, penalties, combined fitness |
| `GA/gait_constants.py` | Defines gait-definition related constants used by other files such as joint limits, SPREAD/CLOSE keyframes, leg coupling map |
| `GA/GA.py` | Runs the GA evolution. Includes initial population seeding, mutation/crossover, selection methods, `run_GA`, show live fitness plot, and export of qualifying gaits for NN training |
| `GA/fitness_function.py` | Defines the fitness function used by the GA. Includes fitness-related constants, rewards, penalties, and a combined `fitness_function` |
| `GA/kinematics.py` | Body/leg geometry and forward kinematics (from the supplied MATLAB; same robot as the plot) |
| `GA/plot_spider_pose.py` | One 3D pose (from the supplied MATLAB) |
| `GA/render_gait.py` | Animate a full saved gait |
| `GA/evolution_graphs.py` | Extra GA diagnostic plots (fitness evolution, initial vs evolved) |
| `GA/try_all_ga_configs.py` | Experiment script: tries combinations of selection, crossover rate, mutation rate and step size, returns information about the best permutation |

For NN training, generation and rendering, see [How to run the NN](#1-how-to-run-the-nn).

#### GA training diagnostic plots
##### Fitness Over Time (`plot_fitness_history` in `GA/GA.py`)

This graph opens **automatically** when a GA run finishes (`python3 -m GA.GA`). It is the primary plot for reading how population fitness progresses across the whole run.

**What it shows**
- **Best fitness** (thick line) — used for ΔF
- **Mean fitness**
- **Worst–best band** (shaded) — population range that generation
- **ΔF on the legend:** \(\Delta F = F^* - F_0\)  
  (\(F_0\) = best at generation 0, \(F^*\) = highest best fitness in the run)

The terminal also prints:
`DeltaF: F0(best)=...; F*(best)=...; DeltaF=... at generation ...`

**How to open it**
1. Automatic after any full run:
   ```bash
   python3 -m GA.GA
   ```
   Close the Matplotlib window when finished.

2. Re-plot from `recent_run.pkl` without running the GA again:
   ```bash
   python3 -c "
   import pickle
   import matplotlib.pyplot as plt
   from GA.GA import plot_fitness_history
   with open('recent_run.pkl', 'rb') as f:
       data = pickle.load(f)
   plot_fitness_history(data['fitness_history'], 'Recent GA run')
   plt.show()
   "
   ```


##### Additional evolution visualisations (`GA/evolution_graphs.py`)

Separate from the live window in `main()`. There is **one data helper** and **two PNG graphs**.

**Helper (not a graph)**

| Function | Role |
| --- | --- |
| `collect_generation_summary` | From the saved populations, builds best/mean fitness curves, the best gait each generation, and the best-ever gait. Call this once, then pass its `summary` dict into the plot functions. |

**The two graphs**

| # | Function | Output file | What it shows / why it matters |
| --- | --- | --- | --- |
| 1 | `plot_fitness_evolution` | `graph1_fitness_evolution.png` | **Best** and **mean** fitness vs generation. Shows that the GA is learning. ΔF is the rise of the best curve from generation 0 to its peak (\(F^* - F_0\)). |
| 2 | `plot_initial_vs_evolved` | `graph2_initial_vs_evolved.png` | For every leg and joint, the **300-frame angle trajectory** of the **generation-0 best** (grey) vs the **best-ever** gait (blue). Shows *what* changed in the walk, not only that fitness went up. |

**How to generate the two graphs** (from the repository root, venv activated).  
Collect every generation with `run_GA`’s `on_generation` callback, build a summary, then call the plot functions:

```bash
python3 << 'EOF'
from pathlib import Path
import numpy as np
from GA.GA import run_GA, evaluate_fitness, tournament_selection
from GA.evolution_graphs import (
    collect_generation_summary,
    plot_fitness_evolution,
    plot_initial_vs_evolved,
)

populations = []

def on_generation(generation, fitness, population):
    populations.append(population.copy())

run_GA(
    population_size=100,
    num_generations=1000,
    crossover_rate=0.9,
    mutation_rate=0.002,
    mutation_std=0.005,
    selection_method=lambda p, f, n: tournament_selection(p, f, n, tournament_size=7),
    pop_seed=42,
    initial_std=0.01,
    on_generation=on_generation,
)

summary = collect_generation_summary(np.asarray(populations), evaluate_fitness)
out_dir = Path(".")
print(plot_fitness_evolution(summary, out_dir))
print(plot_initial_vs_evolved(summary, out_dir))
EOF
```

Open `graph1_fitness_evolution.png` and `graph2_initial_vs_evolved.png`.  

### 2. Encoding

The brief asks for a **gait**, so metrics like smoothness and stepping only make sense across many frames. One individual is therefore the whole 300-frame sequence, not a single pose.


| Term       | Here                               | Size                 |
| ---------- | ---------------------------------- | -------------------- |
| Allele     | One joint angle, radians           | 1 number             |
| Gene       | That joint at one frame            | 1                    |
| Leg        | Coxa, femur, tibia at one frame    | 3                    |
| Frame      | All eight legs                     | 24                   |
| Chromosome | The full gait the operators act on | 300 \times 24 = 7200 |
| Individual | One chromosome plus its fitness    | 1                    |


Layout: `chromosome[frame][leg][joint]`, shape `(300, 8, 3)`, `float64`. One frame is the brief’s 1×24 pose (`[L1a, L1b, L1c, …, R1c]`), stacked over ~300 frames for a gait.  
Leg order matches the brief/MATLAB model: L1, L2, L3, L4, R4, R3, R2, R1.  
Joints are innermost → outermost: **coxa** (swings the leg around the body), **femur** (raises the upper leg), **tibia** (bends the lower leg). Angles are radians. (In code comments these are often called hip / thigh / knee — same three joints.)

**Why the whole gait.** A pose-only GA cannot score stepping or the standing photos as a cycle. Manglik, Gupta and Bhanot (2016) encode a sequence of steps, each holding every leg’s three angles, using a six-legged model; we take that to eight legs and 300 frames.

**Why decimal?** We chose to represent the chromosome as a decimal over a binary because a binary representation would show the angles as fixed steps rather than continuous (Heinen and Osório, 2006a; Vice, Sukthankar and Douglas, 2022; Oliveira et al., 2011).

**Angle convention.** Target poses come from the Webots controller, mapped into the renderer: mirrored coxae swing opposite ways; femur and tibia share a sign on left/right; tibia is negated relative to the controller so a standing pose plants the feet.

### 3. GA Approach

#### Fitness function

The fitness function is defined as `base_fitness + sum(rewards) - sum(penalties)` where each reward and penalty have their own weightings and scales. We set our base fitness to 1, and see our reward & penalty weightings below. These we're primarily devised through experimentation.

$F = 1 + 0.3R_{\text{move}} + R_{\text{step}} - \sum_i \frac{w_i}{s_i} P_i$

Nominal ceiling is **2.3** (`MAX_FITNESS`); scores may go negative. `fitness_breakdown` reports each weighted term. A raw error equal to scale s_i costs weight w_i. Detail for each penalty/reward is in `GA/fitness_function.py`.
| Term              | What it measures                                                                                                         | Weight / scale |
| ----------------- | ------------------------------------------------------------------------------------------------------------------------ | -------------- |
| `step_reward`     | FK of the feet: visible lift, tetrapod antiphase, hip forward while up and back while planted. A hip-only fan scores ~0. | +1.0 max       |
| `movement_reward` | Mean over 24 joints of \min(\sigma_j / 0.15, 1). Stuck joints are visible in the number.                                 | +0.3 max       |
| `joint_limit`     | RMS range-normalised overflow. Replaces clamping.                                                                        | 1.0 / 0.02     |
| `leg_overlap`     | Socket heading + hip yaw stay in order around the body.                                                                  | 0.8 / 0.05     |
| `target_pose`     | RMS error at frames 0, 150, 299 vs SPREAD/CLOSE/SPREAD. Weak on purpose.                                                 | 0.05 / 0.05    |
| `acceleration`    | RMS second difference.                                                                                                   | 1.0 / 0.01     |
| `symmetry`        | Left/right mirror.                                                                                                       | 0.3 / 0.10     |
| `couple`          | Thigh/knee match on ipsilateral pairs. Hips excluded (front vs rear yaw to hit CLOSE).                                   | 0.5 / 0.08     |
| `support`         | Shortage of planted feet below 3 per frame.                                                                              | 0.6 / 0.25     |


Step and support use the same foot heights as the renderer (Heinen and Osório, 2006, also score feet on the ground rather than trusting joint motion). We do **not** reward closeness to the sinusoidal seed; this is in an attempt to encourage the chromosome to learn to *walk* as defined by the fitness function, rather than learning to blindly follow the sinusoidal motion.

#### Selection, Mutation, and crossover

**Selection.** Tournament. Configurable size gives more control over selection pressure than roulette selection -- another knob to turn when tuning the GA, the current value is size 7. Oliveira et al. (2011) also used tournament selection for a GA. Additionally, a single elite individual (the highest fitness) per generation is copied unchanged (Heinen and Osório, 2006a; Wang et al., 2021). This acts as a measure to prevent loss of promising genes, rather than as a genuine selection basis.

**Crossover.** Uniform **whole-leg** blocks: with probability `crossover_rate` a pair crosses, each of eight legs swapped independently, taking that whole leg’s (all 3 angles) 300-frame path (Manglik, Gupta and Bhanot, 2016). Nothing downstream will smooth a cut through a leg, so the block is the unit.

**Mutation.** Additive Gaussian: gene flips with `mutation_rate`, then $\mathcal{N}(0, \sigma^2)$ (Heinen and Osório, 2006b; Vice et al., 2022). No clamp, no neighbour-mean, no protected frames. Low `mutation_rate` (0.002) is on purpose: each child has on the order of 14 spikes. `mutation_rate = 0.01` drowned children in acceleration cost.

Crossover and mutation do not fix bad angles. If a gait leaves the joint limits or crosses its legs, we still score it — the more wrong it is, the lower the fitness (e.g. 1° over a limit costs less than 50° over). Throwing invalid children away would discard almost everything early on in a 7,200-gene search. Soft penalties of this kind are standard (Raheem and Khaleel, 2015, for stability).

#### Generation 0

Every individual is `sinusoidal_seed_gait() + N(0, initial_std²)`. The current `initial_std` is in Parameters below. Seeding only chooses where search *begins* (Vice, Sukthankar and Douglas, 2022, start from mutations of a hand-tuned gait).

The seed is:

1. a coxa path through SPREAD → CLOSE → SPREAD, **phased with the lift** (forward in the air, back on the ground), `NUM_STEPS` cycles;
2. half-rectified sine femur/tibia lifts, tetrapod antiphase, same `NUM_STEPS`;
3. no hard-coded fade back to standing at the end of the phase — endpoints stay evolvable;
4. independent Gaussian noise on every gene.

After generation 0, every frame is open to crossover and mutation.

This approach allows us to give our individuals a "head start" by starting them closer to a desirable gait than completely random. It does not direct evolution or fitness past generation 0.

#### Parameters

Current defaults in `GA.GA.main`:

| Parameter        | `python -m GA.GA`  |
| ---------------- | ------------------ |
| Population       | 100                |
| Generations      | 500                |
| Selection        | tournament, size 7 |
| `crossover_rate` | 0.9                |
| `mutation_rate`  | 0.002              |
| `mutation_std`   | 0.005 rad          |
| `initial_std`    | 0.005 rad          |


These values were derived through a combination of automated experimentation (see `GA.try_all_ga_configs.py`) followed by further human experimentation for refinement.
`try_all_ga_configs` trains on a grid of 2 × 3 × 3 × 3 = 54 configurations, not one-factor-at-a-time. Population sizes sit in the range Heinen and Osório (2006a) and Wang et al. (2021) used. No paper justified a single `crossover_rate`, `mutation_rate` pair, which is why we still sweep them.

`run_GA` returns only the last population. Whatever invokes it can pass an `on_generation` hook each generation to plot fitness and save good gaits for Part 2.

`./GA/GA.py` also defines a `FITNESS_SAVE_THRESHOLD` constant. Any individual with a fitness above this threshhold will be saved to `./NN/data/` for later Neural Network training.

### 4. Design History

#### First pass (repair the children)

The first GA treated “make it look like a walk” as something the GA should guarantee:

- force (clamp) angles back into range after crossover and mutation;
- smooth each mutation into nearby frames;
- lock frames 0 and 299 to SPREAD;
- score the whole gait against an essentially hand-drawn 300-frame walk.

That reference interpolated SPREAD -> CLOSE -> SPREAD across 300 frames but only moved the **coxa**; femur and tibia stayed fixed. So the GA was never searching for a walk — it was copying a hips-only design. Bad children were fixed before fitness saw them.

#### Improvements in second iteration

- **no clamping** after mutation or crossover;
- **no mutation blending**;
- **do not** put a designed walk in fitness as the thing to copy;
- joint constraints belong in fitness as **graded** penalties and rewards;
- Crossover on whole legs instead of single joints;
- seeding generation 0 is allowed;
- every joint must be **free to evolve** (not locked to a hips-only reference);
- method over appearance.

#### Second pass (legal operators, too-good a seed)

We seeded **half** the population with a sine walk and left the rest uniform random. Gen 0’s **average** looked bad because of the random half, but the **best** individuals were already near the fitness ceiling. Selection kept those elites; fitness jumped in the first few generations then plateaued (typical best **1.75 -> 1.76**). An unseeded control (`seeded_fraction = 0`) stayed around **−42**. The GA was polishing a seed, not discovering a walk.

#### Third pass (where we're at now)

- **every** individual starts as the seed walk plus random jitter on each angle (`initial_std`; see Parameters), not a 50/50 mix of perfect and junk;
- coxa and femur/tibia share `NUM_STEPS` (one swing cycle = one lift) — the previous desync looked like tap-dancing;
- coxa seed is forward while airborne and backward while planted, with no fade back to standing at the ends;
- `step_reward` credits that same forward/back split, not just “the coxa moved while the foot was up”;
- `target_pose` **weight 1.0 -> 0.05** so the last frames are not yanked onto CLOSE;
- `acceleration` **weight 0.25 -> 1.0** to combat against jittering;
- good enough gaits (fitness above a threshold) are saved to `NN/data/` for Part 2.

The seed’s lift (sine) and coxa swing are only a start. They are not a fitness target.

### 5. What the runs show

**Current approach (noisy seed of everyone).** With every individual starting near the walk plus noise, longer runs show real improvement rather than an instant ceiling: a ~5k-gen check went about **−6.87 -> −1.38** (still shaky); another shorter check (seed 42, pop 100, 300 gens, current-style settings) was about **1.37 -> 1.45**, ΔF ≈ 0.08 and still climbing, which is why `main` now runs 500 gens.

The honest claim: fitness rewards stepping and punishes illegal motion; we start from a sinusoidal approximation of a walk *with noise*; selection and mutation have room to move — a head start, not a designed walk in the fitness, and not an elite parked on an un-noised sine.

Render: `python -m GA.render_gait recent_run.pkl`. `main` also draws the fitness-history plot.


### 6. References

Heinen, M. R. and Osório, F. S. (2006a). Applying genetic algorithms to control gait of physically based simulated robots. In: *2006 IEEE International Conference on Evolutionary Computation*. IEEE. [https://doi.org/10.1109/CEC.2006.1688528](https://doi.org/10.1109/CEC.2006.1688528)

Heinen, M. R. and Osório, F. S. (2006b). Gait control generation for physically based simulated robots using genetic algorithms. In: *Advances in Artificial Intelligence – IBERAMIA-SBIA 2006*, Lecture Notes in Artificial Intelligence, vol. 4140. Berlin: Springer, pp. 562–571. [https://doi.org/10.1007/11874850_60](https://doi.org/10.1007/11874850_60)

Manglik, A., Gupta, K. and Bhanot, S. (2016). Adaptive gait generation for hexapod robot using genetic algorithm. In: *2016 IEEE 1st International Conference on Power Electronics, Intelligent Control and Energy Systems (ICPEICES)*. IEEE, pp. 1–6. [https://doi.org/10.1109/ICPEICES.2016.7853681](https://doi.org/10.1109/ICPEICES.2016.7853681)

Oliveira, M., Costa, L., Rocha, A., Santos, C. and Ferreira, M. (2011). Multiobjective optimization of a quadruped robot locomotion using a genetic algorithm. In: *Soft Computing in Industrial Applications*, Advances in Intelligent and Soft Computing, vol. 96. Berlin: Springer, pp. 427–436. [https://doi.org/10.1007/978-3-642-20505-7_38](https://doi.org/10.1007/978-3-642-20505-7_38)

Raheem, F. A. and Khaleel, H. Z. (2015). Hexapod robot static stability enhancement using genetic algorithm. *Al-Khwarizmi Engineering Journal*, 11(4), pp. 44–59.

Vice, J., Sukthankar, G. and Douglas, P. K. (2022). Leveraging evolutionary algorithms for feasible hexapod locomotion across uneven terrain. In: *Proceedings of the 35th International FLAIRS Conference*. [https://doi.org/10.48550/arXiv.2203.15948](https://doi.org/10.48550/arXiv.2203.15948)

Wang, B., Cui, X., Sun, J., and Gao, Y. (2021). Parameters optimization of central pattern generators for hexapod robot based on multi-objective genetic algorithm. *International Journal of Advanced Robotic Systems*. [https://doi.org/10.1177/17298814211044934](https://doi.org/10.1177/17298814211044934)

## 13. Neural network: how it works

### What the five inputs mean

The network answers: **“At this point in the animation, what should the spider's
24 joint angles be?”** It predicts every pose directly, including frame zero.
It needs no starting pose, and one prediction is never fed into the next.

For frame `f` in `0..299`, let `t = f / 299`. Its five inputs are:

| Input | What it tells the network |
| --- | --- |
| `t` | Progress through the full animation, from 0 to 1 |
| `sin(2πt)`, `cos(2πt)` | Position around one complete cycle |
| `sin(4πt)`, `cos(4πt)` | Position around a cycle that repeats twice |

All five inputs are calculated from the frame number. They are different ways of
describing time, much like elapsed time together with the positions of clock hands.
A sine/cosine pair distinguishes positions that a sine value alone cannot distinguish.
These features offer a useful representation of periodic patterns; their benefit
for this dataset still needs a controlled comparison against time alone.

**Why this encoding?** Tancik et al. (2020) study sinusoidal input mappings for
learning functions of low-dimensional coordinates with MLPs. Their work supports
using Fourier features as input representations; it does not establish our exact
encoding as optimal for gaits. We use the first two harmonics as a compact basis:
one cycle expresses the whole animation's rhythm, while two cycles can describe
variation that repeats twice within it. This is our modelling choice, not a claim
that every joint must move at either frequency. Adding raw `t` retains elapsed
progress and distinguishes the start from the end. Kazemi et al. (2019) similarly
combine non-periodic and periodic time components in Time2Vec, although they learn
the periodic parameters; our encoding keeps them fixed.
([Tancik et al., 2020](https://arxiv.org/abs/2006.10739);
[Kazemi et al., 2019](https://arxiv.org/abs/1907.05321).)

Both circular pairs return to the same position at the endpoints. Their inclusion
does not supply new information beyond `t`; it changes how that information is
presented to the network. The appropriate follow-up is a validation comparison of
`t` alone, `t` plus one circular pair, and our five-feature encoding.

**The sine and cosine values are not the target joint angles.** The target for
frame 75 is the GA gait's actual pose at frame 75. The target for frame 76 is its
actual pose at frame 76. The input features supply useful periodic building blocks;
the learned weights determine how those features map to the evolved gait.

```text
GA evolves a complete 300-frame gait
                 ↓
For every frame: encode time → use the actual GA pose as the target
                 ↓
Train the NN using prediction error against those GA poses
                 ↓
Generate all 300 poses independently from their time features
```

### Architecture and learning

The default network is **5 → 64 → 24**: five inputs, one hidden layer with 64 neurons,
and one output for each joint in leg-major order L1, L2, L3, L4, R4, R3, R2, R1.
It has 1,944 trainable weights and biases. The 64-neuron width is the starting choice
from the phase experiment, not a claim that this is the optimal width.

The original phase implementation in `NN/NN.py` uses sigmoid in both trainable layers. Its output is restricted to 0–1,
whereas the targets contain negative and positive radians. We therefore change
units using the GA model's joint-limit constants:

```text
scaled_angle = (angle - minimum) / (maximum - minimum)
angle = minimum + scaled_angle * (maximum - minimum)
```

For a hip range of -1.57 to +1.57 radians, -1.57 becomes 0, zero becomes 0.5,
and +1.57 becomes 1. This conversion is reversible. It does not fix a joint at
one angle or tell the network which pose to produce; the GA data supplies that.
The limits are assumptions inherited from `GA/gait_constants.py`, not quantities
the network has discovered or independent proof of the robot's physical limits.

**Does this constrain the network? Yes.** Sigmoid followed by inverse scaling
restricts each predicted angle to the configured interval. The generator applies
the inverse scale directly, without an extra clipping step.
Loading rejects training examples outside the interval. Thus this workflow is
supervised approximation of GA gaits within a chosen output range, rather than an
unrestricted search over all angles. This differs deliberately from the GA's
penalty-based search, which permits invalid candidates and scores them.

We retain this representation to use the existing sigmoid network and express the
chosen valid-angle domain directly. It is not compulsory for neural regression.
A linear output layer with MSE can instead predict unrestricted real-valued angles,
with optional standardisation and a penalty or evaluation metric for violations.
Goodfellow, Bengio and Courville (2016), section 6.2.2.1, describe linear outputs
for regression. That alternative would require changing the output activation and
its backpropagation derivative, then comparing results; simply removing scaling
would leave sigmoid unable to represent negative radians.
([Goodfellow et al., 2016](https://www.deeplearningbook.org/contents/mlp.html).)
Files and rendered gaits remain in radians throughout.

Training uses the team's generic `NeuralNetwork` class in `NN/NN.py`: mean squared
error across the 24 scaled outputs, backpropagation, and stochastic gradient descent
with an update after each frame example. The default learning rate is 0.1 and the
default run is 300 epochs. An epoch presents the selected gait in frame order;
reported loss is the mean measured during those updates. Xavier-uniform initialisation
centres the weights with the aim of reducing initial saturation, following
[Glorot and Bengio (2010)](https://proceedings.mlr.press/v9/glorot10a.html).
This does not establish sigmoid as the best hidden activation. Biases start at zero.
Each gait contributes 300 same-frame examples, including both endpoints.

### Evaluation and limitations

This workflow trains on one selected GA gait: its loss measures reconstruction
of that gait, rather than held-out generalisation. It prints the generated gait's
GA fitness and the mean per-joint range of motion over its last 50 frames.
Inspect the loss curve and animation together; low angle error or legal joint
limits alone does not prove effective walking, and GA fitness is not a substitute
for simulator measurements.

A time-only network generates **one trajectory**. It cannot choose between gait
styles or adapt to disturbances. If extended to train on multiple gaits with the
same time inputs, MSE would encourage their mean pose at each frame, which might
be ineffective if their timing or styles differ. Separate models or additional
conditioning would be needed for distinct gait families. Squared-error regression
and its conditional-mean interpretation are discussed by
[Goodfellow et al. (2016)](https://www.deeplearningbook.org/contents/mlp.html).

The periodic features do not force the first and last poses to match, because raw
`t` distinguishes the endpoints. A seamless loop needs explicit evaluation and,
if necessary, a suitable training objective. Before tuning or making claims about
generalisation, reserve independent GA runs for validation and final testing.

### Saved outputs and generation

The workflow writes these files under `nn_results/phase_experiment/`:

- `phase_model.pkl`: architecture, weights, biases, joint limits and phase-format identity.
- `training_loss.png`: mean scaled-angle training MSE by epoch.
- `generated_gaits.npy`: one generated gait, shape `(1, 300, 8, 3)`, in radians.

The existing Python interface uses the same functions as the command-line workflow:

```python
from pathlib import Path
from NN.NN import generate_phase_gait, load_phase_network

network = load_phase_network(Path("nn_results/phase_experiment/phase_model.pkl"))
gait = generate_phase_gait(network)  # (300, 8, 3), radians; no seed pose needed
```

Only load trusted pickle models. Original phase models remain compatible;
25-input recursive models must be retrained. The old recursive template and
standalone experiment scripts have been removed so there is one gait workflow.
The generic `NeuralNetwork` class and the phase functions retain their existing APIs.

To render the saved output separately:

```bash
python -m GA.render_gait nn_results/phase_experiment/generated_gaits.npy
```

The renderer opens a looping animation at a target 30 FPS. Close its window to stop.
It recomputes fitness using the current GA implementation; this may differ from
previously recorded scores. Interactive rendering needs a GUI Matplotlib backend.
`MPLBACKEND=Agg` is suitable for headless training and tests only.

## 14. Neural network: how we got here

### The previous idea: predict the next pose

Our first design used **25 → 40 → 24**: the current 24 joint angles plus normalised
frame number as inputs, and the next pose as the target. It was trained on true
GA poses. To generate 300 frames, we supplied a starting pose and repeatedly fed
each predicted pose back into the network. This seemed useful because it could
condition the next prediction on the current configuration.

The difficulty was the change in inputs at generation time: the network then saw
its own imperfect predictions rather than the true poses used during training.
Errors could influence later predictions. This training/inference mismatch is
also discussed by [Bengio et al. (2015)](https://arxiv.org/abs/1506.03099) for
sequence models. Our network was a feedforward model called recursively, not an
RNN with a learned hidden state, but it encountered the same type of mismatch.

### Why we replaced it for this task

We tested both complete-run train/test assignments using the two supplied GA
archives (3,469 and 2,419 individuals). In each direction we sampled 16 training
gaits and 32 testing gaits, keeping runs separate. Training used learning rate
0.1 and seeds 7, 42 and 123 for 100 epochs; seed 42 continued to 300 epochs.
These are sampled exploratory results, not full-dataset training or independent
confidence intervals. At 300 epochs, the results were:

| Train/test direction | One-step RMSE using true previous poses | Recursive generation RMSE |
| --- | ---: | ---: |
| Run `0314dcd3…` → run `3c48185f…` | 0.01211 rad | 0.13763 rad |
| Run `3c48185f…` → run `0314dcd3…` | 0.01193 rad | 0.13507 rad |

Errors cover frames 1–299 and all joints, excluding the supplied seed pose.
At 100 epochs, recursive error was already 4.4–4.7 times the one-step error across
the six fits; at 300 epochs it was about 11 times larger. Longer training improved
one-step predictions but worsened generation. Supplying a true pose every ten
predictions reduced the 300-epoch generation error by about 81%, supporting
feedback as a substantial source of error. Those true-pose resets were a diagnostic,
not a solution available during independent generation.

We therefore rejected recursive pose prediction **for this fixed-trajectory task**
and chose direct phase-to-pose prediction. A frame prediction no longer depends
on earlier predicted angles, removing that route for cumulative error. The
single-gait phase experiment gave held-out pose RMSE of 0.02784–0.02809 radians.
Its training budget and architecture differed, so this is supporting evidence,
not a controlled proof that phase models always outperform transition models.

We did not conclude that every divergent trajectory was ineffective: some
100-epoch recursive gaits scored above the GA references, while the 300-epoch
ones scored below. Those fitness values used main's scoring function at the time,
which differs from this branch's current scoring function. Nor do these results demonstrate broad generalisation: the
mean training trajectory baseline reached about 0.01046 radians, suggesting the
two runs cover a narrow aligned gait family. More independent runs, a validation
set and simulator measurements are needed before claiming a general controller.

These measurements describe the earlier comparison experiment; the current
phase entry point does not implement the rejected predictor. Removing feedback
does not remove approximation
error, guarantee cyclic continuity or provide response to physical disturbances.

### Sources for the NN design

- Tancik, M. et al. (2020). *Fourier Features Let Networks Learn High Frequency
  Functions in Low Dimensional Domains*. NeurIPS 33.
  [Paper](https://arxiv.org/abs/2006.10739).
- Kazemi, S. M. et al. (2019). *Time2Vec: Learning a Vector Representation of Time*.
  arXiv:1907.05321. [Paper](https://arxiv.org/abs/1907.05321).
- Goodfellow, I., Bengio, Y. and Courville, A. (2016). *Deep Learning*, chapter 6.
  MIT Press. [Chapter](https://www.deeplearningbook.org/contents/mlp.html).
- Glorot, X. and Bengio, Y. (2010). *Understanding the difficulty of training deep
  feedforward neural networks*. AISTATS, PMLR 9, 249–256.
  [Paper](https://proceedings.mlr.press/v9/glorot10a.html).
- Bengio, S., Vinyals, O., Jaitly, N. and Shazeer, N. (2015). *Scheduled Sampling
  for Sequence Prediction with Recurrent Neural Networks*. NeurIPS 28.
  [Paper](https://arxiv.org/abs/1506.03099).


## Part 2: Predicting Joint Angles Using Neural Networks

### 1. How to run the NN

Once the virtual environment has been set up and activated, run these commands from the repository root after `./NN/data/` has been populated by at least 1 successful GA run:

```bash
python -m NN.NN --train  # Train a neural network on the data stored in `./NN/data/`; Saves the trained model to `./NN/output/model.pkl`;
python -m NN.NN          # Load the model stored in `./NN/output/model.pkl` and generate one full gait using it; Saves the gait to `./NN/output/generated_gait.npy`
python -m GA.render_gait ./NN/output/generated_gait.npy  # Render the gait generated by the neural network stored in `./NN/output/model.pkl`
```

Training uses all saved individuals in the `run_*.npz` archives and also saves `NN/output/training_loss.png`.
Generation prints fitness and movement scores; the separate rendering command opens the animation.

### 2. How it works

#### What the five inputs mean

The network answers: **“At this point in the animation, what should the spider's 24 joint angles be?”** It predicts every pose directly, including frame zero.
It needs no starting pose, and one prediction is never fed into the next.

For frame `f` in `0..299`, let `t = f / 299`. Its five inputs are:

| Input | What it tells the network |
| --- | --- |
| `t` | Progress through the full animation, from 0 to 1 |
| `sin(2πt)`, `cos(2πt)` | Position around one complete cycle |
| `sin(4πt)`, `cos(4πt)` | Position around a cycle that repeats twice |

**Why use more than `t`?** Time alone tells the network where it is in the animation, but a steadily increasing number does not directly show the repeated back-and-forth movement of a leg. The network could learn that movement from `t` alone, but supplying sine and cosine gives it repeating shapes to work with, so it can spend more of its learning on how those shapes relate to the GA joint angles. For example, a joint that swings forwards and then backwards has a rise-and-fall pattern that a sine wave already resembles.

To build intuitition, we can think of `t` as a stopwatch and each sine/cosine pair as the position of a clock hand. One hand goes around once during the animation; the other goes around twice. Sine and cosine give the hand's vertical and horizontal positions. Both are useful because the same vertical position occurs on either side of the clock face; the horizontal position tells those points apart. Keeping `t` also distinguishes the start from the end, when both hands have returned to their starting positions. These sine/cosine inputs are called Fourier features.

This idea is not ours. Tancik et al. (2020) show that Fourier features can help networks learn functions that vary rapidly with their inputs. Time2Vec (Kazemi et al., 2019) also combines steady progress with repeating time features. These papers motivated our choice to try this method when using just `t` wasn't giving us the results we wanted. Comparitive results showed that using the fourier features input system decreased our error by roughly 6x at epoch 300.

Please note that **the sine and cosine values are not the target joint angles.** The target for
frame 75 is the GA gait's actual pose at frame 75, the target for frame 76 is its
actual pose at frame 76, etc. The input features supply useful periodic building blocks;
the learned weights determine how those features map to the evolved gait.

```text
GA evolves a complete 300-frame gait
                 ↓
For every frame: encode time → use the actual GA pose as the target
                 ↓
Train the NN using prediction error against those GA poses
                 ↓
Generate all 300 poses independently from their time features
```

#### Architecture and learning

The default network is **5 → 64 → 24**: five inputs, one hidden layer with 64 neurons, and one output for each joint in leg-major order L1, L2, L3, L4, R4, R3, R2, R1.
It has 1,944 trainable weights and biases.

The 64 neuron width was determined through experimentation. We tried widths 16, 32, 64, and 128. 64 and 128 had comparible losses at epoch 300, whilst 16 and 32 were both lower. We therefore settled for 64.

The `NeuralNetwork` implementation model uses **sigmoid hidden units and a linear output layer** (`a = z`).
We chose linear outputs because joint angles are continuous, signed targets: the network can predict radians directly without min/max scaling or fixed output bounds.
The output derivative is 1, avoiding output-activation saturation during mean squared error (MSE) training.
The sigmoid hidden layer still learns a nonlinear mapping from phase to pose.

Training uses the team's generic `NeuralNetwork` class in `NN/NN.py`: MSE across the 24 radian outputs, backpropagation, and gradient descent with an update after each frame example.
The default learning rate is 0.1 and the default run is **5 epochs**.
An epoch presents every saved gait in frame order. The loss plot (logarithmic y-axis) and console show
dataset MSE before training (epoch 0) and after each completed epoch, using fixed
weights at every measurement so the 0→1 improvement is directly comparable.
Xavier-uniform initialisation centres the weights with the aim of reducing initial saturation, following Glorot and Bengio (2010).
Biases start at zero.

#### Evaluation and limitations
This workflow trains on all saved GA gaits: its loss measures reconstruction of those gaits, rather than held-out generalisation. It prints the generated gait's GA fitness and the mean per-joint range of motion over its last 50 frames.
Inspect the loss curve and animation together; low angle error or legal joint
limits alone does not prove effective walking, and GA fitness is not a substitute
for simulator measurements.

With a test 3,616-gait archive, one epoch already makes **1,084,800 weight updates**. Therefore, learning is fast -- few epochs are needed. We therefore default to 5 epochs of training.
In the inspected one-epoch testing model, fitness rose from **1.56123** for the mean GA trajectory to **1.99450**. About **97% of this gain** came from a smaller acceleration penalty: the NN smoothed out jitter while largely preserving stepping.

A time-only network generates **one trajectory**. It cannot choose between gait styles or adapt to disturbances. Training on multiple gaits with the same time inputs encourages their mean pose at each frame, which might be ineffective if their timing or styles differ.
Separate models or additional conditioning would be needed for distinct gait families.

#### Saved outputs and generation

The workflow writes these files under `NN/output/`:

- `model.pkl`: architecture, weights, biases and the `phase_pose_linear_v1` format identity.
- `training_loss.png`: mean training MSE in radians squared by epoch.
- `generated_gait.npy`: one generated gait, shape `(1, 300, 8, 3)`, in radians.

To render the saved output separately:

```bash
python -m GA.render_gait NN/output/generated_gait.npy
```

### 3. How we got here

#### The previous idea: predict the next pose

Our first design used **25 → 40 → 24**: the current 24 joint angles plus normalised frame number as inputs, and the next pose as the target. It was trained on true GA poses.
To generate 300 frames, we supplied a starting pose and repeatedly fed each predicted pose back into the network. This seemed useful because it could condition the next prediction on the current configuration.

The difficulty was the change in inputs at generation time: the network then saw its own imperfect predictions rather than the true poses used during training.
Errors could influence later predictions -- the nature of the feedback mechanism meant that errors accumulated.

#### Why we replaced it for this task

We tested both complete-run train/test assignments using two generated GA archives (3,469 and 2,419 individuals).
In each direction we sampled 16 training gaits and 32 testing gaits, keeping runs separate.
Training used learning rate 0.1 and 100 epochs for 3 different seeds; one seed continued to 300 epochs.
At 300 epochs, the results were:

| Train/test direction | One-step RMSE using true previous poses | Recursive generation RMSE |
| --- | ---: | ---: |
| Run `0314dcd3…` → run `3c48185f…` | 0.01211 rad | 0.13763 rad |
| Run `3c48185f…` → run `0314dcd3…` | 0.01193 rad | 0.13507 rad |

Errors cover frames 1–299 and all joints, excluding the supplied seed pose.
At 100 epochs, recursive error was already 4.4–4.7 times the one-step error across the six fits; at 300 epochs it was about 11 times larger.
Longer training improved one-step predictions but worsened generation.
Supplying a true pose every ten predictions reduced the 300-epoch generation error by about 81%, supporting feedback as a substantial source of error.

We therefore rejected recursive pose prediction for this fixed-trajectory task and chose direct phase-to-pose prediction.
A frame prediction no longer depends on earlier predicted angles, removing that route for cumulative error.
The single-gait phase experiment gave held-out pose RMSE of 0.02784–0.02809 radians.

### 4. References

- Tancik, M. et al. (2020). *Fourier Features Let Networks Learn High Frequency
  Functions in Low Dimensional Domains*. NeurIPS 33.
  [Paper](https://proceedings.neurips.cc/paper_files/paper/2020/hash/55053683268957697aa39fba6f231c68-Abstract.html).
- Kazemi, S. M. et al. (2019). *Time2Vec: Learning a Vector Representation of Time*.
  arXiv:1907.05321. [Paper](https://arxiv.org/abs/1907.05321).
- Goodfellow, I., Bengio, Y. and Courville, A. (2016). *Deep Learning*, chapter 6.
  MIT Press. [Chapter](https://www.deeplearningbook.org/contents/mlp.html).
- Glorot, X. and Bengio, Y. (2010). *Understanding the difficulty of training deep
  feedforward neural networks*. AISTATS, PMLR 9, 249–256.
  [Paper](https://proceedings.mlr.press/v9/glorot10a.html).
- Bengio, S., Vinyals, O., Jaitly, N. and Shazeer, N. (2015). *Scheduled Sampling
  for Sequence Prediction with Recurrent Neural Networks*. NeurIPS 28.
  [Paper](https://arxiv.org/abs/1506.03099).
