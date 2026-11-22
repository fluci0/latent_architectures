# Experiment A — Representation Collapse in Temporal JEPA: EMA vs. No EMA

**Latent Architectures · Representation Learning · Pendulum Dynamics**

## Overview

This experiment investigates how **Exponential Moving Average (EMA)** affects training stability, latent-space geometry, and linearly recoverable physical information in a minimal temporal Joint-Embedding Predictive Architecture (JEPA).

Two models are trained on the same pendulum trajectory data:

- **M1 — No EMA:** a single encoder is shared between context and target branches. Gradients are stopped on the target branch, but the shared weights change whenever the context encoder is updated.
- **M2 — EMA:** separate context and target encoders are initialized identically. The context encoder is trained by backpropagation; the target encoder is updated exclusively through EMA.

The purpose is **not** to maximize prediction accuracy or claim that one model is universally better. It is to distinguish *training stability*, *representation collapse*, *latent anisotropy*, and *physical information recoverability*.

## Research questions

1. Does either training configuration exhibit complete or dimensional representation collapse?
2. How does EMA affect the scale and geometry of the learned latent space?
3. Does a more stable, higher-effective-rank representation retain more linearly recoverable physical information?
4. Is EMA necessary for this specific task? What remains unresolved?

## Architecture

Both models use an MLP context encoder and an MLP predictor:

| Component | Architecture |
| --- | --- |
| Context encoder | 3 → 64 → 64 → 2 |
| Predictor | 2 → 64 → 64 → 2 |
| Target encoder (M2) | 3 → 64 → 64 → 2 |
| Hidden activation | ReLU |
| Latent dimension | 2 |
| Predictive objective | Mean squared error in latent space |

**M1 — shared encoder, no EMA**

```text
x_t     ──> Context Encoder Eθ ──> Predictor P ──> z_pred ──┐
             ↑ gradients                                     ├─> Latent MSE
x_(t+1) ──> SAME Encoder Eθ ──> stop-gradient ──> z_target ─┘

Backpropagation updates Eθ and P only through the context/predictor branch.
Both branches use the same encoder weights.
```

**M2 — separate target encoder, EMA**

```text
x_t     ──> Context Encoder Eθ ──> Predictor P ──> z_pred ──┐
             ↑ gradients                                     ├─> Latent MSE
x_(t+1) ──> Target Encoder Eξ ──> stop-gradient ──> z_target ┘
                  ↑
             EMA update only

ξ ← m ξ + (1 − m) θ, where m = 0.996
```

The target branch does not receive backpropagated gradients in either configuration. The difference is **shared weights (M1)** versus **a separately maintained EMA target (M2)**.

## Dataset and preprocessing

The model uses consecutive observations from pendulum trajectories:

$$
x_t = [\sin(\theta_t),\ \cos(\theta_t),\ \omega_t]
$$

The target is the next state \(x_{t+1}\). The script:

- Reads `train.csv`, `val.csv`, and `test.csv` from `dataset/`.
- Sorts rows by `trajectory_id` and `time_s`.
- Constructs consecutive pairs **only within the same trajectory**, avoiding transitions across trajectory boundaries.
- Computes feature normalization statistics **only from the training split**, and reuses them for validation and test.

Expected columns include `trajectory_id`, `time_s`, `sin_theta`, `cos_theta`, and `omega_rad_s`.

## Experimental setup

| Parameter              | Value                                   |
| ---------------------- | --------------------------------------- |
| Seeds                  | 42, 43, 44, 45, 46                      |
| Epochs                 | 100                                     |
| Batch size             | 512                                     |
| Optimizer              | Adam                                    |
| Learning rate          | 0.001                                   |
| EMA momentum (M2 only) | 0.996                                   |
| Input features         | `sin_theta`, `cos_theta`, `omega_rad_s` |
| Latent dimension       | 2                                       |

The experiment includes five runs per model (ten runs in total). 

## Evaluation

### 1. Latent predictive MSE

$$
\mathcal{L}_{\mathrm{JEPA}} =
\mathrm{MSE}\left(
P(E_{\theta}(x_t)),
\mathrm{stopgrad}(E_{\mathrm{target}}(x_{t+1}))
\right)
$$

Training and validation MSE are tracked each epoch. **These losses are measured in each model's own latent coordinates and are not direct physical-state prediction errors.** Their absolute values are therefore not a fair standalone measure of which model predicts the physical pendulum better.

### 2. Covariance eigenvalues and effective rank

For the validation-set latent representations, compute the covariance matrix and its eigenvalues \(\lambda_1 \geq \lambda_2\) was required.

- **Total variance:** \(\lambda_1+\lambda_2\).
- **Effective rank:** \(\exp(-\sum_i p_i\log p_i)\), where \(p_i=\lambda_i/\sum_j\lambda_j\), when total variance is above the numerical floor.
- **Anisotropy:** a large imbalance between eigenvalues indicates concentration of variance along one principal direction.

Effective rank alone cannot establish whether a representation has collapsed: both eigenvalues can become very small while their relative proportions remain balanced.

### 3. Frozen linear probe

After training, the context encoder is frozen. An ordinary least-squares linear regression is fitted on training representations and evaluated on the held-out test set to reconstruct the **current** physical state:

$$
\hat{x}_t = W E_\theta(x_t) + b
$$

Results indicates R² per variable and MSE for `sin_theta`, `cos_theta`, and `omega_rad_s`. This measures **linear recoverability**, not all information encoded in the representation, and **not** future-state prediction.

## Results

### Summary across five seeds

| Metric                                        | M1: No EMA |   M2: EMA |
| --------------------------------------------- | ---------: | --------: |
| Mean effective rank                           |      1.203 | **1.713** |
| Mean total latent variance                    |  54,374.24 |   0.02523 |
| Mean validation latent MSE                    |      17.94 | 0.0000178 |
| Mean linear-probe R² — `sin_theta`            |  **0.597** |     0.082 |
| Mean linear-probe R² — `cos_theta`            |      0.074 | **0.198** |
| Mean linear-probe R² — `omega_rad_s`          |  **0.429** |     0.071 |
| Mean linear-probe R² — three-variable average |  **0.367** |     0.117 |

*Values are arithmetic means across seeds 42–46. The latent MSE values use model-dependent scales; they should not be interpreted as comparable physical prediction accuracy.*

### Linear probe by seed

| Seed | M1: Mean R² | M2: Mean R² |
| --- | ---: | ---: |
| 42 | 0.410 | 0.045 |
| 43 | 0.090 | 0.113 |
| 44 | 0.439 | 0.168 |
| 45 | 0.614 | 0.147 |
| 46 | 0.280 | 0.112 |

M1 outperforms M2 in mean linear-probe R² in **four out of five seeds**, although its results vary substantially by initialization. Neither variant recovers all three physical variables equally well.

### Observed behavior

**M1 — No EMA**

- Latent variance increases substantially, with pronounced fluctuations.
- The latent space is strongly anisotropic across all five seeds; effective rank is typically close to one.
- Latent predictive MSE grows or fluctuates substantially rather than settling into the low, stable regime seen with EMA.
- Despite this instability, `sin_theta` and angular velocity are often more linearly recoverable than in M2.

**M2 — EMA**

- Latent predictive MSE is low and comparatively stable.
- Latent variance contracts strongly and remains at a much smaller scale.
- The two covariance eigenvalues are more balanced in relative terms, producing a higher effective rank.
- Better geometric balance does **not** translate into better average linear recovery of all measured physical variables.

## Conclusions

1. **No complete representation collapse was observed** at the end of training in either model: latent variance remains nonzero, and both covariance eigenvalues are positive. This does **not** rule out dimensional degeneration or future collapse with longer training.
2. **M1 exhibits pronounced anisotropy** across all five seeds, consistent with strong concentration of variance along one principal direction. This is compatible with partial dimensional degeneration, but is not proof of complete information loss.
3. **EMA improves training and latent-scale stability** in this configuration. M1 instead exhibits latent expansion and unstable predictive losses.
4. **EMA does not guarantee more linearly recoverable physical information.** M1 achieves higher average probe R² for `sin_theta` and angular velocity, whereas M2 performs better for `cos_theta`.
5. **Physical future-state prediction remains untested.** The training loss measures latent prediction, and the linear probe measures recovery of the *current* state. Neither establishes which model predicts the physical next state more accurately.
6. **The necessity of EMA remains unresolved.** In this task, EMA was not required to avoid observed *complete* collapse or to retain some linearly recoverable physical information; however, it was beneficial for stability. These findings do not establish whether EMA is necessary in other settings.

## Limitations and open questions

- Only one dynamical system, one architecture, one EMA momentum and one training horizon were evaluated.
- No untrained/random encoder baseline was included; therefore, the amount of information attributable specifically to JEPA training is not isolated.
- Linear probes evaluate only linear access to the state variables.
- Physical next-state prediction was not measured.
- A low effective rank indicates anisotropy but does not, on its own, prove loss of physically meaningful information.
- This experiment does not evaluate VICReg; collapse regularization is intentionally reserved for a separate study.

## Repository layout

The script expects this structure:

```text
.
├── README.md
├── experiment_01_m1_m2_probe.py
├── dataset/
│   ├── train.csv
│   ├── val.csv
│   └── test.csv
└── results/
    └── experiment_A/
        ├── final_<mode>_seed_<seed>.json
        ├── history_<mode>_seed_<seed>.csv
        ├── latent_<mode>_seed_<seed>.npy
        ├── latent_<mode>_seed_<seed>.png
        ├── history_<mode>_seed_<seed>.png
        └── eigenvalues_<mode>_seed_<seed>.png
```

Here, `<mode>` is `no_ema` or `ema`, and `<seed>` is one of the configured seeds. Dataset files are required to reproduce the run; they are not generated by this training script.

## Installation and execution

Requires Python and the following packages:

```bash
pip install numpy pandas torch matplotlib scikit-learn
```

Run all five seeds and both models:

```bash
python experiment_01_m1_m2_probe.py
```

Or specify seeds and epochs:

```bash
python experiment_01_m1_m2_probe.py --epochs 100 --seeds 42 43 44 45 46
```

Outputs are saved automatically to `results/experiment_A/`. The script uses Matplotlib's noninteractive `Agg` backend and saves figures as PNG files.

## Scope

This is a controlled learning experiment within **Latent Architectures**, focused on understanding the behavior of latent predictive models. It is not a benchmark of production-grade world models or a claim about the general necessity of EMA.
