# SNN-PC Engineering Overview

Replication of Lee et al. (2024) — *Predictive coding with spiking neurons and feedforward gist signaling*, Frontiers in Computational Neuroscience 18:1338280.

## Files

| File | Purpose |
|---|---|
| `snn_pc.py` | Core model: AdEx neurons, PCArea, SNNPC network, training loop, analysis utilities |
| `run_experiment.py` | Experiment runner — reproduces Figures 6, 7, 8 from the paper |
| `load_data.py` | MNIST loader via torchvision with sklearn-digits fallback |
| `paper.txt` | Full text of the source paper |

## Architecture

```
Area 0 (784) → Area 1 (400) → Area 2 (225) → Area 3 (64) [→ Area 4 (10, optional cls)]
```

Each area `l > 0` has three neuron groups: **R** (representation), **E+** (positive error), **E−** (negative error). All state tensors are shaped `(B, n)` for batched simulation.

## Key Classes

**`NeuronGroup`** — AdEx integrate-and-fire neuron with AMPA/NMDA-like synaptic traces (`X`, `Y`). Biophysical parameters from Brette & Gerstner 2005 (Table 1). `step(I_ext)` advances one `dt=1ms` timestep.

**`PCArea`** — Holds one `R`, one `E+`, one `E−` `NeuronGroup` plus weight matrix `W` to the area above. Weight init std: `1.0 / n_R_above` (non-negative, clamped after each update).

**`SNNPC`** — Full network. Key methods:
- `run_batch(pixel_pA, class_label)` — runs T=350ms sim for a batch, returns time-averaged synaptic traces over the last tw=100ms window
- `weight_update(X_R, X_EP, X_EN)` — batched Hebbian update: `dW = lr*(E+.T @ R_above − E−.T @ R_above)/B − reg*(W>0)`
- `step(pixel_pA, class_label)` — single timestep; called inside `run_batch`

## Dynamics (one timestep)

```python
pred  = R_above.X @ W.T                        # top-down prediction
E+.step((R_below - pred) * gain * scale)
E−.step((pred - R_below) * gain * scale)
bu_p  = E+.X @ W;  bu_n = E−.X @ W            # bottom-up error
I_R   = (bu_p - bu_n - td_p + td_n) * gain * scale
R_above.step(I_R)
```

Input pixels are rescaled to `[600, 3000]` pA. `syn_gain=1000`, `I_scale=1e-12` (converts pA to amps for the AdEx ODE).

## Known Fixes vs. the Paper

| Issue | Paper value | Fix |
|---|---|---|
| Weight init std | `0.3/n_R_above` → ~280 pA (below ~600 pA threshold) | `1.0/n_R_above` → ~900 pA |
| LR/reg ratio | `lr=1e-7, reg=1e-5` → reg 35× stronger, erases weights | `lr=1e-5, reg=1e-7` |

## Running

```bash
python run_experiment.py              # full paper setup (50 epochs, 512 train/class)
python run_experiment.py --smoke      # fast sanity check (2 epochs, 5 samples)
python run_experiment.py --no-ffg     # PC-only (required; FFG not ported to torch)
python run_experiment.py --with-classification --class-clamp-gain 800.0
python run_experiment.py --seed 42    # reproducible run (default)
```

Results written to `results/` (NRMSE curves, RDMs, RSA bar charts, reconstructions, `weights.npz`).

## Branches

| Branch | Purpose |
|---|---|
| `main` | Stable base: PC-only, bug fixes applied |
| `torch_imp` | PyTorch rewrite — GPU, fully batched; **current active branch** |
| `batched_branch` | Early NumPy batching prototype; superseded by `torch_imp` |
| `add_clamp_gain` | Adds `cls_clamp_gain` param; changes label injection from additive to overwrite |
| `set_I_R` | Further label-clamping experiments; Pearson → Spearman RSA metric |
| `overwrite_fired` | Forces correct class neuron to spike every N steps (`cls_force_spike_every`) |

## Active Research Direction

Branches explore how to inject a supervised signal into an otherwise unsupervised Hebbian PC model:
1. **Additive current** (`I_R += clamp`) — soft nudge
2. **Overwrite current** (`I_R = clamp`) — hard override (`add_clamp_gain`, `set_I_R`)
3. **Forced spikes** — guarantee training signal propagates regardless of threshold (`overwrite_fired`)

## FFG Pathway

Not yet ported to the torch backend. Constructing `SNNPC(use_ffg=True)` raises `NotImplementedError`. Figure 8 ablation (PC+FFG vs PC-only vs FFG-only) is skipped automatically when running `--no-ffg`.
