"""
snn_pc.py — Spiking Neural Network for Predictive Coding (language edition)

Based on Lee et al. (2024), Frontiers in Computational Neuroscience 18:1338280.
This is the LANGUAGE branch: the model is fed four-letter words rendered in the
Rumelhart-Siple 14-segment font (see language_data.py) and learns to predict /
reconstruct that input. Classification and the feedforward-gist pathway are gone;
the task here is pure predictive-coding reconstruction.

Architecture (classification head removed). Language default is 3 areas on
bare Rumelhart–Siple segments:

    Area 0 (56)  →  Area 1 (28)  →  Area 2 (14)

    Each area l>0: R^l (representation), E+^l, E-^l (error units)
    Learning:      Hebbian on inter-areal weights W^{l,l+1} (Eq. 23).
                   Optional NMF / Lee–Seung update on W0 (--nmf): the same
                   Hebbian numerator with an explaining-away denominator so
                   decoder columns cannot all copy the mean word.
    Neurons:       AdEx (adaptive exponential integrate-and-fire)
    Synapses:      AMPA + NMDA kinetics (rise 5 ms, decay 50 ms)

Dynamics are UNCHANGED from the MNIST PC model. Input is the 56-dim
Rumelhart–Siple stroke code (Area 0 = 56).

FIX vs original (carried over from the MNIST replication):
    PCArea weight init std 0.3/n_R_above → 1.0/n_R_above, so the top-down
    prediction current clears the ~600 pA spike threshold.
"""

from __future__ import annotations

import time
import warnings

import numpy as np
from scipy.stats import rankdata, spearmanr

warnings.filterwarnings("ignore")

# ─────────────────────────────────────────────────────────────
# AdEx parameters (Table 1, Brette & Gerstner 2005)
# ─────────────────────────────────────────────────────────────
CM = 281e-12
GL = 30e-9
EL = -70.6e-3
VT = -50.4e-3
DELTA_T = 2e-3
TREF = 2
C_ADP = 4e-9
B_ADP = 0.0805e-9
TAU_A = 144e-3
TAU_RISE = 5e-3
TAU_DEC = 50e-3
VR = -70.6e-3


# ─────────────────────────────────────────────────────────────
# 1.  AdEx Neuron Group  (batched: state shape (B, n))
# ─────────────────────────────────────────────────────────────
class NeuronGroup:
    def __init__(self, n: int, dt: float = 1e-3, B: int = 1):
        self.n = n
        self.B = B
        self.dt = dt
        self._alloc(B)

    def _alloc(self, B: int):
        self.B = B
        self.V = np.full((B, self.n), EL, dtype=np.float32)
        self.a = np.zeros((B, self.n), dtype=np.float32)
        self.Y = np.zeros((B, self.n), dtype=np.float32)
        self.X = np.zeros((B, self.n), dtype=np.float32)
        self.spk = np.zeros((B, self.n), dtype=bool)
        self.ref = np.zeros((B, self.n), dtype=np.int32)

    def step(self, I_ext):
        I_ext = np.asarray(I_ext, dtype=np.float32)
        dt = self.dt
        V = self.V
        a = self.a
        exp_arg = np.clip((V - VT) / DELTA_T, -30.0, 20.0)
        exp_term = GL * DELTA_T * np.exp(exp_arg)
        dV = (-GL * (V - EL) + exp_term + I_ext - a) / CM * dt
        da = (C_ADP * (V - EL) - a) / TAU_A * dt
        self.V += dV
        self.a += da

        in_ref = self.ref > 0
        self.V[in_ref] = VR
        self.ref[in_ref] -= 1
        fired = (self.V > VT) & (~in_ref)
        self.spk = fired
        self.V[fired] = VR
        self.a[fired] += B_ADP
        self.ref[fired] = TREF
        self.Y[fired] = 1.0

        dX = (self.Y / TAU_RISE - self.X / TAU_DEC) * dt
        dY = (-self.Y / TAU_DEC) * dt
        self.X += dX
        self.Y += dY
        np.clip(self.X, 0.0, None, out=self.X)
        np.clip(self.Y, 0.0, None, out=self.Y)

    def reset(self, B: int | None = None):
        if B is not None and B != self.B:
            self._alloc(B)
            return
        self.V.fill(EL)
        self.a.fill(0.0)
        self.Y.fill(0.0)
        self.X.fill(0.0)
        self.spk.fill(False)
        self.ref.fill(0)


# ─────────────────────────────────────────────────────────────
# 2.  Predictive-Coding Area
# ─────────────────────────────────────────────────────────────
class PCArea:
    def __init__(self, l: int, n_R: int, n_R_above=None, B: int = 1, rng=None):
        if rng is None:
            rng = np.random.default_rng()
        self.l = l
        self.n_R = n_R
        self.R = NeuronGroup(n_R, B=B)
        self.EP = NeuronGroup(n_R, B=B)
        self.EN = NeuronGroup(n_R, B=B)
        if n_R_above is not None:
            scaled_std = 1.0 / n_R_above
            raw = rng.normal(0.0, scaled_std, (n_R, n_R_above)).astype(np.float32)
            self.W = np.abs(raw)
        else:
            self.W = None

    def reset(self, B: int | None = None):
        self.R.reset(B)
        self.EP.reset(B)
        self.EN.reset(B)


# ─────────────────────────────────────────────────────────────
# 3.  Full SNN-PC Network  (batched, NumPy)
# ─────────────────────────────────────────────────────────────
class SNNPC:
    def __init__(self, area_sizes=None,
                 dt=1e-3, lr=1e-5, reg=1e-7,
                 nmf: bool = False,
                 tw_ms=100, T_ms=350,
                 syn_gain=1000.0, rng=None):
        if area_sizes is None:
            area_sizes = [56, 28, 14]
        if rng is None:
            rng = np.random.default_rng()
        self.area_sizes = list(area_sizes)
        self.n_areas = len(area_sizes)
        self.L = self.n_areas
        self.dt = dt
        self.lr = lr
        self.reg = reg
        # W0 Lee–Seung NMF: Hebbian x y^T in the numerator, current
        # reconstruction energy in the denominator (explaining-away).
        self.nmf = bool(nmf)
        self.tw = int(tw_ms / (dt * 1000))
        self.T = int(T_ms / (dt * 1000))
        self.I_scale = 1e-12
        self.syn_gain = syn_gain
        self.areas = []
        for l in range(self.n_areas):
            n_above = area_sizes[l + 1] if l < self.n_areas - 1 else None
            self.areas.append(PCArea(l, area_sizes[l], n_above, B=1, rng=rng))

    def reset_all(self, B: int):
        for area in self.areas:
            area.reset(B)

    def step(self, pixel_pA):
        areas = self.areas
        gain = self.syn_gain
        scale = self.I_scale

        pixel_pA = np.asarray(pixel_pA, dtype=np.float32)
        areas[0].R.step(pixel_pA * scale)

        for l in range(self.n_areas - 1):
            W = areas[l].W
            R_above = areas[l + 1].R.X
            R_below = areas[l].R.X

            pred = R_above @ W.T
            areas[l].EP.step((R_below - pred) * gain * scale)
            areas[l].EN.step((pred - R_below) * gain * scale)

            bu_p = areas[l].EP.X @ W
            bu_n = areas[l].EN.X @ W

            if l + 1 < self.n_areas - 1:
                td_p = areas[l + 1].EP.X
                td_n = areas[l + 1].EN.X
            else:
                td_p = np.zeros_like(bu_p)
                td_n = np.zeros_like(bu_n)

            I_R = (bu_p - bu_n - td_p + td_n) * gain * scale
            areas[l + 1].R.step(I_R)

    def run_batch(self, pixel_pA, reset: bool = True):
        """Run a T-step simulation for a batch of inputs.

        reset=True  → fresh state (standard trial).
        reset=False → keep neuron/synapse state from the previous run_batch,
                      which is what lets one presentation carry over into the
                      next (used for the repetition / carry-over analysis).

        Returns time-averaged traces over the last tw ms:
            X_R  {l: (B, n)}  representation traces, l = 0..L-1
            X_EP {l: (B, n)}  positive-error traces, l = 0..L-2
            X_EN {l: (B, n)}  negative-error traces, l = 0..L-2
        """
        pixel_pA = np.asarray(pixel_pA, dtype=np.float32)
        if pixel_pA.ndim != 2:
            raise ValueError(f"pixel_pA must be (B, n0); got shape {pixel_pA.shape}")
        B = pixel_pA.shape[0]

        if reset:
            self.reset_all(B)

        n, tw = self.T, self.tw
        R_acc = {l: np.zeros((B, self.area_sizes[l]), dtype=np.float64) for l in range(self.L)}
        EP_acc = {l: np.zeros((B, self.area_sizes[l]), dtype=np.float64) for l in range(self.L - 1)}
        EN_acc = {l: np.zeros((B, self.area_sizes[l]), dtype=np.float64) for l in range(self.L - 1)}

        for t in range(n):
            self.step(pixel_pA)
            if t >= n - tw:
                for l in range(self.L):
                    R_acc[l] += self.areas[l].R.X
                for l in range(self.L - 1):
                    EP_acc[l] += self.areas[l].EP.X
                    EN_acc[l] += self.areas[l].EN.X

        X_R = {l: (R_acc[l] / tw).astype(np.float32) for l in range(self.L)}
        X_EP = {l: (EP_acc[l] / tw).astype(np.float32) for l in range(self.L - 1)}
        X_EN = {l: (EN_acc[l] / tw).astype(np.float32) for l in range(self.L - 1)}
        return X_R, X_EP, X_EN

    def run_steps(self, pixel_pA, n_steps: int, reset: bool = True, acc_last: int | None = None):
        """Run exactly n_steps with a (possibly blank) clamped input.

        Unlike run_batch this does not force T=350. Used for word–blank–word
        protocols. Returns traces averaged over the last acc_last steps
        (default min(n_steps, tw)).
        """
        pixel_pA = np.asarray(pixel_pA, dtype=np.float32)
        if pixel_pA.ndim != 2:
            raise ValueError(f"pixel_pA must be (B, n0); got shape {pixel_pA.shape}")
        B = pixel_pA.shape[0]
        if reset:
            self.reset_all(B)
        n_steps = int(n_steps)
        if acc_last is None:
            acc_last = min(n_steps, self.tw)
        acc_last = max(1, min(int(acc_last), n_steps))

        R_acc = {l: np.zeros((B, self.area_sizes[l]), dtype=np.float64) for l in range(self.L)}
        EP_acc = {l: np.zeros((B, self.area_sizes[l]), dtype=np.float64) for l in range(self.L - 1)}
        EN_acc = {l: np.zeros((B, self.area_sizes[l]), dtype=np.float64) for l in range(self.L - 1)}
        for t in range(n_steps):
            self.step(pixel_pA)
            if t >= n_steps - acc_last:
                for l in range(self.L):
                    R_acc[l] += self.areas[l].R.X
                for l in range(self.L - 1):
                    EP_acc[l] += self.areas[l].EP.X
                    EN_acc[l] += self.areas[l].EN.X
        X_R = {l: (R_acc[l] / acc_last).astype(np.float32) for l in range(self.L)}
        X_EP = {l: (EP_acc[l] / acc_last).astype(np.float32) for l in range(self.L - 1)}
        X_EN = {l: (EN_acc[l] / acc_last).astype(np.float32) for l in range(self.L - 1)}
        return X_R, X_EP, X_EN

    def weight_update(self, X_R: dict, X_EP: dict, X_EN: dict):
        """Eq. 23 Hebbian update. If nmf=True, W0 uses Lee–Seung NMF.

        Paper Hebbian:  ΔW ∝ (E+ − E−)^T R_above
        NMF (W0):       W ← W ⊙ (R0^T R1) / (W R1^T R1)
        Same Hebbian correlation in the numerator; the denominator is the
        energy already explained by the current decoder, so later columns
        cannot all copy the same mean-word template.
        """
        B = next(iter(X_R.values())).shape[0]
        dW_out = {}
        for l in range(self.L - 1):
            W = self.areas[l].W
            r_above = np.asarray(X_R[l + 1], dtype=np.float32)
            ep = np.asarray(X_EP[l], dtype=np.float32)
            en = np.asarray(X_EN[l], dtype=np.float32)
            if self.nmf and l == 0:
                r_below = np.asarray(X_R[0], dtype=np.float32)
                num = (r_below.T @ r_above) / B
                den = W @ ((r_above.T @ r_above) / B) + 1e-8
                ratio = np.maximum(num, 0.0) / den
                dW = W * (ratio - 1.0)
                W *= ratio
                np.clip(W, 0.0, None, out=W)
                dW_out[l] = dW
                continue
            g_W = (W > 0).astype(W.dtype)
            hebb = (ep.T @ r_above - en.T @ r_above) / B
            dW = self.lr * hebb - self.reg * g_W
            W += dW
            np.clip(W, 0.0, None, out=W)
            dW_out[l] = dW
        return dW_out


# ─────────────────────────────────────────────────────────────
# 4.  Input preprocessing
# ─────────────────────────────────────────────────────────────
def preprocess_batch(X, lo: float = 0.0, hi: float = 3000.0):
    """Map binary segment vectors (0/1) to input currents in pA.

    Segment ON → hi pA (well above the ~600 pA spike threshold),
    segment/pixel OFF → lo pA. Accepts (N, D) or (D,) — D=800 for images,
    D=56 for the flat segment code.

    This is operationally the same as the MNIST preprocess for binary input:
    MNIST's L2-norm + min-max rescaling maps its min value to lo and its max to
    hi, and a binary word vector always has both a 0 and a 1, so it reduces to
    exactly `x*(hi-lo)+lo`. The ONE deliberate language difference is lo=0 (not
    600): with the binary font an OFF current of 600 pA sits right at the AdEx
    spike threshold, so OFF segments still fired and washed out the contrast
    between words (Area-1 representations became nearly identical). Making OFF
    segments truly silent (lo=0) restores word-specific representations. hi=3000
    matches MNIST.
    """
    x = np.asarray(X, dtype=np.float32)
    return x * (hi - lo) + lo


# ─────────────────────────────────────────────────────────────
# 5.  NRMSE — works for (n,) or (B, n) (last-axis reduction)
# ─────────────────────────────────────────────────────────────
def compute_nrmse(actual, predicted):
    """Normalized RMSE, normalized by the target's range (max - min).

    This is the SAME metric as the MNIST code (range normalization); the only
    addition is vectorization over a leading batch axis. Range normalization is
    fragile when the target's across-neuron variance collapses (the deep areas
    can saturate toward a near-uniform vector, shrinking max-min and inflating
    NRMSE), but it is kept identical to MNIST to avoid operational differences.
    """
    actual = np.asarray(actual, dtype=np.float32)
    predicted = np.asarray(predicted, dtype=np.float32)
    rmse = np.sqrt(np.mean((actual - predicted) ** 2, axis=-1))
    r = actual.max(axis=-1) - actual.min(axis=-1)
    if np.ndim(rmse) == 0:
        return np.float32(0.0) if r < 1e-10 else np.float32(rmse / r)
    out = np.zeros_like(rmse)
    mask = r > 1e-10
    out[mask] = rmse[mask] / r[mask]
    return out


# ─────────────────────────────────────────────────────────────
# 6.  Training loop (reconstruction, frequency-weighted sampling)
# ─────────────────────────────────────────────────────────────
def train_snn_pc(model: SNNPC, X_train,
                 n_epochs=50, batch_size=32,
                 samples_per_epoch=None, sample_p=None,
                 verbose=True, log_interval=5, rng=None,
                 restore_best=True, early_stop_patience=None):
    """Train the network on word encodings.

    sample_p : optional (N,) probability vector over training items. When given,
               each epoch draws `samples_per_epoch` items WITH REPLACEMENT
               according to sample_p (frequency-weighted presentation). When
               None, falls back to a uniform permutation of the training set.

    restore_best : keep a snapshot of the weights at the epoch with the lowest
               Area-1 (input) reconstruction NRMSE and restore it at the end.
    early_stop_patience : if set, stop once the Area-1 NRMSE has not improved for
               this many consecutive epochs.
    """
    N = len(X_train)
    if rng is None:
        rng = np.random.default_rng()
    if samples_per_epoch is None:
        samples_per_epoch = N

    history = {
        "nrmse": {l: [] for l in range(model.L - 1)},
        "epoch_time": [],
        "best_epoch": None,
        "diag": {
            "X_R_mean":  {l: [] for l in range(model.L - 1)},
            "X_EP_mean": {l: [] for l in range(model.L - 1)},
            "X_EN_mean": {l: [] for l in range(model.L - 1)},
            "dW_frob":   {l: [] for l in range(model.L - 1)},
        },
    }

    best_metric = np.inf
    best_epoch = -1
    best_W = None
    since_improve = 0

    for epoch in range(n_epochs):
        t0 = time.time()
        if sample_p is not None:
            stream = rng.choice(N, size=int(samples_per_epoch), replace=True, p=sample_p)
        else:
            stream = rng.permutation(N)
        n_batches = max(1, len(stream) // batch_size)

        ep_nrmse   = {l: [] for l in range(model.L - 1)}
        ep_XR_mean = {l: [] for l in range(model.L - 1)}
        ep_EP_mean = {l: [] for l in range(model.L - 1)}
        ep_EN_mean = {l: [] for l in range(model.L - 1)}
        ep_dW_frob = {l: [] for l in range(model.L - 1)}

        for b in range(n_batches):
            idx = stream[b * batch_size: (b + 1) * batch_size]
            if len(idx) == 0:
                continue
            pA_B = preprocess_batch(X_train[idx])
            X_R, X_EP, X_EN = model.run_batch(pA_B)

            for l in range(model.L - 1):
                pred_l = X_R[l + 1] @ model.areas[l].W.T
                ep_nrmse[l].extend(compute_nrmse(X_R[l], pred_l).tolist())
                ep_XR_mean[l].append(float(X_R[l + 1].mean()))
                ep_EP_mean[l].append(float(X_EP[l].mean()))
                ep_EN_mean[l].append(float(X_EN[l].mean()))

            dW_batch = model.weight_update(X_R, X_EP, X_EN)
            for l in range(model.L - 1):
                ep_dW_frob[l].append(float(np.linalg.norm(dW_batch[l])))

        elapsed = time.time() - t0
        for l in range(model.L - 1):
            history["nrmse"][l].append(float(np.mean(ep_nrmse[l])))
            history["diag"]["X_R_mean"][l].append(float(np.mean(ep_XR_mean[l])))
            history["diag"]["X_EP_mean"][l].append(float(np.mean(ep_EP_mean[l])))
            history["diag"]["X_EN_mean"][l].append(float(np.mean(ep_EN_mean[l])))
            history["diag"]["dW_frob"][l].append(float(np.mean(ep_dW_frob[l])))
        history["epoch_time"].append(elapsed)

        metric = history["nrmse"][0][-1]
        if metric < best_metric - 1e-6:
            best_metric = metric
            best_epoch = epoch
            best_W = [model.areas[l].W.copy() for l in range(model.L - 1)]
            since_improve = 0
        else:
            since_improve += 1

        if verbose and (epoch % log_interval == 0 or epoch == n_epochs - 1):
            nstr = "  |  ".join(
                f"Area{l+1}: {history['nrmse'][l][-1]:.4f}" for l in range(model.L - 1)
            )
            print(f"  Epoch {epoch+1:3d}/{n_epochs}  |  {nstr}  |  {elapsed:.1f}s")

        if early_stop_patience is not None and since_improve >= early_stop_patience:
            if verbose:
                print(f"  Early stop at epoch {epoch+1} "
                      f"(no Area-1 improvement for {early_stop_patience} epochs)")
            break

    history["best_epoch"] = best_epoch + 1
    if restore_best and best_W is not None:
        for l in range(model.L - 1):
            model.areas[l].W[...] = best_W[l]
        if verbose:
            print(f"  Restored best weights from epoch {best_epoch+1} "
                  f"(Area-1 NRMSE={best_metric:.4f})")
    return history



# ─────────────────────────────────────────────────────────────
# 7.  Representation / prediction-error readout
# ─────────────────────────────────────────────────────────────
def get_representations(model: SNNPC, X, chunk_size: int = 32, verbose: bool = False):
    """Run the model over inputs X and return per-item traces.

    Returns:
        R_list  — list of dicts {l: X_R[l]} per item
        EP_list — list of dicts {l: X_EP[l]} per item
        EN_list — list of dicts {l: X_EN[l]} per item
    """
    N = len(X)
    R_list = [None] * N
    EP_list = [None] * N
    EN_list = [None] * N
    for start in range(0, N, chunk_size):
        end = min(start + chunk_size, N)
        pA_B = preprocess_batch(X[start:end])
        X_R, X_EP, X_EN = model.run_batch(pA_B)
        for j in range(end - start):
            i = start + j
            R_list[i] = {l: X_R[l][j] for l in range(model.L)}
            EP_list[i] = {l: X_EP[l][j] for l in range(model.L - 1)}
            EN_list[i] = {l: X_EN[l][j] for l in range(model.L - 1)}
        if verbose:
            print(f"    {end}/{N}")
    return R_list, EP_list, EN_list


def prediction_error(model: SNNPC, X, area: int = 0, chunk_size: int = 32):
    """Per-item prediction error at a given area boundary.

    Returns two arrays of length N:
        err_neuron — mean error-neuron activity  (X_EP[area] + X_EN[area]).mean
                     (the network's own PC prediction-error signal)
        nrmse      — NRMSE between area's R trace and the top-down prediction
                     from the area above (reconstruction error at that area)
    """
    N = len(X)
    err_neuron = np.zeros(N, dtype=np.float32)
    nrmse = np.zeros(N, dtype=np.float32)
    for start in range(0, N, chunk_size):
        end = min(start + chunk_size, N)
        pA_B = preprocess_batch(X[start:end])
        X_R, X_EP, X_EN = model.run_batch(pA_B)
        pred = X_R[area + 1] @ model.areas[area].W.T
        err_neuron[start:end] = (X_EP[area] + X_EN[area]).mean(axis=1)
        nrmse[start:end] = compute_nrmse(X_R[area], pred)
    return err_neuron, nrmse


def reconstruct(model: SNNPC, X_R_item, area: int = 0):
    """Top-down reconstruction of the input from a representation dict.

    pred_area = W[area] @ X_R[area+1].  For area=0 this is the input
    reconstruction from area 1.
    """
    return model.areas[area].W @ X_R_item[area + 1]


# ─────────────────────────────────────────────────────────────
# 8.  Representational similarity (optional analysis helpers)
# ─────────────────────────────────────────────────────────────
def compute_rdm(representations):
    reps = np.asarray(representations)
    Xr = rankdata(reps, axis=1, method="average")
    X = Xr - Xr.mean(axis=1, keepdims=True)
    nrm = np.maximum(np.linalg.norm(X, axis=1, keepdims=True), 1e-10)
    X = X / nrm
    sim = X @ X.T
    np.clip(sim, -1.0, 1.0, out=sim)
    return 1.0 - sim


def second_order_rsa(rdm_a, rdm_b) -> float:
    rdm_a = np.asarray(rdm_a)
    rdm_b = np.asarray(rdm_b)
    idx = np.triu_indices(rdm_a.shape[0], k=1)
    rho, _ = spearmanr(rdm_a[idx], rdm_b[idx])
    return float(rho)


# Names used by run_experiment.py
preprocess_batch = preprocess_batch
get_representations = get_representations
