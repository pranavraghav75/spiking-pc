"""
run_experiment.py — Language SNN-PC experiment runner.

Task: predictive-coding reconstruction of four-letter words in the
Rumelhart–Siple 14-segment font (56 stroke features, not pixels).

Default: Area 0 = 56, 3 areas (56 → 28 → 14). Pure Hebbian PC learning.
Sampling is Zipf-like (p ∝ frequency^4) so rare words stay rare.
Frequency plots use letter error, not Area-0 trace NRMSE.

Words are presented with frequency-weighted sampling, and we probe:
  1. Frequency effect
  2. Repetition / carry-over
  3. Orthographic neighborhood (analysis only)

Usage:
  python run_experiment.py                 # 56→28→14, paper Hebbian
  python run_experiment.py --nmf           # W0 Lee–Seung NMF (decoder diversity)
  python run_experiment.py --hidden 40 20
  python run_experiment.py --smoke
"""

import argparse
import os
import warnings

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from scipy.stats import spearmanr

warnings.filterwarnings("ignore")

from snn_pc import (SNNPC, train_snn_pc, preprocess_batch,
                    get_representations, prediction_error, reconstruct,
                    compute_nrmse, compute_rdm, second_order_rsa)
from language_data import (load_lexicon, frequency_weights, N_SEGMENTS, N_LETTERS,
                           IMAGE_SHAPE, soft_recon_to_font,
                           soft_segments_to_font, render_word_image,
                           decode_word_from_segments,
                           render_soft_segments_as_font,
                           decode_word_image_nearest)


# ─────────────────────────────────────────────────────────────
# Plotting helpers
# ─────────────────────────────────────────────────────────────
def plot_nrmse_curves(history, outpath):
    n = len(history["nrmse"])
    fig, axes = plt.subplots(1, n, figsize=(3.5 * n, 3))
    if n == 1:
        axes = [axes]
    for l, ax in enumerate(axes):
        ax.plot(range(1, len(history["nrmse"][l]) + 1), history["nrmse"][l],
                lw=1.5, color="steelblue")
        ax.set_xlabel("Epoch")
        ax.set_ylabel("NRMSE")
        ax.set_title(f"Area {l+1}")
        ax.grid(True, alpha=0.3)
    fig.suptitle("Prediction error during training", fontsize=9)
    plt.tight_layout()
    plt.savefig(outpath, dpi=120, bbox_inches="tight")
    plt.close()
    print(f"  Saved: {outpath}")


def _to_show(arr, lo=None, hi=None):
    """Scale an array to [0, 1] for imshow.

    Default uses 2nd–98th percentiles so a few hot pixels don't crush contrast
    (soft Hebbian reconstructions otherwise look like gray mush even when they
    correlate ~0.85 with the input).
    """
    arr = np.asarray(arr, dtype=np.float32)
    if lo is None:
        lo = float(np.percentile(arr, 2))
    if hi is None:
        hi = float(np.percentile(arr, 98))
    if hi <= lo:
        lo, hi = float(arr.min()), float(arr.max())
    return np.clip((arr - lo) / (hi - lo + 1e-10), 0.0, 1.0)


def plot_reconstructions(model, words, X, R_list, outpath, n_show=8, shape=None):
    """Input vs. top-down reconstruction (W @ Area-1 R).

    Segments shown as 14×4 stroke grid; image encoding uses 20×40.
    Soft / blurry recon is expected from linear Hebbian PC.
    """
    n_show = min(n_show, len(words))
    is_image = shape is not None and shape == IMAGE_SHAPE

    def _to_grid(vec):
        if is_image:
            return np.asarray(vec).reshape(shape)
        return np.asarray(vec).reshape(N_LETTERS, N_SEGMENTS).T

    fig, axes = plt.subplots(2, n_show, figsize=(n_show * 1.6, 3.4))
    if n_show == 1:
        axes = axes.reshape(2, 1)
    for i in range(n_show):
        inp = _to_grid(X[i])
        rec = np.maximum(_to_grid(reconstruct(model, R_list[i], 0)), 0.0)
        axes[0, i].imshow(inp, cmap="gray_r", vmin=0, vmax=1, aspect="auto",
                          interpolation="nearest")
        axes[0, i].set_title(words[i], fontsize=8)
        axes[0, i].axis("off")
        axes[1, i].imshow(_to_show(rec), cmap="gray_r", vmin=0, vmax=1,
                          aspect="auto", interpolation="nearest")
        axes[1, i].axis("off")
    axes[0, 0].set_ylabel("Input", fontsize=8)
    axes[1, 0].set_ylabel("Recon", fontsize=8)
    kind = "rendered word image" if is_image else "14 seg × 4 letters"
    fig.suptitle(f"Input ({kind}) vs. reconstruction (W @ Area1)", fontsize=9)
    plt.tight_layout()
    plt.savefig(outpath, dpi=120, bbox_inches="tight")
    plt.close()
    print(f"  Saved: {outpath}")


def plot_reconstructions_font(model, words, X, R_list, outpath, shape=None):
    """True word vs readable model recon vs nearest-letter snap.

    Middle row is the MNIST analog: the 56-d recon drawn as a font image
    (A–Z glyphs blended by match strength), so you can see what the model
    thinks it is seeing. Bottom row snaps each slot to one letter.
    """
    n_show = len(words)
    is_image = shape is not None and shape == IMAGE_SHAPE

    fig, axes = plt.subplots(3, n_show, figsize=(n_show * 1.6, 4.6))
    if n_show == 1:
        axes = axes.reshape(3, 1)

    for i, w in enumerate(words):
        soft = np.maximum(reconstruct(model, R_list[i], 0), 0.0)
        if is_image:
            inp = X[i].reshape(IMAGE_SHAPE)
            soft_mid = _to_show(soft.reshape(IMAGE_SHAPE))
            font = soft_recon_to_font(soft.reshape(IMAGE_SHAPE))
        else:
            inp = render_word_image(w, binarize=True)
            soft_mid = render_soft_segments_as_font(soft)
            font = soft_segments_to_font(soft)

        axes[0, i].imshow(inp, cmap="gray_r", vmin=0, vmax=1, aspect="auto",
                          interpolation="nearest")
        axes[0, i].set_title(w, fontsize=8)
        axes[0, i].axis("off")
        axes[1, i].imshow(soft_mid, cmap="gray_r", vmin=0, vmax=1, aspect="auto",
                          interpolation="bilinear")
        axes[1, i].axis("off")
        axes[2, i].imshow(font, cmap="gray_r", vmin=0, vmax=1, aspect="auto",
                          interpolation="nearest")
        axes[2, i].axis("off")

    axes[0, 0].set_ylabel("True word", fontsize=8)
    axes[1, 0].set_ylabel("Model recon\n(readable)", fontsize=7)
    axes[2, 0].set_ylabel("Nearest\nletter", fontsize=7)
    fig.suptitle("True word vs. model reconstruction vs. nearest-letter snap",
                 fontsize=9)
    plt.tight_layout()
    plt.savefig(outpath, dpi=120, bbox_inches="tight")
    plt.close()
    print(f"  Saved: {outpath}")


def report_collapse(model, X, n: int = 24, words=None):
    """Diagnose mean-template collapse on the 56-dim font code."""
    n = min(n, len(X))
    mean_x = X.mean(0)
    R_list, _, _ = get_representations(model, X[:n])
    R1 = np.array([R_list[i][1] for i in range(n)])
    recs = np.stack([
        np.maximum(reconstruct(model, R_list[i], 0), 0.0) for i in range(n)
    ])
    r1_pw = float(np.corrcoef(R1)[np.triu_indices(n, 1)].mean())
    rec_pw = float(np.corrcoef(recs)[np.triu_indices(n, 1)].mean())
    c_mean = float(np.mean([np.corrcoef(recs[i], mean_x)[0, 1] for i in range(n)]))
    c_true = float(np.mean([np.corrcoef(recs[i], X[i])[0, 1] for i in range(n)]))
    W0 = model.areas[0].W
    Wn = W0 / (np.linalg.norm(W0, axis=0, keepdims=True) + 1e-12)
    col_cos = float(Wn.T.dot(Wn)[np.triu_indices(W0.shape[1], 1)].mean())
    print("\n── Collapse diagnostics ──")
    print(f"  Area1 R pairwise corr     = {r1_pw:.3f}  (low = word-specific codes)")
    print(f"  soft-recon pairwise corr  = {rec_pw:.3f}  (≈1 = collapsed to one template)")
    print(f"  corr(recon, corpus-mean)  = {c_mean:.3f}")
    print(f"  corr(recon, true input)   = {c_true:.3f}  (want >> corr with mean)")
    print(f"  W0 column cosine (mean)   = {col_cos:.3f}  (high = parallel predictors)")
    out = {"r1_pw": r1_pw, "rec_pw": rec_pw, "c_mean": c_mean, "c_true": c_true,
           "w0_col_cos": col_cos}
    if words is not None and recs.shape[1] == 56:
        decoded = [decode_word_from_segments(recs[i]) for i in range(n)]
        letter_acc = float(np.mean([
            sum(a == b for a, b in zip(decoded[i], words[i])) / 4.0
            for i in range(n)
        ]))
        word_acc = float(np.mean([decoded[i] == words[i] for i in range(n)]))
        print(f"  nearest-letter acc        = {letter_acc:.3f}  "
              f"(word acc {word_acc:.3f}, WordKit 14-d)")
        out["letter_acc"] = letter_acc
        out["word_acc"] = word_acc
    return out


def _binned_means(x, y, n_bins=10, log_bins=False):
    x = np.asarray(x, dtype=np.float64)
    y = np.asarray(y, dtype=np.float64)
    if log_bins:
        lo, hi = np.percentile(x[x > 0], [2, 98])
        lo = max(lo, x[x > 0].min())
        edges = np.logspace(np.log10(lo), np.log10(hi), n_bins + 1)
    else:
        order = np.argsort(x)
        x, y = x[order], y[order]
        edges = np.quantile(x, np.linspace(0, 1, n_bins + 1))
        edges[-1] += 1e-9
    centers, means, sems = [], [], []
    for b in range(n_bins):
        m = (x >= edges[b]) & (x < edges[b + 1])
        if m.sum() < 8:
            continue
        centers.append(x[m].mean())
        means.append(y[m].mean())
        sems.append(y[m].std() / max(np.sqrt(m.sum()), 1))
    return np.array(centers), np.array(means), np.array(sems)


def plot_effect(x, y, xlabel, ylabel, title, outpath, invert_expectation="",
                log_x=False, jitter_y=0.0):
    rho, p = spearmanr(x, y)
    cx, cm, cs = _binned_means(x, y, n_bins=8, log_bins=log_x)
    fig, ax = plt.subplots(figsize=(4.2, 3.2))
    y_plot = np.asarray(y, dtype=np.float64)
    if jitter_y:
        rng_j = np.random.default_rng(0)
        y_plot = y_plot + rng_j.uniform(-jitter_y, jitter_y, size=len(y_plot))
    ax.scatter(x, y_plot, s=6, alpha=0.25, color="gray")
    ax.errorbar(cx, cm, yerr=cs, fmt="o-", color="crimson", capsize=3, lw=1.5,
                 label="binned mean")
    ax.set_xlabel(xlabel)
    ax.set_ylabel(ylabel)
    if log_x:
        ax.set_xscale("log")
    ax.set_title(f"{title}\nSpearman ρ={rho:.3f} (p={p:.1e})", fontsize=9)
    ax.legend(fontsize=7)
    ax.grid(True, alpha=0.3)
    plt.tight_layout()
    plt.savefig(outpath, dpi=120, bbox_inches="tight")
    plt.close()
    print(f"  Saved: {outpath}  |  Spearman ρ={rho:.3f} (p={p:.1e}) {invert_expectation}")
    return rho, p


def letter_error_from_recon(model, X, words, encoding="segments"):
    """Fraction of letters wrong (0–1) from nearest-letter snap of W0 @ R1."""
    R_list, _, _ = get_representations(model, X)
    err = np.empty(len(X), dtype=np.float32)
    decoded = []
    for i, w in enumerate(words):
        rec = np.maximum(reconstruct(model, R_list[i], 0), 0.0)
        if encoding == "image":
            dec = decode_word_image_nearest(rec.reshape(IMAGE_SHAPE))
        else:
            dec = decode_word_from_segments(rec)
        decoded.append(dec)
        err[i] = sum(a != b for a, b in zip(dec, w)) / float(len(w))
    return err, decoded


def plot_language_effects(freq, onsize, y, outdir, n_presentations=None,
                            ylabel="Prediction error"):
    """Frequency + neighborhood effects.

    y is typically Area-0 error-neuron PE (what we want for familiarity) or
    letter error. X-axis is how often the word was trained (log).
    """
    if n_presentations is None:
        x = np.maximum(np.asarray(freq, dtype=np.float64), 1e-6)
        xlabel = "Word frequency (log)"
    else:
        x = np.maximum(np.asarray(n_presentations, dtype=np.float64), 0.5)
        xlabel = "Expected training presentations (log)"
    print(f"\n── Effect 1: Frequency (expect NEGATIVE ρ: higher freq → lower {ylabel}) ──")
    plot_effect(x, y, xlabel, ylabel,
                "Frequency effect",
                os.path.join(outdir, "effect_frequency.png"),
                invert_expectation="[expect negative]", log_x=True,
                jitter_y=0.04 if "letter" in ylabel.lower() else 0.0)

    print(f"\n── Effect 3: Orthographic neighborhood (expect POSITIVE ρ: larger ON → higher {ylabel}) ──")
    plot_effect(onsize, y, "Orthographic neighborhood size (ON)", ylabel,
                "Orthographic neighborhood effect",
                os.path.join(outdir, "effect_orthographic_neighborhood.png"),
                invert_expectation="[expect positive]")


# ─────────────────────────────────────────────────────────────
# Representational similarity analysis (MNIST Fig 6C/6D style)
# ─────────────────────────────────────────────────────────────
def run_representation_analysis(model, X, outdir, n_sample=150, rng=None):
    """Per-area RDMs + second-order RSA vs. the input, mirroring MNIST Fig 6.

    Builds the input RDM from the 56-dim word encodings and, for each area,
    the representation RDM from the R traces, then measures how much each
    area's similarity structure matches the input's (Spearman ρ).
    """
    if rng is None:
        rng = np.random.default_rng()
    N = len(X)
    n_sample = min(n_sample, N)
    idx = rng.choice(N, size=n_sample, replace=False)
    Xs = X[idx]

    rdm_inp = compute_rdm(Xs)
    R_list, _, _ = get_representations(model, Xs)

    def _save_rdm(rdm, title, fname):
        fig, ax = plt.subplots(figsize=(3, 2.8))
        im = ax.imshow(rdm, cmap="RdBu_r", vmin=0, vmax=2)
        plt.colorbar(im, ax=ax)
        ax.set_title(title, fontsize=9)
        plt.tight_layout()
        plt.savefig(os.path.join(outdir, fname), dpi=120)
        plt.close()
        print(f"  Saved: {os.path.join(outdir, fname)}")

    _save_rdm(rdm_inp, "RDM Input", "rdm_input.png")

    rhos = {}
    for l in range(1, model.L):
        R_mat = np.array([R_list[i][l] for i in range(n_sample)])
        rdm_l = compute_rdm(R_mat)
        rhos[l] = second_order_rsa(rdm_inp, rdm_l)
        _save_rdm(rdm_l, f"RDM Area {l}", f"rdm_area{l}.png")

    fig, ax = plt.subplots(figsize=(3.5, 3))
    ax.barh([f"Area {l}" for l in rhos], list(rhos.values()), color="steelblue")
    ax.set_xlabel("Representational similarity (ρ)")
    ax.set_xlim(0, 1.05)
    ax.set_title("2nd-order RSA (area vs. input)")
    plt.tight_layout()
    plt.savefig(os.path.join(outdir, "rsa.png"), dpi=120)
    plt.close()
    print(f"  Saved: {os.path.join(outdir, 'rsa.png')}  |  RSA ρ (area→ρ): "
          + ", ".join(f"A{l}={r:.3f}" for l, r in rhos.items()))
    return rhos


# ─────────────────────────────────────────────────────────────
# Effect 2: repetition / carry-over
# ─────────────────────────────────────────────────────────────
def _pe(X_EP, X_EN):
    return (X_EP[0] + X_EN[0]).mean(axis=1)


def repetition_effect(model, X_probe, rng, t_on=350, t_gap=10):
    """Word → blank → probe, no state reset between the three phases.

    Training shows each word as one T-step clamp (default 350 ms) and reads out
    the last tw steps (default 100 ms). This probe mirrors that: t_on steps of
    a word, t_gap steps of blank (0 pA), then t_on steps of the probe.

    repeated : same word both ons
    novel    : different word in the first on, probe in the second

    Returns (err_1st, err_2nd_rep, err_2nd_nov): Area-0 error-neuron PE
    averaged over the last tw ms of each on-window (same as training readout).
    """
    B = len(X_probe)
    probe_pA = preprocess_batch(X_probe)
    blank = np.zeros_like(probe_pA)
    acc = min(model.tw, t_on)

    perm = rng.permutation(B)
    same = perm == np.arange(B)
    if same.any():
        perm[same] = (perm[same] + 1) % B
    other_pA = preprocess_batch(X_probe[perm])

    # Repeated: word → blank → same word
    _, ep1, en1 = model.run_steps(probe_pA, t_on, reset=True, acc_last=acc)
    model.run_steps(blank, t_gap, reset=False, acc_last=1)
    _, ep2, en2 = model.run_steps(probe_pA, t_on, reset=False, acc_last=acc)
    err_1st = _pe(ep1, en1)
    err_rep = _pe(ep2, en2)

    # Novel: other word → blank → probe
    model.run_steps(other_pA, t_on, reset=True, acc_last=1)
    model.run_steps(blank, t_gap, reset=False, acc_last=1)
    _, epn, enn = model.run_steps(probe_pA, t_on, reset=False, acc_last=acc)
    err_nov = _pe(epn, enn)
    return err_1st, err_rep, err_nov


def plot_repetition(err_1st, err_rep, err_nov, outpath, t_on=350, t_gap=10):
    means = [err_1st.mean(), err_rep.mean(), err_nov.mean()]
    sems = [e.std() / np.sqrt(len(e)) for e in (err_1st, err_rep, err_nov)]
    fig, ax = plt.subplots(figsize=(4.4, 3.2))
    ax.bar(["1st on", f"2nd on\n(same word)", "2nd on\n(new word)"],
           means, yerr=sems, capsize=4, color=["gray", "steelblue", "salmon"])
    ax.set_ylabel("Prediction error (Area 0)")
    ax.set_title(f"Repetition: {t_on} on / {t_gap} blank / {t_on} on", fontsize=9)
    plt.tight_layout()
    plt.savefig(outpath, dpi=120, bbox_inches="tight")
    plt.close()
    print(f"  Saved: {outpath}")


# ─────────────────────────────────────────────────────────────
# Main
# ─────────────────────────────────────────────────────────────
def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--smoke", action="store_true")
    parser.add_argument("--outdir", default="results_lang")
    parser.add_argument("--lexicon", default="lexicon_characteristics.csv")
    parser.add_argument("--epochs", type=int, default=None)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--samples-per-epoch", type=int, default=None,
                        help="Words drawn (with replacement, by frequency) per epoch.")
    parser.add_argument("--freq-floor", type=float, default=0.0,
                        help="Uniform baseline added to frequency weights (0 = pure frequency).")
    parser.add_argument("--freq-power", type=float, default=4.0,
                        help="Raise corpus frequency to this power before sampling "
                             "(1=linear. Default 4 = strong Zipf: rare words are "
                             "barely shown, so a frequency–error slope can appear).")
    parser.add_argument("--early-stop-patience", type=int, default=None,
                        help="Stop if Area-1 NRMSE doesn't improve for this many epochs "
                             "(best weights are always restored regardless).")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--encoding", choices=["segments", "image"], default="segments",
                        help="Model input: 'segments' (default) = Rumelhart–Siple "
                             "56-dim stroke code; 'image' = 20×40 raster (optional).")
    parser.add_argument("--hidden", type=int, nargs="+", default=None,
                        help="Sizes of areas above the input. Default: 28 14 "
                             "(3 areas total: 56→28→14). Example 4-area MNIST: "
                             "--hidden 400 225 64.")
    parser.add_argument("--nmf", action="store_true",
                        help="W0 uses Lee–Seung NMF instead of additive Hebbian: "
                             "the Hebbian numerator is divided by already-explained "
                             "energy so decoder columns cannot all copy the mean word.")
    parser.add_argument("--t-on", type=int, default=350,
                        help="On-window length (timesteps) for the repetition probe "
                             "(default 350, same as training trial length T).")
    parser.add_argument("--t-gap", type=int, default=10,
                        help="Blank timesteps between the two on-windows "
                             "(0 pA input, state carries over).")
    args = parser.parse_args()

    os.makedirs(args.outdir, exist_ok=True)
    rng = np.random.default_rng(args.seed)

    if args.smoke:
        N_EP = args.epochs or 3
        SPE = args.samples_per_epoch or 256
        N_EVAL = 200
        print("[SMOKE] Minimal run — not paper-accurate.")
    else:
        N_EP = args.epochs or 50
        SPE = args.samples_per_epoch or 2048
        N_EVAL = None  # all words

    # ── Data ─────────────────────────────────────────────────
    print("\n=== Loading lexicon ===")
    lex = load_lexicon(args.lexicon, encoding=args.encoding)
    words = lex["words"]
    X = lex["X"]
    freq = lex["frequency"]
    onsize = lex["ONsize"]
    N = len(words)
    in_shape = IMAGE_SHAPE if args.encoding == "image" else (N_SEGMENTS, N_LETTERS)
    desc = (f"rendered word images, {in_shape[0]}×{in_shape[1]} px"
            if args.encoding == "image"
            else f"{N_LETTERS} letters × {N_SEGMENTS} Rumelhart–Siple segments")
    print(f"  {N} four-letter words, input dim = {X.shape[1]} ({desc})")
    print(f"  frequency range [{freq.min():.4f}, {freq.max():.4f}]  "
          f"ONsize range [{onsize.min():.0f}, {onsize.max():.0f}]")

    sample_p = frequency_weights(np.power(freq, args.freq_power), floor=args.freq_floor)
    expected = sample_p * float(SPE * N_EP)
    print(f"  sampling: p ∝ frequency^{args.freq_power:g}  (floor={args.freq_floor})")
    print(f"  expected presentations over {N_EP} epochs: "
          f"median={np.median(expected):.0f}  "
          f"p10={np.percentile(expected, 10):.1f}  "
          f"p90={np.percentile(expected, 90):.0f}  "
          f"unseen(<1)={(expected < 1).sum()}")

    # ── Train ────────────────────────────────────────────────
    # Default: 3 areas. Segments → 56→28→14; image → 800→400→225.
    if args.hidden:
        hidden = args.hidden
    elif args.encoding == "image":
        hidden = [400, 225]
    else:
        hidden = [28, 14]
    print("\n=== Training SNN-PC (reconstruction, frequency-weighted) ===")
    model = SNNPC(area_sizes=[X.shape[1], *hidden], lr=1e-5, reg=1e-7,
                  nmf=args.nmf, rng=rng)
    print(f"  Areas: {model.area_sizes}  W0 update: "
          f"{'Lee–Seung NMF' if args.nmf else 'Eq. 23 Hebbian'}")
    print(f"  Each training trial: clamp the word for T={model.T} steps "
          f"(dt=1 ms), read out last tw={model.tw} steps, then one weight update. "
          f"Repetition probe: {args.t_on} on / {args.t_gap} blank / {args.t_on} on "
          f"(readout last {min(model.tw, args.t_on)} steps of each on-window).")
    history = train_snn_pc(
        model, X, n_epochs=N_EP, batch_size=args.batch_size,
        samples_per_epoch=SPE, sample_p=sample_p,
        verbose=True, log_interval=1, rng=rng,
        restore_best=True, early_stop_patience=args.early_stop_patience,
    )

    np.savez(os.path.join(args.outdir, "weights.npz"),
             **{f"W{l}": model.areas[l].W for l in range(model.L - 1)})

    # Diagnostics CSV (per-epoch traces, eqs 21/23)
    diag = history["diag"]
    diag_csv = os.path.join(args.outdir, "diagnostics.csv")
    with open(diag_csv, "w") as f:
        headers = ["epoch"]
        for l in range(model.L - 1):
            headers += [f"nrmse_l{l}", f"X_R_mean_l{l}", f"X_EP_mean_l{l}",
                        f"X_EN_mean_l{l}", f"dW_frob_l{l}"]
        f.write(",".join(headers) + "\n")
        n_done = len(history["nrmse"][0])
        for ep in range(n_done):
            row = [str(ep + 1)]
            for l in range(model.L - 1):
                row += [
                    f"{history['nrmse'][l][ep]:.6e}",
                    f"{diag['X_R_mean'][l][ep]:.6e}",
                    f"{diag['X_EP_mean'][l][ep]:.6e}",
                    f"{diag['X_EN_mean'][l][ep]:.6e}",
                    f"{diag['dW_frob'][l][ep]:.6e}",
                ]
            f.write(",".join(row) + "\n")
    print(f"  Saved: {diag_csv}")

    plot_nrmse_curves(history, os.path.join(args.outdir, "nrmse_curves.png"))

    # ── Evaluation set ───────────────────────────────────────
    if N_EVAL is not None and N_EVAL < N:
        eval_idx = rng.choice(N, size=N_EVAL, replace=False)
    else:
        eval_idx = np.arange(N)
    X_ev = X[eval_idx]
    words_ev = [words[i] for i in eval_idx]
    freq_ev = freq[eval_idx]
    on_ev = onsize[eval_idx]

    print(f"\n=== Evaluating prediction error on {len(eval_idx)} words ===")
    err_neuron, nrmse = prediction_error(model, X_ev, 0)
    report_collapse(model, X_ev, n=24, words=words_ev)

    # Reconstructions (a few high-frequency words for readability)
    top = np.argsort(freq_ev)[::-1][:8]
    R_list, _, _ = get_representations(model, X_ev[top])
    plot_reconstructions(model, [words_ev[i] for i in top], X_ev[top], R_list,
                         os.path.join(args.outdir, "reconstructions.png"),
                         shape=in_shape)
    plot_reconstructions_font(model, [words_ev[i] for i in top], X_ev[top], R_list,
                              os.path.join(args.outdir, "reconstructions_font.png"),
                              shape=in_shape)

    # MNIST Fig 6C/6D-style representational analysis (RDMs + 2nd-order RSA)
    print("\n── Representational similarity (MNIST Fig 6 style) ──")
    n_rdm = 60 if args.smoke else 150
    run_representation_analysis(model, X_ev, args.outdir, n_sample=n_rdm, rng=rng)

    letter_err, decoded_ev = letter_error_from_recon(
        model, X_ev, words_ev, encoding=args.encoding)

    # Per-word CSV
    perword_csv = os.path.join(args.outdir, "per_word_error.csv")
    with open(perword_csv, "w") as f:
        f.write("word,frequency,ONsize,err_neuron,nrmse,letter_err,decoded\n")
        for i in range(len(eval_idx)):
            f.write(f"{words_ev[i]},{freq_ev[i]:.6f},{on_ev[i]:.1f},"
                    f"{err_neuron[i]:.6e},{nrmse[i]:.6e},"
                    f"{letter_err[i]:.4f},{decoded_ev[i]}\n")
    print(f"  Saved: {perword_csv}")
    print(f"  letter error mean={letter_err.mean():.3f}  "
          f"word acc={np.mean([d == w for d, w in zip(decoded_ev, words_ev)]):.3f}")

    plot_language_effects(freq_ev, on_ev, err_neuron, args.outdir,
                          n_presentations=expected[eval_idx],
                          ylabel="Prediction error (Area 0)")

    # ── Effect 2: repetition / carry-over ────────────────────
    print("\n── Effect 2: Repetition (word → blank → probe; expect 2nd-same < 2nd-new) ──")
    n_probe = min(128, len(eval_idx))
    probe_sel = rng.choice(len(eval_idx), size=n_probe, replace=False)
    err_1st, err_rep, err_nov = repetition_effect(
        model, X_ev[probe_sel], rng, t_on=args.t_on, t_gap=args.t_gap)
    plot_repetition(err_1st, err_rep, err_nov,
                    os.path.join(args.outdir, "effect_repetition.png"),
                    t_on=args.t_on, t_gap=args.t_gap)
    print(f"  1st on PE={err_1st.mean():.4e}  |  2nd same={err_rep.mean():.4e}  |  "
          f"2nd new={err_nov.mean():.4e}  |  Δ(new−same)={err_nov.mean()-err_rep.mean():.4e}")

    print(f"\n=== Done. Results in: {args.outdir}/ ===")


if __name__ == "__main__":
    main()
