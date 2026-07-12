"""
inspect_top_layer.py - Top-layer activation probe for the SNN-PC class area.

Answers the PI's debugging question: for a handful of known inputs, where is
the label information encoded at the top (class) layer - in V, X, or elsewhere?

Loads a trained weights.npz, picks n_per_class examples of each digit, runs
UNCLAMPED inference, and dumps the class-area signals side by side:
  - X      : spike trace  (mean over the tw readout window)
  - V      : membrane potential (mean over window)
  - spikes : spike count   (sum over window)
  - logits : W-projection  (mean area-3 trace @ W[3]) - the current readout

For each signal it reports argmax-vs-label accuracy and a per-digit-averaged
(10 x 10) table so you can see whether the diagonal stands out.

Run (on a machine with torch installed):
  python inspect_top_layer.py --weights results_set_IR/weights.npz \
                              --outdir results_set_IR --n-per-class 2
"""

import argparse
import numpy as np
import torch

from snn_pc import SNNPC, preprocess_batch, _to_numpy
from load_data import load_mnist


def build_model_from_weights(path):
    d = np.load(path)
    model = SNNPC(use_ffg=False, use_class_area=True)
    for l in range(model.L - 1):
        key = f"W{l}"
        if key not in d.files:
            raise KeyError(f"{path} is missing {key}; is this a classification model?")
        W = torch.as_tensor(d[key], dtype=torch.float32, device=model.device)
        if tuple(W.shape) != tuple(model.areas[l].W.shape):
            raise ValueError(
                f"{key} shape {tuple(W.shape)} != model area {l} W "
                f"{tuple(model.areas[l].W.shape)}"
            )
        model.areas[l].W.copy_(W)
    return model


def pick_examples(y, n_per_class):
    idx = []
    for c in range(10):
        ci = np.where(y == c)[0][:n_per_class]
        idx.extend(ci.tolist())
    return np.array(idx, dtype=int)


def probe(model, X):
    """Run unclamped inference; return class-area V, X, spike counts, and
    the W-projection logits, each shaped (B, 10)."""
    B = len(X)
    pA = torch.as_tensor(preprocess_batch(X), dtype=torch.float32, device=model.device)
    model.reset_all(B)
    L = model.L
    n, tw = model.T, model.tw

    top = model.areas[L - 1].R
    a3 = model.areas[L - 2].R
    V_acc = torch.zeros((B, model.area_sizes[-1]), device=model.device)
    X_acc = torch.zeros_like(V_acc)
    spk_acc = torch.zeros_like(V_acc)
    a3_acc = torch.zeros((B, model.area_sizes[-2]), device=model.device)
    cnt = 0
    for t in range(n):
        model.step(pA, class_label=None)
        if t >= n - tw:
            V_acc += top.V
            X_acc += top.X
            spk_acc += top.spk.float()
            a3_acc += a3.X
            cnt += 1

    V_mean = _to_numpy(V_acc / cnt)
    X_mean = _to_numpy(X_acc / cnt)
    spk_cnt = _to_numpy(spk_acc)
    a3_mean = a3_acc / cnt
    logits = _to_numpy(a3_mean @ model.areas[L - 2].W)
    return V_mean, X_mean, spk_cnt, logits


def report(name, mat, labels):
    preds = mat.argmax(axis=1)
    acc = float(np.mean(preds == labels))
    print(f"\n=== {name} ===    argmax accuracy = {acc:.3f}")
    print("  per-input argmax vs true label:")
    print("    true:", " ".join(f"{int(l)}" for l in labels))
    print("    pred:", " ".join(f"{int(p)}" for p in preds))
    # per-digit-averaged 10x10 (rows = true digit, cols = class unit)
    avg = np.zeros((10, 10))
    for c in range(10):
        rows = mat[labels == c]
        if len(rows):
            avg[c] = rows.mean(axis=0)
    print("  per-digit-averaged activation (row=true digit, col=class unit):")
    print("  (a working readout has the max on the diagonal:)")
    header = "      " + " ".join(f"{j:>7d}" for j in range(10))
    print(header)
    for c in range(10):
        star = "  <-diag-max" if avg[c].argmax() == c else ""
        print(f"  {c}: " + " ".join(f"{avg[c, j]:7.3f}" for j in range(10)) + star)
    diag_hits = sum(avg[c].argmax() == c for c in range(10))
    print(f"  digits whose row-max is on the diagonal: {diag_hits}/10")
    return acc, preds, avg


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--weights", default="results_set_IR/weights.npz")
    ap.add_argument("--outdir", default="results_set_IR")
    ap.add_argument("--n-per-class", type=int, default=2)
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()

    _, _, X_te, y_te = load_mnist(seed=args.seed)
    idx = pick_examples(y_te, args.n_per_class)
    X, y = X_te[idx], y_te[idx].astype(int)
    print(f"Probing {len(y)} inputs ({args.n_per_class}/digit). Labels: {y.tolist()}")

    model = build_model_from_weights(args.weights)
    V_mean, X_mean, spk_cnt, logits = probe(model, X)

    accs = {}
    avgs = {}
    for name, mat in [
        ("V (membrane potential)", V_mean),
        ("X (spike trace)", X_mean),
        ("spikes (count)", spk_cnt),
        ("logits (W-projection, current readout)", logits),
    ]:
        acc, _, avg = report(name, mat, y)
        accs[name] = acc
        avgs[name] = avg

    outpath = f"{args.outdir}/top_layer_inspection.npz"
    np.savez(
        outpath,
        labels=y,
        V_mean=V_mean,
        X_mean=X_mean,
        spike_count=spk_cnt,
        logits=logits,
        **{f"avg10x10_{k.split()[0]}": v for k, v in avgs.items()},
    )
    print(f"\nSaved raw 20x10 tables + per-digit averages to {outpath}")
    print("\nSUMMARY (argmax-vs-label accuracy per signal):")
    for k, v in accs.items():
        print(f"  {k:45s} {v:.3f}")


if __name__ == "__main__":
    main()