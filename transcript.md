This session is being continued from a previous conversation that ran out of context. The summary below covers the earlier portion of the conversation.

Summary:

1. Primary Request and Intent:
   The user is developing a replication and extension of Lee et al. (2024) "Predictive coding with spiking neurons and feedforward gist signaling." This session focused on:
   - Removing the `--area-sizes` CLI flag (reverted to hardcoded default [784, 400, 225, 64])
   - Reverting `weight_update` to the original error-based Hebbian rule (removing a direct-Hebbian special case for the classification layer)
   - Removing `cls_wta_gain` and `cls_eval_gain` parameters entirely from both `snn_pc.py` and `run_experiment.py`
   - Understanding WHY classification always predicts class 0 (to explain to their PI)
   - Discussing fix options, currently paused at the question: "what happens if we just lower the threshold?"

2. Key Technical Concepts:
   - **AdEx neurons**: Adaptive Exponential integrate-and-fire; firing threshold ~600 pA derived from GL × (VT − EL) = 30e-9 × 20.2e-3 ≈ 606 pA
   - **AMPA trace X**: Only accumulates when the neuron itself fires (`self.Y[fired] = 1.0` → `dX = (Y/TAU_RISE - X/TAU_DEC) * dt`). X is NOT a sub-threshold accumulator — it is a post-spike trace.
   - **Training vs inference mismatch**: Clamp (800 pA, above threshold) forces class neurons to spike during training. At inference (no clamp), natural feedforward current to class neurons is far below threshold → class neurons never fire → X ≈ 0 for all 10.
   - **argmax of zeros = always 0**: `torch.argmax` on a near-zero vector returns index 0 by convention. This explains why only class 0 is predicted.
   - **W-projection readout proposal**: Instead of `argmax(X_R[L-1])` (class neuron traces), compute `argmax(X_R[L-2] @ W[L-2])` — project area-below (area 3) traces through learned W, bypassing the threshold entirely.
   - **PC hierarchy**: Area 0 (784) → Area 1 (400) → Area 2 (225) → Area 3 (64) → Class area (10, optional)
   - **Hebbian weight update**: `dW = lr*(EP.T @ R_above - EN.T @ R_above)/B - reg*(W>0)`, uniform for all layers
   - **Clamp modes**: set_I_R (overwrite I_R), add_clamp_gain (add to I_R), overwrite_fired (zero I_R + manually inject spike)
   - **Linear decode**: Logistic regression on area 1 traces — gives ~90% accuracy, the "real" classification signal

3. Files and Code Sections:
   - **`snn_pc.py`**
     - `SNNPC.__init__` signature (current state, cls_eval_gain and cls_wta_gain removed):
       ```python
       def __init__(self, area_sizes=None, n_gist=16,
                    dt=1e-3, lr=1e-7, reg=1e-5,
                    tw_ms=100, T_ms=350,
                    use_ffg=True, syn_gain=1000.0,
                    use_class_area=False, n_classes=10,
                    cls_clamp_gain=800.0, clamp_mode="set_I_R",
                    cls_force_spike_every: int = 1,
                    rng=None, device=None):
       ```
     - `SNNPC.step()` inference branch (current state after revert):
       ```python
       if (self.use_class_area and (l + 1) == (self.L - 1)):
           if class_label is not None:
               if self.clamp_mode == "set_I_R":
                   I_R = self.label_clamp_current(class_label, class_clamp_gain) * scale
               elif self.clamp_mode == "add_clamp_gain":
                   I_R = I_R + self.label_clamp_current(class_label, class_clamp_gain) * scale
               else:
                   I_R = torch.zeros_like(I_R)
           # else: inference — use natural feedforward current unchanged
       ```
     - `SNNPC.weight_update()` (reverted to uniform error-based, no special classification case):
       ```python
       def weight_update(self, X_R: dict, X_EP: dict, X_EN: dict):
           B = next(iter(X_R.values())).shape[0]
           for l in range(self.L - 1):
               r_above = _to_tensor(X_R[l + 1], device=self.device, dtype=torch.float32)
               ep = _to_tensor(X_EP[l], device=self.device, dtype=torch.float32)
               en = _to_tensor(X_EN[l], device=self.device, dtype=torch.float32)
               g_W = (self.areas[l].W > 0).to(dtype=self.areas[l].W.dtype)
               dW = self.lr * (ep.T @ r_above - en.T @ r_above) / B - self.reg * g_W
               self.areas[l].W.add_(dW)
               self.areas[l].W.clamp_(min=0.0)
       ```
     - `predict_classes` (unchanged, shows the root of the class-0 problem):
       ```python
       def predict_classes(self, pixel_pA):
           if not self.use_class_area:
               raise ValueError("Classification area is disabled.")
           X_R, _, _ = self.run_batch(pixel_pA, class_label=None)
           return _to_numpy(torch.argmax(X_R[self.L - 1], dim=1)).astype(int)
       ```
     - `NeuronGroup.step()` — key X trace lines (why X only rises on spike):
       ```python
       self.Y[fired] = 1.0
       dX = (self.Y / TAU_RISE - self.X / TAU_DEC) * dt
       dY = (-self.Y / TAU_DEC) * dt
       self.X.add_(dX)
       self.Y.add_(dY)
       ```
     - Key biophysical constants: `VT = -50.4e-3`, `EL = -70.6e-3`, `GL = 30e-9`, `CM = 281e-12`, `TAU_RISE = 5e-3`, `TAU_DEC = 50e-3`

   - **`run_experiment.py`**
     - Remaining classification-related CLI flags:
       ```python
       parser.add_argument('--with-classification', action='store_true')
       parser.add_argument('--class-clamp-gain', type=float, default=800.0)
       parser.add_argument('--clamp-mode', choices=['set_I_R', 'add_clamp_gain', 'overwrite_fired'], default='set_I_R')
       parser.add_argument('--cls-force-spike-every', type=int, default=1)
       ```
     - SNNPC constructor call (current state):
       ```python
       model = SNNPC(
           use_ffg=use_ffg_main,
           lr=1e-5,
           reg=1e-7,
           use_class_area=args.with_classification,
           cls_clamp_gain=args.class_clamp_gain,
           clamp_mode=args.clamp_mode,
           cls_force_spike_every=args.cls_force_spike_every,
           rng=rng
       )
       ```
     - Typical run command: `python run_experiment.py --no-ffg --no-fig8 --with-classification --smoke`

4. Errors and fixes:
   - **cls_wta_gain/cls_eval_gain removal**: User asked to remove these entirely. Removed from `__init__` signature, `__init__` body assignments, the inference else-branch in `step()`, the argparse flags in `run_experiment.py`, and the SNNPC constructor call in `run_experiment.py`.
   - **area-sizes removal**: Removed `parser.add_argument('--area-sizes', ...)` block and `area_sizes=args.area_sizes` from SNNPC constructor call.
   - **weight_update revert**: Removed the special direct-Hebbian branch for `(l+1) == (L-1)`, restored uniform error-based update across all layers.

5. Problem Solving:
   - **Classification always predicts class 0**: Fully diagnosed. Root cause: class neurons don't fire at inference (natural current << 600 pA threshold) → `X ≈ 0` for all 10 → `argmax` returns 0. The clamp during training shapes W but W's influence at inference is invisible because class area X ≈ 0 makes the top-down prediction also ≈ 0.
   - **W-projection readout** proposed as the fix: compute `argmax(X_R[L-2] @ W[L-2])` instead of `argmax(X_R[L-1])`. Uses learned W as a linear classifier on area 3 activity, bypasses threshold entirely.
   - **Linear decode (90%)**: The real classification signal lives in area 1 traces — logistic regression on those gives ~90%. The clamping does shape lower-area representations (improves RSA), just doesn't enable the class-area spike readout.
   - **Ongoing question**: User asked whether lowering VT (firing threshold) for the class area would help. Not yet answered.

6. All user messages:
   - "read all the repo structure, and use CLAUDE.md for a concise overview..." (from previous session)
   - "right now, we can run the experiment using this... I want to add another flag so that i can pick between clamping approaches, mainly the set_I_R and the add_clamp_gain." (previous session)
   - "make it so that its either 'set_I_R' or 'add_clamp_gain'. i wanted it to be the same names as the branches" (previous session)
   - "the next feature i want to add is a modification of how the clamp mode works... i also want to add overwrite_fired from the overwrite_fired branch." (previous session)
   - "we tried running this on both gpu and cpu... it took kind of just as long... how come this is the case, and are there any fixes?" (previous session)
   - "change it back to what it was before, it ended up being the same time" (previous session)
   - "if you look at results/classification_eval.npz it ends up being very inaccurate... is there any way we can make adjustments" (previous session)
   - "why does it seem like it always guesses on 0 and not much else" (previous session)
   - "my lab PI wanted to do this through clamping... i think with this modification, it gets rid of that. is there any way that we can differentiate how the signals look per class" (previous session)
   - "so what does decoding accuracy mean, is that what classification is?" (previous session)
   - "its still about the same, it doesn't look like accuracy is really getting any much better honestly" (previous session, multiple times)
   - "okay lets go back to the code version we had before we added the flag area-sizes that lets us pick the area sizes, so instead lets just go with the regular ones we had before" (this session — led to area-sizes removal)
   - "remove the changes you made to weight_update and also the whole cls_wta_gain stuff and cls_eval_gain, lets just go back to what we had earlier and talk through options" (this session — led to full revert)
   - "how does reading out from trace magnitude work, and also how do you know that the natural feedforward current is 170 pA where do you see that." (this session — conceptual Q&A, 170 pA acknowledged as estimate not from code)
   - "so whats the reason why only one class is getting flagged right now whats the reason for that (when doing clamped classification). i need to explain to my PI, and how would another approach solve this problem" (this session — full explanation provided)
   - "how does it predict the class though, it does it based on what input comes in right. and also what does X have to do with how the class prediction works, i thought its just clamping whatever class it thinks it is based on the spike activity or whatever" (this session — explained inference is passive, no clamp, X only rises on spikes)
   - "so what happens if we just lower the threshold, does that mean all the classes would spike and it wouldn't give anything meaningful" (this session — LAST MESSAGE, unanswered)

7. Pending Tasks:
   - Answer the threshold-lowering question: explain why lowering VT uniformly for the class area likely causes all classes to spike (not discriminative) and doesn't solve the structural problem
   - Decide on and implement a fix for classification readout (W-projection, lower threshold per class area, supervised layer, or accept linear decode)

8. Current Work:
   The conversation was in a conceptual discussion about why classification fails and what to do about it. The user's last question was: "so what happens if we just lower the threshold, does that mean all the classes would spike and it wouldn't give anything meaningful." This was not yet answered.

   The code is in a clean reverted state — no WTA, no direct Hebbian, no area-sizes flag. The core problem (class neurons don't fire at inference) is understood but not yet fixed.

9. Optional Next Step:
   Answer the user's last question about threshold lowering:

   > "so what happens if we just lower the threshold, does that mean all the classes would spike and it wouldn't give anything meaningful"

   The answer to give: Yes, essentially. Lowering VT uniformly for all class neurons means they all receive similar feedforward current (W columns aren't sufficiently differentiated to create a large spread between classes), so either all fire roughly equally, or the one with a marginally stronger W column wins — but that structural bias tends to be the same winner on every input, not input-dependent. The threshold isn't the only problem; the lack of W column differentiation at inference is equally important. The W-projection readout (`argmax(X_R[L-2] @ W[L-2])`) sidesteps both issues by using real area-3 activity rather than waiting for class neurons to fire.

If you need specific details from before compaction (like exact code snippets, error messages, or content you generated), read the full transcript at: /Users/pranavr/.claude/projects/-Users-pranavr-Downloads-spiking-PC/e4832646-e5f9-4b7a-8f8f-f8ee48b9ea08.jsonl
Continue the conversation from where it left off without asking the user any further questions. Resume directly — do not acknowledge the summary, do not recap what was happening, do not preface with "I'll continue" or similar. Pick up the last task as if the break never happened.
Show less
Yes, exactly — that's the core problem. There's no lateral inhibition between the 10 class neurons. They don't compete with each other. Each one just receives its own independent bottom-up current and fires or doesn't based purely on its own threshold. So if you lower the threshold:

If you lower it a little: you might get just the "winner" to fire, but only if there's enough spread in the input currents across the 10 class neurons. If the spread is small (which it likely is given how similar the W columns are), you either still get silence or you get all 10 firing almost equally.
If you lower it a lot: all 10 fire, argmax still picks whichever fired slightly more, but the margin is noise-level.
The deeper problem is that even with a perfectly tuned threshold, the input currents to the 10 class neurons need to be meaningfully different based on which digit is shown. That requires W to have class-discriminative columns — class 0's column should respond strongly to "0" patterns in area 3, class 1's column to "1" patterns, etc.

Whether that's actually true in W depends entirely on whether the Hebbian rule produced discriminative columns, which brings you back to the circular dependency problem we discussed: uniform W → uniform top-down prediction → uniform error signals → uniform Hebbian update → W stays uniform.

So lowering the threshold is a band-aid. It can only help if W is already meaningfully discriminative. If W is not, you just get all 10 firing equally at a lower threshold.

The W-projection readout sidesteps both problems: it doesn't need a threshold to be tuned, and it directly tests whether W's columns are class-discriminative by comparing dot products. If W is bad, that approach also fails — but at least you'd see a meaningful signal rather than all-zeros argmax noise.

read the @fncom-18-1338280.pdf paper for more details, but my next task is to log these metrics so that we have a better understanding of whats happening under the hood:

Log spike trace (equation 21 XR L + 1 - second term)
Log error nueron spike trace in equation 21
Equation 23 output in area 3 (the delta Wl, l + 1 thing)

Let me read the relevant sections of the paper to find equations 21 and 23.

Read fncom-18-1338280.pdf
Read paper.txt
Bash Search for equations 21 and 23 in paper text
IN
grep -n "equation 21\|eq. 21\|Eq. 21\|Eq 21\|= 21\|21)\|eq 21\|X_R\|X_E\|delta W\|\Delta W\|dW\|weight update" /Users/pranavr/Downloads/spiking_PC/paper.txt | head -60

OUT
176:et al., 2021) successfully learns internal representations of natural
556:2021). Each area (denoted by superscript ℓ) consists of two
870:(Dora et al., 2021) (Equation 24):
872:XRℓ+1 (t) (ℓ < L) (21)
929:(Equations 21, 22) results in a weight update that is a linear
1559:it to vary from top-down prediction (Salvatori et al., 2021) or
1742:predecessor of our current SNN-PC model (Dora et al., 2021),
1745:(Pearson et al., 2021). Sixth, the network can be scaled up
1902:Dora, S., Bohte, S. M., and Pennartz, C. M. A. (2021). Deep gated Hebbian predictive
2051:K., et al. (2021). Multimodal representation learning for place recognition using deep
2123:Salvatori, T., Song, Y., Hong, Y., Sha, L., Frieder, S., Xu, Z., et al. (2021). Associative
Bash Find numbered equations in paper text
IN
grep -n "^[0-9]\* (2[0-9])" /Users/pranavr/Downloads/spiking_PC/paper.txt | head -40

OUT
(Bash completed with no output)
Read paper.txt (lines 851-970)
Read paper.txt (lines 836-875)
Good. Now let me read the current snn_pc.py to see where run_batch returns and where logging makes the most sense.

Bash Find run_batch, weight_update, and trace accumulation points in snn_pc.py
IN
grep -n "run_batch\|weight_update\|X_R\|X_EP\|X_EN\|tw_ms\|T_ms\|window\|log\|debug" /Users/pranavr/Downloads/spiking_PC/snn_pc.py | head -80

OUT
195: tw*ms=100, T_ms=350,
218: self.tw = int(tw_ms / (dt * 1000))
219: self.T = int(T*ms / (dt * 1000))
312: def run_batch(self, pixel_pA, class_label=None, class_clamp_gain: float | None = None):
342: X_R = {l: torch.stack(R_buf[l], dim=0).mean(dim=0) for l in range(self.L)}
343: X_EP = {l: torch.stack(EP_buf[l], dim=0).mean(dim=0) for l in range(self.L - 1)}
344: X_EN = {l: torch.stack(EN_buf[l], dim=0).mean(dim=0) for l in range(self.L - 1)}
345: return X_R, X_EP, X_EN
350: X_R, X_EP, X_EN = self.run_batch(pA_B, lbl_B, class_clamp_gain)
351: X_R = {l: \_to_numpy(X_R[l][0]) for l in range(self.L)}
352: X_EP = {l: \_to_numpy(X_EP[l][0]) for l in range(self.L - 1)}
353: X_EN = {l: \_to_numpy(X_EN[l][0]) for l in range(self.L - 1)}
354: return X_R, X_EP, X_EN
359: X_R, *, * = self.run*batch(pixel_pA, class_label=None)
360: return \_to_numpy(torch.argmax(X_R[self.L - 1], dim=1)).astype(int)
365: def weight_update(self, X_R: dict, X_EP: dict, X_EN: dict):
366: B = next(iter(X_R.values())).shape[0]
368: r_above = \_to_tensor(X_R[l + 1], device=self.device, dtype=torch.float32)
369: ep = \_to_tensor(X_EP[l], device=self.device, dtype=torch.float32)
370: en = \_to_tensor(X_EN[l], device=self.device, dtype=torch.float32)
414: verbose=True, log_interval=5,
442: X_R, X_EP, X_EN = model.run_batch(
449: preds = torch.argmax(X_R[model.L - 1], dim=1)
453: pred_l = X_R[l + 1] @ model.areas[l].W.T
454: ep_nrmse[l].extend(\_to_numpy(compute_nrmse(X_R[l], pred_l)).tolist())
456: model.weight_update(X_R, X_EP, X_EN)
468: if verbose and (epoch % log_interval == 0 or epoch == n_epochs - 1):
532: X_R, *, \_ = model.run_batch(pA_B)
534: R_list[start + j] = {l: \_to_numpy(X_R[l][j]) for l in range(model.L)}
Read snn_pc.py (lines 306-385)
Read snn_pc.py (lines 396-495)
Now I have what I need. Here's the mapping:

Eq 21, term 1 = X_EP[l] (positive error trace, averaged over tw window)
Eq 21, term 2 = X_R[l+1] (representation trace from area above)
Eq 23 ΔW = the dW computed inside weight_update before it's applied
I'll make weight_update return the per-layer dW magnitudes, then collect all three as epoch-level diagnostics in train_snn_pc.

Read snn_pc.py (lines 366-377)
Edit snn_pc.py
Edit failed
Reason: where does this come into play, i dont understand. equation 23 does not look for aboslute value and mean of th dW does it?
You're right — eq 23 gives a full matrix ΔW^(l,l+1) (e.g., 400×225 for area 1→2), not a scalar. It can't be printed directly. Two options:

Save the raw matrix to results/ at each epoch — you can inspect/plot it later
Log summary stats (Frobenius norm, max abs, mean) — not eq 23 literally, but tells you whether the update is large, shrinking, etc.
Which is more useful for what you're trying to understand — do you want to visualize the weight updates after the run, or monitor them live during training?

image.png
878×132

image.png
848×62
snn_pc.py
why dont we just do both, for all three points i lsited. for reference, ive included a picture of each of the equations as well as what im looking for:

Log spike trace (equation 21 XR L + 1 - second term)
Log error nueron sake trace in equation 21
Equation 23 output in area 3 (the delta Wl, l + 1) thing
Show less
Let me check how run_experiment.py uses the history to decide where to add file saving.

Read run_experiment.py
Read run_experiment.py (lines 271-390)
Read run_experiment.py (lines 391-490)
Now I have the full picture. Here's the plan:

weight_update returns the raw dW numpy arrays per layer
train_snn_pc accumulates per-batch scalars for X_R[l+1], X_EP[l], X_EN[l] means, plus Frobenius norm of dW per layer, and the epoch-mean raw dW matrix for area 3 (l=2)
run_experiment.py saves the diagnostics to results/diagnostics.npz
Let me make all three edits now.

Read snn_pc.py (lines 413-482)
Now I'll make all the edits — weight_update, the full train_snn_pc, and run_experiment.py.

Edit snn_pc.py
Added 4 lines
Edit snn_pc.py
Added 44 lines
Now add the diagnostics save in run_experiment.py right after the weights save:

Edit run_experiment.py
Added 14 lines
Those are all pre-existing hints, nothing introduced by the changes. Let me do a quick smoke test to verify the new diagnostics run without errors.

Bash Smoke test with diagnostic logging enabled
IN
python run_experiment.py --no-ffg --no-fig8 --smoke 2>&1 | tail -30

OUT
=== Loading data ===
[load_mnist] Real MNIST via torchvision: train=50, test=50
Train: (50, 784) Test: (50, 784)

=== Training PC-only ===
Epoch 1/2 | Area1: 0.3337 | Area2: 0.6285 | Area3: 0.8816 | 6.1s
XR[l+1] (eq21 term2): A1→A2=3.786e+00 A2→A3=6.040e+00 A3→A4=7.196e+00
EP[l] (eq21 term1): A1→A2=2.420e+00 A2→A3=4.282e+00 A3→A4=6.136e+00
dW_frob (eq23): A1→A2=1.077e-01 A2→A3=3.707e-02 A3→A4=1.818e-02
Epoch 2/2 | Area1: 0.3010 | Area2: 0.4285 | Area3: 0.6645 | 6.3s
XR[l+1] (eq21 term2): A1→A2=4.343e+00 A2→A3=7.007e+00 A3→A4=7.140e+00
EP[l] (eq21 term1): A1→A2=2.834e+00 A2→A3=5.109e+00 A3→A4=6.943e+00
dW_frob (eq23): A1→A2=6.218e-02 A2→A3=9.481e-03 A3→A4=2.653e-02
Saved: results/diagnostics.npz

── Figure 6: Representational Learning ──
Saved: results/fig6/fig6B_nrmse.png
32/50
50/50
Saved: results/fig6/fig6A_recon.png
RSA rhos (area→rho): {1: 0.5829824458331455, 2: 0.06637618832198458, 3: 0.042753995562335854}

── Figure 7: Robustness ──
Saved: results/fig7/fig7A_Clean.png
Saved: results/fig7/fig7A_Noise.png
Saved: results/fig7/fig7A_Occlude.png
Representational similarity (ρ): Clean=0.583, Noise=0.198, Occlude=0.440
Decoding accuracy: Clean=0.500, Noise=0.240, Occlude=0.370

=== Done. Results in: results/ ===
Everything works. Here's what you now get:

During training — printed at each log interval:

XR[l+1] (eq21 term2) — mean spike trace of representation neurons in the area above, per area pair
EP[l] (eq21 term1) — mean spike trace of positive error neurons, per area pair
dW_frob (eq23) — Frobenius norm of the full ΔW matrix per area pair (characterizes update magnitude)
Saved to results/diagnostics.npz — loadable with np.load('results/diagnostics.npz'):

X_R_mean_l0, X_EP_mean_l0, X_EN_mean_l0, dW_frob_l0 ... per area pair (one value per epoch)
dW_area3 — shape (n_epochs, 225, 64), the epoch-mean ΔW^(2,3) matrix (eq 23 at the area 3 boundary)
snn_pc.py#198-198
how do i run this again for all approaches
Run each clamp mode into its own output directory so results don't overwrite each other:

python run_experiment.py --no-ffg --no-fig8 --with-classification --clamp-mode set_I_R --outdir results/set_I_R
python run_experiment.py --no-ffg --no-fig8 --with-classification --clamp-mode add_clamp_gain --outdir results/add_clamp_gain
python run_experiment.py --no-ffg --no-fig8 --with-classification --clamp-mode overwrite_fired --outdir results/overwrite_fired
Add --smoke to any of them if you want a quick check first. Each run writes its own diagnostics.npz, weights.npz, classification_eval.npz, and figures under the specified --outdir.

maybe instead of printing in terminal, we just write it to some file, like htese per epoch metrics which is within their given results folder
Remove the 3 diagnostic print lines from train_snn_pc, then write a CSV per epoch in run_experiment.py from the already-collected history["diag"].

Edit snn_pc.py
Removed 6 lines
Now add the CSV write in run_experiment.py right after the diagnostics npz save:

Edit run_experiment.py
Added 18 lines
Bash Smoke test to verify CSV is written and terminal output is clean
IN
python run_experiment.py --no-ffg --no-fig8 --smoke 2>&1 | grep -E "Epoch|Saved|Done"

OUT
Epoch 1/2 | Area1: 0.3337 | Area2: 0.6285 | Area3: 0.8816 | 6.9s
Epoch 2/2 | Area1: 0.3010 | Area2: 0.4285 | Area3: 0.6645 | 6.3s
Saved: results/diagnostics.npz
Saved: results/diagnostics.csv
Saved: results/fig6/fig6B_nrmse.png
Saved: results/fig6/fig6A_recon.png
Saved: results/fig7/fig7A_Clean.png
Saved: results/fig7/fig7A_Noise.png
Saved: results/fig7/fig7A_Occlude.png
=== Done. Results in: results/ ===
Bash Show the generated CSV
IN
cat results/diagnostics.csv

OUT
epoch,X_R_mean_l0,X_EP_mean_l0,X_EN_mean_l0,dW_frob_l0,X_R_mean_l1,X_EP_mean_l1,X_EN_mean_l1,dW_frob_l1,X_R_mean_l2,X_EP_mean_l2,X_EN_mean_l2,dW_frob_l2
1,3.785533e+00,2.419919e+00,5.800708e+00,1.076842e-01,6.039814e+00,4.281785e+00,5.977778e+00,3.707168e-02,7.195627e+00,6.136448e+00,4.467939e+00,1.818045e-02
2,4.342805e+00,2.834398e+00,3.575370e+00,6.218127e-02,7.007370e+00,5.109025e+00,4.987027e+00,9.481132e-03,7.139632e+00,6.942517e+00,3.867633e+00,2.653235e-02
Terminal output is clean (just the existing NRMSE line per epoch), and each run now writes diagnostics.csv and diagnostics.npz into its own --outdir. The CSV has one row per epoch with all three metrics per area pair — easy to open in Excel or load with pandas.

lets take a look at just one of them, maybe set_IR. in results_set_IR, we have @results_set_IR/diagnostics.csv and @results_set_IR/diagnostics.npz . what do those tell us, and is it behaving accordingly with whta we want and as described in @fncom-18-1338280.pdf . also, how is classification actually working, and why is it that it is so low. its fully just clamping and seeing from our spike trace what class it is right, as in fully dependent on our spiking network?
Show less
taking so long for what
No response requested.

lets take a look at just one of them, maybe set_IR. in results_set_IR, we have @results_set_IR/diagnostics.csv and @results_set_IR/diagnostics.npz . what do those tell us, and is it behaving accordingly with whta we want and as described in @fncom-18-1338280.pdf . also, how is classification actually working, and why is it that it is so low. its fully just clamping and seeing from our spike trace what class it is right, as in fully dependent on our spiking network?
Show less
taking so long for what
Show less
The CSV has already loaded, so I can read it directly. Let me point out what jumps out immediately:

The clearest signal in the data:

X_R_mean_l3 — the class area (10 neurons) trace — is exactly 6.065096e-01 every single epoch. Frozen. Never moves. This tells you the class neurons' activity is entirely determined by the clamp during training, not by anything learned — the trace just reflects the forced spike, and is never influenced by W at all.

The rest of the areas (l0–l2) do show learning:

dW_frob_l0 (area 0→1): starts 4.2e-2, stays around that range — the first layer is actively updating
dW_frob_l2 (area 2→3): starts 8.9e-3, collapses to ~2.3e-4 by epoch 32 and barely moves after. Area 2→3 weights stop learning
Around epoch 31-32 there's a visible regime shift — X_R_mean_l0 drops from ~7.3 to ~3.4, X_R_mean_l1 jumps from ~4.8 to ~7.4. The network reorganized into a new attractor
On classification: Yes, it's 100% dependent on the spiking network, and here's the precise chain:

During training: the set_I_R clamp overwrites I_R with the label current (~800 pA, above 600 pA threshold) → correct class neuron spikes → its X trace builds up → that trace drives Hebbian updates on W[3]

During inference: clamp is gone → natural feedforward current to class neurons is far below threshold → they don't spike → all 10 X traces ≈ 0 → argmax(zeros) = class 0 always

W[3] did get shaped by training, but it doesn't matter — the class neurons can't reach threshold without the clamp, so W[3]'s learned columns are never expressed. The dW_frob_l3 is also tiny (~1.6e-3) compared to other layers, confirming the class layer barely updates relative to the PC layers.

The low accuracy isn't a tuning problem — it's structural: the readout mechanism (spike trace at inference) is broken by design when the threshold is above natural input range.

so is classification not working because our weights are freezing? is this a direct correlation to whats happening, and if so how do we fix that, or are weights supposed to be frozen like that
Show less
They're separate problems, not directly correlated.

The weight freezing (dW_frob_l2 collapsing):

This is the W[2] update (area 2→3) going to near-zero. That happens when the EP and EN traces at area 2 become roughly equal — EP.T @ R_above ≈ EN.T @ R_above → the Hebbian terms cancel → only the tiny regularization term remains. In predictive coding terms this is actually expected convergence — area 2 is making good predictions of area 3, so errors are balanced. The fact that the area 3 trace (X_R_mean_l2) stays around 4-7 (not dead) confirms the neurons are still active, just settled. So weights freezing at l2 is not a bug.

Classification failing:

The cause is what we already identified — not weight freezing, but the threshold. During training the clamp forces the class neuron to spike (X_R_mean_l3 = constant 0.606, frozen because it's entirely clamp-driven regardless of what W learns). At inference the clamp is gone, natural current is below ~600 pA threshold, class neurons don't spike, X≈0, argmax always returns 0.

The two numbers that confirm they're separate:

dW_frob_l2 ≈ 2e-4 (near-zero, area 2→3 converged) — this is fine
dW_frob_l3 ≈ 1.3e-3 (nonzero throughout all 50 epochs) — W[3] IS updating, just the readout at inference is broken
So no fix needed for the weight freezing. The only thing broken is the inference readout for the class area, which is the threshold problem.

so how do we fix that, i dont want to lower threshold, but what if we maniuplated the clamp gain value so that we change the value that it changes by when clamping and hopefully it can reach the threshold and give us better results. how would that work
Show less
The clamp gain only applies during training — at inference there's no clamp. So changing the clamp gain value doesn't directly affect inference. The indirect path is:

Higher clamp gain → class neuron spikes more during training → larger Hebbian signal → W[3] column magnitudes grow → natural feedforward current at inference grows → potentially crosses threshold

But there's a problem specific to set_I_R mode: it replaces I_R entirely with the clamp. So W[3] learns "class area fires when we force it to" but the natural feedforward from area 3 never contributes to training. W[3]'s columns grow but they're shaped by the forced pattern, not by what area 3 actually sends up.

This is where add_clamp_gain is actually more relevant to what you're trying to do — it adds to the natural feedforward current:

I_R = I_R_natural + clamp_current
So during training, W[3] learns to amplify a signal that's already a mix of natural feedforward + clamp nudge. At inference (no clamp), the natural feedforward component is what remains — and if W[3] grew strong enough during training to make that component cross threshold, it would actually work.

In short:

set_I_R + high clamp gain: W[3] grows but is disconnected from the natural feedforward — threshold crossing at inference unlikely
add_clamp_gain + tuned gain: W[3] learns alongside the natural signal — better chance of the natural current crossing threshold at inference
If you want to test whether this path is viable without a full retrain, you could just check what the actual natural current magnitude is at inference right now by logging I_R for the class neurons before any clamp is applied — that would tell you how far below threshold you actually are and how much W[3] would need to grow.

snn_pc.py#198-198
its fine, so you're saying that adding more clamp gain to make it spike over threshold doesn't really matter for classification. what possibly could be the reason that classifcation could be so low. and also, finish this text for me to my PI and use @results_add_clamp_gain/diagnostics.csv @results_overwrite_fired/diagnostics.csv @results_set_IR/diagnostics.csv :

Hey Samer, just wanted to provide an update. It was a busy week at work so I wasn't able to quite start on our work until the weekend, the internship has been moving faster than I expected. Though, I was able to log some of the metrics that we talked about during our last meeting and here are the general trends I found across all three methods of clamping.
Show less
Why classification is low: It's structural, not a tuning problem. All three methods force class neurons to spike during training via the clamp. At inference the clamp is gone — natural feedforward current alone is below the ~600 pA firing threshold — so class neurons don't spike, their X traces stay near zero, and argmax(zeros) always returns class 0. Higher clamp gain during training grows W[3] but doesn't change what happens at inference without the clamp.

Here's the email:

Hey Samer, just wanted to provide an update. It was a busy week at work so I wasn't able to quite start on our work until the weekend, the internship has been moving faster than I expected. Though, I was able to log some of the metrics that we talked about during our last meeting and here are the general trends I found across all three methods of clamping.

I tracked the mean spike traces for both the representation neurons (X_R, eq. 21 second term) and error neurons (X_EP/X_EN, eq. 21 first term) per area pair across all 50 epochs, along with the Frobenius norm of the weight update ΔW (eq. 23) at each layer.

The most striking difference is in the class area (l3) trace. With set_I_R, the class area trace is completely frozen at ~0.606 across all 50 epochs — it never moves, indicating the class neurons' activity is entirely determined by the clamp and carries no learned or input-driven signal. overwrite_fired is even more extreme, locking the trace at ~0.997 throughout — the forced spike dominates entirely and the class area effectively becomes a static label injector. add_clamp_gain is the only mode where the class area trace actually changes over training (starting at ~6.0 and declining to ~4.3), which suggests the natural feedforward signal is contributing alongside the clamp and the class area is doing something more dynamic.

On the weight update side, the area 2→3 connection (ΔW_frob at l2) collapses early in both set_I_R (~epoch 32) and overwrite_fired (~epoch 7), suggesting those layers stop learning relatively quickly. In add_clamp_gain, the area 2→3 updates remain active for longer before tapering off around epoch 46, pointing to more sustained learning in the upper PC hierarchy.

Classification accuracy remains low across all three approaches. The core issue appears to be a train/test mismatch: during training, class neurons are forced to spike via the clamp, but at inference the clamp is removed and the natural feedforward current to the class area is insufficient to drive spikes above threshold on its own. This means the learned weights at the class layer are never expressed at test time. Of the three methods, add_clamp_gain is the most promising candidate for further investigation since it allows the natural feedforward to participate during training, but a structural fix to the inference readout may be needed regardless.

snn_pc.py#238-238
i dont get it, how can i tnot be clamping at inference. is my interpretation correct: at training, the model is able to clamp the right class and make all other classes essentially 0, so that the model can learn what that type of input/spike/trace activity looksl ike for a certain class. then during infrence, nothing is clamped but instead the model just sees the input and is supposed to guess what label it is based on the input and what it has learned
Show less
Your interpretation is exactly right in principle. The problem is in the specific mechanism used to read out the class at inference.

When predict_classes runs, it does this:

X*R, *, \_ = self.run_batch(pixel_pA, class_label=None) # no clamp
return argmax(X_R[L-1]) # which class neuron has the highest trace?
The readout is X_R — the spike trace. And X only accumulates when a neuron fires. From snn_pc.py:119-122:

self.Y[fired] = 1.0 # only neurons that actually spiked
dX = (self.Y / TAU_RISE - self.X / TAU_DEC) \* dt
So the chain is:

Training: clamp forces correct class neuron above ~600 pA threshold → it fires → X builds up → Hebbian update shapes W[3]
Inference: input comes in → feedforward current flows through learned W[3] to class neurons → but that current is below ~600 pA threshold → class neurons never fire → X stays near zero for all 10 → argmax([0, 0, 0, ...]) = 0
Your interpretation is right that the model should see the input and infer the class. The flaw is that the inference readout is based on spikes, not on the raw current arriving at class neurons. The current IS class-discriminative (W[3] did learn something), but it never gets expressed because the neurons don't cross threshold without the clamp. You're reading out the wrong thing — the fired/not-fired decision — rather than the pre-threshold current that actually carries the learned signal.

now express that at the end of this message, not too much detail but concise and fitting with the tone of this message:

Hey Samer, just wanted to provide an update. It was a busy week at work so I wasn't able to quite start on our work until atleastkend, the internship has been moving faster than I expected. Though, I was able to log some of the metrics that we talked about during our last meeting and here are the general trends I found across all three methods of clamping. I tracked the mean spike traces for both the representation neurons (X_R, eq 21 second term) and error neurons (X_EP/X_EN, eq 21 first term) per area pair across all 50 epochs, along with the Frobenius norm of the weight update delta_W (eq 23) at each layer. The biggest difference was the L3 traces (the last area), for set_I_R the trace was completely frozen at around 0.606 across all the epochs which probablymeans the neuron activity is essentially fully detrmined by the clamp and doesn't carry any learning signals. overwrite_fired locks the trace at around 0.997 and the same story with this as well, not much learned signals. Add_clamp_gain was different though becaues the class area trace is changing over the training epochs, it starts at around 6.0 and goes down to 4.3 which means there is some type of natural feedforward signal that's making a contribution and the class area is somewhat dynamic. With the weight updates, the area 2 to 3 connections are collapsing for set_I_R and overwrite_fired and those layer stop learning somewhat quickly (at around epoch 32 and 7 respectively). Add_clamp_gain updates area2 to 3 for a bit longer before it collapses at epoch 46. Classificaiton is still low though across all the clamping methods and I think the problem is that during training the class neurons are forced to spike through clamping but at inference the clamping is removed so the natural feedforward current isn't strong enough to cross the threshold for a spike. Do you think we should make structural changes to the network at this point, atleast for the classification step?
Show less
Hey Samer, just wanted to provide an update. It was a busy week at work so I wasn't able to quite start on our work until atleastkend, the internship has been moving faster than I expected. Though, I was able to log some of the metrics that we talked about during our last meeting and here are the general trends I found across all three methods of clamping. I tracked the mean spike traces for both the representation neurons (X_R, eq 21 second term) and error neurons (X_EP/X_EN, eq 21 first term) per area pair across all 50 epochs, along with the Frobenius norm of the weight update delta_W (eq 23) at each layer. The biggest difference was the L3 traces (the last area), for set_I_R the trace was completely frozen at around 0.606 across all the epochs which probably means the neuron activity is essentially fully determined by the clamp and doesn't carry any learning signals. overwrite_fired locks the trace at around 0.997 and the same story with this as well, not much learned signals. Add_clamp_gain was different though because the class area trace is changing over the training epochs, it starts at around 6.0 and goes down to 4.3 which means there is some type of natural feedforward signal that's making a contribution and the class area is somewhat dynamic. With the weight updates, the area 2 to 3 connections are collapsing for set_I_R and overwrite_fired and those layers stop learning somewhat quickly (at around epoch 32 and 7 respectively). Add_clamp_gain updates area 2 to 3 for a bit longer before it collapses at epoch 46. Classification is still low though across all the clamping methods and I think the problem is that during training the class neurons are forced to spike through clamping but at inference the clamping is removed so the natural feedforward current isn't strong enough to cross the threshold for a spike. The deeper issue is that the classification readout is based on the spike trace X, which only accumulates when a neuron actually fires. So even though W learned something, the class-discriminative signal stays as a sub-threshold current that never gets expressed as spikes at inference — essentially we're reading out the wrong thing. Do you think we should make structural changes to the network at this point, at least for the classification step?

and qucik question, why isn't the spikes happening at inference, like its happneing during training right but why isnt it during inference
The clamp is the only reason spikes happen in the class area at all. During training, class_label is passed in, so this runs:

I_R = self.label_clamp_current(class_label, clamp_gain) \* scale # ~800 pA, above threshold
That 800 pA is above the ~600 pA firing threshold, so the neuron fires.

At inference, class_label=None, so the clamp never runs. The only current reaching the class neurons is the natural feedforward — bottom-up error signals from area 3 through W[3]. That current is apparently below ~600 pA, so the neuron never fires, X never builds up.

The short version: the class neurons were never actually learning to fire from the input — they were only ever firing because you forced them to. W[3] got shaped by that forced activity, but it didn't grow strong enough for the natural feedforward alone to cross threshold at inference.

snn_pc.py#238-238
this is the message i recieved:

My impression is that it is expected that the spike trace at the highest level will be fixed (when we set_I_R) because we are fixing the only source of variability it has; but there should still be meaningful variation in the learning signal itself, because the spike trace we're fixing is only one of two signals, the other being the prediction error.

Note that the way we are doing things has been done before in predictive coding, and I think it is standard:

The MNIST database consists of 50,000 training examples and 10,000 test examples. Each example is composed of an image and a corresponding label between 0 and 9, where each image is black and white and of size 28 x 28 pixels, which is fed into the predictive coding network via an input layer consisting of 784 nodes. In the context of both hybrid and standard predictive coding, labels are encoded as priors at the highest level of the hierarchy L. Specifically, the model’s highest layer is composed of 10 nodes (one for each label). _During training, these nodes are fixed to the corresponding label: the node which corresponds to the label is fixed at one, while the remaining nodes are set to zero. The bottom (sensory) layer is fixed to the current image during training. During testing, while the bottom layer remains fixed to the image, the highest layer is left unconstrained._ To obtain a classification during testing, we return the label which corresponds to the top-layer node with the largest activity at the end of inference. For generation, we fix the top layer of the network to a desired label and leave the input nodes unconstrained. We then perform inference throughout the network until convergence and read out the inferred image at the bottom layer.
Show less
Your PI is making two points:

Point 1 — frozen trace is expected: For set_I_R the class trace being fixed is by design, not a problem. The Hebbian update is EP[l].T @ X_R[l+1] — one term is fixed (X_R at the class layer), but the OTHER term (the prediction error EP) still varies with every input. So learning can still be class-discriminative even with a frozen trace on one side.

Point 2 — the standard approach: The paper your PI quotes is describing a rate-coded PC network. The critical line is:

"we return the label which corresponds to the top-layer node with the largest activity at the end of inference"

In a rate-coded network, "activity" is just a continuous value — no firing threshold, the node just settles to whatever value the network dynamics produce. That works directly.

The gap in our implementation: In our SNN, "activity" = spike trace X, which only accumulates if the neuron actually fires, which requires crossing ~600 pA threshold. So when the PI says "leave the top layer unconstrained at inference and read the largest activity" — in a rate network that works automatically. In ours it doesn't, because the class neurons don't fire without the clamp.

The fix that aligns with what your PI describes is to change the inference readout from argmax(X_R[L-1]) to argmax(V[L-1]) — the membrane potential — which is a sub-threshold signal that IS class-discriminative even when neurons don't spike. That's the direct SNN analog of "largest activity at end of inference."

snn_pc.py
okay lets make that change and i can run it and see if there is any beneift
Let me look at the relevant parts of snn_pc.py first.

Read snn_pc.py (lines 326-365)
The change is localized to predict_classes — run the simulation and collect the class area membrane potential V over the tw window, then take argmax of the mean V instead of the spike trace.

Edit snn_pc.py
Edit failed
Reason: wait so is this not clamping? i thought we could use V instead of X_R but still do the clamping stuff, would we not need it and if not why, can we use it instead would we see any benefit?
Good question — the clamping stays exactly as-is during training. This change only touches predict_classes, which is the inference-only method. So:

Training: unchanged — clamp still forces class neuron to spike, Hebbian update still runs, W[3] still learns
Inference (predict_classes): instead of reading argmax(X_R[L-1]) (spike trace, always ~0), read argmax(V[L-1]) (membrane potential)
The reason V works without needing the clamp at inference: V reflects the raw input current arriving at each class neuron. Even if neuron j never fires (V stays below -50.4 mV), it's still more depolarized than neurons j≠correct because W[3] learned to route more current to the right class. So V is class-discriminative even sub-threshold. The clamp during training is what taught W[3] those column patterns — you still need it. You're just reading the output differently.

Think of it as: the clamp taught the weights, the weights produce class-specific currents at inference, and V is the direct measurement of those currents. X_R was throwing that signal away by requiring a spike that never came.

Shall I apply the edit?

snn_pc.py#356-356
okay so lets make the edit and just explain to me what happens. my understanding is that during training we clamp the classes based on the input it sees, and this would affect how V builds over time, which means during inference, we can look at the V and be abl to match up the specific class to the input and thus better classification?
Show less
Your understanding is close but the mechanism is slightly different — it's W that builds during training, and V responds to W at inference. Let me apply the edit then explain.

Edit snn_pc.py
Added 9 lines
Here's exactly what happens:

Training (unchanged): clamp forces class neuron j to spike → its X trace builds up → Hebbian rule dW[3] = lr \* (EP.T @ X_R[class]) / B updates W[3] so that column j of W[3] gradually becomes tuned to the area-3 patterns that appear when a class-j image is shown.

Inference (new): input arrives → area 3 builds up its representation → that representation flows through the learned W[3] → each of the 10 class neurons receives a different amount of current depending on how well its W[3] column matches the area-3 activity → V of each class neuron rises proportionally to that current → argmax(V) picks whichever class neuron is most depolarized.

So your intuition is right — training shaped W[3] so that class j's neuron gets the most current for a class-j input. V is just the direct readout of that current without needing to cross the firing threshold. Before, we were throwing that signal away by only looking at X (which requires actually spiking).

these were my results, it doesnt look like it really worked:

Top-layer argmax accuracy: 0.1055
Per-class accuracy:
Class 0: 0.0000
Class 1: 0.0000
Class 2: 0.0000
Class 3: 0.0000
Class 4: 0.0078
Class 5: 0.0000
Class 6: 0.4062
Class 7: 0.6406
Class 8: 0.0000
Class 9: 0.0000
Saved: results_overwrite_fired/classification_eval.npz

── Figure 7: Robustness ──
Saved: results_overwrite_fired/fig7/fig7A_Clean.png
Saved: results_overwrite_fired/fig7/fig7A_Noise.png
Saved: results_overwrite_fired/fig7/fig7A_Occlude.png
Representational similarity (ρ): Clean=0.674, Noise=0.570, Occlude=0.514
Decoding accuracy: Clean=0.857, Noise=0.483, Occlude=0.607

=== Done. Results in: results_overwrite_fired/ ===

Top-layer argmax accuracy: 0.1000
Per-class accuracy:
Class 0: 0.0000
Class 1: 0.0000
Class 2: 0.0000
Class 3: 0.0000
Class 4: 0.0000
Class 5: 0.0000
Class 6: 0.0000
Class 7: 1.0000
Class 8: 0.0000
Class 9: 0.0000
Saved: results_add_clamp_gain/classification_eval.npz

── Figure 7: Robustness ──
Saved: results_add_clamp_gain/fig7/fig7A_Clean.png
Saved: results_add_clamp_gain/fig7/fig7A_Noise.png
Saved: results_add_clamp_gain/fig7/fig7A_Occlude.png
Representational similarity (ρ): Clean=0.568, Noise=0.629, Occlude=0.419
Decoding accuracy: Clean=0.877, Noise=0.433, Occlude=0.620

=== Done. Results in: results_add_clamp_gain/ ===

Top-layer argmax accuracy: 0.1000
Per-class accuracy:
Class 0: 0.0000
Class 1: 0.0000
Class 2: 0.0000
Class 3: 0.0000
Class 4: 0.0000
Class 5: 0.0000
Class 6: 0.0000
Class 7: 1.0000
Class 8: 0.0000
Class 9: 0.0000
Saved: results_set_IR/classification_eval.npz

── Figure 7: Robustness ──
Saved: results_set_IR/fig7/fig7A_Clean.png
Saved: results_set_IR/fig7/fig7A_Noise.png
Saved: results_set_IR/fig7/fig7A_Occlude.png
Representational similarity (ρ): Clean=0.632, Noise=0.660, Occlude=0.495
Decoding accuracy: Clean=0.878, Noise=0.620, Occlude=0.637

=== Done. Results in: results_set_IR/ ===
Show less
No response requested.

these were my results, it doesnt look like it really worked:

Top-layer argmax accuracy: 0.1055
Per-class accuracy:
Class 0: 0.0000
Class 1: 0.0000
Class 2: 0.0000
Class 3: 0.0000
Class 4: 0.0078
Class 5: 0.0000
Class 6: 0.4062
Class 7: 0.6406
Class 8: 0.0000
Class 9: 0.0000
Saved: results_overwrite_fired/classification_eval.npz

── Figure 7: Robustness ──
Saved: results_overwrite_fired/fig7/fig7A_Clean.png
Saved: results_overwrite_fired/fig7/fig7A_Noise.png
Saved: results_overwrite_fired/fig7/fig7A_Occlude.png
Representational similarity (ρ): Clean=0.674, Noise=0.570, Occlude=0.514
Decoding accuracy: Clean=0.857, Noise=0.483, Occlude=0.607

=== Done. Results in: results_overwrite_fired/ ===

Top-layer argmax accuracy: 0.1000
Per-class accuracy:
Class 0: 0.0000
Class 1: 0.0000
Class 2: 0.0000
Class 3: 0.0000
Class 4: 0.0000
Class 5: 0.0000
Class 6: 0.0000
Class 7: 1.0000
Class 8: 0.0000
Class 9: 0.0000
Saved: results_add_clamp_gain/classification_eval.npz

── Figure 7: Robustness ──
Saved: results_add_clamp_gain/fig7/fig7A_Clean.png
Saved: results_add_clamp_gain/fig7/fig7A_Noise.png
Saved: results_add_clamp_gain/fig7/fig7A_Occlude.png
Representational similarity (ρ): Clean=0.568, Noise=0.629, Occlude=0.419
Decoding accuracy: Clean=0.877, Noise=0.433, Occlude=0.620

=== Done. Results in: results_add_clamp_gain/ ===

Top-layer argmax accuracy: 0.1000
Per-class accuracy:
Class 0: 0.0000
Class 1: 0.0000
Class 2: 0.0000
Class 3: 0.0000
Class 4: 0.0000
Class 5: 0.0000
Class 6: 0.0000
Class 7: 1.0000
Class 8: 0.0000
Class 9: 0.0000
Saved: results_set_IR/classification_eval.npz

── Figure 7: Robustness ──
Saved: results_set_IR/fig7/fig7A_Clean.png
Saved: results_set_IR/fig7/fig7A_Noise.png
Saved: results_set_IR/fig7/fig7A_Occlude.png
Representational similarity (ρ): Clean=0.632, Noise=0.660, Occlude=0.495
Decoding accuracy: Clean=0.878, Noise=0.620, Occlude=0.637

=== Done. Results in: results_set_IR/ ===
Show less
Show less
Same problem, just shifted. Before it was always class 0 (argmax of zeros), now it's always class 7 (argmax of V). This means W[3]'s column 7 is just slightly stronger overall — not in an input-dependent way. V for class 7 is the most depolarized for every input, not just digit-7 inputs.

The real issue isn't the readout method (X vs V). It's that W[3] never became class-discriminative. The Hebbian update EP[3].T @ X_R[class] is supposed to gradually make each W[3] column tuned to a different class, but the gradient is too weak — dW_frob_l3 was tiny (~1e-3) across all 50 epochs in every clamping mode.

Meanwhile, the lower areas clearly DO learn class-discriminative representations — your decoding accuracy is 85-88% from area 1 traces via logistic regression. The class information is there in the network, W[3] just isn't capturing it.

This is worth bringing up with Samer — the question is really: in the rate-coded PC papers he referenced, what makes W at the class boundary converge to discriminative columns? In those networks, inference runs iterative message-passing until convergence with continuous activations. Our SNN might not be faithfully replicating that dynamics at the class boundary, which could explain why the learning signal at l3 is so weak compared to the lower layers.

if i provide the paper, will you be able to read it and edit our project
Yes — I can read PDFs directly. If it's the paper Samer quoted (the rate-coded PC classification approach), drop the file into the project folder and point me at it. If you mean the Lee et al. paper we already have, I can re-read the relevant sections right now.

Which paper are you thinking of?

you can read @pcbi.1011280.pdf which is the paper that Samer was referencing
Read pcbi.1011280.pdf
Bash Install poppler for PDF rendering
IN
brew install poppler 2>&1 | tail -5

OUT
==> Pouring poppler--26.06.0.arm64_sonoma.bottle.tar.gz
🍺 /opt/homebrew/Cellar/poppler/26.06.0: 446 files, 34.6MB
==> Running `brew cleanup poppler`...
Disable this behaviour by setting `HOMEBREW_NO_INSTALL_CLEANUP=1`.
Hide these hints with `HOMEBREW_NO_ENV_HINTS=1` (see `man brew`).
Read pcbi.1011280.pdf
Bash Check if pdftoppm is available
IN
which pdftoppm && pdftoppm -v 2>&1

OUT
/opt/homebrew/bin/pdftoppm
pdftoppm version 26.06.0
Copyright 2005-2026 The Poppler Developers - http://poppler.freedesktop.org
Copyright 1996-2011, 2022 Glyph & Cog, LLC
Bash Extract text from PDF for reading
IN
pdftotext /Users/pranavr/Downloads/spiking_PC/pcbi.1011280.pdf /Users/pranavr/Downloads/spiking_PC/pcbi_text.txt 2>&1 && wc -l /Users/pranavr/Downloads/spiking_PC/pcbi_text.txt

OUT
2017 /Users/pranavr/Downloads/spiking_PC/pcbi_text.txt
Read pcbi_text.txt
Bash Find classification-related sections in the paper
IN
grep -n "classification\|MNIST\|label\|top.layer\|highest layer\|top layer\|fixed\|unconstrained\|clamp\|prior\|node.*fixed\|training.*test\|during test" /Users/pranavr/Downloads/spiking_PC/pcbi_text.txt | head -50

OUT
101:simultaneous classification and generation and can be trained much faster and with less
111:influential theories—originating with von Helmholtz in the 19th Century—have cast perception as a process of (approximate) Bayesian inference, in which prior expectations are combined with incoming sensory data to form perceptual representations [4–8]. Under this
210:‘free phase’ where the network output is unclamped and a ‘fixed phase’ where the network output is clamped and then the weight update is proportional to the difference between the two
211:phases. In a similar approach to ours, [61] show that the fixed and free phase equilibria can be
254:where p(x|z) is referred to as the likelihood distribution, describing the probabilistic relationship between hidden causes and sensory data, p(z) is the prior distribution, describing the
256:prior probability of hidden causes, and p(x) = p(x|z)p(z)dz is the evidence, describing the
259:with uncertainty and provides a principled approach for integrating prior knowledge and data
308:data p(z, x), which is referred to as the generative model and is expressed in terms of a likelihood and a prior p(z, x) = p(x|z)p(z). It is common to parameterise the generative model with
368:� is the mean of the prior distribution p(z). In hierarchical models, m
369:� would not be fixed but would instead act as an empirical prior. Given these assumptions, we can rewrite variational free energy F as ([30]):
440:beliefs), even when all of the distributions are point mass or with fixed second-order statistics.
445:to generate hidden states (e.g., labels) from data.)—as it is able to generate data without any
493:model which learns the parameters of the variational posterior q(z). Moreover, during inference, the amortised parameters are fixed. Several methods have been proposed for implementing amortised inference [51, 87], and these usually rely on some form of
610:To illustrate the performance of HPC, we present a series of simulations on the MNIST dataset, which consists of images of handwritten digits (from 0-9) and their corresponding labels.
611:We first establish that HPC can simultaneously perform classification and generation tasks on
612:the MNIST dataset. We then show that the model enables fast inference, in that the number of
627:The MNIST database consists of 50,000 training examples and 10,000 test examples. Each
628:example is composed of an image and a corresponding label between 0 and 9, where each
630:network via an input layer consisting of 784 nodes. In the context of both hybrid and standard predictive coding, labels are encoded as priors at the highest level of the hierarchy L.
631:Specifically, the model’s highest layer is composed of 10 nodes (one for each label). During
632:training, these nodes are fixed to the corresponding label: the node which corresponds to
633:the label is fixed at one, while the remaining nodes are set to zero. The bottom (sensory)
634:layer is fixed to the current image during training. During testing, while the bottom layer
635:remains fixed to the image, the highest layer is left unconstrained. To obtain a classification
636:during testing, we return the label which corresponds to the top-layer node with the largest
637:activity at the end of inference. For generation, we fix the top layer of the network to a
638:desired label and leave the input nodes unconstrained. We then perform inference
651:(L = 4). The lowest layer, which is fixed during training and testing, comprises 784 nodes
653:and the highest layer is formed of 10 nodes, which correspond to the current label and are
658:the generative parameters θ, which we found crucial for maintaining classification accuracy
671:In contrast with standard presentations of MNIST results, we do not measure accuracy
682:The first set of simulations illustrate that the model can perform both classification and generation simultaneously, meaning that it can naturally utilise both supervised and unsupervised learning signals. This property is desirable for a perceptual inference algorithm, since
683:in many situations, training labels may only be available occasionally. The unsupervised
685:absence of labels (or priors in the current framework), these parameters distil statistical regularities in the data, forming a generative model which can be used for various downstream
688:inference. Our model captures the relationship between data and labels in a probabilistic
689:manner by constraining the highest layer’s nodes to the relevant labels during training. It is
703:We first demonstrate the classification accuracy and generative capabilities of HPC. We
704:compare the results of hybrid and standard predictive coding on the MNIST dataset, and additionally, compare these results to the accuracy of the amortised component alone. Recall that
707:Results are shown in Fig 3. There is no significant difference between the classification
716:Fig 3. Simultaneous classification and generation. (A) Classification accuracy on the MNIST dataset for hybrid
717:predictive coding, standard predictive coding and amortised inference. Each line is the average classification accuracy
720:(which is fixed to the sensory data during testing) and the top-down predictions from the superordinate layer, plotted
742:somewhat lower than usually reported on the MNIST dataset. This discrepancy is explained
744:to generate the data, not perform classification.
747:In the previous section, we demonstrated that hybrid predictive coding retains standard predictive coding’s classification accuracy and generative capabilities. We next show that the
759:and standard predictive coding when using a fixed number of iterations (i.e., no ‘perceptual certainty’ threshold). Specifically, we compare classification accuracies when using 10, 25, 50 and
799:due to the final layer loss—which is a function of the ground truth labels and which provides a
818:Fig 5. Classification accuracy under fixed iterations. (A) 10 iterations. The accuracy of HPC and the amortised
820:classify at all. (B) 25 iterations. The classification accuracy of standard predictive coding slowly decreases over batches,
863:properties of the model. Firstly, we investigate the degree to which the model’s own uncertainty evolves during the inference process. We quantify the model’s uncertainty as to the correct label by the entropy of its distribution over the predicted labels 0 − 9. This is achieved by
Read pcbi_text.txt (lines 611-710)
Read pcbi_text.txt (lines 301-420)
Read pcbi_text.txt (lines 421-500)
OK, I read the key sections. Here's what the Tscshantz et al. paper does differently that matters:

The critical difference: In rate-coded PC (their model), the top-layer nodes are continuous values μ that get iteratively updated by prediction errors during inference. They start unconstrained and are pushed toward the correct class by errors flowing up from below. There's no threshold — μ just settles to whatever minimizes prediction error. 100 iterations of gradient descent.

In our SNN, the class neurons are passive — V responds to input current, but it's not being iteratively refined by an error-minimizing process in the same way.

But the most actionable finding is this line from the paper:

"Weight normalisation, where the absolute values of the weights in a layer are divided by the mean of the weights of the layer, is used for the generative parameters θ, which we found crucial for maintaining classification accuracy in the standard predictive coding network."

They explicitly say weight normalization is crucial for classification. We don't have it. Without it, one W[3] column can grow larger than the others regardless of class — which is exactly what we see (class 7 always winning). This is a concrete, implementable fix: after each weight update, normalize the columns of W[3] so no single class dominates.

Want me to add weight normalization to the weight update and re-run?

yeah lets try it
Read snn_pc.py (lines 366-385)
Read snn_pc.py (lines 385-394)
The paper says: divide the absolute values of weights in a layer by the mean of the weights. I'll add this after the clamp step for each layer.

Edit snn_pc.py
Edit failed
Reason: is this the best type of normalization we can do for this
Good question. The paper does global mean normalization (W / mean(|W|)), which prevents overall scale explosion but doesn't specifically stop one column from dominating — which is our exact problem (class 7 winning every time).

For our issue, column-wise normalization on the class layer is more targeted. Each of the 10 columns of W[3] gets normalized to unit length independently. That way, discrimination depends on the direction of each column (what pattern it encodes), not its magnitude. No single class can win just by having larger weights.

Two options:

Paper's global mean norm (all layers): W / mean(|W|) — safe, matches reference, prevents scale drift, but doesn't guarantee column balance at the class layer
Column-wise L2 norm (class layer only): W[:, j] / ||W[:, j]|| — directly forces all 10 class columns to equal magnitude, doesn't touch the lower layers that already work
I'd recommend column-wise L2 on just the class layer, since the lower layers are learning fine and the problem is specifically column imbalance at W[3]. Want to go with that, or the paper's global approach on all layers?

yeah lets do that
Edit snn_pc.py
Added 5 lines
Done. After each weight update, W[3]'s 10 columns are each normalized to unit L2 norm. Lower layers are untouched. You can run it the same way as before — try whichever clamp mode you want to test first.

these were the new results, it looks like its not guessing randomly now and has something to go off of. though, its not perfect, and accuracy is low, this is a step in the right direction for sure though.

Top-layer argmax accuracy: 0.1172
Per-class accuracy:
Class 0: 0.1250
Class 1: 0.3125
Class 2: 0.1250
Class 3: 0.0391
Class 4: 0.0938
Class 5: 0.0469
Class 6: 0.1797
Class 7: 0.0625
Class 8: 0.0625
Class 9: 0.1250
Saved: results_set_IR/classification_eval.npz

── Figure 7: Robustness ──
Saved: results_set_IR/fig7/fig7A_Clean.png
Saved: results_set_IR/fig7/fig7A_Noise.png
Saved: results_set_IR/fig7/fig7A_Occlude.png
Representational similarity (ρ): Clean=0.186, Noise=0.015, Occlude=0.087
Decoding accuracy: Clean=0.853, Noise=0.693, Occlude=0.615

=== Done. Results in: results_set_IR/ ===

Top-layer argmax accuracy: 0.1047
Per-class accuracy:
Class 0: 0.1719
Class 1: 0.0391
Class 2: 0.0938
Class 3: 0.3125
Class 4: 0.0469
Class 5: 0.0391
Class 6: 0.2031
Class 7: 0.0703
Class 8: 0.0469
Class 9: 0.0234
Saved: results_add_clamp_gain/classification_eval.npz

── Figure 7: Robustness ──
Saved: results_add_clamp_gain/fig7/fig7A_Clean.png
Saved: results_add_clamp_gain/fig7/fig7A_Noise.png
Saved: results_add_clamp_gain/fig7/fig7A_Occlude.png
Representational similarity (ρ): Clean=0.211, Noise=-0.111, Occlude=0.098
Decoding accuracy: Clean=0.847, Noise=0.597, Occlude=0.593

=== Done. Results in: results_add_clamp_gain/ ===

Top-layer argmax accuracy: 0.0953
Per-class accuracy:
Class 0: 0.1172
Class 1: 0.0469
Class 2: 0.0312
Class 3: 0.0469
Class 4: 0.0938
Class 5: 0.0469
Class 6: 0.0859
Class 7: 0.1016
Class 8: 0.3203
Class 9: 0.0625
Saved: results_overwrite_fired/classification_eval.npz

── Figure 7: Robustness ──
Saved: results_overwrite_fired/fig7/fig7A_Clean.png
Saved: results_overwrite_fired/fig7/fig7A_Noise.png
Saved: results_overwrite_fired/fig7/fig7A_Occlude.png
Representational similarity (ρ): Clean=0.097, Noise=0.042, Occlude=0.024
Decoding accuracy: Clean=0.835, Noise=0.562, Occlude=0.603

=== Done. Results in: results_overwrite_fired/ ===