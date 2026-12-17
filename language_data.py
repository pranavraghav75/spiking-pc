"""
language_data.py — Language input for the SNN-PC model.

Replaces the MNIST loader. Instead of 28x28 digit images, the model now sees
four-letter words rendered in the Rumelhart & Siple (1974) 14-segment font
(the font used by the Interactive Activation model, McClelland & Rumelhart 1981).

Encoding
    "segments" (default) — Rumelhart–Siple font as stroke features, not pixels.
               Each letter → 14 binary segments; each word → 4×14 = 56 features.
               Area 0 is always 56 for this encoding.
    "image"    — rasterize the same font to a 20×40 pixel canvas (800 dims).
               Optional ablation only.

Sampling
    Unlike MNIST (uniform per-class sampling), words are drawn with probability
    proportional to their corpus frequency. High-frequency words are therefore
    seen more often during training, so the model should end up with lower
    prediction error on them.

The lexicon (lexicon_characteristics.csv) carries, per word:
    words, ONsize (orthographic neighborhood size), frequency, concreteness
ONsize is NOT fed to the model — it is kept only for post-hoc analysis of the
orthographic-neighborhood effect.

Font source: WordKit (Tulkens et al., 2018), the standard machine-readable
transcription of the Rumelhart-Siple font. Segment numbering 0–13 is arbitrary
but internally consistent, so shared segments (hence visual similarity between
letters) are preserved — which is all the model depends on.
"""

from __future__ import annotations

import csv
import os

import numpy as np

N_SEGMENTS = 14
N_LETTERS = 4
INPUT_DIM = N_SEGMENTS * N_LETTERS  # 56

# ─────────────────────────────────────────────────────────────
# Rumelhart-Siple 14-segment font (all 26 letters, lowercase keys).
# Each value is a 14-element binary vector: 1 = segment present, 0 = absent.
# ─────────────────────────────────────────────────────────────
FOURTEEN_SEGMENT = {
    "a": [1, 1, 1, 0, 1, 1, 0, 0, 0, 1, 1, 0, 0, 0],
    "b": [1, 1, 1, 1, 0, 0, 0, 1, 0, 1, 0, 0, 1, 0],
    "c": [1, 0, 0, 1, 1, 1, 0, 0, 0, 0, 0, 0, 0, 0],
    "d": [1, 1, 1, 1, 0, 0, 0, 1, 0, 1, 0, 0, 0, 0],
    "e": [1, 0, 0, 1, 1, 1, 0, 0, 0, 1, 0, 0, 0, 0],
    "f": [1, 0, 0, 0, 1, 1, 0, 0, 0, 1, 0, 0, 0, 0],
    "g": [1, 0, 1, 1, 1, 1, 0, 0, 0, 0, 1, 0, 0, 0],
    "h": [0, 1, 1, 0, 1, 1, 0, 0, 0, 1, 1, 0, 0, 0],
    "i": [1, 0, 0, 1, 0, 0, 0, 1, 0, 0, 0, 0, 1, 0],
    "j": [0, 1, 1, 1, 1, 0, 0, 0, 0, 0, 0, 0, 0, 0],
    "k": [0, 0, 0, 0, 1, 1, 0, 0, 1, 1, 0, 0, 0, 1],
    "l": [0, 0, 0, 1, 1, 1, 0, 0, 0, 0, 0, 0, 0, 0],
    "m": [0, 1, 1, 0, 1, 1, 1, 0, 1, 0, 0, 0, 0, 0],
    "n": [0, 1, 1, 0, 1, 1, 1, 0, 0, 0, 0, 0, 0, 1],
    "o": [1, 1, 1, 1, 1, 1, 0, 0, 0, 0, 0, 0, 0, 0],
    "p": [1, 1, 0, 0, 1, 1, 0, 0, 0, 1, 1, 0, 0, 0],
    "q": [1, 1, 1, 1, 1, 1, 0, 0, 0, 0, 0, 0, 0, 1],
    "r": [1, 1, 0, 0, 1, 1, 0, 0, 0, 1, 1, 0, 0, 1],
    "s": [1, 0, 1, 1, 0, 1, 0, 0, 0, 1, 1, 0, 0, 0],
    "t": [1, 0, 0, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1, 0],
    "u": [0, 1, 1, 1, 1, 1, 0, 0, 0, 0, 0, 0, 0, 0],
    "v": [0, 0, 0, 0, 1, 1, 0, 0, 1, 0, 0, 1, 0, 0],
    "w": [0, 1, 1, 0, 1, 1, 0, 0, 0, 0, 0, 1, 0, 1],
    "x": [0, 0, 0, 0, 0, 0, 1, 0, 1, 0, 0, 1, 0, 1],
    "y": [0, 0, 0, 0, 0, 0, 0, 1, 1, 0, 0, 0, 1, 0],
    "z": [1, 0, 0, 1, 0, 0, 0, 0, 1, 0, 0, 1, 0, 0],
}

# Precompute as a (26, 14) float array indexed by ord(c) - ord('a').
_LETTER_MATRIX = np.zeros((26, N_SEGMENTS), dtype=np.float32)
for _ch, _vec in FOURTEEN_SEGMENT.items():
    _LETTER_MATRIX[ord(_ch) - ord("a")] = np.asarray(_vec, dtype=np.float32)


def encode_letter(ch: str) -> np.ndarray:
    """Return the 14-dim binary segment vector for a single letter."""
    ch = ch.lower()
    if not ("a" <= ch <= "z"):
        raise ValueError(f"Unsupported character {ch!r}; only a-z are defined.")
    return _LETTER_MATRIX[ord(ch) - ord("a")].copy()


def encode_word(word: str) -> np.ndarray:
    """Encode a four-letter word as a flat 56-dim (4×14) binary vector.

    Layout: [letter0(14) | letter1(14) | letter2(14) | letter3(14)].
    """
    if len(word) != N_LETTERS:
        raise ValueError(f"Expected a {N_LETTERS}-letter word; got {word!r}.")
    return np.concatenate([encode_letter(c) for c in word]).astype(np.float32)


def encode_words(words) -> np.ndarray:
    """Encode a list of words into an (N, 56) array."""
    return np.stack([encode_word(w) for w in words]).astype(np.float32)


def decode_letter_from_segments(scores_14: np.ndarray) -> str:
    """Nearest A–Z letter in the WordKit 14-d code the model actually uses.

    Do not use _ALPHABET_14 here: that numbering is only for drawing glyphs
    and does not match FOURTEEN_SEGMENT / Area-0 layout.
    """
    scores = np.maximum(np.asarray(scores_14, dtype=np.float32).ravel(), 0.0)
    if scores.size != N_SEGMENTS:
        raise ValueError(f"Expected {N_SEGMENTS} segment scores; got {scores.size}.")
    best_ch, best = "?", -1e9
    for i in range(26):
        on = _LETTER_MATRIX[i] > 0.5
        sc = float(scores[on].mean() - scores[~on].mean())
        if sc > best:
            best, best_ch = sc, chr(ord("A") + i)
    return best_ch


def decode_word_from_segments(recon_56: np.ndarray) -> str:
    """Nearest four-letter string for a soft 56-d WordKit reconstruction."""
    v = np.maximum(np.asarray(recon_56, dtype=np.float32).ravel(), 0.0)
    if v.size != INPUT_DIM:
        raise ValueError(f"Expected length-{INPUT_DIM} segment vector; got {v.size}.")
    return "".join(
        decode_letter_from_segments(v[i * N_SEGMENTS:(i + 1) * N_SEGMENTS])
        for i in range(N_LETTERS)
    )


# ─────────────────────────────────────────────────────────────
# Image rendering of the Rumelhart-Siple font (optional --encoding image).
# Default model input is the flat 56-dim segment code, not this raster.
#
# Geometry: a standard 14-segment display cell in normalized coords (x right,
# y down, both in [0,1]). Segment index -> (start, end) line endpoints.
# ─────────────────────────────────────────────────────────────
_SEG_GEOM = {
    0:  ((0.0, 0.0), (1.0, 0.0)),   # top
    1:  ((1.0, 0.0), (1.0, 0.5)),   # upper-right vertical
    2:  ((1.0, 0.5), (1.0, 1.0)),   # lower-right vertical
    3:  ((0.0, 1.0), (1.0, 1.0)),   # bottom
    4:  ((0.0, 0.5), (0.0, 1.0)),   # lower-left vertical
    5:  ((0.0, 0.0), (0.0, 0.5)),   # upper-left vertical
    6:  ((0.0, 0.5), (0.5, 0.5)),   # middle-left horizontal
    7:  ((0.5, 0.5), (1.0, 0.5)),   # middle-right horizontal
    8:  ((0.0, 0.0), (0.5, 0.5)),   # upper-left diagonal (TL->center)
    9:  ((0.5, 0.0), (0.5, 0.5)),   # upper-center vertical
    10: ((1.0, 0.0), (0.5, 0.5)),   # upper-right diagonal (TR->center)
    11: ((0.5, 0.5), (0.0, 1.0)),   # lower-left diagonal (center->BL)
    12: ((0.5, 0.5), (0.5, 1.0)),   # lower-center vertical
    13: ((0.5, 0.5), (1.0, 1.0)),   # lower-right diagonal (center->BR)
}

# Standard 14-segment uppercase alphabet: which segments are lit per letter.
# (Independent of the WordKit ordering used above; defined against _SEG_GEOM so
# the rendered glyphs are legible. Verified by rendering a letter sheet.)
_ALPHABET_14 = {
    "A": {0, 1, 2, 4, 5, 6, 7},
    "B": {0, 1, 2, 3, 7, 9, 12},
    "C": {0, 3, 4, 5},
    "D": {0, 1, 2, 3, 9, 12},
    "E": {0, 3, 4, 5, 6},
    "F": {0, 4, 5, 6},
    "G": {0, 2, 3, 4, 5, 7},
    "H": {1, 2, 4, 5, 6, 7},
    "I": {0, 3, 9, 12},
    "J": {1, 2, 3, 4},
    "K": {4, 5, 6, 10, 13},
    "L": {3, 4, 5},
    "M": {1, 2, 4, 5, 8, 10},
    "N": {1, 2, 4, 5, 8, 13},
    "O": {0, 1, 2, 3, 4, 5},
    "P": {0, 1, 4, 5, 6, 7},
    "Q": {0, 1, 2, 3, 4, 5, 13},
    "R": {0, 1, 4, 5, 6, 7, 13},
    "S": {0, 2, 3, 5, 6, 7},
    "T": {0, 9, 12},
    # U: open cup (left+right verticals + bottom).
    "U": {1, 2, 3, 4, 5},
    # V: left verticals + the BL→TR diagonal (seg 11 then 10 through the center).
    "V": {4, 5, 10, 11},
    "W": {1, 2, 4, 5, 11, 13},
    "X": {8, 10, 11, 13},
    "Y": {8, 10, 12},
    "Z": {0, 3, 10, 11},
}

# Per-letter cell (pixels). 4 letters side by side -> (CELL_H, 4*CELL_W) image.
CELL_H, CELL_W = 20, 10
STROKE = 1.15  # hard-ish stroke radius in pixels (crisper than soft AA)
IMAGE_SHAPE = (CELL_H, N_LETTERS * CELL_W)
IMAGE_DIM = CELL_H * N_LETTERS * CELL_W  # 800
# Pixels above this after rasterization become 1.0 in the model input. Soft AA
# edges otherwise create many mid-gray levels that the PC hierarchy struggles
# to reconstruct; binarizing makes letters MNIST-like (on/off ink).
_BINARIZE_THRESH = 0.35

# Interior margin so strokes at the cell edge aren't clipped.
_MX, _MY = 1.5, 1.5


def _render_segments(segs) -> np.ndarray:
    """Rasterize an arbitrary set of segment indices to a (CELL_H, CELL_W) image."""
    segs = set(segs)
    ys, xs = np.mgrid[0:CELL_H, 0:CELL_W].astype(np.float32)
    x0, x1 = _MX, CELL_W - 1 - _MX
    y0, y1 = _MY, CELL_H - 1 - _MY
    img = np.zeros((CELL_H, CELL_W), dtype=np.float32)
    for s in segs:
        if s not in _SEG_GEOM:
            continue
        (ax, ay), (bx, by) = _SEG_GEOM[s]
        ax = x0 + ax * (x1 - x0); bx = x0 + bx * (x1 - x0)
        ay = y0 + ay * (y1 - y0); by = y0 + by * (y1 - y0)
        vx, vy = bx - ax, by - ay
        L2 = vx * vx + vy * vy
        t = ((xs - ax) * vx + (ys - ay) * vy) / (L2 + 1e-9)
        t = np.clip(t, 0.0, 1.0)
        px, py = ax + t * vx, ay + t * vy
        dist = np.sqrt((xs - px) ** 2 + (ys - py) ** 2)
        stroke = np.clip(1.0 - (dist - STROKE) / 0.4, 0.0, 1.0)
        img = np.maximum(img, stroke)
    return img


def _render_letter(ch: str) -> np.ndarray:
    """Rasterize one letter to a (CELL_H, CELL_W) graded image in [0, 1]."""
    return _render_segments(_ALPHABET_14.get(ch.upper(), set()))


# Precomputed soft masks for scoring which segments are "drawn" in a letter cell.
_SEGMENT_MASKS = np.stack([_render_segments({s}) for s in range(N_SEGMENTS)])  # (14, H, W)


def score_letter_segments(cell: np.ndarray) -> np.ndarray:
    """Score each of the 14 segments against a (CELL_H, CELL_W) soft letter cell.

    Score = mean intensity under the segment mask, normalized by mask mass.
    Higher = that stroke is more present in the reconstruction.
    """
    cell = np.asarray(cell, dtype=np.float32)
    cell = np.clip(cell, 0.0, None)
    if cell.max() > 0:
        cell = cell / cell.max()
    mass = _SEGMENT_MASKS.reshape(N_SEGMENTS, -1).sum(axis=1) + 1e-9
    scores = (_SEGMENT_MASKS * cell[None, :, :]).reshape(N_SEGMENTS, -1).sum(axis=1) / mass
    return scores.astype(np.float32)


def decode_letter_segments(cell: np.ndarray, relative_thresh: float = 0.75) -> set:
    """Binary ON/OFF segment set for one letter cell.

    A segment is ON if its score is >= relative_thresh * max(scores).
    0.75 matches true Rumelhart-Siple letter sets well on soft Hebbian recons.
    """
    scores = score_letter_segments(cell)
    peak = float(scores.max())
    if peak < 1e-8:
        return set()
    return {s for s, sc in enumerate(scores) if sc >= relative_thresh * peak}


def decode_word_image_segments(word_img: np.ndarray, relative_thresh: float = 0.75):
    """Decode a (CELL_H, 4*CELL_W) soft word image into 4 segment-sets (len-4 list)."""
    word_img = np.asarray(word_img, dtype=np.float32)
    if word_img.ndim == 1:
        word_img = word_img.reshape(IMAGE_SHAPE)
    out = []
    for i in range(N_LETTERS):
        cell = word_img[:, i * CELL_W:(i + 1) * CELL_W]
        out.append(decode_letter_segments(cell, relative_thresh=relative_thresh))
    return out


def render_word_from_segments(seg_sets, binarize: bool = True) -> np.ndarray:
    """Draw a word image from four sets of ON segments (Rumelhart-Siple strokes)."""
    if len(seg_sets) != N_LETTERS:
        raise ValueError(f"Expected {N_LETTERS} segment-sets; got {len(seg_sets)}.")
    img = np.concatenate([_render_segments(s) for s in seg_sets], axis=1)
    if binarize:
        img = (img >= _BINARIZE_THRESH).astype(np.float32)
    return img


def decode_letter_nearest(cell: np.ndarray) -> str:
    """Pick the A–Z letter whose Rumelhart–Siple pattern best matches `cell`.

    Scores segments 0–13 in the soft letter cell, then chooses the glyph that
    maximizes (mean score on its strokes) − (mean score off its strokes).
    Matching whole letters (not independent thresholds) reduces near-miss
    swaps like H↔A from a single spurious segment.
    """
    scores = score_letter_segments(cell)
    best_ch, best = "?", -1e9
    for ch, segs in _ALPHABET_14.items():
        on = np.array([s in segs for s in range(N_SEGMENTS)], dtype=bool)
        on_mean = float(scores[on].mean()) if on.any() else 0.0
        off_mean = float(scores[~on].mean()) if (~on).any() else 0.0
        if on_mean - off_mean > best:
            best, best_ch = on_mean - off_mean, ch
    return best_ch


def decode_word_image_nearest(word_img: np.ndarray) -> str:
    """Decode a soft (CELL_H, 4*CELL_W) word image to a 4-letter string."""
    word_img = np.asarray(word_img, dtype=np.float32)
    if word_img.ndim == 1:
        word_img = word_img.reshape(IMAGE_SHAPE)
    chars = []
    for i in range(N_LETTERS):
        cell = word_img[:, i * CELL_W:(i + 1) * CELL_W]
        chars.append(decode_letter_nearest(cell))
    return "".join(chars)


def soft_recon_to_font(recon_img: np.ndarray, relative_thresh: float = 0.75,
                       nearest_letter: bool = True) -> np.ndarray:
    """Soft pixel recon → hard Rumelhart-Siple font.

    nearest_letter=True (default): pick the closest A–Z glyph per cell.
    nearest_letter=False: independent per-segment threshold (legacy).
    """
    if nearest_letter:
        word = decode_word_image_nearest(recon_img)
        return render_word_image(word, binarize=True)
    segs = decode_word_image_segments(recon_img, relative_thresh=relative_thresh)
    return render_word_from_segments(segs, binarize=True)


def render_soft_segments_as_font(recon_56: np.ndarray, temperature: float = 0.12) -> np.ndarray:
    """MNIST-style readable reconstruction: paint the 56-d recon as a word image.

    For each letter slot, score A–Z against the 14 reconstructed lines, then
    draw a blend of those glyphs (softmax over match scores). Bright, sharp
    letters = the model is sure; a mushy mix = it is torn between letters.
    """
    v = np.maximum(np.asarray(recon_56, dtype=np.float32).ravel(), 0.0)
    if v.size != INPUT_DIM:
        raise ValueError(f"Expected length-{INPUT_DIM} segment vector; got {v.size}.")
    tau = max(float(temperature), 1e-3)
    cells = []
    for i in range(N_LETTERS):
        scores = v[i * N_SEGMENTS:(i + 1) * N_SEGMENTS]
        logits = np.empty(26, dtype=np.float32)
        for j in range(26):
            on = _LETTER_MATRIX[j] > 0.5
            logits[j] = float(scores[on].mean() - scores[~on].mean())
        z = (logits - logits.max()) / tau
        w = np.exp(z)
        w /= w.sum() + 1e-12
        cell = np.zeros((CELL_H, CELL_W), dtype=np.float32)
        for j in range(26):
            if w[j] < 0.02:
                continue
            cell += w[j] * _render_letter(chr(ord("A") + j))
        cells.append(np.clip(cell, 0.0, 1.0))
    return np.concatenate(cells, axis=1)


def soft_segments_to_font(recon_56: np.ndarray, relative_thresh: float = 0.75,
                          nearest_letter: bool = True) -> np.ndarray:
    """Soft 56-dim segment recon → hard Rumelhart-Siple font.

    Letter identity is scored in WordKit order (same 56-d code as Area 0).
    The chosen letters are then drawn with the geometric font.
    """
    v = np.asarray(recon_56, dtype=np.float32).ravel()
    if v.size != INPUT_DIM:
        raise ValueError(f"Expected length-{INPUT_DIM} segment vector; got {v.size}.")
    v = np.maximum(v, 0.0)
    if nearest_letter:
        return render_word_image(decode_word_from_segments(v), binarize=True)
    seg_sets = []
    for i in range(N_LETTERS):
        scores = v[i * N_SEGMENTS:(i + 1) * N_SEGMENTS]
        peak = float(scores.max())
        if peak < 1e-8:
            seg_sets.append(set())
        else:
            seg_sets.append({s for s, sc in enumerate(scores) if sc >= relative_thresh * peak})
    return render_word_from_segments(seg_sets, binarize=True)


def render_word_image(word: str, binarize: bool = False) -> np.ndarray:
    """Render a four-letter word as a (CELL_H, 4*CELL_W) image in [0, 1]."""
    if len(word) != N_LETTERS:
        raise ValueError(f"Expected a {N_LETTERS}-letter word; got {word!r}.")
    img = np.concatenate([_render_letter(c) for c in word], axis=1)
    if binarize:
        img = (img >= _BINARIZE_THRESH).astype(np.float32)
    return img


def encode_word_image(word: str) -> np.ndarray:
    """Flatten the rendered word image to a 1-D binary vector (row-major)."""
    return render_word_image(word, binarize=True).reshape(-1).astype(np.float32)


def encode_words_image(words) -> np.ndarray:
    """Encode a list of words into an (N, IMAGE_DIM) array of rendered images."""
    return np.stack([encode_word_image(w) for w in words]).astype(np.float32)


def load_lexicon(path: str = "lexicon_characteristics.csv", encoding: str = "segments"):
    """Load the four-letter-word lexicon.

    encoding
        "segments" — Rumelhart–Siple stroke features, X shape (N, 56).
        "image"    — rendered 20×40 pixel canvas, X shape (N, 800).

    Returns a dict with:
        words           — list[str]           length N
        X               — (N, D) float32      model input
        X_segments      — (N, 56) float32     canonical 14×4 code (always)
        encoding        — str
        frequency       — (N,) float32
        ONsize          — (N,) float32
        concreteness    — (N,) float32
    """
    if encoding not in ("image", "segments"):
        raise ValueError(f"encoding must be 'image' or 'segments'; got {encoding!r}")
    if not os.path.isabs(path):
        path = os.path.join(os.path.dirname(os.path.abspath(__file__)), path)

    words, freq, onsize, conc = [], [], [], []
    with open(path, newline="") as f:
        for row in csv.DictReader(f):
            w = row["words"].strip()
            if len(w) != N_LETTERS or not w.isalpha():
                continue
            # The Rumelhart-Siple font renders CAPITAL letters, so store and
            # display words in uppercase (letter lookup is case-insensitive).
            words.append(w.upper())
            freq.append(float(row["frequency"]))
            onsize.append(float(row["ONsize"]))
            conc.append(float(row.get("concreteness", 0) or 0))

    X_seg = encode_words(words)
    return {
        "words": words,
        "X": encode_words_image(words) if encoding == "image" else X_seg,
        "X_segments": X_seg,
        "encoding": encoding,
        "frequency": np.asarray(freq, dtype=np.float32),
        "ONsize": np.asarray(onsize, dtype=np.float32),
        "concreteness": np.asarray(conc, dtype=np.float32),
    }


def frequency_weights(frequency, floor: float = 0.0) -> np.ndarray:
    """Turn raw frequencies into a normalized sampling distribution.

    floor > 0 adds a uniform baseline so that even zero-frequency words have a
    small chance of being shown (set floor=0 to sample strictly by frequency).
    """
    w = np.asarray(frequency, dtype=np.float64).copy()
    w = np.clip(w, 0.0, None)
    if floor > 0.0:
        w = w + floor * w.max()
    total = w.sum()
    if total <= 0.0:
        return np.full(len(w), 1.0 / len(w))
    return w / total


def sample_by_frequency(n_samples, frequency, rng=None, floor: float = 0.0):
    """Draw `n_samples` word indices with probability proportional to frequency.

    Sampling is with replacement, so high-frequency words recur more often —
    this is the language analog of MNIST's uniform per-class sampling.
    """
    if rng is None:
        rng = np.random.default_rng()
    p = frequency_weights(frequency, floor=floor)
    return rng.choice(len(p), size=int(n_samples), replace=True, p=p)
