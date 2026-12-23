"""Prediction and explanations for the authors' Heart-ViT model.

Put this file in the Heartbeat folder (next to run_eval.py).

What it adds on top of the authors' code
  * Normalizer       plain clinical numbers (age 32 ...) -> the normalised values the model expects
  * predict_patient  one CHD score per patient (average over the patient's images, like the authors)
  * grad_cam         heatmap of the image regions that pushed the CHD score up
  * shapley_clinical exact SHAP values of the 4 clinical fields (16 combinations)
"""
import itertools
import math
import os

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F

from dataloader.transforms import transform_val
from models.heart_vit import HeartViT

VIEW_INDEX = {"3VT": 0, "4C": 1, "RVOT": 2, "LVOT": 3}
FIELDS = ["maternal_age", "gestational_age_wk", "three_vessels", "growth_percentile"]

# fold: (view_embedding_dim, adanorm_layers, heads, decision threshold)
# copied from scripts/test/2T/heart-vit.sh; a patient is "at risk" when score > threshold
FOLD_CONFIG = {
    1: (8, 2, 2, 0.44),
    2: (16, 3, 3, 0.03),
    3: (16, 3, 3, 0.47),
    4: (16, 2, 2, 0.33),
}


def view_of(filename):
    """'P0163.4C.01.png' -> '4C'  (None when the name carries no known view)."""
    parts = os.path.basename(str(filename)).split(".")
    return parts[1] if len(parts) > 2 and parts[1] in VIEW_INDEX else None


# --------------------------------------------------------------------------- clinical values
class Normalizer:
    """Turns plain clinical numbers into the normalised values the model was trained on.

    The mapping is learned from the authors' own files (metadata_raw.csv and
    metadata_normalized.csv list the same images), so nothing is guessed.
    """

    def __init__(self, raw_csv, norm_csv):
        raw, nrm = pd.read_csv(raw_csv), pd.read_csv(norm_csv)
        for table in (raw, nrm):
            table["_name"] = table["image"].map(lambda s: os.path.basename(str(s)))
        both = raw.merge(nrm, on="_name", suffixes=("_raw", "_norm"))
        if both.empty:
            raise ValueError("metadata_raw.csv and metadata_normalized.csv share no images")

        self.maps, self.report = {}, {}
        for field in FIELDS:
            pairs = both[[field + "_raw", field + "_norm"]].astype(float).drop_duplicates()
            x, y = pairs.iloc[:, 0].to_numpy(), pairs.iloc[:, 1].to_numpy()
            if len(np.unique(x)) < 2:
                self.maps[field] = ("const", float(y.mean()))
                self.report[field] = "constant in this data"
                continue
            a, b = np.polyfit(x, y, 1)
            err = float(np.abs(a * x + b - y).max())
            if err < 1e-3:
                self.maps[field] = ("linear", float(a), float(b))
                self.report[field] = (f"linear: normalised = {a:.5f} x raw + {b:.5f} "
                                      f"(max error {err:.1e})")
            else:
                grouped = pd.DataFrame({"x": x, "y": y}).groupby("x")["y"].mean().sort_index()
                self.maps[field] = ("table", grouped.index.to_numpy(), grouped.to_numpy())
                self.report[field] = f"not linear: lookup over {len(grouped)} observed values"

    def transform(self, raw_values):
        """4 plain numbers (FIELDS order) or a (k, 4) array -> normalised float32 array."""
        arr = np.atleast_2d(np.asarray(raw_values, dtype=float))
        out = np.zeros_like(arr)
        for j, field in enumerate(FIELDS):
            kind, *params = self.maps[field]
            if kind == "const":
                out[:, j] = params[0]
            elif kind == "linear":
                out[:, j] = params[0] * arr[:, j] + params[1]
            else:
                out[:, j] = np.interp(arr[:, j], params[0], params[1])
        out = out.astype(np.float32)
        return out if np.ndim(raw_values) > 1 else out[0]


def reference_patients(raw_csv, k, seed=0):
    """Plain-number reference patients for SHAP.

    k = 1: a typical patient (the median of every field). k > 1: k random real patients.
    """
    raw = pd.read_csv(raw_csv)
    raw["_code"] = raw["image"].map(lambda s: os.path.basename(str(s)).split(".")[0])
    per_patient = raw.drop_duplicates("_code")[FIELDS].astype(float)
    if k == 1:
        return per_patient.median().to_numpy()[None, :]
    return per_patient.sample(n=min(k, len(per_patient)), random_state=seed).to_numpy()


# --------------------------------------------------------------------------- model
def load_model(root, fold, device="cpu"):
    """Load one of the authors' 2T Heart-ViT checkpoints. Returns (model, threshold)."""
    dim, layers, heads, threshold = FOLD_CONFIG[fold]
    model = HeartViT(2, view_embedding_dim=dim, adanorm_layers=layers,
                     adanorm_attention_heads=heads, dropout=0.0, metadata_values=4,
                     pretrained=False)  # the checkpoint holds every weight
    ckpt = os.path.join(root, "checkpoints", "2T", "heart-vit", f"heart-vit_fold_{fold}.pth")
    model.load_state_dict(torch.load(ckpt, map_location=device, weights_only=True))
    model.to(device).eval()
    for p in model.parameters():
        p.requires_grad_(False)
    return model, threshold


def to_tensor(pil_images):
    """PIL images -> normalised (n, 3, 224, 224) tensor, exactly like the authors' loader."""
    return torch.stack([transform_val(np.array(im.convert("RGB"))) for im in pil_images])


def encode_plain(model, images):
    """The 12 ordinary ViT layers. They do not depend on the clinical values."""
    bb = model.backbone
    x = bb._process_input(images)
    x = torch.cat([bb.class_token.expand(x.shape[0], -1, -1), x], dim=1)
    x = bb.encoder.dropout(x + bb.encoder.pos_embedding)
    return bb.encoder.layers(x)


def conditioned_logits(model, x_pre, views, meta):
    """The clinical-conditioned layers + classifier. meta: (n, 4), one row per image."""
    proj = model.metadata_projection(torch.cat((views.unsqueeze(1), meta), dim=1))
    x = x_pre
    for block in model.backbone.encoder.adanorm_layers:
        x = block(x, proj)
    return model.backbone.heads(model.backbone.encoder.ln(x)[:, 0])


def predict_patient(model, images, views, meta_row):
    """Score every image, then average to one CHD score for the patient (authors' rule)."""
    with torch.no_grad():
        x_pre = encode_plain(model, images)
        meta = meta_row.unsqueeze(0).repeat(len(images), 1)
        probs = F.softmax(conditioned_logits(model, x_pre, views, meta), dim=1)[:, 1]
    return {"per_image": probs.numpy(), "patient": float(probs.mean()), "x_pre": x_pre}


# --------------------------------------------------------------------------- explanations
def grad_cam(model, x_pre, views, meta_row):
    """Grad-CAM for the ViT: one 224x224 map (values 0..1) per image.

    Uses the 14x14 patch tokens at the last clinical-conditioned layer
    (the layer-norm before its attention) and the gradient of the CHD logit.
    """
    block = model.backbone.encoder.adanorm_layers[-1]
    store = {}

    def hook(_module, _inputs, output):
        output = output.detach().requires_grad_(True)
        store["act"] = output
        return output

    handle = block.ln_1.register_forward_hook(hook)
    try:
        with torch.enable_grad():
            meta = meta_row.unsqueeze(0).repeat(len(x_pre), 1)
            logits = conditioned_logits(model, x_pre, views, meta)
            score = (logits[:, 1] - logits[:, 0]).sum()
            grads = torch.autograd.grad(score, store["act"])[0]
    finally:
        handle.remove()

    act = store["act"].detach()
    weights = grads[:, 1:, :].mean(dim=1, keepdim=True)          # importance of each channel
    cam = F.relu((weights * act[:, 1:, :]).sum(-1))              # n x 196
    side = int(math.sqrt(cam.shape[1]))
    cam = cam.reshape(-1, 1, side, side)
    cam = F.interpolate(cam, size=(224, 224), mode="bilinear", align_corners=False)[:, 0]
    flat = cam.flatten(1)
    lo, hi = flat.min(1)[0], flat.max(1)[0]
    return ((cam - lo[:, None, None]) / (hi - lo + 1e-8)[:, None, None]).numpy()


def overlay(pil_image, cam, alpha=0.45):
    """Heatmap on top of the image -> RGB float array in 0..1."""
    import matplotlib
    base = np.asarray(pil_image.convert("RGB").resize((224, 224)), dtype=float) / 255.0
    heat = matplotlib.colormaps["jet"](cam)[..., :3]
    return np.clip((1 - alpha) * base + alpha * heat, 0, 1)


def shapley_clinical(model, x_pre, views, meta_row, background):
    """Exact Shapley (SHAP) values of the 4 clinical fields for the patient's CHD score.

    meta_row:   (4,) normalised values of this patient
    background: (K, 4) normalised reference patients ("what a usual patient looks like")
    A field outside the combination takes the reference patient's value.
    Returns (values, base_value, full_value) with  sum(values) = full_value - base_value.
    """
    d, n, k = len(FIELDS), len(x_pre), len(background)
    combos = list(itertools.product([0, 1], repeat=d))
    rows = []
    for combo in combos:
        mask = torch.tensor(combo, dtype=torch.bool)
        r = background.clone()
        r[:, mask] = meta_row[mask]
        rows.append(r)
    rows = torch.cat(rows, 0)                                     # (16 * K, 4)
    uniq, inverse = torch.unique(rows, dim=0, return_inverse=True)  # identical rows run once

    scores = torch.zeros(len(uniq))
    step = max(1, 64 // n)
    with torch.no_grad():
        for s in range(0, len(uniq), step):
            chunk = uniq[s:s + step]
            m = len(chunk)
            logits = conditioned_logits(model, x_pre.repeat(m, 1, 1), views.repeat(m),
                                        chunk.repeat_interleave(n, dim=0))
            scores[s:s + m] = F.softmax(logits, dim=1)[:, 1].reshape(m, n).mean(1)

    value = scores[inverse].reshape(len(combos), k).mean(1)       # one number per combination
    index = {c: i for i, c in enumerate(combos)}
    phi = np.zeros(d)
    for i in range(d):
        for combo in combos:
            if combo[i]:
                continue
            size = sum(combo)
            weight = math.factorial(size) * math.factorial(d - size - 1) / math.factorial(d)
            with_i = list(combo)
            with_i[i] = 1
            phi[i] += weight * float(value[index[tuple(with_i)]] - value[index[combo]])
    return phi, float(value[index[(0,) * d]]), float(value[index[(1,) * d]])
