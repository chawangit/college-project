"""Our own model: ResNet18 (transfer learning) + clinical information -> fetal cardiac risk.

Put this file in the Heartbeat folder (next to run_eval.py).  It is used by
    train_cnn.py        (trains and evaluates the model)
    app_heartvit.py     (dashboard: prediction, Grad-CAM, SHAP)

How it works (simple version)
  1. Image preparation (OpenCV): grey scale -> contrast boost (CLAHE) -> 224 x 224 -> ImageNet scaling.
  2. ResNet18 trained on ImageNet turns every image into 512 numbers ("image features").
     This part is frozen (transfer learning).
  3. A small network (the "fusion head") reads  image features + view name + 4 clinical values
     and gives a CHD score for every image.  The patient score is the average over the images.
  4. Five heads (one per cross-validation fold) are averaged.  Patient is "at risk" when the
     score is above the decision threshold found during cross-validation.
  5. Explanations: Grad-CAM (image regions) and exact SHAP values (the 4 clinical fields).
"""
import glob
import itertools
import json
import math
import os

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F

try:
    import cv2
except ImportError as exc:  # pragma: no cover
    raise ImportError("OpenCV is missing. Run:  pip install opencv-python-headless") from exc

VIEW_INDEX = {"3VT": 0, "4C": 1, "RVOT": 2, "LVOT": 3}
FIELDS = ["maternal_age", "gestational_age_wk", "three_vessels", "growth_percentile"]
# plain value -> model input. Same scaling the authors use (age/45, weeks/38, vessels, growth/99).
SCALE = np.array([45.0, 38.0, 1.0, 99.0], dtype=np.float32)
CLIP = {"maternal_age": (10, 60), "gestational_age_wk": (10, 45),
        "three_vessels": (0, 1), "growth_percentile": (0, 100)}   # tames the one outlier (345)
MEAN = np.array([0.485, 0.456, 0.406], dtype=np.float32)
STD = np.array([0.229, 0.224, 0.225], dtype=np.float32)
OUT_DIRNAME = "own_model_results"


def view_of(filename):
    parts = os.path.basename(str(filename)).split(".")
    return parts[1] if len(parts) > 2 and parts[1] in VIEW_INDEX else None


def results_dir(root):
    return os.path.join(root, OUT_DIRNAME)


# --------------------------------------------------------------------------- data
def clinical_to_input(raw_values):
    """Plain numbers (age 32, weeks 21, vessels 1, growth 50) -> model input. (4,) or (k, 4)."""
    arr = np.atleast_2d(np.asarray(raw_values, dtype=np.float32)).copy()
    for j, field in enumerate(FIELDS):
        arr[:, j] = np.clip(arr[:, j], *CLIP[field])
    out = arr / SCALE
    return out if np.ndim(raw_values) > 1 else out[0]


def load_split(root, split):
    """One row per image of dataset/2T/<split>: path, patient, label (1 = CHD), view, 4 clinical fields."""
    folder = os.path.join(root, "dataset", "2T", split)
    raw = pd.read_csv(os.path.join(folder, "metadata_raw.csv"))
    index = {os.path.basename(p): p for p in glob.glob(os.path.join(folder, "*", "*", "*.png"))}
    raw["name"] = raw["image"].map(lambda s: os.path.basename(str(s)))
    raw["path"] = raw["name"].map(index)
    raw = raw.dropna(subset=["path"]).reset_index(drop=True)
    raw["patient"] = raw["name"].map(lambda s: s.split(".")[0])
    raw["view"] = raw["name"].map(view_of)
    raw["view_id"] = raw["view"].map(VIEW_INDEX).fillna(1).astype(int)
    raw["label"] = (raw["class"] == "CHD").astype(int)
    return raw[["path", "name", "patient", "label", "view", "view_id"] + FIELDS]


# --------------------------------------------------------------------------- image preparation (OpenCV)
_CLAHE = None


def prepare_image(pil_image):
    """PIL image -> float32 array (3, 224, 224): grey, CLAHE contrast, resize, ImageNet scaling."""
    global _CLAHE
    if _CLAHE is None:
        _CLAHE = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))
    grey = np.asarray(pil_image.convert("L"), dtype=np.uint8)
    grey = _CLAHE.apply(grey)
    grey = cv2.resize(grey, (224, 224), interpolation=cv2.INTER_AREA)
    rgb = np.repeat(grey[..., None].astype(np.float32) / 255.0, 3, axis=2)
    return ((rgb - MEAN) / STD).transpose(2, 0, 1).astype(np.float32)


def to_tensor(pil_images):
    return torch.from_numpy(np.stack([prepare_image(im) for im in pil_images]))


# --------------------------------------------------------------------------- networks
def make_backbone(pretrained):
    """ResNet18 without its classifier. Output of forward(): (n, 512, 7, 7)."""
    import torchvision
    weights = torchvision.models.ResNet18_Weights.IMAGENET1K_V1 if pretrained else None
    net = torchvision.models.resnet18(weights=weights)
    body = nn.Sequential(net.conv1, net.bn1, net.relu, net.maxpool,
                         net.layer1, net.layer2, net.layer3, net.layer4)
    return body


class FusionHead(nn.Module):
    """image features (512) + view (4 kinds) + clinical values (4)  ->  2 logits (No CHD, CHD)."""

    def __init__(self, feat_dim=512, hidden=64, dropout=0.3):
        super().__init__()
        self.img = nn.Sequential(nn.Dropout(dropout), nn.Linear(feat_dim, hidden), nn.ReLU())
        self.view = nn.Embedding(4, 8)
        self.clin = nn.Sequential(nn.Linear(4, 16), nn.ReLU())
        self.out = nn.Sequential(nn.Dropout(dropout), nn.Linear(hidden + 8 + 16, 32),
                                 nn.ReLU(), nn.Linear(32, 2))

    def forward(self, feat, view, clin):
        z = torch.cat([self.img(feat), self.view(view), self.clin(clin)], dim=1)
        return self.out(z)


class OwnModel:
    """Frozen backbone + ensemble of fusion heads + decision threshold."""

    def __init__(self, backbone, heads, threshold, info):
        self.backbone, self.heads, self.threshold, self.info = backbone, heads, threshold, info
        for module in [backbone] + heads:
            module.eval()
            for p in module.parameters():
                p.requires_grad_(False)

    def prob(self, feat, view, clin):
        """Mean CHD probability of the heads. feat (n,512), view (n,), clin (n,4) -> (n,)"""
        return torch.stack([F.softmax(h(feat, view, clin), 1)[:, 1] for h in self.heads]).mean(0)


def load_own(root, device="cpu"):
    """Load own_model_results/backbone.pt + heads.pt. Raises FileNotFoundError if not trained yet."""
    folder = results_dir(root)
    heads_path, bb_path = os.path.join(folder, "heads.pt"), os.path.join(folder, "backbone.pt")
    if not (os.path.exists(heads_path) and os.path.exists(bb_path)):
        raise FileNotFoundError("Own model is not trained yet. Run:  python train_cnn.py")
    pack = torch.load(heads_path, map_location=device, weights_only=False)
    backbone = make_backbone(pretrained=False)
    backbone.load_state_dict(torch.load(bb_path, map_location=device, weights_only=True))
    heads = []
    for state in pack["states"]:
        head = FusionHead()
        head.load_state_dict(state)
        heads.append(head)
    return OwnModel(backbone, heads, float(pack["threshold"]), pack)


def extract_features(backbone, images, batch=32):
    """(n, 3, 224, 224) -> (n, 512) pooled ResNet18 features (no gradients)."""
    out = []
    with torch.no_grad():
        for s in range(0, len(images), batch):
            out.append(backbone(images[s:s + batch]).mean(dim=(2, 3)))
    return torch.cat(out)


# --------------------------------------------------------------------------- prediction
def predict_patient(model, images, views, clin_row):
    """One CHD score per patient = average of the image scores (same rule as Heart-ViT).

    images (n,3,224,224) tensor, views (n,) long, clin_row (4,) model-input values.
    """
    feats = extract_features(model.backbone, images)
    clin = clin_row.unsqueeze(0).repeat(len(images), 1)
    with torch.no_grad():
        probs = model.prob(feats, views, clin)
    return {"per_image": probs.numpy(), "patient": float(probs.mean()), "feats": feats}


def grad_cam(model, images, views, clin_row):
    """Grad-CAM on the last ResNet block (7 x 7 grid). One 224 x 224 map (0..1) per image."""
    clin = clin_row.unsqueeze(0).repeat(len(images), 1)
    with torch.enable_grad():
        fmap = model.backbone(images).detach().requires_grad_(True)       # (n, 512, 7, 7)
        feat = fmap.mean(dim=(2, 3))
        score = 0
        for h in model.heads:
            logits = h(feat, views, clin)
            score = score + (logits[:, 1] - logits[:, 0])
        grads = torch.autograd.grad(score.sum(), fmap)[0]
    weights = grads.mean(dim=(2, 3), keepdim=True)
    cam = F.relu((weights * fmap).sum(1, keepdim=True))
    cam = F.interpolate(cam, size=(224, 224), mode="bilinear", align_corners=False)[:, 0]
    flat = cam.flatten(1)
    lo, hi = flat.min(1)[0], flat.max(1)[0]
    return ((cam - lo[:, None, None]) / (hi - lo + 1e-8)[:, None, None]).detach().numpy()


def shapley_clinical(model, feats, views, clin_row, background):
    """Exact Shapley (SHAP) values of the 4 clinical fields for the patient's CHD score.

    background: (K, 4) model-input values of reference patients. A field outside the
    combination takes the reference patient's value. Returns (values, base, full).
    """
    d, n, k = len(FIELDS), len(feats), len(background)
    combos = list(itertools.product([0, 1], repeat=d))
    rows = []
    for combo in combos:
        mask = torch.tensor(combo, dtype=torch.bool)
        r = background.clone()
        r[:, mask] = clin_row[mask]
        rows.append(r)
    rows = torch.cat(rows, 0)                                        # (16 * K, 4)
    scores = torch.zeros(len(rows))
    with torch.no_grad():
        for i, row in enumerate(rows):
            scores[i] = model.prob(feats, views, row.unsqueeze(0).repeat(n, 1)).mean()
    value = scores.reshape(len(combos), k).mean(1)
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


def load_json(root, name):
    path = os.path.join(results_dir(root), name)
    if not os.path.exists(path):
        return None
    with open(path, encoding="utf-8") as fh:
        return json.load(fh)
