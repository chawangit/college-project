"""Streamlit dashboard: Heart-ViT prediction + Grad-CAM + SHAP.

Put this file in the Heartbeat folder (next to run_eval.py) and run:
    streamlit run app_heartvit.py
"""
import glob
import io
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import altair as alt
import pandas as pd
import streamlit as st
import torch
from PIL import Image, ImageDraw

import heartvit_explain as hx

try:                                   # our own model needs OpenCV; the page still works without it
    import own_model as om
    OM_ERROR = None
except Exception as exc:               # pragma: no cover
    om, OM_ERROR = None, str(exc)

ROOT = os.path.dirname(os.path.abspath(__file__))
DATA = os.path.join(ROOT, "dataset", "2T")
CV = os.path.join(DATA, "cross_val")
TEST = os.path.join(DATA, "test")

st.set_page_config(page_title="Fetal Cardiac Risk", page_icon="\U0001FAC0", layout="wide")

import base64
import math

CSS = """
@import url('https://fonts.googleapis.com/css2?family=Fraunces:opsz,wght@9..144,500;9..144,650&family=Public+Sans:wght@400;500;600&display=swap');
:root{--ink:#0F2230;--teal:#17808A;--rose:#E4566F;--mint:#55C7A0;--muted:#5C6F7B;--line:#D5DEE2;--panel:#F1F5F6;}
.stApp{font-family:'Public Sans','Segoe UI',system-ui,sans-serif;color:var(--ink);}
.block-container{padding-top:2.4rem;max-width:1180px;}
h1,h2,h3,h4,.serif{font-family:'Fraunces',Georgia,serif !important;font-weight:600 !important;letter-spacing:-.01em;color:var(--ink);}
[data-testid="stSidebar"]{background:#EEF3F4;border-right:1px solid var(--line);}
[data-testid="stSidebar"] h2{font-size:1.1rem !important;margin-top:.6rem;}
button[data-baseweb="tab"]{font-weight:500;color:var(--muted);}
button[data-baseweb="tab"][aria-selected="true"]{color:var(--ink);}
div[data-baseweb="tab-highlight"]{background:var(--teal) !important;}
button[kind="primary"]{background:var(--teal);border:0;border-radius:8px;font-weight:600;padding:.5rem 1.3rem;}
button[kind="primary"]:hover{background:#126872;}
[data-testid="stExpander"] details{border:1px solid var(--line);border-radius:10px;background:#fff;}
.hero{display:flex;align-items:center;justify-content:space-between;gap:28px;padding:4px 0 22px;border-bottom:1px solid var(--line);margin-bottom:18px;}
.hero-title{font-family:'Fraunces',Georgia,serif;font-weight:600;font-size:2.55rem;line-height:1.08;margin:0 0 12px;max-width:15em;color:var(--ink);}
.hero-sub{max-width:34em;color:var(--muted);font-size:1.02rem;line-height:1.55;margin:0 0 16px;}
.hero-steps{display:flex;flex-wrap:wrap;gap:8px 26px;list-style:none;padding:0;margin:0;counter-reset:s;}
.hero-steps li{counter-increment:s;font-size:.92rem;color:var(--ink);}
.hero-steps li::before{content:counter(s);font-family:'Fraunces',Georgia,serif;font-size:1.15rem;color:var(--teal);margin-right:8px;}
.hero-fan{width:250px;flex:none;}
.sec-title{font-family:'Fraunces',Georgia,serif;font-weight:600;font-size:1.35rem;color:var(--ink);margin:6px 0 2px;}
.sec-sub{color:var(--muted);font-size:.9rem;margin:0 0 10px;line-height:1.5;}
.record{display:grid;grid-template-columns:repeat(4,1fr);border-top:1px solid var(--line);margin:8px 0 18px;}
.rec{padding:12px 14px 12px 0;border-bottom:1px solid var(--line);}
.rec .l{font-size:.78rem;color:var(--muted);}
.rec .v{font-size:1.15rem;font-weight:600;color:var(--ink);line-height:1.3;margin:2px 0;}
.rec .n{font-size:.76rem;color:var(--muted);}
.rec .n.ok{color:var(--teal);}
.rec .n.edit{color:#B5701C;}
.verdict{display:flex;align-items:center;justify-content:space-between;flex-wrap:wrap;gap:20px 30px;background:var(--ink);border-radius:18px;padding:26px 32px;margin:4px 0 10px;color:#fff;}
.verdict-text{flex:1 1 300px;}
.verdict-label{font-size:.88rem;color:#9FB6C4;}
.verdict-word{font-family:'Fraunces',Georgia,serif;font-weight:650;font-size:3.4rem;line-height:1.05;margin:2px 0 8px;}
.verdict-line{font-size:1rem;color:#E4EDF2;}
.verdict-note{font-size:.9rem;color:#9FB6C4;margin-top:6px;max-width:32em;line-height:1.5;}
.gauge{position:relative;width:min(100%,320px);flex:none;}
.gauge img{width:100%;display:block;}
.gauge-num{position:absolute;left:0;right:0;bottom:15%;text-align:center;font-family:'Fraunces',Georgia,serif;font-size:2.5rem;line-height:1;color:#fff;}
.gauge-cap{position:absolute;left:0;right:0;bottom:3%;text-align:center;font-size:.72rem;color:#9FB6C4;}
.legend-bar{height:9px;width:280px;max-width:100%;border-radius:5px;background:linear-gradient(90deg,#0F2230,#3B0F70,#8C2981,#DE4968,#FE9F6D,#FCFDBF);margin:6px 0 2px;}
.legend-ends{width:280px;max-width:100%;display:flex;justify-content:space-between;font-size:.75rem;color:var(--muted);}
@media (max-width:760px){.hero{flex-direction:column;align-items:flex-start;}.hero-title{font-size:2rem;}.record{grid-template-columns:repeat(2,1fr);}.verdict-word{font-size:2.6rem;}}
"""


def _b64(svg):
    return "data:image/svg+xml;base64," + base64.b64encode(svg.encode()).decode()


def fan_svg():
    cx, cy, radius, half = 120, 8, 170, 42

    def pt(r, deg):
        t = math.radians(deg)
        return cx + r * math.sin(t), cy + r * math.cos(t)

    xl, yl = pt(radius, -half)
    xr, yr = pt(radius, half)
    parts = ['<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 240 190">',
             '<defs><radialGradient id="g" cx="120" cy="8" r="175" gradientUnits="userSpaceOnUse">'
             '<stop offset="0" stop-color="#17808A" stop-opacity=".22"/>'
             '<stop offset="1" stop-color="#17808A" stop-opacity="0"/></radialGradient></defs>',
             f'<path d="M{cx},{cy} L{xl:.1f},{yl:.1f} A{radius},{radius} 0 0 0 {xr:.1f},{yr:.1f} Z" fill="url(#g)"/>']
    for deg in (-42, -21, 0, 21, 42):
        x, y = pt(radius, deg)
        parts.append(f'<line x1="{cx}" y1="{cy}" x2="{x:.1f}" y2="{y:.1f}" stroke="#17808A" stroke-opacity=".4"/>')
    for r, op in ((45, .55), (85, .45), (125, .35), (170, .7)):
        x1, y1 = pt(r, -half)
        x2, y2 = pt(r, half)
        parts.append(f'<path d="M{x1:.1f},{y1:.1f} A{r},{r} 0 0 0 {x2:.1f},{y2:.1f}" fill="none" '
                     f'stroke="#17808A" stroke-opacity="{op}" stroke-width="1.2"/>')
    parts.append("</svg>")
    return _b64("".join(parts))


def gauge_svg(score, threshold, color):
    s = float(np.clip(score, 0, 1))
    v = max(s * 100, 1.2)

    def p(frac, r):
        a = math.pi * frac
        return 110 - r * math.cos(a), 112 - r * math.sin(a)

    x1, y1 = p(threshold, 72)
    x2, y2 = p(threshold, 104)
    arc = "M22,112 A88,88 0 0 1 198,112"
    svg = (
        '<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 220 130">'
        f"<style>.f{{stroke-dasharray:{v:.1f} 100;animation:d 1s ease-out}}"
        f"@keyframes d{{from{{stroke-dasharray:0 100}}to{{stroke-dasharray:{v:.1f} 100}}}}"
        "@media (prefers-reduced-motion:reduce){.f{animation:none}}</style>"
        f'<path d="{arc}" pathLength="100" fill="none" stroke="#2A4153" stroke-width="14" stroke-linecap="round"/>'
        f'<path class="f" d="{arc}" pathLength="100" fill="none" stroke="{color}" stroke-width="14" stroke-linecap="round"/>'
        f'<line x1="{x1:.1f}" y1="{y1:.1f}" x2="{x2:.1f}" y2="{y2:.1f}" stroke="#fff" stroke-width="3"/>'
        '<text x="22" y="128" font-family="sans-serif" font-size="10" fill="#8FA6B4" text-anchor="middle">0</text>'
        '<text x="198" y="128" font-family="sans-serif" font-size="10" fill="#8FA6B4" text-anchor="middle">1</text>'
        "</svg>")
    return _b64(svg)


def heat_overlay(pil_image, cam, strength=0.78):
    """Magma heat that fades to the plain image where the model paid little attention."""
    base = np.asarray(pil_image.convert("RGB").resize((224, 224)), dtype=float) / 255.0
    heat = matplotlib.colormaps["magma"](cam)[..., :3]
    w = np.clip(cam, 0, 1)[..., None] ** 1.3 * strength
    return np.clip((1 - w) * base + w * heat, 0, 1)


def section(title, sub=""):
    st.markdown(f'<div class="sec-title">{title}</div>'
                + (f'<div class="sec-sub">{sub}</div>' if sub else ""), unsafe_allow_html=True)


def record_item(label, value, note="", kind=""):
    return (f'<div class="rec"><div class="l">{label}</div><div class="v">{value}</div>'
            f'<div class="n {kind}">{note}</div></div>')


st.markdown("<style>" + CSS + "</style>", unsafe_allow_html=True)
st.markdown(
    f"""<div class="hero"><div>
<h1 class="hero-title">Explainable prenatal cardiac risk prediction</h1>
<p class="hero-sub">The model reads fetal heart ultrasound views and four clinical values, then shows where it looked and which clinical values mattered.</p>
<ol class="hero-steps"><li>Choose the patient's images</li><li>Check the clinical values</li><li>Predict and explain</li></ol>
</div><img class="hero-fan" src="{fan_svg()}" alt=""/></div>""", unsafe_allow_html=True)
st.caption("Student research prototype on the Heartbeat dataset and the Heart-ViT model "
           "(Rodriguez et al., 2026). Not a medical diagnosis.")

if not os.path.isdir(TEST):
    st.error(f"Dataset not found at {DATA}. Keep this file inside the Heartbeat folder.")
    st.stop()


@st.cache_resource(show_spinner="Loading the Heart-ViT checkpoint...")
def get_model(fold):
    return hx.load_model(ROOT, fold)


@st.cache_resource(show_spinner=False)
def get_normalizer():
    return hx.Normalizer(os.path.join(CV, "metadata_raw.csv"),
                         os.path.join(CV, "metadata_normalized.csv"))


@st.cache_resource(show_spinner="Loading our trained model...")
def get_own():
    return om.load_own(ROOT)


def _counts(y, sc, thr):
    y, sc = np.asarray(y), np.asarray(sc)
    pred = sc > thr
    return (int((pred & (y == 1)).sum()), int((~pred & (y == 0)).sum()),
            int((pred & (y == 0)).sum()), int((~pred & (y == 1)).sum()))      # tp tn fp fn


@st.cache_data(show_spinner=False)
def own_thresholds():
    """Balanced threshold (best F1, from training) and screening threshold (catch >= 80% of CHD
    in cross-validation). Both come from cross-validation only, never from the test set."""
    path = os.path.join(om.results_dir(ROOT), "cv_predictions.csv")
    metrics = om.load_json(ROOT, "metrics.json")
    if not os.path.exists(path) or metrics is None:
        return None
    cv = pd.read_csv(path)
    u = np.unique(cv["score"].to_numpy())
    cand = (u[:-1] + u[1:]) / 2 if len(u) > 1 else u
    ok = [t for t in cand if _counts(cv["label"], cv["score"], t)[0] /
          max(1, int((cv["label"] == 1).sum())) >= 0.80]
    return {"balanced": float(metrics["threshold"]), "screening": float(max(ok)) if ok else None}


OWN_READY = om is not None and os.path.exists(os.path.join(om.results_dir(ROOT), "heads.pt"))


@st.cache_data(show_spinner=False)
def test_patients():
    raw = pd.read_csv(os.path.join(TEST, "metadata_raw.csv"))
    raw["code"] = raw["image"].map(lambda s: os.path.basename(str(s)).split(".")[0])
    return raw.drop_duplicates("code")[["code", "class"] + hx.FIELDS].reset_index(drop=True)


@st.cache_data(show_spinner=False)
def training_ranges():
    """Age and gestational-age ranges seen in training (second-trimester cross-validation set)."""
    raw = pd.read_csv(os.path.join(CV, "metadata_raw.csv"))
    raw["code"] = raw["image"].map(lambda s: os.path.basename(str(s)).split(".")[0])
    per_patient = raw.drop_duplicates("code")
    return {f: (float(per_patient[f].min()), float(per_patient[f].max()))
            for f in ("maternal_age", "gestational_age_wk")}


@st.cache_data(show_spinner=False)
def patient_registry():
    """Every patient of the Heartbeat 2T data: clinical values, label, source, image count, views."""
    frames = []
    for split_name, folder in [("Held-out test set", TEST),
                               ("Cross-validation (training) set", CV)]:
        path = os.path.join(folder, "metadata_raw.csv")
        if not os.path.exists(path):
            continue
        raw = pd.read_csv(path)
        raw["code"] = raw["image"].map(lambda s: os.path.basename(str(s)).split(".")[0])
        raw["view"] = raw["image"].map(hx.view_of)
        grouped = raw.groupby("code")
        info = grouped[["class"] + hx.FIELDS].first()
        info["n_images"] = grouped.size()
        info["views"] = grouped["view"].apply(
            lambda v: ", ".join(f"{k} x{c}" for k, c in v.value_counts().items()))
        info["split"] = split_name
        frames.append(info)
    registry = pd.concat(frames)
    return registry[~registry.index.duplicated()]


# ------------------------------------------------------------------ sidebar
st.sidebar.header("1. Model")
OWN_NAME, VIT_NAME = "Our model (ResNet18 + clinical)", "Heart-ViT (authors' pretrained)"
model_choice = st.sidebar.radio(
    "Which model?", [OWN_NAME, VIT_NAME], index=0 if OWN_READY else 1,
    help="Our model was trained by us on the Heartbeat data. Heart-ViT is the published model "
         "of the dataset authors, shown for comparison.")
use_own = model_choice == OWN_NAME
fold = 1
thr_mode = "Balanced"
if use_own:
    if not OWN_READY:
        st.sidebar.error("Our model is not trained yet. Run  python train_cnn.py  in the Heartbeat "
                         "folder, then reload this page." + (f" ({OM_ERROR})" if OM_ERROR else ""))
    else:
        st.sidebar.caption("Frozen ResNet18 image features + a small network that also reads the "
                           "heart view and the 4 clinical values. 5 trained heads are averaged.")
        _thr = own_thresholds()
        if _thr and _thr["screening"] is not None:
            thr_mode = st.sidebar.radio(
                "Decision threshold", ["Screening (catch more CHD)", "Balanced (fewer false alarms)"],
                help="Screening is chosen so that at least 80% of CHD patients are caught in "
                     "cross-validation. Balanced maximises F1. Both were chosen without the test set.")
else:
    fold = st.sidebar.selectbox(
        "Checkpoint (cross-validation fold)", [1, 2, 3, 4],
        help="The authors trained 4 separate models. Each has its own decision threshold.")

st.sidebar.header("2. Patient images")
mode = st.sidebar.radio("Patient source",
                        ["Example from the held-out test set", "Upload my own images"])
sources, actual = [], None          # (file name, view, function that opens the image)

if mode.startswith("Example"):
    patients = test_patients()
    group = st.sidebar.radio("Show", ["CHD patients", "No-CHD patients"], horizontal=True)
    cls = "CHD" if group.startswith("CHD") else "No_CHD"
    subset = patients[patients["class"] == cls]
    code = st.sidebar.selectbox("Patient code", subset["code"].tolist())
    row = subset[subset["code"] == code].iloc[0]
    paths = sorted(glob.glob(os.path.join(TEST, cls, code, "*.png")),
                   key=lambda p: (hx.VIEW_INDEX.get(hx.view_of(p), 9), p))
    sources = [(os.path.basename(p), hx.view_of(p), lambda p=p: Image.open(p)) for p in paths]
    defaults = [float(v) for v in row[hx.FIELDS]]
    actual = cls
else:
    code = "upload"
    files = st.sidebar.file_uploader("Fetal heart images (PNG/JPG, up to 30)",
                                     type=["png", "jpg", "jpeg"], accept_multiple_files=True)
    defaults = [32.0, 21.0, 1.0, 50.0]
    # a file called P0163.4C.01.png belongs to patient P0163: look the patient up in the dataset
    codes = sorted({os.path.basename(f.name).split(".")[0] for f in (files or [])})
    registry = patient_registry()
    matched = None
    if len(codes) == 1 and codes[0] in registry.index:
        matched = registry.loc[codes[0]]
        code = codes[0]
        defaults = [float(matched[f]) for f in hx.FIELDS]
        actual = matched["class"]


def clip_int(value, lo, hi):
    return int(np.clip(round(value), lo, hi))


st.sidebar.header("3. Clinical information")
age = st.sidebar.number_input("Maternal age (years)", 15, 55, clip_int(defaults[0], 15, 55),
                              key=f"age_{code}")
weeks = st.sidebar.number_input("Gestational age (weeks)", 10, 42, clip_int(defaults[1], 10, 42),
                                key=f"weeks_{code}")
vessels = st.sidebar.selectbox("Umbilical cord vessels",
                               ["3 vessels (usual)", "2 vessels (single artery)"],
                               index=0 if defaults[2] >= 0.5 else 1, key=f"ves_{code}")
growth = st.sidebar.number_input("Fetal growth percentile", 0, 100, clip_int(defaults[3], 0, 100),
                                 key=f"gp_{code}")
three = 1.0 if vessels.startswith("3") else 0.0

st.sidebar.header("4. Explanation detail")
detail = st.sidebar.select_slider(
    "SHAP reference patients (more = slower)", options=[1, 3, 6], value=1,
    help="1 = compare with a typical patient. 3 or 6 = average over that many real patients.")

# ------------------------------------------------------------------ main page
if not mode.startswith("Example"):
    st.warning("**Demo only.** The model was trained on tightly cropped fetal-heart views "
               "(4C, 3VT, LVOT, RVOT) from one hospital cohort. Results on images from other "
               "machines or other kinds of scan are not reliable and are not a medical assessment.")
    with st.expander("How to prepare your own image (read this first)", expanded=not files):
        st.markdown(
            "1. Use a **fetal echocardiography** image of one standard heart view "
            "(4C, 3VT, LVOT or RVOT). A whole-body, profile or early-pregnancy scan will not work.\n"
            "2. **Crop tightly around the heart** with the sliders below, so the heart fills the "
            "picture and machine text and measurements are cut off.\n"
            "3. Choose the **correct view** for each image.\n"
            "4. Add several images of the same fetus if you have them: the model averages them.\n"
            "5. Enter the real clinical values. The model has only seen gestational ages in the "
            "second trimester (13 to 33 weeks) and mothers aged 20 to 48.")
    card_box = st.container()
    if files and len(files) > 30:
        st.warning("Only the first 30 images are used.")
    for idx, f in enumerate((files or [])[:30]):
        img = Image.open(io.BytesIO(f.getvalue())).convert("RGB")
        w, h = img.size
        with st.expander(f"Image {idx + 1}: {f.name}", expanded=(idx == 0)):
            c1, c2, c3 = st.columns(3)
            guess = hx.view_of(f.name) or "4C"
            view = c3.selectbox("Which heart view is this?", list(hx.VIEW_INDEX),
                                index=list(hx.VIEW_INDEX).index(guess), key=f"view_{idx}_{f.name}")
            x0, x1 = c3.slider("Keep from left to right (%)", 0, 100, (0, 100),
                               key=f"x_{idx}_{f.name}")
            y0, y1 = c3.slider("Keep from top to bottom (%)", 0, 100, (0, 100),
                               key=f"y_{idx}_{f.name}")
            x0, y0 = min(x0, 95), min(y0, 95)
            x1, y1 = max(x1, x0 + 5), max(y1, y0 + 5)           # keep at least 5 % of each side
            box = (int(w * x0 / 100), int(h * y0 / 100), int(w * x1 / 100), int(h * y1 / 100))
            marked = img.copy()
            ImageDraw.Draw(marked).rectangle(box, outline=(255, 0, 0), width=max(2, w // 120))
            crop = img.crop(box)
            c1.image(marked, caption="Your image (red box = part that is kept)", width="stretch")
            c2.image(crop, caption="What the model will see", width="stretch")
            ratio = crop.width / max(crop.height, 1)
            if ratio > 1.8 or ratio < 0.55:
                c2.warning("This crop is very wide or tall. It will be squeezed into a square.")
        sources.append((f.name, view, lambda crop=crop: crop))

if not mode.startswith("Example") and files:
    with card_box:
        section("Patient record", "Filled in from the dataset when the file names match a patient.")
        if matched is not None:
            st.success(f"Patient **{code}** was found in the Heartbeat dataset. The clinical values "
                       "below were filled in from the dataset. You can still edit them in the sidebar.")
            if matched["split"].startswith("Cross"):
                st.warning("This patient is in the cross-validation (training) data, which the "
                           "models learned from, so the result is not an independent test. "
                           "Use a patient from the held-out test set for an unbiased demo.")
        elif len(codes) > 1:
            st.warning("These images belong to different patients (" + ", ".join(codes[:6]) +
                       "). Upload the images of one patient at a time, because the app averages "
                       "all uploaded images into one result.")
        else:
            st.info("This patient is not in the Heartbeat dataset, so the clinical values could not "
                    "be filled in. Enter them in the sidebar.")

        def note_for(field, current, shown):
            if matched is None:
                return "entered by you"
            stored = float(matched[field])
            return "from the dataset" if abs(stored - current) < 1e-9 else f"edited (dataset: {shown(stored)})"

        count = {}
        for _n, v, _o in sources:
            count[v] = count.get(v, 0) + 1
        views_text = ", ".join(f"{v} x{c}" for v, c in
                               sorted(count.items(), key=lambda kv: hx.VIEW_INDEX[kv[0]]))
        pcode = (code if matched is not None
                 else ("several patients" if len(codes) > 1 else "not in dataset"))
        in_data = int(matched["n_images"]) if matched is not None else None

        def kind_of(field, current):
            if matched is None:
                return ""
            return "ok" if abs(float(matched[field]) - current) < 1e-9 else "edit"

        items = [
            record_item("Maternal age", f"{age} years",
                        note_for("maternal_age", age, lambda x: f"{x:.0f}"), kind_of("maternal_age", age)),
            record_item("Gestational age", f"{weeks} weeks",
                        note_for("gestational_age_wk", weeks, lambda x: f"{x:.0f}"),
                        kind_of("gestational_age_wk", weeks)),
            record_item("Umbilical cord vessels", "3 vessels" if three else "2 vessels",
                        note_for("three_vessels", three, lambda x: "3" if x >= 0.5 else "2"),
                        kind_of("three_vessels", three)),
            record_item("Fetal growth percentile", f"{growth}",
                        note_for("growth_percentile", growth, lambda x: f"{x:.0f}"),
                        kind_of("growth_percentile", growth)),
            record_item("Patient code", pcode,
                        matched["split"] if matched is not None else "no dataset record"),
            record_item("Images uploaded", f"{len(sources)}",
                        f"{in_data} in the dataset" if in_data else ""),
            record_item("Views uploaded", views_text or "none", "the model uses all of them"),
            record_item("Dataset label", "hidden until you predict" if matched is not None
                        else "not available", "shown with the result"),
        ]
        st.markdown('<div class="record">' + "".join(items) + "</div>", unsafe_allow_html=True)

st.write(f"**{len(sources)} image(s) selected.** "
         "The model scores every image, then averages them into one score for the patient.")

ranges = training_ranges()
for label, value, key, unit in [("Maternal age", age, "maternal_age", "years"),
                                ("Gestational age", weeks, "gestational_age_wk", "weeks")]:
    lo, hi = ranges[key]
    if not lo <= value <= hi:
        st.warning(f"{label} {value} {unit} is outside the range the model saw in training "
                   f"({lo:.0f} to {hi:.0f} {unit}). The result is unreliable.")

if sources and mode.startswith("Example"):
    with st.expander("Show the selected images"):
        cols = st.columns(6)
        for j, (name, view, opener) in enumerate(sources[:18]):
            cols[j % 6].image(opener(), caption=f"{view} | {name}", width="stretch")

run = st.button("Predict and explain", type="primary",
                disabled=not sources or (use_own and not OWN_READY))

if run:
    pil = [opener() for _name, _view, opener in sources]
    names = [name for name, _view, _opener in sources]
    view_names = [view for _name, view, _opener in sources]
    meta_raw = [age, weeks, three, growth]
    if use_own:
        model = get_own()
        _thr = own_thresholds()
        screening = bool(_thr and _thr["screening"] is not None and thr_mode.startswith("Screening"))
        threshold = _thr["screening"] if screening else model.threshold
        thr_text = "ensemble of 5 heads, " + ("screening threshold" if screening else "balanced threshold")
        grid_text = "7 x 7"
        views = torch.tensor([hx.VIEW_INDEX[v] for v in view_names], dtype=torch.long)
        meta = torch.tensor(om.clinical_to_input(meta_raw), dtype=torch.float32)
        with st.spinner("Preparing and scoring the images..."):
            images = om.to_tensor(pil)
            out = om.predict_patient(model, images, views, meta)
    else:
        model, threshold = get_model(fold)
        thr_text = f"fold {fold}"
        grid_text = "14 x 14"
        nz = get_normalizer()
        views = torch.tensor([hx.VIEW_INDEX[v] for v in view_names], dtype=torch.float32)
        meta = torch.tensor(nz.transform(meta_raw), dtype=torch.float32)
        images = hx.to_tensor(pil)
        with st.spinner("Scoring the images..."):
            out = hx.predict_patient(model, images, views, meta)
    st.caption(f"Model used: **{OWN_NAME if use_own else VIT_NAME}**")
    score = out["patient"]
    at_risk = score > threshold        # the authors' rule: strictly above the threshold

    tab1, tab2, tab3 = st.tabs(["Prediction", "Where the model looked", "Clinical factors"])
    order = np.argsort(-out["per_image"])

    # ---------------------------------------------------------- tab 1: prediction
    with tab1:
        colour = "#FF8497" if at_risk else "#6FD6B0"
        verdict = "At risk" if at_risk else "Normal"
        note = ("The score is above the decision threshold." if at_risk
                else "The score is at or below the decision threshold.")
        if abs(score - threshold) < 0.05:
            note += " It is close to the threshold, so treat it as borderline."
        st.markdown(
            f"""<div class="verdict"><div class="verdict-text">
<div class="verdict-label">Prediction for fetal CHD risk</div>
<div class="verdict-word" style="color:{colour}">{verdict}</div>
<div class="verdict-line">Decision threshold <b>{threshold:.2f}</b> ({thr_text}), shown as the white tick</div>
<div class="verdict-note">{note}</div>
</div><div class="gauge"><img src="{gauge_svg(score, threshold, colour)}" alt="Score gauge"/>
<div class="gauge-num">{score:.3f}</div><div class="gauge-cap">CHD score</div></div></div>""",
            unsafe_allow_html=True)
        st.caption("The score is a model output, not a calibrated probability: compare it with "
                   "the threshold." + ("" if use_own else " Different folds use different thresholds."))
        if actual is not None:
            st.info(f"Label stored in the dataset (shown for demonstration): "
                    f"{'CHD' if actual == 'CHD' else 'No CHD'}")

        table = pd.DataFrame({"image": names, "view": view_names,
                              "CHD score": out["per_image"].astype(float)})
        by_view = table.groupby("view")["CHD score"].mean().reindex(list(hx.VIEW_INDEX)).dropna()
        left, right = st.columns([1, 1])
        with left:
            section("Average score per heart view", "Rose bars are above the decision threshold.")
            chart_df = by_view.rename("score").reset_index()
            bars = alt.Chart(chart_df).mark_bar(cornerRadiusTopLeft=4, cornerRadiusTopRight=4,
                                                  size=46).encode(
                x=alt.X("view:N", sort=list(hx.VIEW_INDEX), title=None,
                        axis=alt.Axis(labelAngle=0, labelColor="#5C6F7B", domain=False, ticks=False)),
                y=alt.Y("score:Q", scale=alt.Scale(domain=[0, 1]), title=None,
                        axis=alt.Axis(labelColor="#5C6F7B", gridColor="#E3EAED", domain=False)),
                color=alt.condition(f"datum.score > {threshold}", alt.value("#E4566F"),
                                    alt.value("#17808A")),
                tooltip=["view", alt.Tooltip("score:Q", format=".3f")])
            rule = alt.Chart(pd.DataFrame({"t": [threshold]})).mark_rule(
                color="#0F2230", strokeDash=[5, 4]).encode(y="t:Q")
            chart = (bars + rule).configure_view(strokeWidth=0)
            st.altair_chart(chart, width="stretch")
            st.caption("Dashed line: decision threshold. Different views can disagree, and the patient score is the average of all images.")
        with right:
            section("Score of each image", "Highest first.")
            st.dataframe(table.iloc[order].reset_index(drop=True), width="stretch", height=240,
                         column_config={"CHD score": st.column_config.NumberColumn(format="%.3f")})

    # ---------------------------------------------------------- tab 2: Grad-CAM
    with tab2:
        section("Where the model looked", "Grad-CAM heatmaps for the highest-scoring images.")
        st.markdown(
            "Bright orange and yellow areas pushed the CHD score up. Areas without a tint had little "
            "effect. It shows where the model looked, not where a defect is."
            '<div class="legend-bar"></div><div class="legend-ends"><span>little influence</span>'
            "<span>strong influence</span></div>", unsafe_allow_html=True)
        with st.spinner("Drawing heatmaps..."):
            cams = (om.grad_cam(model, images, views, meta) if use_own
                    else hx.grad_cam(model, out["x_pre"], views, meta))
        shown = order[:4]
        for start in range(0, len(shown), 2):
            cols = st.columns(4)
            for k, i in enumerate(shown[start:start + 2]):
                cols[2 * k].image(pil[i].convert("RGB").resize((224, 224)), width="stretch",
                                  caption=f"{view_names[i]}, {names[i]}")
                cols[2 * k + 1].image(heat_overlay(pil[i], cams[i]), width="stretch",
                                      caption=f"Heatmap, image score {out['per_image'][i]:.2f}")
        if len(order) > len(shown):
            st.caption(f"Showing the {len(shown)} highest-scoring images of {len(order)}.")
        st.caption(f"Limit: the map is built from a coarse {grid_text} grid of image patches, so it is "
                   "approximate and can also light up borders or on-screen text.")

    # ---------------------------------------------------------- tab 3: SHAP
    with tab3:
        section("Which clinical values mattered", "SHAP: how much each value moved the score compared with a reference patient.")
        ref_raw = hx.reference_patients(os.path.join(CV, "metadata_raw.csv"), detail)
        with st.spinner("Computing SHAP values..."):
            if use_own:
                background = torch.tensor(om.clinical_to_input(ref_raw), dtype=torch.float32)
                phi, base, full = om.shapley_clinical(model, out["feats"], views, meta, background)
            else:
                background = torch.tensor(nz.transform(ref_raw), dtype=torch.float32)
                phi, base, full = hx.shapley_clinical(model, out["x_pre"], views, meta, background)

        labels = [f"Maternal age {age}", f"Gestational age {weeks} wk",
                  f"Umbilical vessels {3 if three else 2}", f"Growth percentile {growth}"]
        idx = np.argsort(np.abs(phi))
        left, right = st.columns([3, 2])
        with left:
            fig, ax = plt.subplots(figsize=(6.4, 2.9))
            vals = phi[idx]
            ax.barh([labels[i] for i in idx], vals,
                    color=["#E4566F" if v > 0 else "#17808A" for v in vals], height=0.55)
            ax.axvline(0, color="#0F2230", lw=1)
            span = max(float(np.abs(phi).max()), 1e-4)
            ax.set_xlim(min(0, float(vals.min())) - span * 0.35, max(0, float(vals.max())) + span * 0.35)
            for y, v in enumerate(vals):
                ax.text(v + (span * 0.04 if v >= 0 else -span * 0.04), y, f"{v:+.3f}", va="center",
                        ha="left" if v >= 0 else "right", fontsize=9, color="#5C6F7B")
            for side in ("top", "right", "left"):
                ax.spines[side].set_visible(False)
            ax.spines["bottom"].set_color("#D5DEE2")
            ax.tick_params(axis="y", length=0, labelsize=10, colors="#0F2230")
            ax.tick_params(axis="x", labelsize=8, colors="#5C6F7B")
            ax.set_xlabel("Change in CHD score (rose pushes towards CHD, teal pushes away)",
                          fontsize=9, color="#5C6F7B")
            fig.tight_layout()
            st.pyplot(fig)
        with right:
            top = int(np.argmax(np.abs(phi)))
            word = "up" if phi[top] > 0 else "down"
            st.success(f"**{labels[top]}** moved the score the most ({word} by {abs(phi[top]):.3f}).")
            if np.abs(phi).max() < 0.02:
                st.info("All clinical effects are very small here, so the **images** decided this "
                        "result, not the clinical values.")
            if detail == 1:
                r = ref_raw[0]
                ref_text = (f"a typical patient (age {r[0]:.0f}, {r[1]:.0f} weeks, "
                            f"{'3' if r[2] >= 0.5 else '2'} vessels, growth percentile {r[3]:.0f})")
            else:
                ref_text = f"the average of {len(ref_raw)} real patients from the training data"
            st.caption(f"Reference: {ref_text} has a score of {base:.3f}. This patient scores "
                       f"{full:.3f}. The four bars add up exactly to that difference.")

with st.expander("How to read this page"):
    st.markdown(
        "- **Prediction** compares the patient's score with the model's threshold.\n"
        "- **Grad-CAM** highlights image regions that raised the CHD score.\n"
        "- **SHAP** shows how much each clinical value moved the score compared with a reference.\n"
        "- Only 4 clinical values exist in this dataset, and umbilical vessels is almost always 3, "
        "so that bar is usually small.\n"
        "- The model was trained on cropped, standard heart views from one hospital cohort. "
        "Other images may not work well.")

VIT_ROWS = {"sensitivity": "79.16 +/- 8.33", "specificity": "93.18 +/- 2.29", "ppv": "56.95 +/- 6.99",
            "auroc": "88.56 +/- 3.80", "f1": "65.63 +/- 2.09"}
ROW_NAMES = [("sensitivity", "Sensitivity"), ("specificity", "Specificity"), ("ppv", "PPV"),
             ("auroc", "AUROC"), ("f1", "F1")]

section("Evidence", "How the models were prepared and how well they work.")
tab_a, tab_b, tab_c = st.tabs(["Model performance", "Data preparation", "Technical details"])

with tab_a:
    metrics = om.load_json(ROOT, "metrics.json") if om is not None else None
    if metrics is None:
        st.info("Our model has not been trained yet. Run  python train_cnn.py  in the Heartbeat "
                "folder. The results (tables, ROC curve, confusion matrix) will appear here.")
    else:
        t = metrics["test"]
        ens, mean, std = t["ensemble"], t["folds_mean"], t["folds_std"]
        lines = ["| metric (percent) | Our model, 5 heads averaged | Our model, mean +/- std of the 5 heads "
                 "| Heart-ViT, mean +/- std of 4 folds |", "|---|---|---|---|"]
        for key, name in ROW_NAMES:
            lines.append(f"| {name} | {ens[key]:.1f} | {mean[key]:.1f} +/- {std[key]:.1f} | {VIT_ROWS[key]} |")
        st.markdown("\n".join(lines))
        ci = ens.get("ci95", {})
        ci_text = (f" 95% interval for our AUROC: {ci['auroc'][0]:.0f} to {ci['auroc'][1]:.0f}." if "auroc" in ci else "")
        st.caption(f"Held-out 2T test set: {t['patients']} patients, only {t['chd']} with CHD, so every "
                   f"number is noisy.{ci_text} Heart-ViT is the dataset authors' published model "
                   "(numbers reproduced from their checkpoints); ours is a simpler student model.")
        c1, c2 = st.columns(2)
        roc_png = os.path.join(om.results_dir(ROOT), "roc_curve.png")
        cm_png = os.path.join(om.results_dir(ROOT), "confusion_matrix.png")
        if os.path.exists(roc_png):
            c1.image(roc_png, width="stretch")
        if os.path.exists(cm_png):
            c2.image(cm_png, width="stretch")
        thr = own_thresholds()
        if thr and thr["screening"] is not None:
            cvp = pd.read_csv(os.path.join(om.results_dir(ROOT), "cv_predictions.csv"))
            tep = pd.read_csv(os.path.join(om.results_dir(ROOT), "test_predictions.csv"))
            rows = []
            for name, t_ in [("Balanced", thr["balanced"]), ("Screening", thr["screening"])]:
                row = {"threshold": name, "value": round(t_, 3)}
                for tag, d, col in [("CV", cvp, "score"), ("Test", tep, "ensemble")]:
                    tp, tn, fp, fn = _counts(d["label"], d[col], t_)
                    row[f"{tag} sensitivity %"] = round(100 * tp / max(1, tp + fn), 1)
                    row[f"{tag} specificity %"] = round(100 * tn / max(1, tn + fp), 1)
                    if tag == "Test":
                        row["Test: CHD caught"] = f"{tp} of {tp + fn}"
                        row["Test: false alarms"] = fp
                rows.append(row)
            st.markdown("**Choice of decision threshold**")
            st.dataframe(pd.DataFrame(rows), width="stretch", hide_index=True)
            st.caption("Screening catches more CHD patients but also flags more normal ones. "
                       "Both thresholds were chosen from cross-validation, not from the test set.")
        cvm = metrics["cross_validation"]
        cv = cvm["at_ensemble_threshold"]
        st.markdown(
            f"**Cross-validation on the training data** ({cvm['patients']} patients, {cvm['chd']} with CHD; "
            "every patient scored by a model that never saw them): "
            f"AUROC {cv['auroc']:.1f}, sensitivity {cv['sensitivity']:.1f}, "
            f"specificity {cv['specificity']:.1f}. This sample has more CHD patients, so it is a steadier "
            "estimate than the small test set.")

with tab_b:
    summary = om.load_json(ROOT, "data_summary.json") if om is not None else None
    if summary is None:
        st.info("Run  python train_cnn.py  to create the data summary.")
    else:
        st.markdown("**Steps used to prepare every ultrasound image**")
        st.markdown("\n".join(f"{n}. {step}" for n, step in enumerate(summary["preprocessing"], 1)))
        rows = []
        for name, e in summary["splits"].items():
            rows.append({"set": "Training + validation (cross_val)" if name == "cross_val" else "Held-out test",
                         "patients": e["patients"], "CHD patients": e["patients_chd"],
                         "No-CHD patients": e["patients_no_chd"], "images": e["images"],
                         "views": ", ".join(f"{k} {v}" for k, v in e["images_per_view"].items())})
        st.dataframe(pd.DataFrame(rows), width="stretch", hide_index=True)
        cl = []
        for f_, label in zip(["maternal_age", "gestational_age_wk", "three_vessels", "growth_percentile"],
                             ["Maternal age (years)", "Gestational age (weeks)", "Three vessels (share)",
                              "Growth percentile"]):
            c = summary["splits"]["cross_val"]["clinical"][f_]
            cl.append({"clinical field": label, "CHD patients (mean)": round(c["CHD_mean"], 2),
                       "No-CHD patients (mean)": round(c["No_CHD_mean"], 2),
                       "range": f"{c['min']:.0f} to {c['max']:.0f}"})
        st.markdown("**Clinical information of the training patients**")
        st.dataframe(pd.DataFrame(cl), width="stretch", hide_index=True)
        st.caption("Patients are split by person: images of one patient are never in training and "
                   "validation together. The test set is used only once, for the final numbers.")

with tab_c:
    st.write("How plain clinical numbers are converted for Heart-ViT (learned from the authors' "
             "metadata files):")
    st.json(get_normalizer().report)
    if om is not None:
        st.write("Our model reads the clinical values as: age / 45, weeks / 38, vessels (0 or 1), "
                 "growth percentile / 99.")
