"""Streamlit aplikacija za detekciju pneumonije na RTG snimcima grudnog koša.
"""
import base64
from pathlib import Path

import cv2
import numpy as np
import streamlit as st

from image_utils import read_image, to_model_array, display_image
from model_utils import (load_model, model_files_exist, predict,
                         ensemble_files_exist, load_ensemble, predict_ensemble)

MODEL_DIR = Path(__file__).parent / 'model'
DISPLAY_SIZE = 768

st.set_page_config(page_title='Analiza RTG snimka pluća', page_icon='🫁',
                   layout='wide', initial_sidebar_state='collapsed')

# ---------------------------------------------------------------- Izgled
st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=Public+Sans:wght@400;500;600;700&display=swap');

:root {
    --bg: #EEF1F4;
    --surface: #FFFFFF;
    --ink: #1A2230;
    --muted: #5B6676;
    --line: #D5DBE2;
    --film: #000000;
    --pos: #B8322B;
    --pos-soft: #F6E3E1;
    --neg: #2E7A66;
    --neg-soft: #DFF0EA;
}

html { font-size: 18px; }
html, body, .stApp, .stMarkdown, button, input, label, p, li {
    font-family: 'Public Sans', system-ui, sans-serif !important;
}
.stApp { background: var(--bg); color: var(--ink); }

#MainMenu, footer, header[data-testid="stHeader"], [data-testid="stSidebar"],
[data-testid="collapsedControl"], [data-testid="stToolbar"] { display: none !important; }

.block-container { max-width: 1240px; padding-top: 3.5rem; padding-bottom: 4rem; }

h1.title {
    font-size: 2.9rem; font-weight: 700; letter-spacing: -0.02em; line-height: 1.1;
    margin: 0 0 0.6rem 0; color: var(--ink);
}
p.lead { font-size: 1.15rem; line-height: 1.55; color: var(--muted); max-width: 40em; margin: 0 0 2.2rem 0; }

/* Polje za učitavanje */
[data-testid="stFileUploader"] label p { font-size: 1rem; font-weight: 600; color: var(--ink); }
[data-testid="stFileUploaderDropzone"] {
    background: var(--surface); border: 1.5px dashed #9AA6B4; border-radius: 14px; padding: 2.2rem 1.6rem;
}
[data-testid="stFileUploaderDropzone"]:hover { border-color: var(--ink); }

/* Nalaz */
.verdict { margin: 2.4rem 0 0.4rem 0; }
.verdict .word { font-size: 3.1rem; font-weight: 700; letter-spacing: -0.025em; line-height: 1.05; margin: 0; }
.verdict.pos .word { color: var(--pos); }
.verdict.neg .word { color: var(--neg); }

.meter { margin: 1.6rem 0 2.6rem 0; max-width: 760px; }
.meter .row { display: flex; justify-content: space-between; align-items: baseline; margin-bottom: 0.7rem; }
.meter .label { font-size: 1.05rem; color: var(--muted); }
.meter .value { font-size: 1.9rem; font-weight: 600; color: var(--ink); font-variant-numeric: tabular-nums; }
.meter .track { position: relative; height: 14px; background: var(--line); border-radius: 7px; }
.meter .fill { position: absolute; left: 0; top: 0; bottom: 0; border-radius: 7px; }
.verdict-block.pos .fill { background: var(--pos); }
.verdict-block.neg .fill { background: var(--neg); }
.meter .tick { position: absolute; top: -7px; bottom: -7px; width: 2px; background: var(--ink); }
.meter .tick span {
    position: absolute; top: 30px; transform: translateX(-50%); white-space: nowrap;
    font-size: 0.85rem; color: var(--muted);
}
.meter .scale { display: flex; justify-content: space-between; margin-top: 2.1rem; font-size: 0.8rem; color: #8C96A3; }

/* Snimci */
figure.film { margin: 0; }
figure.film img {
    width: 100%; aspect-ratio: 1 / 1; object-fit: contain; display: block;
    background: var(--film); border-radius: 10px;
}
figure.film figcaption { margin-top: 0.8rem; font-size: 1rem; line-height: 1.45; color: var(--muted); }
figure.film figcaption strong { color: var(--ink); font-weight: 600; }

.note { font-size: 0.95rem; color: var(--muted); margin-top: 1rem; }

/* Dugmad, proširenja */
[data-testid="stPopover"] button, [data-testid="stPopoverButton"] {
    border-radius: 10px; font-size: 0.95rem;
}
[data-testid="stExpander"] { background: var(--surface); border-radius: 12px; border: 1px solid var(--line); }
[data-testid="stExpander"] summary p { font-size: 1.05rem; font-weight: 600; }
[data-testid="stExpander"] li, [data-testid="stExpander"] p { font-size: 1rem; line-height: 1.6; }

.footer {
    margin-top: 3.5rem; padding-top: 1.4rem; border-top: 1px solid var(--line);
    font-size: 0.88rem; line-height: 1.6; color: var(--muted); max-width: 48em;
}

@media (max-width: 760px) {
    html { font-size: 16px; }
    h1.title { font-size: 2.1rem; }
    .verdict .word { font-size: 2.3rem; }
}

/* Siva zona i nesiguran nalaz */
:root { --unc: #8A5A00; --unc-fill: #C98A1B; }
.verdict.unc .word { color: var(--unc); }
.verdict-block.unc .fill { background: var(--unc-fill); }
.verdict .sub { font-size: 1.15rem; color: var(--muted); margin: 0.6rem 0 0 0; max-width: 40em; }
.meter .zone { position: absolute; top: -4px; bottom: -4px; background: rgba(91, 102, 118, 0.22);
    border-left: 1px dashed var(--muted); border-right: 1px dashed var(--muted); }
.meter .legend { margin-top: 0.9rem; font-size: 0.9rem; color: var(--muted); }

/* Procena svakog modela */
.votes { display: grid; grid-template-columns: 11rem 1fr 4.5rem; gap: 0.7rem 1rem; align-items: center; margin-top: 0.4rem; }
.votes .name { font-size: 1rem; color: var(--ink); font-weight: 500; }
.votes .bar { position: relative; height: 10px; background: var(--line); border-radius: 5px; }
.votes .bar span { position: absolute; left: 0; top: 0; bottom: 0; border-radius: 5px; background: var(--ink); }
.votes .val { font-size: 1rem; text-align: right; font-variant-numeric: tabular-nums; color: var(--ink); }
</style>
""", unsafe_allow_html=True)


def fmt_pct(x, decimals=0):
    """Procenat u srpskom formatu (decimalni zarez)."""
    return f'{x * 100:.{decimals}f}'.replace('.', ',') + '%'


def overlay_cam(base_gray, cam, alpha=0.7):
    """Grad-CAM mapa preko snimka; boja se dodaje samo tamo gde je mapa aktivna."""
    size = base_gray.shape[0]
    base_rgb = cv2.cvtColor(base_gray, cv2.COLOR_GRAY2RGB).astype(np.float32)
    cam_big = np.clip(cv2.resize(cam.astype(np.float32), (size, size), interpolation=cv2.INTER_LINEAR), 0, 1)
    heat = cv2.cvtColor(cv2.applyColorMap(np.uint8(cam_big * 255), cv2.COLORMAP_JET), cv2.COLOR_BGR2RGB)
    weight = (alpha * cam_big)[..., None]
    return (base_rgb * (1 - weight) + heat.astype(np.float32) * weight).astype(np.uint8)


def film(img, caption_html, alt):
    """Snimak na crnoj podlozi sa opisom ispod, kao HTML."""
    if img.ndim == 3:
        img = cv2.cvtColor(img, cv2.COLOR_RGB2BGR)
    ok, buf = cv2.imencode('.png', img)
    data = base64.b64encode(buf.tobytes()).decode()
    return (f'<figure class="film"><img src="data:image/png;base64,{data}" alt="{alt}">'
            f'<figcaption>{caption_html}</figcaption></figure>')


@st.cache_resource(show_spinner='Učitavam model...')
def get_model():
    """Ansambl ako postoji (deo 15), inače jedan model (deo 13)."""
    if ensemble_files_exist(MODEL_DIR):
        models, cfg = load_ensemble(MODEL_DIR)
        return 'ansambl', models, cfg
    model, cfg = load_model(MODEL_DIR)
    return 'jedan', model, cfg


# ---------------------------------------------------------------- Zaglavlje
st.markdown('<h1 class="title">Analiza RTG snimka pluća</h1>', unsafe_allow_html=True)
st.markdown(
    '<p class="lead">Učitaj frontalni snimak grudnog koša. Model procenjuje verovatnoću pneumonije '
    'i pokazuje na koje delove snimka se oslonio.</p>', unsafe_allow_html=True)

if not (ensemble_files_exist(MODEL_DIR) or model_files_exist(MODEL_DIR)):
    st.error(
        'Model nije pronađen. U folder `pneumonija_app/model` treba da budu `model.pt` i `config.json` '
        '(deo 13 notebooka) ili ansambl iz dela 15. Pokreni notebook do kraja.')
    st.stop()

mode, model, cfg = get_model()
metrics = cfg.get('test_metrics', {})
names = cfg.get('model_names', {})

uploaded = st.file_uploader('Snimak (PNG, JPG ili DICOM)', type=['png', 'jpg', 'jpeg', 'dcm', 'dicom'])


def footer():
    stats = ''
    if 'AUC' in metrics:
        auc = f"{metrics['AUC']:.3f}".replace('.', ',')
        stats = (f" Na test skupu: AUC {auc}, senzitivnost {fmt_pct(metrics.get('Senzitivnost', 0))}, "
                 f"specifičnost {fmt_pct(metrics.get('Specifičnost', 0))}.")
    st.markdown(
        f'<div class="footer">{cfg["display_name"]}, treniran na skupu '
        f'{cfg.get("dataset", "RSNA Pneumonia Detection Challenge")}.{stats} '
        'Ovo je studentski projekat i nije medicinski uređaj. Rezultat nije dijagnoza i ne zamenjuje '
        'mišljenje lekara.</div>', unsafe_allow_html=True)


if uploaded is None:
    footer()
    st.stop()

try:
    img, info = read_image(uploaded.getvalue(), uploaded.name)
except Exception as e:
    st.error(f'Fajl nije moguće učitati kao sliku ili DICOM snimak ({e}). Izaberi PNG, JPG ili DICOM fajl.')
    st.stop()

if info.get('is_color'):
    st.warning('Slika je u boji, a RTG snimci su crno-beli. Rezultat ima smisla samo za RTG snimke grudnog koša.')

with st.spinner('Analiziram snimak...'):
    arr = to_model_array(img, cfg['img_size'])
    if mode == 'ansambl':
        prob, cam, votes = predict_ensemble(model, cfg, arr)
    else:
        prob, cam = predict(model, cfg, arr)
        votes = {}

# ---------------------------------------------------------------- Podešavanja (pored nalaza)
spacer, settings_col = st.columns([5, 1])
with settings_col:
    with st.popover('Podešavanja'):
        threshold = st.slider(
            'Prag odlučivanja', 0.05, 0.95, float(cfg['threshold']), 0.01,
            help='Od koje verovatnoće se snimak označava kao pneumonija. Niži prag hvata više '
                 'pneumonija, ali daje više lažnih alarma.')
        st.caption(f"Podrazumevani prag je {fmt_pct(cfg['threshold'])}, izabran na validacionom skupu.")
        margin = st.slider(
            'Širina sive zone', 0.0, 0.25, float(cfg.get('uncertain_margin', 0.10)), 0.01,
            help='Verovatnoće ovoliko blizu praga daju nalaz „nesiguran”. 0 isključuje sivu zonu.')
        alpha = st.slider('Jačina Grad-CAM mape', 0.0, 1.0, 0.7, 0.05)

p = min(max(prob, 0.0), 1.0)
lo, hi = max(threshold - margin, 0.0), min(threshold + margin, 1.0)
if margin > 0 and lo <= p < hi:
    cls, word = 'unc', 'Nesiguran nalaz'
    sub = 'Procena je blizu praga. Potreban je pregled radiologa.'
elif p >= threshold:
    cls, word = 'pos', 'Sumnja na pneumoniju'
    sub = 'Model procenjuje da snimak ukazuje na pneumoniju.'
else:
    cls, word = 'neg', 'Bez znakova pneumonije'
    sub = 'Model ne vidi znake pneumonije na ovom snimku.'

zone_html = (f'<div class="zone" style="left:{lo * 100:.1f}%; width:{(hi - lo) * 100:.1f}%"></div>'
             if margin > 0 else '')
legend = (f'<p class="legend">Siva zona: od {fmt_pct(lo)} do {fmt_pct(hi)}. U njoj model nije dovoljno siguran.</p>'
          if margin > 0 else '')

# ---------------------------------------------------------------- Nalaz
st.markdown(f"""
<div class="verdict-block {cls}">
  <div class="verdict {cls}"><p class="word">{word}</p><p class="sub">{sub}</p></div>
  <div class="meter">
    <div class="row">
      <span class="label">Verovatnoća pneumonije</span>
      <span class="value">{fmt_pct(p, 1)}</span>
    </div>
    <div class="track" role="img" aria-label="Verovatnoća {fmt_pct(p, 1)}, prag {fmt_pct(threshold)}">
      {zone_html}
      <div class="fill" style="width:{p * 100:.1f}%"></div>
      <div class="tick" style="left:{threshold * 100:.1f}%"><span>prag {fmt_pct(threshold)}</span></div>
    </div>
    <div class="scale"><span>0%</span><span>100%</span></div>
    {legend}
  </div>
</div>
""", unsafe_allow_html=True)

# ---------------------------------------------------------------- Snimci
cam_model = names.get(cfg.get('gradcam_model', ''), cfg.get('display_name', 'model'))
shown = display_image(img, DISPLAY_SIZE)
col1, col2 = st.columns(2, gap='large')
with col1:
    st.markdown(film(shown, '<strong>Snimak</strong>', 'Učitani RTG snimak'), unsafe_allow_html=True)
with col2:
    st.markdown(film(overlay_cam(shown, cam, alpha=alpha),
                     f'<strong>Grad-CAM ({cam_model}).</strong> Crvene i žute oblasti su najviše uticale na procenu.',
                     'Grad-CAM mapa preko snimka'), unsafe_allow_html=True)

details = [f'{k}: {v}' for k, v in info.items() if k in ('Pol', 'Starost')]
if details:
    st.markdown(f'<p class="note">Podaci iz DICOM zaglavlja: {", ".join(details)}.</p>', unsafe_allow_html=True)

st.write('')
if votes:
    with st.expander('Procena svakog modela'):
        rows = ''.join(
            f'<span class="name">{names.get(n, n)}</span>'
            f'<span class="bar"><span style="width:{v * 100:.1f}%"></span></span>'
            f'<span class="val">{fmt_pct(v, 1)}</span>' for n, v in votes.items())
        st.markdown(f'<div class="votes">{rows}</div>', unsafe_allow_html=True)
        st.markdown('Konačna verovatnoća je prosek ova tri modela, kao zajedničko mišljenje konzilijuma. '
                    'Kad se modeli mnogo razlikuju, nalaz treba uzeti s rezervom.')

with st.expander('Kako tumačiti rezultat'):
    st.markdown(f"""
- Verovatnoća je procena modela, a ne sigurna dijagnoza. Snimak se označava kao pneumonija kada je
  verovatnoća jednaka pragu ili veća od njega.
- Siva zona su verovatnoće blizu praga. Tu je model najčešće grešio, pa za takve snimke daje nalaz
  „nesiguran” i preporučuje pregled radiologa.
- Grad-CAM pokazuje gde je model gledao. Kod dobrog modela aktivne oblasti su u plućnim poljima. Ako je
  mapa aktivna van pluća (oznake, ivice snimka, aparati), procenu treba uzeti s rezervom.
- Model je treniran na frontalnim snimcima odraslih pacijenata iz skupa RSNA. Za dečje, bočne ili snimke
  drugih delova tela, kao i za fotografije ekrana, rezultat nije pouzdan.
- Na test skupu model prepoznaje oko {fmt_pct(metrics.get('Senzitivnost', 0))} pneumonija, a
  {fmt_pct(metrics.get('Specifičnost', 0))} snimaka bez pneumonije tačno označava kao negativne.
""")

footer()
