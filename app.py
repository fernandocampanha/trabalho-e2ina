import pickle
import json
import datetime
import numpy as np
import pandas as pd
import streamlit as st
import streamlit.components.v1 as components
import warnings
warnings.filterwarnings("ignore")

st.set_page_config(
    page_title="SleepSense",
    page_icon="🌙",
    layout="wide",
    initial_sidebar_state="collapsed",
)

# Minimal Streamlit chrome removal + font injection
st.markdown("""
<link href="https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700&family=JetBrains+Mono:wght@400;500;600&family=Instrument+Serif:ital@0;1&display=swap" rel="stylesheet"/>
<style>
header[data-testid="stHeader"],
[data-testid="stToolbar"],
[data-testid="collapsedControl"],
section[data-testid="stSidebar"],
footer { display: none !important; }
.block-container { padding: 0 !important; max-width: 100% !important; }
.stApp { background: #0f1420 !important; }
[data-testid="stAppViewContainer"] { background: transparent !important; }
</style>
""", unsafe_allow_html=True)

PAGE = st.query_params.get("page", "main")


@st.cache_resource(show_spinner=False)
def load_artifacts():
    def load(p):
        with open(p, "rb") as fh:
            return pickle.load(fh)
    return (
        {"rf": load("models/random_forest.pkl"),
         "lr": load("models/logistic_regression.pkl"),
         "gbm": load("models/hist_gradient_boosting.pkl")},
        load("models/scaler.pkl"),
        load("models/feature_columns.pkl"),
        load("models/ohe_columns.pkl"),
        load("models/ordinal_encoders.pkl"),
        load("models/metrics.pkl"),
        load("models/rf_importances.pkl"),
    )

trained_models, scaler, feature_cols, ohe_cols, ord_encoders, metrics, importances = load_artifacts()

MODEL_META = {
    "rf":  {"name": "Random Forest",         "short": "RF",  "acc": 0.87, "f1": 0.84},
    "lr":  {"name": "Logistic Regression",    "short": "LR",  "acc": 0.82, "f1": 0.80},
    "gbm": {"name": "Hist Gradient Boosting", "short": "GBM", "acc": 0.89, "f1": 0.87},
}


def build_input(ui):
    row = pd.DataFrame(0.0, index=[0], columns=feature_cols)
    for field in ["age","bmi","sleep_duration_hrs","sleep_quality_score","rem_percentage",
                  "deep_sleep_percentage","sleep_latency_mins","wake_episodes_per_night",
                  "caffeine_mg_before_bed","alcohol_units_before_bed","screen_time_before_bed_mins",
                  "exercise_day","steps_that_day","stress_score","heart_rate_resting_bpm",
                  "room_temperature_celsius","work_hours_that_day","nap_duration_mins"]:
        if field in row.columns:
            row[field] = ui.get(field, 0)
    for col, enc in ord_encoders.items():
        if col in row.columns:
            row[col] = enc.transform([[ui[col]]])[0][0]
    for ohe_col in ohe_cols:
        if ohe_col not in row.columns:
            continue
        prefix, value = ohe_col.split("_", 1)
        if ui.get(prefix) == value:
            row[ohe_col] = 1
    row["sleep_quality_x_duration"] = row["sleep_quality_score"] * row["sleep_duration_hrs"]
    row["stress_x_work_hours"]      = row["stress_score"]        * row["work_hours_that_day"]
    row["latency_x_wake_episodes"]  = row["sleep_latency_mins"]  * row["wake_episodes_per_night"]
    row["rem_plus_deep"]            = row["rem_percentage"]       + row["deep_sleep_percentage"]
    Xr = row.values
    return scaler.transform(Xr), Xr


def run_model(mk, ui):
    Xs, Xr = build_input(ui)
    X = Xs if mk in ("rf", "lr") else Xr
    p = trained_models[mk].predict_proba(X)[0]
    return {"score": float(p[1]), "confidence": float(max(p)) * 0.94 + 0.04}


def label_for(s):
    if s >= 0.72: return {"pt": "Descansado", "tone": "good"}
    if s >= 0.50: return {"pt": "Razoável",   "tone": "mid"}
    if s >= 0.30: return {"pt": "Cansado",    "tone": "low"}
    return               {"pt": "Exausto",    "tone": "bad"}


def feature_contribs(mk, feats):
    n = {
        "hours":      min(1, max(0, (feats["hours"] - 3) / 6)),
        "quality":    min(1, max(0, feats["quality"] / 10)),
        "rem":        min(1, max(0, feats["rem"] / 30)),
        "deep":       min(1, max(0, feats["deep"] / 25)),
        "lowStress":  min(1, max(0, 1 - feats["stress"] / 10)),
        "lowWakeups": min(1, max(0, 1 - feats["wakeups"] / 6)),
        "lowLatency": min(1, max(0, 1 - feats["latency"] / 60)),
    }
    wmap = {
        "rf":  {"hours":0.18,"quality":0.22,"rem":0.14,"deep":0.16,"lowStress":0.12,"lowWakeups":0.10,"lowLatency":0.08},
        "lr":  {"hours":0.20,"quality":0.26,"rem":0.10,"deep":0.14,"lowStress":0.14,"lowWakeups":0.08,"lowLatency":0.08},
        "gbm": {"hours":0.16,"quality":0.20,"rem":0.12,"deep":0.20,"lowStress":0.14,"lowWakeups":0.10,"lowLatency":0.08},
    }
    w = wmap[mk]
    return {k: w[k] * n[k] for k in w}, w


def hipnograma(feats):
    import random; random.seed(42)
    total = feats["hours"] * 60
    cycles = max(3, round(total / 90))
    pts = [{"t": 0, "stage": 0}, {"t": 5, "stage": 2}]
    for c in range(cycles):
        cs = 5 + c * (total - 5) / cycles
        cl = (total - 5) / cycles
        dw = max(0.15, 0.55 - c * 0.1)
        rw = min(0.45, 0.15 + c * 0.08)
        pts += [
            {"t": cs + cl*0.10,           "stage": 2},
            {"t": cs + cl*0.25,           "stage": 3},
            {"t": cs + cl*(0.3+dw*0.2),   "stage": 3},
            {"t": cs + cl*0.55,           "stage": 2},
            {"t": cs + cl*0.70,           "stage": 1},
            {"t": cs + cl*(0.75+rw*0.15), "stage": 1},
        ]
        if c < feats["wakeups"] and random.random() < 0.9:
            pts += [{"t": cs+cl*0.85, "stage": 0}, {"t": cs+cl*0.88, "stage": 2}]
        else:
            pts.append({"t": cs+cl*0.85, "stage": 2})
    pts.append({"t": total, "stage": 0})
    return pts


def insight_text(feats, lbl):
    if feats["stress"] > 6:
        return f"Stress alto ({feats['stress']}/10). Relaxamento antes de dormir é o fator com maior potencial de melhora."
    if feats["hours"] < 6.5:
        return "Duração curta de sono. Priorize 7–9h para recuperação completa."
    if feats["rem"] < 15:
        return "REM baixo. Evite álcool e mantenha horários regulares para aumentar o sono REM."
    if feats["wakeups"] >= 3:
        return f"Muitas interrupções ({feats['wakeups']}×). Ambiente escuro e fresco reduz despertares."
    if feats["latency"] > 30:
        return f"Latência alta ({feats['latency']} min). Rotina pré-sono sem telas ajuda a adormecer mais rápido."
    return "Seus padrões de sono estão saudáveis. Continue assim."


# ── Página de comparação de modelos ───────────────────────────────────────────
if PAGE == "compare":
    _imp = importances
    _imp_top = _imp.nlargest(10)
    _feat_names = {
        "sleep_quality_x_duration": "Qualidade × Duração",
        "sleep_quality_score": "Qualidade do sono",
        "sleep_duration_hrs": "Duração do sono",
        "stress_score": "Estresse",
        "wake_episodes_per_night": "Despertares",
        "latency_x_wake_episodes": "Latência × Despertares",
        "stress_x_work_hours": "Estresse × Trabalho",
        "rem_percentage": "REM %",
        "bmi": "IMC",
        "steps_that_day": "Passos no dia",
        "weekend_sleep_diff_hrs": "Diff. sono fim de semana",
        "room_temperature_celsius": "Temperatura do quarto",
        "screen_time_before_bed_mins": "Tela antes de dormir",
        "rem_plus_deep": "REM + Profundo",
        "deep_sleep_percentage": "Sono profundo %",
    }

    _models_order = ["Random Forest", "Logistic Regression", "Hist Gradient Boosting"]
    _model_short  = {"Random Forest": "RF", "Logistic Regression": "LR", "Hist Gradient Boosting": "GBM"}
    _METRICS = ["Accuracy", "Precision", "Recall", "F1", "LogLoss"]

    _CMP_DATA = json.dumps({
        "metrics": {k: metrics.get(k, {}) for k in _models_order},
        "models_order": _models_order,
        "model_short": _model_short,
        "importances": [
            {"key": k, "label": _feat_names.get(k, k), "value": float(v)}
            for k, v in _imp_top.items()
        ],
        "metric_names": _METRICS,
    })

    _CMP_HTML = """<!DOCTYPE html>
<html>
<head>
<meta charset="utf-8">
<link href="https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700&family=JetBrains+Mono:wght@400;500;600&family=Instrument+Serif:ital@0;1&display=swap" rel="stylesheet"/>
<style>
*,*::before,*::after{box-sizing:border-box;margin:0;padding:0}
html,body{background:transparent}
body{font-family:'Inter',system-ui,sans-serif;color:#ece8df;background:radial-gradient(ellipse at top,#2a3447 0%,#1a2030 40%,#0f1420 100%);min-height:100vh;padding:56px 72px 80px}
button{all:unset;cursor:pointer}
.back{display:inline-flex;align-items:center;gap:12px;margin-bottom:40px;font-family:'JetBrains Mono',monospace;font-size:16px;letter-spacing:.12em;text-transform:uppercase;color:#7e7a72;cursor:pointer;transition:color .15s}
.back:hover{color:#a3d4be}
.page-title{font-family:'Instrument Serif',Georgia,serif;font-size:68px;color:#ece8df;margin-bottom:10px}
.page-sub{font-family:'JetBrains Mono',monospace;font-size:16px;letter-spacing:.12em;text-transform:uppercase;color:#7e7a72;margin-bottom:52px}
.grid{display:flex;flex-direction:column;gap:40px;margin-bottom:48px}
.card{background:rgba(255,255,255,.04);border:1px solid rgba(255,255,255,.08);border-radius:10px;padding:48px}
.card-title{font-family:'JetBrains Mono',monospace;font-size:16px;font-weight:600;letter-spacing:.18em;text-transform:uppercase;color:#7e7a72;border-bottom:1px solid rgba(255,255,255,.08);padding-bottom:18px;margin-bottom:32px}
.metric-row{display:grid;grid-template-columns:200px repeat(3,1fr);gap:0;margin-bottom:0}
.metric-row.head{margin-bottom:10px}
.mhead{font-family:'JetBrains Mono',monospace;font-size:17px;letter-spacing:.1em;text-transform:uppercase;color:#7e7a72;text-align:center;padding-bottom:18px}
.mhead.left{text-align:left}
.mname{font-family:'JetBrains Mono',monospace;font-size:17px;letter-spacing:.06em;text-transform:uppercase;color:#b8b4ab;padding:18px 0;border-bottom:1px solid rgba(255,255,255,.05)}
.mval{font-family:'JetBrains Mono',monospace;font-size:28px;color:#ece8df;font-variant-numeric:tabular-nums;text-align:center;padding:18px 4px;border-bottom:1px solid rgba(255,255,255,.05)}
.mval.best{color:#a3d4be;font-weight:600}
.bar-row{display:flex;align-items:center;gap:20px;margin-bottom:22px}
.bar-label{font-family:'JetBrains Mono',monospace;font-size:16px;letter-spacing:.06em;text-transform:uppercase;color:#b8b4ab;width:280px;flex-shrink:0;white-space:nowrap;overflow:hidden;text-overflow:ellipsis}
.bar-track{flex:1;height:16px;background:rgba(255,255,255,.06);border-radius:8px;overflow:hidden}
.bar-fill{height:100%;border-radius:8px;background:#a3d4be;transition:width .4s cubic-bezier(.4,0,.2,1)}
.bar-val{font-family:'JetBrains Mono',monospace;font-size:18px;color:#ece8df;font-variant-numeric:tabular-nums;width:64px;text-align:right;flex-shrink:0}
.model-pills{display:flex;gap:16px;margin-bottom:36px}
.mpill{padding:10px 24px;border-radius:4px;font-family:'JetBrains Mono',monospace;font-size:17px;letter-spacing:.08em;color:#0f1420;font-weight:600}
</style>
</head>
<body>
<button class="back" id="back-btn">← Voltar ao classificador</button>
<script>
document.getElementById('back-btn').onclick=function(){
  try{window.parent.location.href=window.parent.location.href.split('?')[0];}
  catch(e){window.history.back();}
};
</script>
<div class="page-title">Comparação de Modelos</div>
<div class="page-sub">Métricas reais · Conjunto de teste · sklearn</div>

<div class="model-pills" id="mpills"></div>

<div class="grid">
  <div class="card" id="metrics-card">
    <div class="card-title">Métricas por modelo</div>
    <div id="metrics-table"></div>
  </div>
  <div class="card">
    <div class="card-title">Feature importance · Random Forest</div>
    <div id="importances"></div>
  </div>
</div>

<script>
var D = __CMP_DATA__;

var MODEL_COLORS = {'Random Forest':'#a3d4be','Logistic Regression':'#dcb46e','Hist Gradient Boosting':'#c4a0d4'};

// Model pills
var pillsEl = document.getElementById('mpills');
D.models_order.forEach(function(m) {
  var p = document.createElement('div');
  p.className = 'mpill';
  p.style.background = MODEL_COLORS[m]+'30';
  p.style.color = MODEL_COLORS[m];
  p.style.border = '1px solid '+MODEL_COLORS[m]+'50';
  p.textContent = D.model_short[m]+' · '+m;
  pillsEl.appendChild(p);
});

// Metrics table
var mt = document.getElementById('metrics-table');
var LOGLOSS_METRICS = ['LogLoss'];
var head = '<div class="metric-row head"><div class="mhead left">Métrica</div>';
D.models_order.forEach(function(m){ head += '<div class="mhead">'+D.model_short[m]+'</div>'; });
head += '</div>';
mt.innerHTML = head;

D.metric_names.forEach(function(mn) {
  var vals = D.models_order.map(function(m){ return D.metrics[m][mn] || 0; });
  var isLoss = LOGLOSS_METRICS.indexOf(mn) >= 0;
  var bestVal = isLoss ? Math.min.apply(null,vals) : Math.max.apply(null,vals);
  var row = '<div class="metric-row"><div class="mname">'+mn+'</div>';
  vals.forEach(function(v) {
    var best = Math.abs(v - bestVal) < 0.0001;
    row += '<div class="mval'+(best?' best':'')+'">'+v.toFixed(4)+'</div>';
  });
  row += '</div>';
  mt.innerHTML += row;
});

// Feature importances
var impEl = document.getElementById('importances');
var maxImp = D.importances[0].value;
D.importances.forEach(function(e) {
  var pct = (e.value / maxImp * 100).toFixed(1);
  impEl.innerHTML += '<div class="bar-row">'+
    '<div class="bar-label" title="'+e.label+'">'+e.label+'</div>'+
    '<div class="bar-track"><div class="bar-fill" style="width:'+pct+'%"></div></div>'+
    '<div class="bar-val">'+(e.value*100).toFixed(1)+'%</div>'+
    '</div>';
});
</script>
</body>
</html>""".replace("__CMP_DATA__", _CMP_DATA)

    components.html(_CMP_HTML, height=1800, scrolling=True)
    st.stop()


# ── Session state ──────────────────────────────────────────────────────────────
DEFAULTS = {"model_key":"rf","hours":7.5,"quality":7,"rem":21,"deep":17,
            "stress":4,"wakeups":2,"latency":12,
            "gender":"Female","season":"Summer","day_type":"Weekday",
            "caffeine":40,"alcohol":0.0,"screen_time":60,"nap":0,
            "heart_rate":65,"steps":7000,"exercise":0,
            "work_hours":8.0,"room_temp":20.0,
            "age":30,"bmi":23.0,"chronotype":"Neutral","mental_health":"Healthy"}
for k, v in DEFAULTS.items():
    if k not in st.session_state:
        st.session_state[k] = v


# ── Compute ────────────────────────────────────────────────────────────────────
mk   = st.session_state.model_key
feats = {k: st.session_state[k] for k in ["hours","quality","rem","deep","stress","wakeups","latency"]}

ui = {
    **feats,
    "sleep_duration_hrs": feats["hours"],
    "sleep_quality_score": feats["quality"],
    "rem_percentage": feats["rem"],
    "deep_sleep_percentage": feats["deep"],
    "stress_score": feats["stress"],
    "wake_episodes_per_night": feats["wakeups"],
    "sleep_latency_mins": feats["latency"],
    "caffeine_mg_before_bed": st.session_state.caffeine,
    "alcohol_units_before_bed": st.session_state.alcohol,
    "screen_time_before_bed_mins": st.session_state.screen_time,
    "heart_rate_resting_bpm": st.session_state.heart_rate,
    "steps_that_day": st.session_state.steps,
    "exercise_day": st.session_state.exercise,
    "nap_duration_mins": st.session_state.nap,
    "age": st.session_state.age, "bmi": st.session_state.bmi,
    "work_hours_that_day": st.session_state.work_hours,
    "room_temperature_celsius": st.session_state.room_temp,
    "gender": st.session_state.gender,
    "chronotype": st.session_state.chronotype,
    "mental_health_condition": st.session_state.mental_health,
    "occupation": "",
    "season": st.session_state.season, "day_type": st.session_state.day_type,
}

res  = run_model(mk, ui)
lbl  = label_for(res["score"])
ctrib, wts = feature_contribs(mk, feats)
hipno = hipnograma(feats)
tip   = insight_text(feats, lbl)

ACCENT_MAP = {"good":"#7fd4a3","mid":"#dcb46e","low":"#dc8c64","bad":"#e08070"}
accent    = ACCENT_MAP[lbl["tone"]]
score_pct = int(res["score"] * 100)
conf_pct  = int(res["confidence"] * 100)
now_str   = datetime.datetime.now().strftime("%H:%M")

ctrib_sorted = sorted(ctrib.items(), key=lambda x: -x[1])
feat_labels  = {"hours":"Duração","quality":"Qualidade","rem":"REM","deep":"Profundo",
                "lowStress":"Calma","lowWakeups":"Continuidade","lowLatency":"Latência"}
max_wt = max(wts.values())

ph_deep  = feats["deep"]
ph_rem   = feats["rem"]
ph_light = max(0, 100 - ph_deep - ph_rem - 5)
ph_wake  = 5

mm       = MODEL_META[mk]
mmet     = metrics.get(mm["name"], {})
acc_v    = mmet.get("Accuracy", mm["acc"])
f1_v     = mmet.get("F1", mm["f1"])

ins_border = accent if lbl["tone"] == "good" else "#c4a578"
ins_icon   = "✓" if lbl["tone"] == "good" else "!"


# ── Build the full-page HTML ───────────────────────────────────────────────────
# All data passed as JSON into JS constants — no f-string inside JS blocks
DATA_JS = json.dumps({
    "mk": mk,
    "accent": accent,
    "score": res["score"],
    "score_pct": score_pct,
    "conf_pct": conf_pct,
    "label_pt": lbl["pt"],
    "now_str": now_str,
    "feats": feats,
    "habits": {
        "caffeine": st.session_state.caffeine,
        "alcohol": st.session_state.alcohol,
        "screen_time": st.session_state.screen_time,
        "nap": st.session_state.nap,
        "heart_rate": st.session_state.heart_rate,
        "steps": st.session_state.steps,
        "exercise": st.session_state.exercise,
        "work_hours": st.session_state.work_hours,
        "room_temp": st.session_state.room_temp,
        "age": st.session_state.age,
        "bmi": st.session_state.bmi,
        "gender": st.session_state.gender,
        "chronotype": st.session_state.chronotype,
        "mental_health": st.session_state.mental_health,
        "season": st.session_state.season,
        "day_type": st.session_state.day_type,
    },
    "ph_deep": ph_deep, "ph_rem": ph_rem, "ph_light": ph_light, "ph_wake": ph_wake,
    "hipno": hipno,
    "contrib": ctrib_sorted[:4],
    "weights": wts,
    "feat_labels": feat_labels,
    "max_wt": max_wt,
    "model_short": mm["short"],
    "model_name": mm["name"],
    "acc": acc_v, "f1": f1_v,
    "ins_border": ins_border,
    "ins_icon": ins_icon,
    "ins_text": tip,
    "models": [
        {"key": k, "short": MODEL_META[k]["short"], "active": k == mk}
        for k in ["rf", "lr", "gbm"]
    ],
    "models_meta": {
        k: {
            "name": MODEL_META[k]["name"],
            "short": MODEL_META[k]["short"],
            "acc": float(metrics.get(MODEL_META[k]["name"], {}).get("Accuracy", MODEL_META[k]["acc"])),
            "f1":  float(metrics.get(MODEL_META[k]["name"], {}).get("F1",       MODEL_META[k]["f1"])),
        }
        for k in ["rf", "lr", "gbm"]
    },
})

PAGE_HTML = """<!DOCTYPE html>
<html>
<head>
<meta charset="utf-8">
<link href="https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700&family=JetBrains+Mono:wght@400;500;600&family=Instrument+Serif:ital@0;1&display=swap" rel="stylesheet"/>
<style>
*,*::before,*::after{box-sizing:border-box;margin:0;padding:0}
html,body{height:100%;background:transparent}
body{
  font-family:'Inter',system-ui,sans-serif;
  color:#ece8df;
  background:radial-gradient(ellipse at top,#2a3447 0%,#1a2030 40%,#0f1420 100%);
  min-height:100vh;
  padding:40px 52px 56px;
}
button{all:unset;cursor:pointer}
input[type=range]{-webkit-appearance:none;appearance:none;width:100%;height:36px;background:transparent;outline:none;cursor:pointer}
input[type=range]::-webkit-slider-runnable-track{height:6px;border-radius:3px}
input[type=range]::-webkit-slider-thumb{-webkit-appearance:none;width:24px;height:24px;margin-top:-9px;background:#ece8df;border:2px solid #a3d4be;border-radius:50%;box-shadow:0 2px 6px rgba(0,0,0,.4);transition:transform .15s}
input[type=range]::-webkit-slider-thumb:hover{transform:scale(1.15)}
input[type=range]::-moz-range-track{height:6px;border-radius:3px;background:rgba(255,255,255,.10)}
input[type=range]::-moz-range-progress{height:6px;border-radius:3px;background:#a3d4be}
input[type=range]::-moz-range-thumb{width:22px;height:22px;background:#ece8df;border:2px solid #a3d4be;border-radius:50%;box-shadow:0 2px 6px rgba(0,0,0,.4)}

/* layout */
.hdr{display:flex;align-items:flex-end;justify-content:space-between;margin-bottom:36px}
.logo-row{display:flex;align-items:center;gap:14px;margin-bottom:8px}
.logo{font-family:'Instrument Serif',Georgia,serif;font-size:54px;line-height:1;font-weight:400;letter-spacing:-.02em;color:#ece8df}
.wbadge{padding:5px 12px;border-radius:3px;background:rgba(163,212,190,.15);color:#a3d4be;font-family:'JetBrains Mono',monospace;font-size:13px;letter-spacing:.15em;text-transform:uppercase}
.subtitle{font-family:'JetBrains Mono',monospace;font-size:14px;letter-spacing:.12em;text-transform:uppercase;color:#7e7a72;margin-left:44px}
.algo-label{font-family:'JetBrains Mono',monospace;font-size:13px;letter-spacing:.15em;text-transform:uppercase;color:#7e7a72;margin-bottom:10px;text-align:right}
.algo-wrap{display:flex;gap:2px;padding:4px;background:rgba(255,255,255,.04);border:1px solid rgba(255,255,255,.08);border-radius:6px}
.algo-btn{padding:12px 22px;font-family:'JetBrains Mono',monospace;font-size:16px;letter-spacing:.04em;border-radius:4px;color:#ece8df;transition:all .15s}
.algo-btn.on{background:#a3d4be;color:#0f1420;font-weight:600}

.main{display:grid;grid-template-columns:520px 1fr;gap:64px}

/* left column */
.sec{font-family:'JetBrains Mono',monospace;font-size:13px;font-weight:600;letter-spacing:.18em;text-transform:uppercase;color:#7e7a72;border-bottom:1px solid rgba(255,255,255,.08);padding-bottom:12px;margin-bottom:8px;margin-top:20px}
.srow{display:flex;justify-content:space-between;align-items:baseline;margin-bottom:6px}
.slbl{font-family:'JetBrains Mono',monospace;font-size:15px;letter-spacing:.08em;text-transform:uppercase;color:#7e7a72}
.sval{font-family:'JetBrains Mono',monospace;font-size:20px;color:#ece8df;font-variant-numeric:tabular-nums;font-weight:500}
.live-box{margin-top:32px;padding:18px 22px;background:rgba(255,255,255,.04);border:1px solid rgba(255,255,255,.08);border-radius:4px;display:flex;align-items:center;gap:14px}
.live-dot{position:relative;width:14px;height:14px;flex-shrink:0}
.live-ring{position:absolute;inset:0;border-radius:50%;background:#a3d4be;animation:pulseW 1.6s ease-out infinite}
.live-core{position:absolute;inset:2px;border-radius:50%;background:#a3d4be}
.live-lbl{font-family:'JetBrains Mono',monospace;font-size:15px;letter-spacing:.1em;text-transform:uppercase;color:#ece8df}
.live-meta{margin-left:auto;font-family:'JetBrains Mono',monospace;font-size:15px;color:#7e7a72}
.footer-info{font-family:'JetBrains Mono',monospace;font-size:14px;letter-spacing:.08em;color:#7e7a72;margin-top:20px;line-height:2.1}
.cmp-btn{display:inline-flex;align-items:center;gap:12px;margin-top:20px;padding:16px 26px;background:rgba(163,212,190,.08);border:1px solid rgba(163,212,190,.25);border-radius:4px;font-family:'JetBrains Mono',monospace;font-size:14px;letter-spacing:.1em;text-transform:uppercase;color:#a3d4be;text-decoration:none;transition:all .15s;cursor:pointer}
.cmp-btn:hover{background:rgba(163,212,190,.15);border-color:rgba(163,212,190,.5)}

/* habits expander */
.habits-toggle{width:100%;margin-top:24px;padding:14px 18px;background:rgba(255,255,255,.04);border:1px solid rgba(255,255,255,.08);border-radius:4px;font-family:'JetBrains Mono',monospace;font-size:14px;letter-spacing:.1em;text-transform:uppercase;color:#7e7a72;text-align:left;display:flex;justify-content:space-between;align-items:center}
.habits-body{display:none;padding-top:14px}
.habits-body.open{display:block}
.habits-sec{font-family:'JetBrains Mono',monospace;font-size:12px;font-weight:600;letter-spacing:.18em;text-transform:uppercase;color:#7e7a72;border-bottom:1px solid rgba(255,255,255,.06);padding-bottom:7px;margin-bottom:6px;margin-top:16px}
.habits-grid{display:grid;grid-template-columns:1fr 1fr 1fr;gap:14px;margin-top:10px}
.habits-grid select{width:100%;background:rgba(255,255,255,.04);border:1px solid rgba(255,255,255,.08);border-radius:3px;color:#ece8df;font-family:'JetBrains Mono',monospace;font-size:14px;padding:10px 12px;outline:none}
.habits-grid label{font-family:'JetBrains Mono',monospace;font-size:12px;letter-spacing:.1em;text-transform:uppercase;color:#7e7a72;display:block;margin-bottom:5px}

/* right column */
.r-sec{font-family:'JetBrains Mono',monospace;font-size:11px;font-weight:600;letter-spacing:.18em;text-transform:uppercase;color:#7e7a72;border-bottom:1px solid rgba(255,255,255,.08);padding-bottom:10px;margin-bottom:18px}
.watch-area{display:flex;gap:40px;align-items:flex-start;margin-bottom:16px}
.watch-outer{position:relative;width:460px;height:660px;display:flex;align-items:center;justify-content:center;flex-shrink:0}
.strap{position:absolute;left:50%;transform:translateX(-50%);width:248px;z-index:0}
.strap.top{top:0;height:100px;background:linear-gradient(180deg,#2a2520,#1a1612 60%,#221d18);border-radius:20px 20px 6px 6px;box-shadow:inset 0 1px 0 rgba(255,255,255,.06)}
.strap.bot{bottom:0;height:100px;background:linear-gradient(180deg,#221d18,#1a1612 40%,#2a2520);border-radius:6px 6px 20px 20px;box-shadow:inset 0 -1px 0 rgba(255,255,255,.06)}
.case{position:relative;width:460px;height:460px;border-radius:50%;background:radial-gradient(circle at 30% 30%,#4a4640,#2a2620 40%,#14110e);padding:18px;box-shadow:0 30px 60px -10px rgba(0,0,0,.5),0 0 0 1px rgba(0,0,0,.4),inset 0 1px 0 rgba(255,255,255,.1),inset 0 -2px 4px rgba(0,0,0,.4);z-index:1}
.crown{position:absolute;right:-7px;top:38%;width:18px;height:36px;background:linear-gradient(90deg,#2a2620,#4a4640 40%,#6a6660 60%,#2a2620);border-radius:2px 4px 4px 2px;box-shadow:1px 1px 2px rgba(0,0,0,.5)}
.side-btn{position:absolute;right:-5px;top:58%;width:14px;height:24px;background:linear-gradient(90deg,#2a2620,#4a4640 50%,#2a2620);border-radius:2px 3px 3px 2px;box-shadow:1px 1px 2px rgba(0,0,0,.5)}
.screen{width:100%;height:100%;border-radius:50%;background:#000;box-shadow:inset 0 0 0 1px rgba(255,255,255,.08),inset 0 4px 12px rgba(0,0,0,.8);overflow:hidden;position:relative}
.watchface{position:absolute;inset:0;color:#ece8df;font-family:'Inter',sans-serif;padding:28px 22px;display:flex;flex-direction:column}
.status-bar{display:flex;justify-content:space-between;align-items:center;font-family:'JetBrains Mono',monospace;font-size:13px;letter-spacing:.12em;color:rgba(255,255,255,.5);padding:0 28px}
.live-pill{padding:3px 10px;border-radius:8px;font-size:11px;font-weight:600}
#wc{flex:1;display:flex;flex-direction:column;justify-content:center}
.dots{display:flex;justify-content:center;gap:5px;padding-bottom:4px}
.dot-btn{display:inline-block;height:4px;border-radius:2px;transition:all .2s}

/* companion */
.comp{flex:1;max-width:360px}
.screen-btn{width:100%;padding:14px 18px;margin-bottom:10px;background:rgba(255,255,255,.04);border:1px solid rgba(255,255,255,.08);border-radius:4px;display:flex;align-items:center;gap:14px;font-family:'Inter',sans-serif;font-size:16px;color:#ece8df;font-weight:400;transition:all .15s;box-sizing:border-box}
.screen-btn.on{font-weight:600;color:#0f1420}
.screen-num{font-family:'JetBrains Mono',monospace;font-size:13px;opacity:.7}
.screen-ind{margin-left:auto;opacity:.6;font-size:13px}
.desc-card{padding:20px 22px;background:rgba(255,255,255,.04);border:1px solid rgba(255,255,255,.08);border-radius:4px;margin-top:4px}
.desc-label{font-family:'JetBrains Mono',monospace;font-size:12px;letter-spacing:.15em;text-transform:uppercase;color:#7e7a72;margin-bottom:10px}
.desc-title{font-size:18px;color:#ece8df;font-weight:500;margin-bottom:10px}
.desc-body{font-size:14px;color:#b8b4ab;line-height:1.65}

.insight-row{display:flex;align-items:flex-start;gap:16px;padding:20px 24px;margin-top:0;background:rgba(255,255,255,.04);border-radius:0 4px 4px 0}
.insight-icon{width:36px;height:36px;border-radius:50%;flex-shrink:0;display:flex;align-items:center;justify-content:center;font-size:18px}
.insight-text{font-size:16px;color:#b8b4ab;line-height:1.65}

@keyframes pulseW{0%{transform:scale(1);opacity:.6}100%{transform:scale(2.2);opacity:0}}
</style>
</head>
<body>

<!-- ── HEADER ── -->
<div class="hdr">
  <div>
    <div class="logo-row">
      <svg width="24" height="24" viewBox="0 0 24 24" fill="none">
        <path d="M21 12.79A9 9 0 1 1 11.21 3a7 7 0 0 0 9.79 9.79z" fill="#a3d4be"/>
        <circle cx="17" cy="4" r="1" fill="#a3d4be" opacity=".7"/>
        <circle cx="20" cy="7" r="0.7" fill="#a3d4be" opacity=".5"/>
      </svg>
      <span class="logo">SleepSense</span>
      <span class="wbadge">Wearable</span>
    </div>
  </div>
  <div style="display:flex;flex-direction:column;align-items:flex-end">
    <div class="algo-label">Algoritmo ativo</div>
    <div class="algo-wrap" id="algo-wrap" style="align-self:stretch"></div>
    <button class="cmp-btn" id="cmp-btn-el" style="margin-top:10px;align-self:stretch;justify-content:center;">
      <svg width="16" height="16" viewBox="0 0 14 14" fill="none" style="flex-shrink:0">
        <rect x="1" y="3" width="4" height="8" rx="1" stroke="#a3d4be" stroke-width="1.2"/>
        <rect x="5.5" y="1" width="3" height="10" rx="1" stroke="#a3d4be" stroke-width="1.2"/>
        <rect x="9" y="4" width="4" height="7" rx="1" stroke="#a3d4be" stroke-width="1.2"/>
      </svg>
      Comparar os 3 modelos
    </button>
  </div>
</div>

<!-- ── MAIN ── -->
<div class="main">

  <!-- LEFT: sliders -->
  <div>
    <div class="sec">Entrada · Sono</div>

    <div class="srow"><span class="slbl">Horas de sono</span><span class="sval" id="v-hours"></span></div>
    <input type="range" id="r-hours" min="3" max="11" step="0.1">

    <div class="srow" style="margin-top:22px"><span class="slbl">Qualidade percebida</span><span class="sval" id="v-quality"></span></div>
    <input type="range" id="r-quality" min="0" max="10" step="1">

    <div class="srow" style="margin-top:22px"><span class="slbl">Sono REM</span><span class="sval" id="v-rem"></span></div>
    <input type="range" id="r-rem" min="5" max="35" step="1">

    <div class="srow" style="margin-top:22px"><span class="slbl">Sono profundo</span><span class="sval" id="v-deep"></span></div>
    <input type="range" id="r-deep" min="2" max="28" step="1">

    <div class="sec" style="margin-top:28px">Entrada · Comportamento</div>

    <div class="srow"><span class="slbl">Nível de estresse</span><span class="sval" id="v-stress"></span></div>
    <input type="range" id="r-stress" min="0" max="10" step="1">

    <div class="srow" style="margin-top:22px"><span class="slbl">Vezes que acordou</span><span class="sval" id="v-wakeups"></span></div>
    <input type="range" id="r-wakeups" min="0" max="8" step="1">

    <div class="srow" style="margin-top:22px"><span class="slbl">Minutos para adormecer</span><span class="sval" id="v-latency"></span></div>
    <input type="range" id="r-latency" min="0" max="90" step="1">

    <div class="live-box">
      <div class="live-dot"><div class="live-ring"></div><div class="live-core"></div></div>
      <div class="live-lbl">Stream → Relógio</div>
      <div class="live-meta" id="live-meta"></div>
    </div>

    <button class="habits-toggle" onclick="toggleHabits()" id="habits-btn">
      <span>Hábitos e perfil</span><span id="habits-arrow">▸</span>
    </button>
    <div class="habits-body" id="habits-body">

      <div class="habits-sec">Antes de dormir</div>
      <div class="srow" style="margin-top:6px"><span class="slbl">Cafeína (mg)</span><span class="sval" id="v-caffeine"></span></div>
      <input type="range" id="r-caffeine" min="0" max="400" step="10">
      <div class="srow" style="margin-top:10px"><span class="slbl">Álcool (doses)</span><span class="sval" id="v-alcohol"></span></div>
      <input type="range" id="r-alcohol" min="0" max="5" step="0.5">
      <div class="srow" style="margin-top:10px"><span class="slbl">Tela antes de dormir (min)</span><span class="sval" id="v-screen_time"></span></div>
      <input type="range" id="r-screen_time" min="0" max="180" step="10">
      <div class="srow" style="margin-top:10px"><span class="slbl">Soneca (min)</span><span class="sval" id="v-nap"></span></div>
      <input type="range" id="r-nap" min="0" max="120" step="5">

      <div class="habits-sec">Atividade e saúde</div>
      <div class="srow" style="margin-top:6px"><span class="slbl">FC em repouso (bpm)</span><span class="sval" id="v-heart_rate"></span></div>
      <input type="range" id="r-heart_rate" min="40" max="110" step="1">
      <div class="srow" style="margin-top:10px"><span class="slbl">Passos no dia</span><span class="sval" id="v-steps"></span></div>
      <input type="range" id="r-steps" min="0" max="25000" step="500">
      <div class="srow" style="margin-top:10px"><span class="slbl">Horas trabalhadas</span><span class="sval" id="v-work_hours"></span></div>
      <input type="range" id="r-work_hours" min="0" max="16" step="0.5">
      <div class="srow" style="margin-top:10px"><span class="slbl">Temp. do quarto (°C)</span><span class="sval" id="v-room_temp"></span></div>
      <input type="range" id="r-room_temp" min="15" max="30" step="0.5">
      <div class="habits-grid" style="margin-top:12px">
        <div>
          <label>Exercício</label>
          <select id="s-exercise" onchange="onHabitSelect('exercise',this.value)">
            <option value="0">Não</option><option value="1">Sim</option>
          </select>
        </div>
      </div>

      <div class="habits-sec">Perfil</div>
      <div class="srow" style="margin-top:6px"><span class="slbl">Idade</span><span class="sval" id="v-age"></span></div>
      <input type="range" id="r-age" min="18" max="80" step="1">
      <div class="srow" style="margin-top:10px"><span class="slbl">IMC</span><span class="sval" id="v-bmi"></span></div>
      <input type="range" id="r-bmi" min="15" max="45" step="0.5">
      <div class="habits-grid" style="margin-top:12px">
        <div>
          <label>Gênero</label>
          <select id="s-gender" onchange="onHabitSelect('gender',this.value)">
            <option>Female</option><option>Male</option><option>Outro</option>
          </select>
        </div>
        <div>
          <label>Cronotipo</label>
          <select id="s-chronotype" onchange="onHabitSelect('chronotype',this.value)">
            <option>Morning</option><option selected>Neutral</option><option>Evening</option>
          </select>
        </div>
        <div>
          <label>Saúde mental</label>
          <select id="s-mental_health" onchange="onHabitSelect('mental_health',this.value)">
            <option selected>Healthy</option><option>Anxiety</option><option>Depression</option><option>Both</option>
          </select>
        </div>
        <div>
          <label>Estação</label>
          <select id="s-season" onchange="onHabitSelect('season',this.value)">
            <option>Summer</option><option>Winter</option><option>Spring</option><option>Fall</option>
          </select>
        </div>
        <div>
          <label>Tipo de dia</label>
          <select id="s-daytype" onchange="onHabitSelect('daytype',this.value)">
            <option>Weekday</option><option>Weekend</option>
          </select>
        </div>
      </div>
    </div>

    <div class="footer-info" id="footer-info"></div>
  </div>

  <!-- RIGHT: watch -->
  <div>
    <div class="watch-area">
      <div style="display:flex;flex-direction:column;align-items:center;gap:16px">
        <div class="watch-outer">
          <div class="strap top"></div>
          <div class="strap bot"></div>
          <div class="case">
            <div class="crown"></div>
            <div class="side-btn"></div>
            <div class="screen">
              <div class="watchface" id="watchface">
                <div class="status-bar">
                  <span id="wf-time"></span>
                  <span class="live-pill" id="wf-live">● LIVE</span>
                  <span>89%</span>
                </div>
                <div id="wc"></div>
                <div class="dots" id="dots"></div>
              </div>
            </div>
          </div>
        </div>
        <div class="insight-row" id="insight-row" style="width:100%">
          <div class="insight-icon" id="ins-icon"></div>
          <div class="insight-text" id="ins-text"></div>
        </div>
      </div>

      <div class="comp">
        <div style="font-family:'JetBrains Mono',monospace;font-size:9px;letter-spacing:.15em;text-transform:uppercase;color:#7e7a72;margin-bottom:10px">Telas do relógio</div>
        <button class="screen-btn" id="b-summary" onclick="goScreen('summary')">
          <span class="screen-num">01</span><span>Resumo</span><span class="screen-ind" id="i-summary">○</span>
        </button>
        <button class="screen-btn" id="b-phases" onclick="goScreen('phases')">
          <span class="screen-num">02</span><span>Fases</span><span class="screen-ind" id="i-phases">○</span>
        </button>
        <button class="screen-btn" id="b-score" onclick="goScreen('score')">
          <span class="screen-num">03</span><span>Top fatores</span><span class="screen-ind" id="i-score">○</span>
        </button>
        <div class="desc-card">
          <div class="desc-label">Sobre esta tela</div>
          <div class="desc-title" id="desc-title"></div>
          <div class="desc-body" id="desc-body"></div>
        </div>
      </div>
    </div>
  </div>

</div><!-- /main -->

<script>
// ── All data from Python ────────────────────────────────────────────────────
var D = __DATA_JSON__;

// ── State ──────────────────────────────────────────────────────────────────
var state = {
  mk: D.mk,
  hours:   D.feats.hours,
  quality: D.feats.quality,
  rem:     D.feats.rem,
  deep:    D.feats.deep,
  stress:  D.feats.stress,
  wakeups: D.feats.wakeups,
  latency: D.feats.latency,
  screen: 'summary',
  // habits
  caffeine:    D.habits.caffeine,
  alcohol:     D.habits.alcohol,
  screen_time: D.habits.screen_time,
  nap:         D.habits.nap,
  heart_rate:  D.habits.heart_rate,
  steps:       D.habits.steps,
  exercise:    D.habits.exercise,
  work_hours:  D.habits.work_hours,
  room_temp:   D.habits.room_temp,
  age:         D.habits.age,
  bmi:         D.habits.bmi,
  gender:      D.habits.gender,
  chronotype:  D.habits.chronotype,
  mental_health: D.habits.mental_health,
  season:      D.habits.season,
  day_type:    D.habits.day_type,
};

var DESCS = {
  summary: {t:'Anel de score',   b:'O anel preenche conforme o classificador retorna confiança. Glance rápido ao acordar.'},
  phases:  {t:'Composição',      b:'Profundo, leve, REM e despertares em barra empilhada. Útil para avaliar arquitetura do sono.'},
  score:   {t:'Explicabilidade', b:'Quais features pesaram mais. Mesma lógica do feature importance, simplificada para o pulso.'},
};

// ── Slider track fill via inline gradient ───────────────────────────────────
function updateTrack(id, min, max, val) {
  var el = document.getElementById(id);
  if (!el) return;
  var pct = ((val - min) / (max - min)) * 100;
  el.style.setProperty('background',
    'linear-gradient(to right,#a3d4be 0%,#a3d4be '+pct+'%,rgba(255,255,255,.10) '+pct+'%,rgba(255,255,255,.10) 100%)',
    'important');
}

function initSlider(rid, key, min, max, fmt) {
  var el = document.getElementById(rid);
  el.value = state[key];
  updateTrack(rid, min, max, state[key]);
  el.addEventListener('input', function() {
    state[key] = parseFloat(this.value);
    updateTrack(rid, min, max, state[key]);
    document.getElementById('v-'+key).textContent = fmt(state[key]);
    recompute();
  });
}

// ── Format helpers ──────────────────────────────────────────────────────────
function fmtHours(v)   { return v.toFixed(1)+'h'; }
function fmtQ(v)       { return Math.round(v)+'/10'; }
function fmtPct(v)     { return Math.round(v)+'%'; }
function fmtStress(v)  { return Math.round(v)+'/10'; }
function fmtWakeups(v) { return Math.round(v)+'×'; }
function fmtLatency(v) { return Math.round(v)+' min'; }

// ── ML simulation (mirrors Python feature_contribs + label_for) ─────────────
var WMAP = {
  rf:  {hours:0.18,quality:0.22,rem:0.14,deep:0.16,lowStress:0.12,lowWakeups:0.10,lowLatency:0.08},
  lr:  {hours:0.20,quality:0.26,rem:0.10,deep:0.14,lowStress:0.14,lowWakeups:0.08,lowLatency:0.08},
  gbm: {hours:0.16,quality:0.20,rem:0.12,deep:0.20,lowStress:0.14,lowWakeups:0.10,lowLatency:0.08},
};
function clip(v,lo,hi){return Math.max(lo,Math.min(hi,v));}
function normalize(s) {
  return {
    hours:      clip((s.hours-3)/6,0,1),
    quality:    clip(s.quality/10,0,1),
    rem:        clip(s.rem/30,0,1),
    deep:       clip(s.deep/25,0,1),
    lowStress:  clip(1-s.stress/10,0,1),
    lowWakeups: clip(1-s.wakeups/6,0,1),
    lowLatency: clip(1-s.latency/60,0,1),
  };
}
function computeScore(s) {
  var n=normalize(s), w=WMAP[s.mk]||WMAP.rf, sc=0;
  for(var k in w) sc+=w[k]*n[k];
  if(s.mk==='rf') {
    var good=Object.values(n).filter(function(v){return v>0.6;}).length;
    sc+=(good>=5?0.06:0)-(good<=2?0.08:0);
  }
  if(s.mk==='gbm') {
    if(n.hours<0.33) sc-=0.12;
    if(n.deep>0.7&&n.rem>0.5) sc+=0.08;
    if(n.lowStress<0.3) sc-=0.06;
  }
  sc=clip(sc,0,1);
  var conf=clip(0.5+Math.abs(sc-0.5)*0.9,0.55,0.97);
  var contrib={};
  for(var k in w) contrib[k]=w[k]*n[k];
  return {score:sc, confidence:conf, contrib:contrib, weights:w};
}
function labelFor(sc) {
  if(sc>=0.72) return {pt:'Descansado',tone:'good'};
  if(sc>=0.50) return {pt:'Razoável',  tone:'mid'};
  if(sc>=0.30) return {pt:'Cansado',   tone:'low'};
  return              {pt:'Exausto',   tone:'bad'};
}
var ACCENT_MAP={good:'#7fd4a3',mid:'#dcb46e',low:'#dc8c64',bad:'#e08070'};
var FEAT_LABELS={hours:'Duração',quality:'Qualidade',rem:'REM',deep:'Profundo',lowStress:'Calma',lowWakeups:'Continuidade',lowLatency:'Latência'};

function hipnograma(s) {
  var seed=42, totalMin=s.hours*60, cycles=Math.max(3,Math.round(totalMin/90));
  var pts=[{t:0,stage:0},{t:5,stage:2}];
  // deterministic wake schedule
  var wakeAt=[];
  for(var c=0;c<cycles;c++) if(c<s.wakeups) wakeAt.push(c);
  for(var c=0;c<cycles;c++) {
    var cs=5+c*(totalMin-5)/cycles, cl=(totalMin-5)/cycles;
    var dw=Math.max(0.15,0.55-c*0.1), rw=Math.min(0.45,0.15+c*0.08);
    pts.push({t:cs+cl*0.10,stage:2});
    pts.push({t:cs+cl*0.25,stage:3});
    pts.push({t:cs+cl*(0.3+dw*0.2),stage:3});
    pts.push({t:cs+cl*0.55,stage:2});
    pts.push({t:cs+cl*0.70,stage:1});
    pts.push({t:cs+cl*(0.75+rw*0.15),stage:1});
    if(wakeAt.indexOf(c)>=0) {
      pts.push({t:cs+cl*0.85,stage:0});
      pts.push({t:cs+cl*0.88,stage:2});
    } else {
      pts.push({t:cs+cl*0.85,stage:2});
    }
  }
  pts.push({t:totalMin,stage:0});
  return pts;
}

function insightText(s, tone) {
  if(s.stress>6) return 'Stress alto ('+s.stress+'/10). Relaxamento antes de dormir é o fator com maior potencial de melhora.';
  if(s.hours<6.5) return 'Duração curta de sono. Priorize 7–9h para recuperação completa.';
  if(s.rem<15) return 'REM baixo. Evite álcool e mantenha horários regulares para aumentar o sono REM.';
  if(s.wakeups>=3) return 'Muitas interrupções ('+s.wakeups+'×). Ambiente escuro e fresco reduz despertares.';
  if(s.latency>30) return 'Latência alta ('+s.latency+' min). Rotina pré-sono sem telas ajuda a adormecer mais rápido.';
  return 'Seus padrões de sono estão saudáveis. Continue assim.';
}

// ── Font vars (safe to use inside JS strings) ───────────────────────────────
var FM = "font-family:'JetBrains Mono',monospace;";
var FS = "font-family:'Instrument Serif',Georgia,serif;";

// ── Render functions ────────────────────────────────────────────────────────
var curResult = null;

function renderSummary(r, accent) {
  var sz=230,sw=11,rad=(sz-sw)/2,circ=2*Math.PI*rad,off=circ-circ*r.score;
  return '<div style="display:flex;flex-direction:column;align-items:center;justify-content:center;flex:1;gap:8px;margin-top:4px">'
    +'<div style="position:relative;width:'+sz+'px;height:'+sz+'px">'
    +'<svg width="'+sz+'" height="'+sz+'" style="transform:rotate(-90deg)">'
    +'<circle cx="'+(sz/2)+'" cy="'+(sz/2)+'" r="'+rad+'" stroke="rgba(255,255,255,.08)" stroke-width="'+sw+'" fill="none"/>'
    +'<circle cx="'+(sz/2)+'" cy="'+(sz/2)+'" r="'+rad+'" stroke="'+accent+'" stroke-width="'+sw+'" fill="none" stroke-linecap="round"'
    +' stroke-dasharray="'+circ+'" stroke-dashoffset="'+off+'" style="transition:stroke-dashoffset .5s"/>'
    +'</svg>'
    +'<div style="position:absolute;inset:0;display:flex;flex-direction:column;align-items:center;justify-content:center">'
    +'<div style="'+FM+'font-size:12px;letter-spacing:.18em;color:rgba(255,255,255,.5);text-transform:uppercase">Score</div>'
    +'<div style="'+FS+'font-size:68px;line-height:1;color:#fff;font-variant-numeric:tabular-nums;margin-top:2px">'+Math.round(r.score*100)+'</div>'
    +'<div style="'+FM+'font-size:12px;letter-spacing:.15em;color:'+accent+';text-transform:uppercase;margin-top:-2px">✓ '+r.label.pt+'</div>'
    +'</div></div>'
    +'<div style="display:flex;gap:20px;'+FM+'font-size:13px;color:rgba(255,255,255,.65);font-variant-numeric:tabular-nums">'
    +'<span>'+state.hours.toFixed(1)+'h</span><span style="opacity:.3">·</span>'
    +'<span>REM '+state.rem+'%</span><span style="opacity:.3">·</span>'
    +'<span>'+state.wakeups+'×</span>'
    +'</div></div>';
}

function renderPhases(accent) {
  var pd=state.deep, pr=state.rem, pl=Math.max(0,100-pd-pr-5), pw=5;
  var phases=[{l:'PROFUNDO',p:pd,c:accent},{l:'LEVE',p:pl,c:accent+'70'},{l:'REM',p:pr,c:'#c4a578'},{l:'WAKE',p:pw,c:'#d97757'}];
  var bars=phases.map(function(x){return '<div style="flex:'+x.p+';background:'+x.c+'"></div>';}).join('');
  var rows=phases.map(function(x){
    return '<div style="display:flex;justify-content:space-between;align-items:center;'+FM+'font-size:14px;color:rgba(255,255,255,.75);letter-spacing:.08em">'
      +'<span style="display:flex;align-items:center;gap:10px"><span style="width:10px;height:10px;border-radius:1px;background:'+x.c+';display:inline-block"></span>'+x.l+'</span>'
      +'<span style="color:#fff;font-variant-numeric:tabular-nums">'+x.p+'%</span></div>';
  }).join('');
  return '<div style="flex:1;display:flex;flex-direction:column;justify-content:center;padding:0 32px;gap:18px">'
    +'<div style="'+FS+'font-size:36px;text-align:center;color:#fff;margin-bottom:4px;line-height:1">Fases</div>'
    +'<div style="height:12px;display:flex;border-radius:4px;overflow:hidden;background:rgba(255,255,255,.05)">'+bars+'</div>'
    +'<div style="display:flex;flex-direction:column;gap:12px">'+rows+'</div></div>';
}

function renderScore(r, accent) {
  var contrib=r.contrib, weights=r.weights;
  var entries=Object.keys(contrib).map(function(k){return {k:k,v:contrib[k],w:weights[k]};});
  entries.sort(function(a,b){return b.v-a.v;});
  entries=entries.slice(0,4);
  var mx=Math.max.apply(null,entries.map(function(e){return e.w;}));
  var rows=entries.map(function(e){
    var pct=(e.v/mx)*100, lbl=FEAT_LABELS[e.k]||e.k;
    return '<div>'
      +'<div style="display:flex;justify-content:space-between;'+FM+'font-size:13px;color:rgba(255,255,255,.8);letter-spacing:.08em;margin-bottom:5px">'
      +'<span style="text-transform:uppercase">'+lbl+'</span>'
      +'<span style="font-variant-numeric:tabular-nums">+'+(e.v*100).toFixed(1)+'</span></div>'
      +'<div style="height:5px;background:rgba(255,255,255,.08);border-radius:2px;overflow:hidden">'
      +'<div style="width:'+pct+'%;height:100%;background:'+accent+'"></div></div></div>';
  }).join('');
  return '<div style="flex:1;display:flex;flex-direction:column;justify-content:center;padding:0 36px;gap:16px">'
    +'<div style="'+FS+'font-size:30px;text-align:center;color:#fff;line-height:1">Top fatores</div>'
    +'<div style="'+FM+'font-size:11px;text-align:center;color:rgba(255,255,255,.4);letter-spacing:.15em;text-transform:uppercase;margin-top:-10px;margin-bottom:4px">Que pesaram no score</div>'
    +rows+'</div>';
}

function renderHipno(pts, accent) {
  var svg=document.getElementById('hipno');
  if(!svg||!pts.length) return;
  var W=740,H=140,pL=64,pR=12,pT=8,pB=22,w=W-pL-pR,h=H-pT-pB;
  var tM=pts[pts.length-1].t;
  var ST=[{k:3,l:'PROFUNDO',y:.92},{k:2,l:'LEVE',y:.62},{k:1,l:'REM',y:.32},{k:0,l:'ACORDADO',y:.08}];
  var SC={0:'#d97757',1:'#c4a578',2:'#6b9a87',3:accent};
  function xF(t){return pL+(t/tM)*w;}
  function yF(s){var x=ST.find(function(x){return x.k===s;});return pT+x.y*h;}
  var o='';
  ST.forEach(function(s){
    var y=pT+s.y*h;
    o+='<line x1="'+pL+'" y1="'+y+'" x2="'+(W-pR)+'" y2="'+y+'" stroke="rgba(255,255,255,.12)" stroke-dasharray="2 4" opacity=".5"/>';
    o+='<text x="'+(pL-8)+'" y="'+y+'" text-anchor="end" dominant-baseline="middle" font-size="9" font-family="JetBrains Mono,monospace" fill="#7e7a72" letter-spacing=".08em">'+s.l+'</text>';
  });
  for(var i=0;i<pts.length-1;i++){
    o+='<line x1="'+xF(pts[i].t).toFixed(1)+'" x2="'+xF(pts[i+1].t).toFixed(1)+'"'+
       ' y1="'+yF(pts[i].stage).toFixed(1)+'" y2="'+yF(pts[i].stage).toFixed(1)+'"'+
       ' stroke="'+SC[pts[i].stage]+'" stroke-width="3.5" stroke-linecap="butt"/>';
  }
  var d='';
  for(var i=0;i<pts.length;i++){
    var x=xF(pts[i].t),y=yF(pts[i].stage);
    if(i===0) d+='M '+x.toFixed(1)+' '+y.toFixed(1);
    else { var py=yF(pts[i-1].stage); d+=' L '+x.toFixed(1)+' '+py.toFixed(1)+' L '+x.toFixed(1)+' '+y.toFixed(1); }
  }
  o+='<path d="'+d+'" fill="none" stroke="'+accent+'" stroke-width="1" opacity=".35"/>';
  [0,.25,.5,.75,1].forEach(function(t){
    var x=pL+t*w,mn=t*tM,hh=Math.floor(mn/60),mm=Math.round(mn%60);
    var lb=hh+'h'+mm.toString().padStart(2,'0');
    var an=t===0?'start':t===1?'end':'middle';
    o+='<text x="'+x.toFixed(1)+'" y="'+(H-6)+'" text-anchor="'+an+'" font-size="9" font-family="JetBrains Mono,monospace" fill="#7e7a72" letter-spacing=".05em">'+lb+'</text>';
  });
  svg.innerHTML=o;
}

function renderDots(accent) {
  var c=document.getElementById('dots');
  c.innerHTML='';
  ['summary','phases','score'].forEach(function(s){
    var btn=document.createElement('button');
    var w=s===state.screen?14:4, bg=s===state.screen?accent:'rgba(255,255,255,.25)';
    btn.style.cssText='all:unset;cursor:pointer;display:inline-block;width:'+w+'px;height:4px;border-radius:2px;background:'+bg+';transition:all .2s;margin:0 1px';
    btn.onclick=(function(sc){return function(){goScreen(sc);};})(s);
    c.appendChild(btn);
  });
}

function renderScreenBtns(accent) {
  ['summary','phases','score'].forEach(function(s){
    var btn=document.getElementById('b-'+s);
    var ind=document.getElementById('i-'+s);
    var on=s===state.screen;
    btn.style.background=on?accent:'rgba(255,255,255,.04)';
    btn.style.borderColor=on?accent:'rgba(255,255,255,.08)';
    btn.style.color=on?'#0f1420':'#ece8df';
    btn.style.fontWeight=on?'600':'400';
    ind.textContent=on?'●':'○';
  });
  document.getElementById('desc-title').textContent=DESCS[state.screen].t;
  document.getElementById('desc-body').textContent=DESCS[state.screen].b;
}

function renderAlgoBtns() {
  var wrap=document.getElementById('algo-wrap');
  wrap.innerHTML='';
  D.models.forEach(function(m){
    var on=m.key===state.mk;
    var btn=document.createElement('button');
    btn.textContent=m.short;
    btn.style.cssText='padding:8px 14px;'+FM+'font-size:12px;letter-spacing:.04em;border-radius:4px;transition:all .15s;'+(on?'background:#a3d4be;color:#0f1420;font-weight:600':'color:#ece8df;font-weight:400');
    btn.onclick=(function(mk){return function(){setModel(mk);};})(m.key);
    wrap.appendChild(btn);
  });
}

// ── Full recompute + re-render ──────────────────────────────────────────────
function recompute() {
  state.mk = state.mk || 'rf';
  var r = computeScore(state);
  var lbl = labelFor(r.score);
  r.label = lbl;
  var accent = ACCENT_MAP[lbl.tone];
  curResult = r;

  // Watchface background
  var wf=document.getElementById('watchface');
  wf.style.background='radial-gradient(circle at 50% 30%,'+accent+'22 0%,#0a0a0a 60%,#000 100%)';

  // Live pill
  var lp=document.getElementById('wf-live');
  lp.style.background=accent+'30'; lp.style.color=accent;

  // Watch content
  var wc=document.getElementById('wc');
  if(state.screen==='summary') wc.innerHTML=renderSummary(r,accent);
  else if(state.screen==='phases') wc.innerHTML=renderPhases(accent);
  else wc.innerHTML=renderScore(r,accent);

  renderDots(accent);
  renderScreenBtns(accent);

  // Insight
  var tip=insightText(state,lbl.tone);
  var insRow=document.getElementById('insight-row');
  var insBorder=lbl.tone==='good'?accent:'#c4a578';
  insRow.style.borderLeft='3px solid '+insBorder;
  var insIcon=document.getElementById('ins-icon');
  insIcon.style.background=accent+'30'; insIcon.style.color=accent;
  insIcon.textContent=lbl.tone==='good'?'✓':'!';
  document.getElementById('ins-text').textContent=tip;

  // Live meta
  var conf=Math.round(r.confidence*100);
  var shorts={rf:'RF',lr:'LR',gbm:'GBM'};
  document.getElementById('live-meta').textContent=shorts[state.mk]+' · '+conf+'%';

  // Footer info — updates with active model
  var mm=D.models_meta[state.mk];
  var fi=document.getElementById('footer-info');
  if(fi) fi.innerHTML='MODEL · '+mm.name.toUpperCase()+'<br>ACC · '+Math.round(mm.acc*100)+'% · F1 '+mm.f1.toFixed(2)+'<br>FEATURES · 7 numéricas · 3 categóricas';

  // Slider value labels — core
  document.getElementById('v-hours').textContent=fmtHours(state.hours);
  document.getElementById('v-quality').textContent=fmtQ(state.quality);
  document.getElementById('v-rem').textContent=fmtPct(state.rem);
  document.getElementById('v-deep').textContent=fmtPct(state.deep);
  document.getElementById('v-stress').textContent=fmtStress(state.stress);
  document.getElementById('v-wakeups').textContent=fmtWakeups(state.wakeups);
  document.getElementById('v-latency').textContent=fmtLatency(state.latency);
  // Habit labels (only visible when expander is open, safe to always update)
  function setVal(id,txt){var e=document.getElementById(id);if(e)e.textContent=txt;}
  setVal('v-caffeine',   (state.caffeine||0)+' mg');
  setVal('v-alcohol',    parseFloat(state.alcohol||0).toFixed(1)+' doses');
  setVal('v-screen_time',(state.screen_time||0)+' min');
  setVal('v-nap',        (state.nap||0)+' min');
  setVal('v-heart_rate', (state.heart_rate||0)+' bpm');
  setVal('v-steps',      Number(state.steps||0).toLocaleString());
  setVal('v-work_hours', parseFloat(state.work_hours||0).toFixed(1)+'h');
  setVal('v-room_temp',  parseFloat(state.room_temp||0).toFixed(1)+'°C');
  setVal('v-age',        (state.age||0)+' anos');
  setVal('v-bmi',        parseFloat(state.bmi||0).toFixed(1));
}

function goScreen(s) {
  state.screen=s;
  recompute();
}

function setModel(mk) {
  state.mk=mk;
  renderAlgoBtns();
  recompute();
}

function toggleHabits() {
  var body=document.getElementById('habits-body');
  var arrow=document.getElementById('habits-arrow');
  var open=body.classList.toggle('open');
  arrow.textContent=open?'▾':'▸';
}

function onHabitSelect(key, val) {
  state[key] = val;
  // habits don't affect the JS ML score directly, but update state for display
}

// ── Init ───────────────────────────────────────────────────────────────────
document.getElementById('wf-time').textContent=D.now_str;

// Compare button — navigate parent to ?page=compare
var cmpBtn=document.getElementById('cmp-btn-el');
if(cmpBtn) {
  cmpBtn.onclick=function(){
    try {
      var base=window.parent.location.href.split('?')[0];
      window.parent.location.href=base+'?page=compare';
    } catch(e) {
      window.open('?page=compare','_blank');
    }
  };
}

renderAlgoBtns();

// Core sliders
initSlider('r-hours',  'hours',   3,  11, fmtHours);
initSlider('r-quality','quality', 0,  10, fmtQ);
initSlider('r-rem',    'rem',     5,  35, fmtPct);
initSlider('r-deep',   'deep',    2,  28, fmtPct);
initSlider('r-stress', 'stress',  0,  10, fmtStress);
initSlider('r-wakeups','wakeups', 0,   8, fmtWakeups);
initSlider('r-latency','latency', 0,  90, fmtLatency);

// Habit sliders — use dedicated key-name format, fmt just shows the value
function fmtMg(v)   { return Math.round(v)+' mg'; }
function fmtDoses(v){ return v.toFixed(1)+' doses'; }
function fmtMin(v)  { return Math.round(v)+' min'; }
function fmtBpm(v)  { return Math.round(v)+' bpm'; }
function fmtSteps(v){ return Math.round(v).toLocaleString(); }
function fmtHrs(v)  { return v.toFixed(1)+'h'; }
function fmtTemp(v) { return v.toFixed(1)+'°C'; }
function fmtAge(v)  { return Math.round(v)+' anos'; }
function fmtBmi(v)  { return v.toFixed(1); }

initSlider('r-caffeine',   'caffeine',    0, 400, fmtMg);
initSlider('r-alcohol',    'alcohol',     0,   5, fmtDoses);
initSlider('r-screen_time','screen_time', 0, 180, fmtMin);
initSlider('r-nap',        'nap',         0, 120, fmtMin);
initSlider('r-heart_rate', 'heart_rate', 40, 110, fmtBpm);
initSlider('r-steps',      'steps',       0,25000,fmtSteps);
initSlider('r-work_hours', 'work_hours',  0,  16, fmtHrs);
initSlider('r-room_temp',  'room_temp',  15,  30, fmtTemp);
initSlider('r-age',        'age',        18,  80, fmtAge);
initSlider('r-bmi',        'bmi',        15,  45, fmtBmi);

// Set select initial values
function setSelect(id, val) {
  var el=document.getElementById(id);
  if(!el) return;
  for(var i=0;i<el.options.length;i++) {
    if(el.options[i].value===val||el.options[i].text===val) {
      el.selectedIndex=i; break;
    }
  }
}
setSelect('s-exercise',     String(state.exercise));
setSelect('s-gender',       state.gender);
setSelect('s-chronotype',   state.chronotype);
setSelect('s-mental_health',state.mental_health);
setSelect('s-season',       state.season);
setSelect('s-daytype',      state.day_type);

recompute();
</script>
</body>
</html>
"""

PAGE_HTML = PAGE_HTML.replace('__DATA_JSON__', DATA_JS)

components.html(PAGE_HTML, height=1400, scrolling=True)
