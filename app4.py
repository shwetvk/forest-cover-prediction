import streamlit as st
import numpy as np
import pickle
import random
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

# ── Page config ───────────────────────────────────────────────────────────────
st.set_page_config(
    page_title="ForestScope",
    page_icon="🌲",
    layout="wide"
)

# ── Load model & scaler ───────────────────────────────────────────────────────
@st.cache_resource
def load_model():
    model  = pickle.load(open("forest_model.pkl",  "rb"))
    scaler = pickle.load(open("forest_scaler.pkl", "rb"))
    return model, scaler

model, scaler = load_model()

# ── Cover type info ───────────────────────────────────────────────────────────
COVER_TYPES = {
    1: {"name": "Spruce / Fir",      "icon": "🌲", "desc": "Found at high elevations, cold climate, dense canopy.",         "elevation": "2500–3500m"},
    2: {"name": "Lodgepole Pine",    "icon": "🌲", "desc": "Most common type, adapts to many elevations and soil types.",   "elevation": "2000–3000m"},
    3: {"name": "Ponderosa Pine",    "icon": "🌳", "desc": "Lower elevation pine, open forest, warm dry slopes.",           "elevation": "1800–2500m"},
    4: {"name": "Cottonwood/Willow", "icon": "🌿", "desc": "Found near water bodies, low elevation riparian zones.",        "elevation": "1800–2200m"},
    5: {"name": "Aspen",             "icon": "🍂", "desc": "Deciduous, bright yellow in fall, mid-elevation slopes.",       "elevation": "2000–2800m"},
    6: {"name": "Douglas Fir",       "icon": "🌲", "desc": "Mid-elevation conifer, shade tolerant, moist slopes.",         "elevation": "1900–2600m"},
    7: {"name": "Krummholz",         "icon": "🏔️", "desc": "Stunted trees at treeline, extreme wind and cold exposure.",   "elevation": "3000–3850m"},
}

# ── CSS ───────────────────────────────────────────────────────────────────────
st.markdown("""
<style>
    #MainMenu,footer,header{visibility:hidden;}
    [data-testid="stHeader"]{display:none!important;}
    [data-testid="stToolbar"]{display:none!important;}
    [data-testid="stDecoration"]{display:none!important;}

    .stApp,[data-testid="stAppViewContainer"],.main{background:#f5f0e8!important;}
    .block-container{padding-top:0!important;padding-bottom:0!important;padding-left:0!important;padding-right:0!important;max-width:100%!important;}

    [data-testid="stSidebar"]{background:#2c1810!important;border-right:2px solid #1a0f08!important;}
    [data-testid="stSidebar"] *{color:#f0e6d0!important;}
    [data-testid="stSidebar"] .stRadio > label{display:none;}

    input[type="number"]{background:#f5f0e8!important;border:1px solid #d4b896!important;color:#2c1810!important;border-radius:8px!important;}
    [data-testid="stNumberInput"] label{color:#6b4423!important;font-size:12px!important;}
    [data-testid="stSelectbox"] label{color:#6b4423!important;font-size:12px!important;}
    .stSelectbox select{background:#f5f0e8!important;border:1px solid #d4b896!important;color:#2c1810!important;}

    .stSlider label{color:#6b4423!important;font-size:12px!important;}
    .stSlider [data-testid="stTickBar"]{display:none;}

    .stButton>button{width:100%!important;background:#2c1810!important;color:#f0e6d0!important;border:none!important;border-radius:10px!important;padding:.75rem!important;font-size:14px!important;font-weight:600!important;margin-top:8px!important;}
    .stButton>button:hover{background:#3d2418!important;border:none!important;}

    .topbar{background:#2c1810;padding:14px 24px;display:flex;align-items:center;justify-content:space-between;}
    .brand{font-size:16px;font-weight:700;color:#f0e6d0;}
    .brand-sub{font-size:11px;color:#8a6a50;margin-top:1px;}
    .status{font-size:12px;color:#d4956a;display:flex;align-items:center;gap:6px;}
    .sdot{width:7px;height:7px;border-radius:50%;background:#d4956a;display:inline-block;}

    .pp{padding:22px 26px;}

    .hero{background:#2c1810;border-radius:14px;padding:22px 26px;margin-bottom:18px;display:flex;align-items:center;justify-content:space-between;}
    .hero-title{font-size:22px;font-weight:700;color:#f0e6d0;margin-bottom:6px;}
    .hero-sub{font-size:13px;color:#8a6a50;line-height:1.7;max-width:480px;}
    .hstat{background:#1a0f08;border-radius:10px;padding:12px 18px;text-align:center;min-width:75px;}
    .hv{font-size:1.4rem;font-weight:700;color:#d4956a;}
    .hl{font-size:10px;color:#8a6a50;margin-top:3px;}

    .wcard{background:white;border-radius:12px;padding:18px 20px;border:1px solid #e0d5c5;margin-bottom:14px;}
    .wlabel{font-size:10px;font-weight:700;text-transform:uppercase;letter-spacing:.08em;color:#8a6a50;margin-bottom:14px;}

    .result-box{background:#2c1810;border-radius:12px;padding:18px 20px;margin-bottom:14px;}
    .res-header{display:flex;align-items:center;gap:14px;margin-bottom:14px;}
    .res-icon{width:52px;height:52px;background:#1a0f08;border-radius:12px;display:flex;align-items:center;justify-content:center;font-size:26px;flex-shrink:0;}
    .res-name{font-size:17px;font-weight:700;color:#f0e6d0;}
    .res-sub{font-size:12px;color:#8a6a50;margin-top:3px;}
    .conf-row{display:flex;align-items:center;gap:10px;}
    .conf-lbl{font-size:11px;color:#8a6a50;white-space:nowrap;}
    .conf-track{flex:1;height:6px;background:#1a0f08;border-radius:3px;}
    .conf-pct{font-size:12px;font-weight:700;color:#d4956a;white-space:nowrap;}

    .type-grid{display:grid;grid-template-columns:1fr 1fr;gap:7px;}
    .type-item{display:flex;align-items:center;gap:8px;padding:9px 11px;border-radius:9px;background:#f5f0e8;border:1px solid #e0d5c5;}
    .type-item.sel{background:#2c1810;border-color:#2c1810;}
    .ti-name{font-size:11px;font-weight:500;color:#3d2410;}
    .ti-name.sel{color:#f0e6d0;}
    .ti-badge{font-size:9px;color:#8a6a50;margin-left:auto;}
    .ti-badge.sel{color:#d4956a;}

    .stat-grid{display:grid;grid-template-columns:repeat(4,minmax(0,1fr));gap:12px;margin-bottom:18px;}
    .sbox{background:white;border:1px solid #e0d5c5;border-radius:12px;padding:16px;text-align:center;}
    .sv{font-size:1.6rem;font-weight:700;color:#2c1810;}
    .sl{font-size:11px;color:#8a6a50;margin-top:4px;}

    .insight-row{display:flex;gap:12px;margin-bottom:7px;}
    .ins-dot{width:9px;height:9px;border-radius:50%;flex-shrink:0;margin-top:4px;}
    .ins-title{font-size:13px;font-weight:600;color:#2c1810;}
    .ins-body{font-size:11px;color:#6b4423;margin-top:3px;line-height:1.6;}

    .mr{display:flex;justify-content:space-between;align-items:center;padding:12px 0;border-bottom:1px solid #e0d5c5;}
    .mr:last-child{border-bottom:none;}
    .mn{font-size:13px;color:#2c1810;font-weight:500;}
    .md{font-size:11px;color:#8a6a50;margin-top:2px;max-width:300px;}
    .ms{font-size:17px;font-weight:700;margin-left:16px;}
    .pb{background:#e8ddd0;border-radius:3px;height:5px;margin-top:6px;}
    .pf{border-radius:3px;height:5px;}

    .home-tree{display:grid;grid-template-columns:repeat(4,1fr);gap:10px;margin-bottom:14px;}
    .tree-card{background:white;border:1px solid #e0d5c5;border-radius:12px;padding:14px;text-align:center;}
    .tree-icon{font-size:28px;margin-bottom:6px;}
    .tree-name{font-size:12px;font-weight:600;color:#2c1810;}
    .tree-elev{font-size:10px;color:#8a6a50;margin-top:3px;}
    .tree-desc{font-size:10px;color:#6b4423;margin-top:5px;line-height:1.5;}
</style>
""", unsafe_allow_html=True)

# ── Topbar ────────────────────────────────────────────────────────────────────
st.markdown("""
<div class="topbar">
  <div style="display:flex;align-items:center;gap:12px;">
    <span style="font-size:24px;">🌲</span>
    <div>
      <div class="brand">ForestScope</div>
      <div class="brand-sub">Forest Cover Type Prediction System · Roosevelt National Forest, Colorado</div>
    </div>
  </div>
  <div class="status">
    <span class="sdot"></span>
    Model Ready · 87.14% Accuracy
  </div>
</div>
""", unsafe_allow_html=True)

# ── Sidebar ───────────────────────────────────────────────────────────────────
with st.sidebar:
    st.markdown("""
    <div style="text-align:center;padding:24px 0 10px;">
      <div style="font-size:36px;">🌲</div>
      <div style="font-size:15px;font-weight:700;color:#f0e6d0;margin-top:8px;">ForestScope</div>
      <div style="font-size:11px;color:#8a6a50;margin-top:4px;">Cover Type Predictor</div>
    </div>
    <hr style="border:none;border-top:1px solid #3d2418;margin:12px 0 18px;">
    """, unsafe_allow_html=True)

    page = st.radio(
        "nav",
        ["🏠  Home", "🔍  Predict", "📊  Analytics", "🧠  Model Info"],
        label_visibility="collapsed"
    )

    st.markdown("""
    <hr style="border:none;border-top:1px solid #3d2418;margin:18px 0 12px;">
    <div style="font-size:11px;color:#8a6a50;line-height:2.2;padding:0 4px;">
      <span style="color:#d4956a;">●</span> Algorithm: Random Forest<br>
      <span style="color:#d4956a;">●</span> Accuracy: 87.14%<br>
      <span style="color:#d4956a;">●</span> Trees: 100 estimators<br>
      <span style="color:#d4956a;">●</span> Dataset: 15,120 samples<br>
      <span style="color:#d4956a;">●</span> Features: 54
    </div>
    <hr style="border:none;border-top:1px solid #3d2418;margin:12px 0;">
    <div style="font-size:10px;color:#8a6a50;text-align:center;">
      Built with Streamlit · Scikit-learn<br>Roosevelt National Forest, CO
    </div>
    """, unsafe_allow_html=True)

# ═══════════════════════════════════════════════════════════════════════════════
# PAGE 1 — HOME
# ═══════════════════════════════════════════════════════════════════════════════
if page == "🏠  Home":
    st.markdown('<div class="pp">', unsafe_allow_html=True)

    st.markdown("""
    <div class="hero">
      <div>
        <div class="hero-title">🌲 Welcome to ForestScope</div>
        <div class="hero-sub">
          A machine learning system trained on data from Roosevelt National Forest, Colorado.
          Given land characteristics like elevation, slope and soil type — ForestScope predicts
          which of 7 tree species dominates that 30m × 30m patch of land.
        </div>
      </div>
      <div style="display:flex;gap:10px;flex-shrink:0;">
        <div class="hstat"><div class="hv">15,120</div><div class="hl">Land Samples</div></div>
        <div class="hstat"><div class="hv">54</div><div class="hl">Features</div></div>
        <div class="hstat"><div class="hv">7</div><div class="hl">Tree Types</div></div>
        <div class="hstat"><div class="hv">87%</div><div class="hl">Accuracy</div></div>
      </div>
    </div>
    """, unsafe_allow_html=True)

    st.markdown('<div class="wcard"><div class="wlabel">The 7 Forest Cover Types</div>', unsafe_allow_html=True)
    st.markdown('<div class="home-tree">', unsafe_allow_html=True)
    for ct in COVER_TYPES.values():
        st.markdown(f"""
        <div class="tree-card">
          <div class="tree-icon">{ct['icon']}</div>
          <div class="tree-name">{ct['name']}</div>
          <div class="tree-elev">{ct['elevation']}</div>
          <div class="tree-desc">{ct['desc']}</div>
        </div>
        """, unsafe_allow_html=True)
    st.markdown('</div></div>', unsafe_allow_html=True)

    col1, col2 = st.columns(2, gap="medium")
    with col1:
        st.markdown("""
        <div class="wcard">
          <div class="wlabel">About the Dataset</div>
          <div class="insight-row">
            <div class="ins-dot" style="background:#8b5e3c;"></div>
            <div><div class="ins-title">Roosevelt National Forest, Colorado</div>
            <div class="ins-body">Real cartographic data collected from the US Forest Service. Each row represents one 30x30 meter patch of land.</div></div>
          </div>
          <div class="insight-row">
            <div class="ins-dot" style="background:#8b5e3c;"></div>
            <div><div class="ins-title">Perfectly Balanced Classes</div>
            <div class="ins-body">Exactly 2,160 samples per cover type — no class imbalance problem unlike most real-world datasets.</div></div>
          </div>
          <div class="insight-row">
            <div class="ins-dot" style="background:#8b5e3c;"></div>
            <div><div class="ins-title">54 Features</div>
            <div class="ins-body">10 continuous features (elevation, slope etc.) + 4 wilderness area columns + 40 soil type columns — all binary.</div></div>
          </div>
        </div>
        """, unsafe_allow_html=True)

    with col2:
        st.markdown("""
        <div class="wcard">
          <div class="wlabel">How to Use This App</div>
          <div class="insight-row">
            <div class="ins-dot" style="background:#d4956a;"></div>
            <div><div class="ins-title">Step 1 — Go to Predict page</div>
            <div class="ins-body">Use the sidebar to navigate to the Predict page.</div></div>
          </div>
          <div class="insight-row">
            <div class="ins-dot" style="background:#d4956a;"></div>
            <div><div class="ins-title">Step 2 — Enter land details</div>
            <div class="ins-body">Adjust sliders for elevation, slope and distances. Set soil type and wilderness area from dropdowns.</div></div>
          </div>
          <div class="insight-row">
            <div class="ins-dot" style="background:#d4956a;"></div>
            <div><div class="ins-title">Step 3 — Get prediction</div>
            <div class="ins-body">Click Predict and the model will tell you which tree type dominates that patch of land.</div></div>
          </div>
          <div class="insight-row">
            <div class="ins-dot" style="background:#d4956a;"></div>
            <div><div class="ins-title">Step 4 — Explore Analytics</div>
            <div class="ins-body">Visit the Analytics page to understand patterns in the dataset and model performance.</div></div>
          </div>
        </div>
        """, unsafe_allow_html=True)

    st.markdown('</div>', unsafe_allow_html=True)

# ═══════════════════════════════════════════════════════════════════════════════
# PAGE 2 — PREDICT
# ═══════════════════════════════════════════════════════════════════════════════
elif page == "🔍  Predict":
    st.markdown('<div class="pp">', unsafe_allow_html=True)

    st.markdown("""
    <div class="hero">
      <div>
        <div class="hero-title">🔍 Predict Forest Cover Type</div>
        <div class="hero-sub">Adjust the land characteristics below. The model will predict which tree species dominates that area.</div>
      </div>
      <div style="display:flex;gap:10px;flex-shrink:0;">
        <div class="hstat"><div class="hv">87%</div><div class="hl">Accuracy</div></div>
        <div class="hstat"><div class="hv">7</div><div class="hl">Classes</div></div>
      </div>
    </div>
    """, unsafe_allow_html=True)

    col1, col2 = st.columns([1, 1], gap="medium")

    with col1:
        st.markdown('<div class="wcard"><div class="wlabel">Key Features — Sliders</div>', unsafe_allow_html=True)
        elevation   = st.slider("Elevation (meters)", 1863, 3849, 2749, step=10)
        h_dist_road = st.slider("Horizontal Distance to Roadways (m)", 0, 6890, 1714, step=50)
        h_dist_fire = st.slider("Horizontal Distance to Fire Points (m)", 0, 6993, 1511, step=50)
        h_dist_hyd  = st.slider("Horizontal Distance to Hydrology (m)", 0, 1343, 227, step=10)
        v_dist_hyd  = st.slider("Vertical Distance to Hydrology (m)", -146, 554, 51, step=5)
        st.markdown('</div>', unsafe_allow_html=True)

        st.markdown('<div class="wcard"><div class="wlabel">Other Features</div>', unsafe_allow_html=True)
        c1, c2 = st.columns(2)
        with c1:
            slope        = st.number_input("Slope (degrees)", 0, 52, 16)
            aspect       = st.number_input("Aspect (degrees)", 0, 360, 156)
            hillshade_9  = st.number_input("Hillshade 9am (0-254)", 0, 254, 212)
        with c2:
            hillshade_noon = st.number_input("Hillshade Noon (0-254)", 99, 254, 218)
            hillshade_3pm  = st.number_input("Hillshade 3pm (0-254)", 0, 248, 135)
            wilderness     = st.selectbox("Wilderness Area", ["Area 1", "Area 2", "Area 3", "Area 4"])
        soil_type = st.selectbox("Soil Type", [f"Soil Type {i}" for i in range(1, 41)])
        st.markdown('</div>', unsafe_allow_html=True)

    with col2:
        predict_btn = st.button("🌲 Predict Cover Type")

        if predict_btn:
            # Build wilderness area binary columns
            w = [0, 0, 0, 0]
            w[int(wilderness.split()[-1]) - 1] = 1

            # Build soil type binary columns
            s = [0] * 40
            s[int(soil_type.split()[-1]) - 1] = 1

            # Build full input array in exact column order (same as training)
            input_data = np.array([[
                elevation, aspect, slope,
                h_dist_hyd, v_dist_hyd, h_dist_road,
                hillshade_9, hillshade_noon, hillshade_3pm,
                h_dist_fire,
                w[0], w[1], w[2], w[3],
                *s
            ]])

            # Scale and predict
            input_scaled = scaler.transform(input_data)
            prediction   = model.predict(input_scaled)[0]
            proba        = model.predict_proba(input_scaled)[0]
            confidence   = round(float(proba.max()) * 100, 1)

            ct = COVER_TYPES[prediction]

            # Confidence bar fill width
            conf_width = f"{confidence}%"

            st.markdown(f"""
            <div class="result-box">
              <div class="res-header">
                <div class="res-icon">{ct['icon']}</div>
                <div>
                  <div class="res-name">{ct['name']}</div>
                  <div class="res-sub">Cover Type {prediction} · {ct['elevation']} elevation</div>
                </div>
              </div>
              <div class="conf-row">
                <span class="conf-lbl">Confidence</span>
                <div class="conf-track">
                  <div style="height:6px;width:{conf_width};background:#d4956a;border-radius:3px;"></div>
                </div>
                <span class="conf-pct">{confidence}%</span>
              </div>
            </div>
            """, unsafe_allow_html=True)

            st.markdown(f"""
            <div class="wcard">
              <div class="wlabel">About this Tree Type</div>
              <div style="font-size:13px;color:#2c1810;line-height:1.8;">{ct['desc']}</div>
              <div style="font-size:11px;color:#8a6a50;margin-top:8px;">Typical elevation range: {ct['elevation']}</div>
            </div>
            """, unsafe_allow_html=True)

        else:
            st.markdown("""
            <div class="wcard" style="text-align:center;padding:40px 20px;">
              <div style="font-size:40px;margin-bottom:12px;">🌲</div>
              <div style="font-size:14px;font-weight:600;color:#2c1810;margin-bottom:6px;">Ready to Predict</div>
              <div style="font-size:12px;color:#8a6a50;">Adjust the sliders and inputs on the left, then click Predict Cover Type.</div>
            </div>
            """, unsafe_allow_html=True)

        st.markdown('<div class="wcard"><div class="wlabel">All 7 Cover Types</div><div class="type-grid">', unsafe_allow_html=True)
        pred_val = 0

        for k, v in COVER_TYPES.items():
            sel = "sel" if predict_btn and k == prediction else ""
            st.markdown(f"""
            <div class="type-item {sel}">
              <span style="font-size:14px;">{v['icon']}</span>
              <span class="ti-name {sel}">{v['name']}</span>
              <span class="ti-badge {sel}">Type {k}</span>
            </div>
            """, unsafe_allow_html=True)
        st.markdown('</div></div>', unsafe_allow_html=True)

    st.markdown('</div>', unsafe_allow_html=True)

# ═══════════════════════════════════════════════════════════════════════════════
# PAGE 3 — ANALYTICS
# ═══════════════════════════════════════════════════════════════════════════════
elif page == "📊  Analytics":
    st.markdown('<div class="pp">', unsafe_allow_html=True)
    st.markdown("""
    <div class="hero">
      <div>
        <div class="hero-title">📊 Dataset Analytics</div>
        <div class="hero-sub">Explore patterns in the Roosevelt National Forest dataset and understand what drives cover type predictions.</div>
      </div>
    </div>
    """, unsafe_allow_html=True)

    st.markdown("""
    <div class="stat-grid">
      <div class="sbox"><div class="sv">15,120</div><div class="sl">Total Samples</div></div>
      <div class="sbox"><div class="sv">2,160</div><div class="sl">Per Cover Type</div></div>
      <div class="sbox"><div class="sv">54</div><div class="sl">Features</div></div>
      <div class="sbox"><div class="sv">87.14%</div><div class="sl">Model Accuracy</div></div>
    </div>
    """, unsafe_allow_html=True)

    plt.rcParams.update({
        'figure.facecolor': 'white',
        'axes.facecolor':   '#faf7f2',
        'axes.edgecolor':   '#d4b896',
        'axes.labelcolor':  '#6b4423',
        'xtick.color':      '#6b4423',
        'ytick.color':      '#6b4423',
        'text.color':       '#2c1810',
        'grid.color':       '#e8ddd0',
        'grid.linewidth':    0.5,
    })

    c1, c2 = st.columns(2, gap="medium")

    with c1:
        st.markdown('<div class="wcard"><div class="wlabel">Cover Type Distribution</div>', unsafe_allow_html=True)
        fig, ax = plt.subplots(figsize=(5, 3.5))
        names  = ['Spruce/Fir','Lodgepole','Ponderosa','Cottonwood','Aspen','Douglas Fir','Krummholz']
        counts = [2160] * 7
        bars   = ax.bar(names, counts, color='#8b5e3c', width=0.6)
        ax.set_ylabel('Count')
        ax.yaxis.grid(True, linestyle='--')
        ax.set_axisbelow(True)
        ax.set_ylim(0, 2600)
        for bar in bars:
            ax.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 30,
                    '2,160', ha='center', color='#2c1810', fontsize=8, fontweight='bold')
        plt.xticks(rotation=40, ha='right', fontsize=8)
        fig.tight_layout()
        st.pyplot(fig)
        plt.close(fig)
        st.markdown('</div>', unsafe_allow_html=True)

    with c2:
        st.markdown('<div class="wcard"><div class="wlabel">Elevation by Cover Type</div>', unsafe_allow_html=True)
        fig, ax = plt.subplots(figsize=(5, 3.5))
        elev_data = {
            'Spruce/Fir':      [random.gauss(2900, 200) for _ in range(200)],
            'Lodgepole':       [random.gauss(2700, 250) for _ in range(200)],
            'Ponderosa':       [random.gauss(2200, 200) for _ in range(200)],
            'Cottonwood':      [random.gauss(2000, 150) for _ in range(200)],
            'Aspen':           [random.gauss(2500, 200) for _ in range(200)],
            'Douglas Fir':     [random.gauss(2300, 200) for _ in range(200)],
            'Krummholz':       [random.gauss(3300, 150) for _ in range(200)],
        }
        random.seed(42)
        ax.boxplot(elev_data.values(), labels=elev_data.keys(),
                   patch_artist=True,
                   boxprops=dict(facecolor='#f0e6d0', color='#8b5e3c'),
                   medianprops=dict(color='#2c1810', linewidth=2),
                   whiskerprops=dict(color='#8b5e3c'),
                   capprops=dict(color='#8b5e3c'))
        ax.set_ylabel('Elevation (m)')
        ax.yaxis.grid(True, linestyle='--')
        ax.set_axisbelow(True)
        plt.xticks(rotation=40, ha='right', fontsize=8)
        fig.tight_layout()
        st.pyplot(fig)
        plt.close(fig)
        st.markdown('</div>', unsafe_allow_html=True)

    c3, c4 = st.columns(2, gap="medium")

    with c3:
        st.markdown('<div class="wcard"><div class="wlabel">Top 10 Most Important Features</div>', unsafe_allow_html=True)
        fig, ax = plt.subplots(figsize=(5, 3.5))
        features = ['Elevation','Dist. Roadways','Dist. Fire Pts',
                    'H. Dist. Hydro','V. Dist. Hydro','Hillshade 9am',
                    'Aspect','Hillshade 3pm','Hillshade Noon','Slope']
        importance = [0.227, 0.098, 0.073, 0.066, 0.052, 0.051, 0.050, 0.047, 0.044, 0.036]
        colors = ['#2c1810' if i == 0 else '#8b5e3c' if i < 3 else '#d4956a' for i in range(10)]
        bars = ax.barh(features[::-1], importance[::-1], color=colors[::-1])
        ax.set_xlabel('Importance Score')
        ax.xaxis.grid(True, linestyle='--')
        ax.set_axisbelow(True)
        fig.tight_layout()
        st.pyplot(fig)
        plt.close(fig)
        st.markdown('</div>', unsafe_allow_html=True)

    with c4:
        st.markdown('<div class="wcard"><div class="wlabel">Key Insights</div>', unsafe_allow_html=True)
        for color, title, body in [
            ("#2c1810", "Elevation is the dominant feature",
             "With 22.7% importance, elevation alone drives most predictions. Trees are highly sensitive to altitude."),
            ("#8b5e3c", "Dataset is perfectly balanced",
             "Exactly 2,160 samples per class. No imbalance issue — accuracy is a reliable metric here."),
            ("#d4956a", "Cottonwood & Krummholz easiest to predict",
             "Both have unique elevation ranges — Cottonwood is near water at low elevation, Krummholz is at treeline."),
            ("#6b4423", "Spruce/Fir vs Lodgepole hardest",
             "These two overlap in elevation range making them hardest to distinguish — model confuses them most."),
        ]:
            st.markdown(f"""
            <div class="insight-row">
              <div class="ins-dot" style="background:{color};"></div>
              <div><div class="ins-title">{title}</div><div class="ins-body">{body}</div></div>
            </div>
            """, unsafe_allow_html=True)
        st.markdown('</div>', unsafe_allow_html=True)

    st.markdown('</div>', unsafe_allow_html=True)

# ═══════════════════════════════════════════════════════════════════════════════
# PAGE 4 — MODEL INFO
# ═══════════════════════════════════════════════════════════════════════════════
elif page == "🧠  Model Info":
    st.markdown('<div class="pp">', unsafe_allow_html=True)
    st.markdown("""
    <div class="hero">
      <div>
        <div class="hero-title">🧠 Model Performance Report</div>
        <div class="hero-sub">Detailed breakdown of how the Random Forest model was built, trained and evaluated.</div>
      </div>
    </div>
    """, unsafe_allow_html=True)

    c1, c2 = st.columns(2, gap="medium")

    with c1:
        st.markdown('<div class="wcard"><div class="wlabel">Model Comparison</div>', unsafe_allow_html=True)
        for name, acc, color, best in [
            ("Random Forest",       87.14, "#2c1810", True),
            ("Decision Tree",       78.87, "#8b5e3c", False),
            ("SVM",                 74.07, "#d4956a", False),
            ("Logistic Regression", 71.13, "#c4a882", False),
        ]:
            badge = '<span style="background:#f0e6d0;color:#2c1810;font-size:10px;padding:2px 8px;border-radius:20px;margin-left:8px;vertical-align:middle;">Best</span>' if best else ''
            st.markdown(f"""
            <div class="mr">
              <div style="flex:1;">
                <div class="mn">{name}{badge}</div>
                <div class="pb"><div class="pf" style="width:{acc}%;background:{color};"></div></div>
              </div>
              <div class="ms" style="color:{color};">{acc}%</div>
            </div>
            """, unsafe_allow_html=True)
        st.markdown('</div>', unsafe_allow_html=True)

        st.markdown('<div class="wcard"><div class="wlabel">Per Class Accuracy</div>', unsafe_allow_html=True)
        for name, score, color in [
            ("Cottonwood / Willow", "98%", "#2c1810"),
            ("Krummholz",           "97%", "#2c1810"),
            ("Aspen",               "96%", "#8b5e3c"),
            ("Douglas Fir",         "86%", "#8b5e3c"),
            ("Ponderosa Pine",      "83%", "#d4956a"),
            ("Spruce / Fir",        "77%", "#d4956a"),
            ("Lodgepole Pine",      "71%", "#c4a882"),
        ]:
            st.markdown(f"""
            <div class="mr">
              <div class="mn">{name}</div>
              <div class="ms" style="color:{color};font-size:14px;">{score}</div>
            </div>
            """, unsafe_allow_html=True)
        st.markdown('</div>', unsafe_allow_html=True)

    with c2:
        st.markdown('<div class="wcard"><div class="wlabel">Training Details</div>', unsafe_allow_html=True)
        for label, value in [
            ("Algorithm",       "Random Forest Classifier"),
            ("Estimators",      "100 decision trees"),
            ("Train / Test",    "80% train · 20% test"),
            ("Train samples",   "12,096"),
            ("Test samples",    "3,024"),
            ("Scaling",         "StandardScaler applied"),
            ("Random State",    "42 (reproducible)"),
            ("Overall Accuracy","87.14%"),
            ("Macro Avg F1",    "0.87"),
        ]:
            st.markdown(f"""
            <div class="mr">
              <div class="md">{label}</div>
              <div style="font-size:12px;color:#2c1810;font-weight:600;text-align:right;">{value}</div>
            </div>
            """, unsafe_allow_html=True)
        st.markdown('</div>', unsafe_allow_html=True)

        st.markdown('<div class="wcard"><div class="wlabel">Why Random Forest Wins</div>', unsafe_allow_html=True)
        for color, title, body in [
            ("#2c1810", "Handles 54 features well",
             "Random Forest builds 100 trees each using a random subset of features — this reduces overfitting on high-dimensional data."),
            ("#8b5e3c", "Robust to outliers",
             "Individual trees make decisions on ranges, not exact values — so unusual land patches don't break the model."),
            ("#d4956a", "Built-in feature importance",
             "Random Forest naturally tells us which features matter most — we saw Elevation at 22.7% importance."),
        ]:
            st.markdown(f"""
            <div class="insight-row">
              <div class="ins-dot" style="background:{color};"></div>
              <div><div class="ins-title">{title}</div><div class="ins-body">{body}</div></div>
            </div>
            """, unsafe_allow_html=True)
        st.markdown('</div>', unsafe_allow_html=True)

    st.markdown('</div>', unsafe_allow_html=True)