import streamlit as st
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
import seaborn as sns
from scipy import stats
from scipy.stats import shapiro, pearsonr
import statsmodels.api as sm
from statsmodels.stats.outliers_influence import variance_inflation_factor
from sklearn.cluster import KMeans
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import silhouette_score
import warnings
warnings.filterwarnings("ignore")

# ─────────────────────────────────────────────
# PAGE CONFIG
# ─────────────────────────────────────────────
st.set_page_config(
    page_title="Tourism Underperformance Analysis",
    page_icon="🏛️",
    layout="wide",
    initial_sidebar_state="expanded"
)

# ─────────────────────────────────────────────
# STYLE
# ─────────────────────────────────────────────
st.markdown("""
<style>
    .main { background-color: #0f172a; }
    .stApp { background-color: #0f172a; color: #e2e8f0; }
    section[data-testid="stSidebar"] { background-color: #1e293b; }
    .metric-card {
        background: linear-gradient(135deg, #1e293b, #0f2040);
        border: 1px solid #334155;
        border-radius: 12px;
        padding: 18px 20px;
        text-align: center;
        margin: 4px;
    }
    .metric-value { font-size: 2rem; font-weight: 800; }
    .metric-label { font-size: 0.75rem; color: #94a3b8; text-transform: uppercase; letter-spacing: 1px; margin-top: 4px; }
    .section-header {
        background: linear-gradient(90deg, #1e3a5f, transparent);
        border-left: 4px solid #3b82f6;
        padding: 10px 16px;
        border-radius: 0 8px 8px 0;
        margin: 24px 0 16px;
        font-weight: 700;
        font-size: 1.1rem;
    }
    .stDataFrame { border-radius: 8px; }
    h1, h2, h3 { color: #f1f5f9 !important; }
    .stMetric label { color: #94a3b8 !important; }
    .stSelectbox label, .stSlider label { color: #cbd5e1 !important; }
</style>
""", unsafe_allow_html=True)

# ─────────────────────────────────────────────
# CONSTANTS
# ─────────────────────────────────────────────
DV = "TPI"
IVs = ["Seasonality_Index", "Domestic_Tourists", "Growth_Pct_Approx.", "Foreign_Revenue_Percent"]

IV_LABELS = {
    "Seasonality_Index":       "Seasonality Index",
    "Domestic_Tourists":       "Domestic Tourists",
    "Growth_Pct_Approx.":    "Growth % (Approx.)",
    "Foreign_Revenue_Percent": "Foreign Revenue %",
}

COLORS = {"primary": "#3b82f6", "success": "#10b981", "warning": "#f59e0b", "danger": "#ef4444", "purple": "#8b5cf6"}
CLUSTER_COLORS = {"High Performer": "#10b981", "Mid Tier": "#f59e0b", "Underperformer": "#ef4444"}

# ─────────────────────────────────────────────
# DATA LOADING (HARDCODED)
# ─────────────────────────────────────────────
@st.cache_data
def load_data():
    try:
        # Tries to load the local file automatically
        df = pd.read_excel("ABA_Final_Project.xlsx")
        df.columns = (df.columns
                    .str.strip()
                    .str.replace(" ", "_")
                    .str.replace("%", "Pct")
                    .str.replace("(", "").str.replace(")", ""))
        df = df.dropna(subset=["TPI"]).copy()
        return df
    except FileNotFoundError:
        st.error("❌ Error: 'ABA_Final_Project.xlsx' not found in the directory.")
        st.stop()

@st.cache_data
def build_model(_df):
    data = _df[IVs + [DV]].dropna()
    X = data[IVs]
    y = data[DV]
    X_sm = sm.add_constant(X)
    model = sm.OLS(y, X_sm).fit()
    return model, X, y, data

@st.cache_data
def build_clusters(_df):
    data = _df[IVs + [DV]].dropna()
    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(data[IVs])
    
    inertias, silhouettes = [], []
    for k in range(2, 8):
        km = KMeans(n_clusters=k, random_state=42, n_init=10)
        km.fit(X_scaled)
        inertias.append(km.inertia_)
        silhouettes.append(silhouette_score(X_scaled, km.labels_))
    
    km3 = KMeans(n_clusters=3, random_state=42, n_init=10)
    labels = km3.fit_predict(X_scaled)
    data = data.copy()
    data["Cluster"] = labels
    
    cluster_tpi = data.groupby("Cluster")[DV].mean().sort_values(ascending=False)
    label_map = {
        cluster_tpi.index[0]: "High Performer",
        cluster_tpi.index[1]: "Mid Tier",
        cluster_tpi.index[2]: "Underperformer",
    }
    data["Cluster_Label"] = data["Cluster"].map(label_map)
    sil_score = silhouette_score(X_scaled, labels)
    return data, inertias, silhouettes, sil_score

# ─────────────────────────────────────────────
# INITIALIZE APP
# ─────────────────────────────────────────────
df = load_data()
model, X_model, y_model, reg_data = build_model(df)
cluster_data, inertias, silhouettes, sil_score = build_clusters(df)

# Add predictions & residuals back
df_full = df.copy()
df_full = df_full.merge(
    reg_data[IVs + [DV]].assign(
        TPI_Predicted=model.fittedvalues.values,
        Residual=model.resid.values,
        Std_Residual=(model.resid / model.resid.std()).values
    ),
    on=IVs + [DV],
    how="left"
)

def classify_residual(r):
    if pd.isna(r): return "No Data"
    if r < -1.5:   return "Critical Underperformer"
    if r < -0.5:   return "Moderate Underperformer"
    if r >  1.5:   return "Overachiever"
    return "As Expected"

df_full["Performance_Status"] = df_full["Std_Residual"].apply(classify_residual)

# ─────────────────────────────────────────────
# SIDEBAR
# ─────────────────────────────────────────────
with st.sidebar:
    st.markdown("## 🏛️ ABA Project")
    st.markdown("**Topic:** Underperforming Tourism States")
    st.markdown("---")
    st.markdown("### 📌 Variable Setup")
    st.markdown(f"**DV:** `{DV}`")
    for iv in IVs:
        st.markdown(f"  • `{IV_LABELS.get(iv, iv)}`")
    st.markdown("---")
    st.markdown("### ⚙️ Settings")
    alpha = st.slider("Significance level (α)", 0.01, 0.10, 0.05, 0.01)

# ─────────────────────────────────────────────
# MAIN HEADER
# ─────────────────────────────────────────────
st.markdown("""
<div style="background:linear-gradient(135deg,#0f2040,#1e3a5f);
            border:1px solid #1e40af; border-radius:16px; padding:32px 36px; margin-bottom:28px;">
  <div style="font-size:11px;color:#60a5fa;letter-spacing:3px;
              text-transform:uppercase;font-weight:700;margin-bottom:8px;">
    ABA ANALYTICS PROJECT
  </div>
  <h1 style="margin:0;font-size:2rem;font-weight:800;color:#f8fafc;line-height:1.2;">
    Underperforming Tourism States<br>
    <span style="color:#38bdf8;">Identification Dashboard</span>
  </h1>
</div>
""", unsafe_allow_html=True)

# ─────────────────────────────────────────────
# TOP METRICS
# ─────────────────────────────────────────────
col1, col2, col3, col4, col5 = st.columns(5)
metrics = [
    (col1, f"{model.rsquared*100:.1f}%", "R² Score", COLORS["success"]),
    (col2, f"{model.rsquared_adj*100:.1f}%", "Adjusted R²", COLORS["primary"]),
    (col3, f"{int(model.nobs)}", "Observations", COLORS["purple"]),
    (col4, f"{(df_full['Performance_Status'] == 'Critical Underperformer').sum()}", "Critical Underperformers", COLORS["danger"]),
    (col5, f"{(df_full['Performance_Status'] == 'Overachiever').sum()}", "Overachievers", COLORS["warning"]),
]
for col, val, lbl, clr in metrics:
    col.markdown(f'<div class="metric-card"><div class="metric-value" style="color:{clr};">{val}</div><div class="metric-label">{lbl}</div></div>', unsafe_allow_html=True)

# ─────────────────────────────────────────────
# TABS
# ─────────────────────────────────────────────
tab1, tab2, tab3, tab4, tab5 = st.tabs(["📊 EDA", "🔗 Correlation", "📐 Regression", "🤖 Clustering", "🎯 Underperformers"])

with tab1:
    st.markdown('<div class="section-header">📊 Descriptive Statistics</div>', unsafe_allow_html=True)
    st.dataframe(df_full[[DV] + IVs].describe().T.round(4), use_container_width=True)

with tab2:
    st.markdown('<div class="section-header">🔗 Pearson Correlation Heatmap</div>', unsafe_allow_html=True)
    fig, ax = plt.subplots(figsize=(10, 6))
    fig.patch.set_facecolor("#0f172a")
    sns.heatmap(df_full[[DV] + IVs].corr(), annot=True, cmap="RdYlGn", ax=ax)
    st.pyplot(fig)

with tab3:
    st.markdown('<div class="section-header">📐 OLS Regression Summary</div>', unsafe_allow_html=True)
    st.code(str(model.summary()))

with tab4:
    st.markdown('<div class="section-header">🤖 K-Means Cluster Profiles</div>', unsafe_allow_html=True)
    st.dataframe(cluster_data.groupby("Cluster_Label")[DV].agg(["count", "mean"]).round(4), use_container_width=True)

with tab5:
    st.markdown('<div class="section-header">📋 Critical Underperformers</div>', unsafe_allow_html=True)
    critical = df_full[df_full["Performance_Status"] == "Critical Underperformer"].sort_values("Std_Residual")
    st.dataframe(critical[[DV, "TPI_Predicted", "Std_Residual"] + IVs].round(4), use_container_width=True)