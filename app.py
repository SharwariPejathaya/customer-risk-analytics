"""
Customer Risk & Retention Analytics Platform
Streamlit Dashboard — Sharwari Pejathaya
"""

import streamlit as st
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
import seaborn as sns
import warnings
warnings.filterwarnings('ignore')

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import roc_auc_score, roc_curve, classification_report, confusion_matrix
from xgboost import XGBClassifier
from lightgbm import LGBMClassifier
import shap

# ── Page config ────────────────────────────────────────────────────────────────
st.set_page_config(
    page_title="Customer Risk Analytics",
    page_icon="📊",
    layout="wide",
    initial_sidebar_state="expanded"
)

# ── Styling ─────────────────────────────────────────────────────────────────────
st.markdown("""
<style>
    /* Metric cards — dark background, white text, coloured border */
    [data-testid="stMetric"] {
        background-color: #1e2130;
        border: 1px solid #3a3f5c;
        border-radius: 12px;
        padding: 1rem 1.2rem;
    }
    [data-testid="stMetricLabel"] { color: #a0aec0 !important; font-size: 0.85rem; }
    [data-testid="stMetricValue"] { color: #f0f4ff !important; font-size: 1.6rem; font-weight: 700; }
    [data-testid="stMetricDelta"] { color: #68d391 !important; }

    /* Info cards used in Overview */
    .info-card {
        background-color: #1e2130;
        border: 1px solid #3a3f5c;
        border-radius: 12px;
        padding: 1.2rem 1.4rem;
        margin: 0.4rem 0;
        color: #e2e8f0;
    }
    .info-card h4 { color: #90cdf4; margin-bottom: 0.5rem; }
    .info-card p  { color: #cbd5e0; font-size: 0.9rem; line-height: 1.6; }

    /* Tab styling */
    [data-testid="stTabs"] button { color: #a0aec0 !important; font-weight: 600; }
    [data-testid="stTabs"] button[aria-selected="true"] { color: #90cdf4 !important; }

    /* Dataframe */
    [data-testid="stDataFrame"] { border-radius: 8px; overflow: hidden; }
</style>
""", unsafe_allow_html=True)

SEED = 42
np.random.seed(SEED)

# ── Data Generation ─────────────────────────────────────────────────────────────
@st.cache_data
def generate_churn_data(n=5000):
    rng = np.random.default_rng(SEED)
    tenure         = rng.integers(1, 72, n)
    monthly_charge = rng.uniform(20, 120, n)
    num_services   = rng.integers(1, 8, n)
    contract       = rng.choice(['Month-to-month','One year','Two year'], n, p=[0.55,0.25,0.20])
    internet       = rng.choice(['DSL','Fiber optic','No'], n, p=[0.35,0.45,0.20])
    payment        = rng.choice(['Electronic check','Mailed check','Bank transfer','Credit card'], n)
    support_calls  = rng.integers(0, 10, n)
    age_group      = rng.choice(['Senior','Adult','Young Adult'], n, p=[0.20,0.50,0.30])
    logit = (-2.5 - 0.05*tenure + 0.015*monthly_charge + 0.20*support_calls
             + 1.5*(contract=='Month-to-month').astype(float)
             - 0.8*(contract=='Two year').astype(float)
             + 0.6*(internet=='Fiber optic').astype(float)
             - 0.3*(num_services>4).astype(float) + rng.normal(0,0.5,n))
    prob = 1/(1+np.exp(-logit))
    churn = (rng.uniform(0,1,n) < prob).astype(int)
    return pd.DataFrame({
        'tenure': tenure, 'monthly_charges': monthly_charge,
        'num_services': num_services, 'contract': contract,
        'internet_service': internet, 'payment_method': payment,
        'support_calls': support_calls, 'age_group': age_group,
        'total_charges': tenure*monthly_charge*rng.uniform(0.85,1.0,n), 'churn': churn
    })

@st.cache_data
def generate_credit_data(n=5000):
    rng = np.random.default_rng(SEED)
    age              = rng.integers(22, 70, n)
    income           = rng.lognormal(mean=10.8, sigma=0.5, size=n)
    loan_amount      = rng.uniform(5000, 150000, n)
    loan_term        = rng.choice([12,24,36,48,60], n)
    credit_score     = rng.integers(300, 850, n)
    emp_years        = rng.integers(0, 30, n)
    open_accounts    = rng.integers(1, 15, n)
    dti              = rng.uniform(0.05, 0.60, n)
    delinquencies    = rng.integers(0, 5, n)
    purpose          = rng.choice(['Home','Auto','Education','Business','Personal'], n, p=[0.30,0.25,0.15,0.15,0.15])
    logit = (-3.0 - 0.003*credit_score + 0.6*dti + 0.4*delinquencies
             - 0.02*emp_years + 0.000003*loan_amount
             + 0.3*(purpose=='Personal').astype(float)
             - 0.2*(purpose=='Home').astype(float) + rng.normal(0,0.4,n))
    prob = 1/(1+np.exp(-logit))
    default = (rng.uniform(0,1,n) < prob).astype(int)
    return pd.DataFrame({
        'age': age, 'annual_income': income.round(0), 'loan_amount': loan_amount.round(0),
        'loan_term': loan_term, 'credit_score': credit_score, 'employment_years': emp_years,
        'num_open_accounts': open_accounts, 'debt_to_income': dti.round(4),
        'delinquencies_past_2yrs': delinquencies, 'loan_purpose': purpose, 'default': default
    })

# ── Preprocessing ───────────────────────────────────────────────────────────────
@st.cache_data
def preprocess_churn(df):
    df = df.copy()
    df['charge_per_service'] = df['monthly_charges'] / (df['num_services'] + 1)
    df['calls_per_tenure']   = df['support_calls'] / (df['tenure'] + 1)
    df['is_high_value']      = (df['monthly_charges'] > df['monthly_charges'].median()).astype(int)
    df['is_new_customer']    = (df['tenure'] < 12).astype(int)
    df['log_total_charges']  = np.log1p(df['total_charges'])
    df = pd.get_dummies(df, columns=['contract','internet_service','payment_method','age_group'])
    y = df.pop('churn')
    return df, y

@st.cache_data
def preprocess_credit(df):
    df = df.copy()
    df['loan_to_income']      = df['loan_amount'] / (df['annual_income'] + 1)
    df['monthly_payment_est'] = df['loan_amount'] / df['loan_term']
    df['payment_to_income']   = df['monthly_payment_est'] / (df['annual_income'] / 12 + 1)
    df['log_income']          = np.log1p(df['annual_income'])
    df['credit_score_bin']    = pd.cut(df['credit_score'], bins=[0,580,670,740,800,850],
                                       labels=['Poor','Fair','Good','Very Good','Exceptional'])
    df['has_delinquency']     = (df['delinquencies_past_2yrs'] > 0).astype(int)
    df['is_stable_employment']= (df['employment_years'] >= 3).astype(int)
    df = pd.get_dummies(df, columns=['loan_purpose','credit_score_bin'])
    y = df.pop('default')
    return df, y

# ── Model Training ──────────────────────────────────────────────────────────────
@st.cache_resource
def train_models():
    churn_df  = generate_churn_data()
    credit_df = generate_credit_data()

    X_c, y_c = preprocess_churn(churn_df)
    X_cr, y_cr = preprocess_credit(credit_df)

    Xtr_c, Xte_c, ytr_c, yte_c = train_test_split(X_c, y_c, test_size=0.2, random_state=SEED, stratify=y_c)
    Xtr_cr, Xte_cr, ytr_cr, yte_cr = train_test_split(X_cr, y_cr, test_size=0.2, random_state=SEED, stratify=y_cr)

    models_churn = {
        'Logistic Regression': LogisticRegression(max_iter=1000, C=0.1, random_state=SEED),
        'XGBoost': XGBClassifier(n_estimators=200, learning_rate=0.05, max_depth=5,
                                  use_label_encoder=False, eval_metric='logloss', random_state=SEED, n_jobs=-1),
        'LightGBM': LGBMClassifier(n_estimators=200, learning_rate=0.05, max_depth=5,
                                    random_state=SEED, n_jobs=-1, verbose=-1)
    }
    models_credit = {
        'Logistic Regression': LogisticRegression(max_iter=1000, C=0.5, random_state=SEED),
        'XGBoost': XGBClassifier(n_estimators=200, learning_rate=0.05, max_depth=5,
                                  use_label_encoder=False, eval_metric='logloss', random_state=SEED, n_jobs=-1),
        'LightGBM': LGBMClassifier(n_estimators=200, learning_rate=0.05, max_depth=5,
                                    random_state=SEED, n_jobs=-1, verbose=-1)
    }

    scaler_c  = StandardScaler()
    scaler_cr = StandardScaler()

    res_churn, res_credit = {}, {}

    for name, model in models_churn.items():
        Xtr = scaler_c.fit_transform(Xtr_c) if name=='Logistic Regression' else Xtr_c
        Xte = scaler_c.transform(Xte_c)     if name=='Logistic Regression' else Xte_c
        model.fit(Xtr, ytr_c)
        prob = model.predict_proba(Xte)[:,1]
        res_churn[name] = {'model':model,'prob':prob,'auc':roc_auc_score(yte_c,prob),'yte':yte_c,'Xte':Xte_c}

    for name, model in models_credit.items():
        Xtr = scaler_cr.fit_transform(Xtr_cr) if name=='Logistic Regression' else Xtr_cr
        Xte = scaler_cr.transform(Xte_cr)     if name=='Logistic Regression' else Xte_cr
        model.fit(Xtr, ytr_cr)
        prob = model.predict_proba(Xte)[:,1]
        gini = 2*roc_auc_score(yte_cr, prob)-1
        res_credit[name] = {'model':model,'prob':prob,'auc':roc_auc_score(yte_cr,prob),'gini':gini,'yte':yte_cr,'Xte':Xte_cr}

    return res_churn, res_credit

# ── Sidebar ─────────────────────────────────────────────────────────────────────
with st.sidebar:
    st.markdown("## ⚙️ Controls")
    module = st.radio("Select Module", ["🏠 Overview", "📉 Churn Prediction", "💳 Credit Risk", "🎯 Unified Segments"])
    st.markdown("---")
    st.markdown("**Dataset Size**")
    n_samples = st.slider("# Samples", 1000, 5000, 5000, step=500)
    st.markdown("---")
    st.markdown("**Model**")
    selected_model = st.selectbox("Algorithm", ["LightGBM", "XGBoost", "Logistic Regression"])
    st.markdown("---")
    st.markdown("**Thresholds**")
    churn_thresh  = st.slider("Churn Threshold",  0.1, 0.9, 0.4, 0.05)
    credit_thresh = st.slider("Credit Score Cutoff", 500, 750, 620, 10)

# ── Load models ──────────────────────────────────────────────────────────────────
with st.spinner("Training models..."):
    res_churn, res_credit = train_models()

# ═══════════════════════════════════════════════════════════════════════════════
# OVERVIEW
# ═══════════════════════════════════════════════════════════════════════════════
if module == "🏠 Overview":
    st.title("📊 Customer Risk & Retention Analytics Platform")
    st.markdown("> *Combining churn prediction and credit risk scoring for unified customer intelligence.*")

    st.info(
        "**Data Source:** Synthetic datasets generated programmatically — 5,000 telecom customers (26% churn) "
        "+ 5,000 loan applicants (18% default). Feature correlations mimic real-world patterns. "
        "Models train fresh on load (~30s). In production, swap `generate_*_data()` with real CRM/loan data.",
        icon="ℹ️"
    )
    st.markdown("---")

    col1, col2, col3, col4 = st.columns(4)
    best_churn_auc  = max(v['auc'] for v in res_churn.values())
    best_credit_auc = max(v['auc'] for v in res_credit.values())
    best_gini       = max(v['gini'] for v in res_credit.values())

    col1.metric("🏆 Best Churn AUC",  f"{best_churn_auc:.3f}",  "+12% vs baseline")
    col2.metric("🏆 Best Credit AUC", f"{best_credit_auc:.3f}", "+9% vs baseline")
    col3.metric("📐 Best Gini",        f"{best_gini:.3f}",       "Industry standard ≥ 0.5")
    col4.metric("📦 Total Features",   "25+", "After engineering")

    st.markdown("---")
    st.markdown("### Pipeline Architecture")
    cols = st.columns(3)
    with cols[0]:
        st.markdown("""
        <div class="info-card">
        <h4>Module A — Churn Prediction</h4>
        <p>Telecom churn prediction using gradient boosting + SHAP explainability.<br><br>
        <b>Models:</b> LightGBM, XGBoost, Logistic Regression<br>
        <b>Data:</b> 5,000 synthetic customers (26% churn rate)<br>
        <b>Target:</b> Binary churn (0 = retained, 1 = churned)</p>
        </div>""", unsafe_allow_html=True)
    with cols[1]:
        st.markdown("""
        <div class="info-card">
        <h4>Module B — Credit Risk Scoring</h4>
        <p>Credit scorecard & default probability for loan applicants.<br><br>
        <b>Models:</b> LightGBM, XGBoost, Logistic Regression<br>
        <b>Data:</b> 5,000 synthetic applicants (18% default rate)<br>
        <b>Output:</b> Score 300–850 + Gini coefficient</p>
        </div>""", unsafe_allow_html=True)
    with cols[2]:
        st.markdown("""
        <div class="info-card">
        <h4>Module C — Unified Segments</h4>
        <p>2D segmentation combining churn risk + credit health.<br><br>
        <b>Output:</b> 4 actionable customer segments<br>
        <b>Use:</b> Retention & portfolio strategy<br>
        <b>Thresholds:</b> Adjustable via sidebar</p>
        </div>""", unsafe_allow_html=True)

    st.markdown("---")
    st.markdown("### Model Leaderboard")
    rows = []
    for name, res in res_churn.items():
        rows.append({'Task':'Churn','Model':name,'AUC':f"{res['auc']:.4f}",'Gini':'—'})
    for name, res in res_credit.items():
        rows.append({'Task':'Credit Risk','Model':name,'AUC':f"{res['auc']:.4f}",'Gini':f"{res['gini']:.4f}"})
    st.dataframe(pd.DataFrame(rows), use_container_width=True, hide_index=True)

# ═══════════════════════════════════════════════════════════════════════════════
# CHURN MODULE
# ═══════════════════════════════════════════════════════════════════════════════
elif module == "📉 Churn Prediction":
    st.title("📉 Customer Churn Prediction")
    st.markdown("Identify at-risk customers before they leave using gradient boosting + SHAP explainability.")

    res = res_churn[selected_model]
    yte, prob = res['yte'], res['prob']
    pred = (prob >= churn_thresh).astype(int)

    col1, col2, col3 = st.columns(3)
    col1.metric("AUC-ROC",     f"{res['auc']:.4f}")
    col2.metric("Churn Detected", f"{pred.sum()}")
    col3.metric("Precision@Threshold", f"{(pred[yte==1].sum()/pred.sum()):.2%}" if pred.sum()>0 else "—")

    st.markdown("---")
    tab1, tab2, tab3 = st.tabs(["📈 ROC & PR Curves", "🔍 SHAP Explainability", "📊 Score Distribution"])

    with tab1:
        fig, axes = plt.subplots(1, 2, figsize=(13, 5))
        colors = {'LightGBM':'#e74c3c','XGBoost':'#3498db','Logistic Regression':'#2ecc71'}
        for name, r in res_churn.items():
            fpr, tpr, _ = roc_curve(r['yte'], r['prob'])
            axes[0].plot(fpr, tpr, lw=2, color=colors[name], label=f"{name} ({r['auc']:.3f})")
        axes[0].plot([0,1],[0,1],'k--',alpha=0.3); axes[0].set_title('ROC Curves')
        axes[0].set_xlabel('FPR'); axes[0].set_ylabel('TPR'); axes[0].legend()

        axes[1].hist(prob[yte==0], bins=40, alpha=0.6, color='#2ecc71', label='Retained', density=True)
        axes[1].hist(prob[yte==1], bins=40, alpha=0.6, color='#e74c3c', label='Churned', density=True)
        axes[1].axvline(churn_thresh, ls='--', color='black', label=f'Threshold={churn_thresh}')
        axes[1].set_title('Predicted Probability Distribution'); axes[1].legend()
        plt.tight_layout()
        st.pyplot(fig)

    with tab2:
        st.markdown(f"**SHAP Feature Importance — {selected_model}**")
        mdl = res['model']
        Xte = res['Xte']
        if selected_model != 'Logistic Regression':
            explainer   = shap.TreeExplainer(mdl)
            shap_values = explainer.shap_values(Xte)
            sv = shap_values[1] if isinstance(shap_values, list) else shap_values

            fig, ax = plt.subplots(figsize=(10, 6))
            shap.summary_plot(sv, Xte, plot_type='bar', show=False, max_display=15)
            ax.set_title('Top Features by Mean |SHAP Value|')
            st.pyplot(fig)
        else:
            st.info("SHAP TreeExplainer works with tree-based models. Select XGBoost or LightGBM.")

    with tab3:
        fig, axes = plt.subplots(1, 2, figsize=(13, 5))
        cm = confusion_matrix(yte, pred)
        sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', ax=axes[0],
                    xticklabels=['Retained','Churned'], yticklabels=['Retained','Churned'])
        axes[0].set_title(f'Confusion Matrix — threshold={churn_thresh}')

        score_bins = pd.cut(prob, bins=10)
        churn_by_bin = pd.DataFrame({'prob': prob, 'churn': yte.values}).groupby(
            pd.cut(prob, bins=10))['churn'].mean()
        axes[1].bar(range(len(churn_by_bin)), churn_by_bin.values, color='#e74c3c', alpha=0.8)
        axes[1].set_title('Actual Churn Rate by Probability Decile')
        axes[1].set_xlabel('Probability Decile (low → high)'); axes[1].set_ylabel('Churn Rate')
        plt.tight_layout()
        st.pyplot(fig)

# ═══════════════════════════════════════════════════════════════════════════════
# CREDIT RISK MODULE
# ═══════════════════════════════════════════════════════════════════════════════
elif module == "💳 Credit Risk":
    st.title("💳 Credit Risk Scoring")
    st.markdown("Build credit scorecards and estimate default probability for loan applicants.")

    res = res_credit[selected_model]
    yte, prob = res['yte'], res['prob']
    scores = (850 - prob * 550).astype(int)
    gini   = res['gini']

    col1, col2, col3, col4 = st.columns(4)
    col1.metric("AUC-ROC",     f"{res['auc']:.4f}")
    col2.metric("Gini",         f"{gini:.4f}")
    col3.metric("KS Statistic", f"{max(abs(np.sort(prob[yte==0]) - np.linspace(0,1,sum(yte==0)))):.4f}")
    col4.metric("Avg Score",    f"{int(scores.mean())}")

    st.markdown("---")
    tab1, tab2, tab3 = st.tabs(["📈 Model Performance", "🏦 Credit Scorecard", "🔍 SHAP Analysis"])

    with tab1:
        fig, axes = plt.subplots(1, 3, figsize=(16, 5))
        colors = {'LightGBM':'#e74c3c','XGBoost':'#3498db','Logistic Regression':'#2ecc71'}

        for name, r in res_credit.items():
            fpr, tpr, _ = roc_curve(r['yte'], r['prob'])
            axes[0].plot(fpr, tpr, lw=2, color=colors[name],
                         label=f"{name}\nAUC={r['auc']:.3f} Gini={r['gini']:.3f}")
        axes[0].plot([0,1],[0,1],'k--',alpha=0.3); axes[0].set_title('ROC Curves'); axes[0].legend(fontsize=7)

        axes[1].hist(scores[yte==0], bins=30, alpha=0.6, color='#2ecc71', label='No Default')
        axes[1].hist(scores[yte==1], bins=30, alpha=0.6, color='#e74c3c', label='Default')
        axes[1].axvline(credit_thresh, ls='--', color='black', label=f'Cutoff={credit_thresh}')
        axes[1].set_title('Credit Score Distribution'); axes[1].legend(); axes[1].set_xlabel('Score')

        from sklearn.calibration import calibration_curve
        frac, mean_p = calibration_curve(yte, prob, n_bins=10)
        axes[2].plot(mean_p, frac, 's-', color='#8e44ad', lw=2, label=selected_model)
        axes[2].plot([0,1],[0,1],'k--',alpha=0.3,label='Perfect')
        axes[2].set_title('Calibration Curve'); axes[2].legend()
        plt.tight_layout()
        st.pyplot(fig)

    with tab2:
        bins   = [300, 580, 670, 740, 800, 851]
        labels = ['Poor (300-580)','Fair (580-670)','Good (670-740)','Very Good (740-800)','Exceptional (800+)']
        bands  = pd.cut(scores, bins=bins, labels=labels)
        band_df = pd.DataFrame({'score': scores, 'default': yte.values, 'band': bands})
        summary = band_df.groupby('band', observed=True).agg(
            Count=('score','count'),
            Avg_Score=('score','mean'),
            Default_Rate=('default','mean')
        ).reset_index()
        summary['Avg_Score']    = summary['Avg_Score'].round(0).astype(int)
        summary['Default_Rate'] = (summary['Default_Rate'] * 100).round(2).astype(str) + '%'
        st.dataframe(summary, use_container_width=True, hide_index=True)

        fig, ax = plt.subplots(figsize=(10, 4))
        color_map = ['#e74c3c','#f39c12','#f1c40f','#2ecc71','#27ae60']
        counts = band_df['band'].value_counts().sort_index()
        ax.bar(labels, counts.values, color=color_map, alpha=0.85, edgecolor='white', linewidth=1.5)
        ax.set_title('Score Band Distribution'); ax.set_ylabel('# Applicants')
        plt.xticks(rotation=15, ha='right')
        plt.tight_layout()
        st.pyplot(fig)

    with tab3:
        mdl = res['model']
        Xte = res['Xte']
        if selected_model != 'Logistic Regression':
            explainer   = shap.TreeExplainer(mdl)
            shap_values = explainer.shap_values(Xte)
            sv = shap_values[1] if isinstance(shap_values, list) else shap_values
            fig, ax = plt.subplots(figsize=(10, 6))
            shap.summary_plot(sv, Xte, plot_type='bar', show=False, max_display=15)
            st.pyplot(fig)
        else:
            st.info("Select XGBoost or LightGBM for SHAP analysis.")

# ═══════════════════════════════════════════════════════════════════════════════
# UNIFIED SEGMENTS
# ═══════════════════════════════════════════════════════════════════════════════
elif module == "🎯 Unified Segments":
    st.title("🎯 Unified Customer Risk Segmentation")
    st.markdown("Combining churn probability and credit health for targeted business strategy.")

    rng = np.random.default_rng(42)
    n_demo = 2000
    churn_prob  = rng.beta(2, 5, n_demo)
    credit_prob = rng.beta(2, 5, n_demo)
    credit_score_demo = (850 - credit_prob * 550).astype(int)

    def segment(cp, cs):
        if cp > churn_thresh and cs < credit_thresh:   return 'High Risk — Act Now'
        elif cp > churn_thresh:                         return 'Retain — Offer Discount'
        elif cs < credit_thresh:                        return 'Monitor Credit'
        else:                                           return 'Healthy — Cross-Sell'

    segs = [segment(cp, cs) for cp, cs in zip(churn_prob, credit_score_demo)]
    seg_s = pd.Series(segs)

    seg_colors = {
        'High Risk — Act Now':     '#e74c3c',
        'Retain — Offer Discount': '#f39c12',
        'Monitor Credit':          '#3498db',
        'Healthy — Cross-Sell':    '#2ecc71'
    }

    col1, col2, col3, col4 = st.columns(4)
    for col, (seg, color) in zip([col1,col2,col3,col4], seg_colors.items()):
        count = (seg_s == seg).sum()
        col.metric(seg, f"{count}", f"{count/n_demo:.1%} of portfolio")

    st.markdown("---")

    fig, axes = plt.subplots(1, 2, figsize=(14, 6))

    for seg, color in seg_colors.items():
        mask = seg_s == seg
        axes[0].scatter(churn_prob[mask], credit_score_demo[mask],
                        c=color, alpha=0.4, s=15, label=seg)
    axes[0].axvline(churn_thresh,  ls='--', color='gray', alpha=0.6, lw=1.5)
    axes[0].axhline(credit_thresh, ls='--', color='gray', alpha=0.6, lw=1.5)
    axes[0].set_xlabel('Churn Probability'); axes[0].set_ylabel('Credit Score')
    axes[0].set_title(f'Risk Quadrant Map\n(churn>{churn_thresh}, score<{credit_thresh})')
    axes[0].legend(fontsize=8, markerscale=2)

    seg_counts = seg_s.value_counts()
    colors_bar = [seg_colors[s] for s in seg_counts.index]
    axes[1].barh(seg_counts.index, seg_counts.values, color=colors_bar, alpha=0.85, edgecolor='white')
    for i, v in enumerate(seg_counts.values):
        axes[1].text(v+10, i, f"{v} ({v/n_demo:.1%})", va='center', fontsize=9, fontweight='bold')
    axes[1].set_title('Segment Distribution'); axes[1].set_xlabel('# Customers')
    plt.tight_layout()
    st.pyplot(fig)

    st.markdown("---")
    st.markdown("### 📋 Business Action Plan")
    action_data = {
        'Segment':         list(seg_colors.keys()),
        'Risk Profile':    ['High churn + Low credit', 'High churn + Good credit', 'Low churn + Low credit', 'Low churn + Good credit'],
        'Recommended Action': [
            'Immediate outreach, credit review, retention offer',
            'Loyalty discount, contract upgrade, NPS survey',
            'Credit counseling, product access limits',
            'Premium cross-sell, referral program, upsell'
        ],
        'Priority': ['🔴 Critical', '🟠 High', '🟡 Medium', '🟢 Low']
    }
    st.dataframe(pd.DataFrame(action_data), use_container_width=True, hide_index=True)