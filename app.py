import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import streamlit as st
from sklearn.ensemble import RandomForestClassifier, RandomForestRegressor
from sklearn.linear_model import LinearRegression, LogisticRegression
from sklearn.metrics import (accuracy_score, confusion_matrix, f1_score,
                             mean_absolute_error, mean_squared_error,
                             precision_score, r2_score, recall_score)
from sklearn.model_selection import cross_val_score, train_test_split
from sklearn.neighbors import KNeighborsClassifier
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.tree import DecisionTreeClassifier, DecisionTreeRegressor

NAME, R1, R2 = "Aarini Rai Baranwal", 10, -50
MIN_SCORE, MAX_SCORE = -50, 100   # -50 = round not attempted; 0-100 = performance
SKIP_SCORE = -50
SEED = 42
MY_R3_ESTIMATE = 60  # personal estimate, not produced by any model
FEATURES = ["R1", "R2", "Mean_R1_R2", "Change_R1_R2", "Skipped_R1_R2"]
TARGETS = ["R3", "R4", "R5"]
LABELS = ["Low", "Average", "High"]


def category(avg):
    return "High" if avg >= 80 else "Average" if avg >= 60 else "Low"


def add_features(df):
    df["Mean_R1_R2"] = (df["R1"] + df["R2"]) / 2
    df["Change_R1_R2"] = df["R2"] - df["R1"]
    df["Skipped_R1_R2"] = (df["R1"] == SKIP_SCORE).astype(int) + (df["R2"] == SKIP_SCORE).astype(int)
    return df


def make_data(n=2000):
    """SYNTHETIC students. Hidden ability + noise gives a 0-100 performance score;
    each student also has a chance of not attempting a round, which scores -50."""
    rng = np.random.default_rng(SEED)
    ability = rng.normal(60, 20, n)
    perf = np.clip(np.round(ability[:, None] + rng.normal(0, 15, (n, 5))), 0, 100)
    skip_prob = rng.beta(1, 8, n)                       # per-student habit of skipping
    skipped = rng.random((n, 5)) < skip_prob[:, None]
    scores = np.where(skipped, SKIP_SCORE, perf)
    df = pd.DataFrame(scores, columns=["R1", "R2", "R3", "R4", "R5"])
    df["Category"] = [category(a) for a in scores.mean(axis=1)]
    return add_features(df)


@st.cache_resource
def train():
    df = make_data()
    tr, te = train_test_split(df, test_size=0.2, random_state=SEED,
                              stratify=df["Category"])
    me = add_features(pd.DataFrame({"R1": [R1], "R2": [R2]}))[FEATURES]

    regressors = {
        "Linear Regression": LinearRegression(),
        "Decision Tree": DecisionTreeRegressor(max_depth=5, min_samples_leaf=20, random_state=SEED),
        "Random Forest": RandomForestRegressor(n_estimators=150, min_samples_leaf=15, random_state=SEED),
    }
    reg_rows, preds = [], {}
    for name, model in regressors.items():
        cv = -cross_val_score(model, tr[FEATURES], tr[TARGETS], cv=5,
                              scoring="neg_root_mean_squared_error").mean()
        model.fit(tr[FEATURES], tr[TARGETS])
        p = model.predict(te[FEATURES])
        mse = mean_squared_error(te[TARGETS], p)
        reg_rows.append({"Model": name, "CV RMSE": cv,
                         "MAE": mean_absolute_error(te[TARGETS], p),
                         "MSE": mse, "RMSE": np.sqrt(mse),
                         "R²": r2_score(te[TARGETS], p)})
        preds[name] = np.clip(model.predict(me)[0], MIN_SCORE, MAX_SCORE)

    classifiers = {
        "Logistic Regression": make_pipeline(StandardScaler(), LogisticRegression(max_iter=2000)),
        "Decision Tree": DecisionTreeClassifier(max_depth=4, min_samples_leaf=20, random_state=SEED),
        "Random Forest": RandomForestClassifier(n_estimators=150, min_samples_leaf=10, random_state=SEED),
        "KNN": make_pipeline(StandardScaler(), KNeighborsClassifier(n_neighbors=25)),
    }
    clf_rows, cms, cats = [], {}, {}
    for name, model in classifiers.items():
        cv = cross_val_score(model, tr[FEATURES], tr["Category"], cv=5, scoring="f1_macro").mean()
        model.fit(tr[FEATURES], tr["Category"])
        p = model.predict(te[FEATURES])
        kw = dict(average="macro", zero_division=0)
        clf_rows.append({"Model": name, "CV F1": cv,
                         "Accuracy": accuracy_score(te["Category"], p),
                         "Precision": precision_score(te["Category"], p, **kw),
                         "Recall": recall_score(te["Category"], p, **kw),
                         "F1": f1_score(te["Category"], p, **kw)})
        cms[name] = confusion_matrix(te["Category"], p, labels=LABELS)
        cats[name] = model.predict(me)[0]

    reg = pd.DataFrame(reg_rows).set_index("Model")
    clf = pd.DataFrame(clf_rows).set_index("Model")
    return df, len(tr), len(te), reg, preds, clf, cms, cats


df, n_train, n_test, reg, preds, clf, cms, cats = train()
best_reg = reg["CV RMSE"].idxmin()   # chosen on training data only
best_clf = clf["CV F1"].idxmax()
p3, p4, p5 = preds[best_reg]
final_avg = (R1 + R2 + p3 + p4 + p5) / 5

st.set_page_config(page_title="ML Score Predictor", page_icon="📊", layout="wide")

dark = st.toggle("🌙 Dark mode", value=True)
BG, CARD, TEXT, MUTED, BORDER = (
    ("#0f1220", "#1a1f33", "#f1f3fb", "#a7adc6", "#2d3450") if dark
    else ("#f6f7fc", "#ffffff", "#1c2033", "#5b6178", "#dfe3f0"))
ACCENT, ACCENT2 = ("#8b9cff", "#ff8fb1") if dark else ("#4f5bd5", "#d6336c")
SERIES = [ACCENT, ACCENT2, "#2fb8a0", "#e8a23a"]

st.markdown(f"""<style>
.stApp {{ background: {BG}; color: {TEXT}; }}
header[data-testid="stHeader"] {{ background: {BG}; }}
.stApp h1, .stApp h2, .stApp h3, .stApp p, .stApp li, .stApp label {{ color: {TEXT}; }}
[data-testid="stCaptionContainer"] p {{ color: {MUTED}; }}
[data-testid="stMetric"] {{ background: {CARD}; border: 1px solid {BORDER};
    border-top: 4px solid {ACCENT}; border-radius: 14px; padding: 14px 18px; }}
[data-testid="stMetricValue"], [data-testid="stMetricValue"] div {{ color: {TEXT}; }}
.hero {{ background: linear-gradient(120deg, #4f5bd5, #b0327a); border-radius: 18px;
    padding: 26px 30px; margin-bottom: 18px; }}
.stApp .hero h1, .stApp .hero p {{ color: #ffffff; margin: 0; padding: 0; }}
[data-testid="stTable"] table {{ background: {CARD}; color: {TEXT}; }}
[data-testid="stTable"] th, [data-testid="stTable"] td {{ color: {TEXT}; border-color: {BORDER}; }}
[data-testid="stNumberInput"] input, [data-testid="stNumberInput"] button {{
    background: {CARD}; color: {TEXT}; }}
.stDownloadButton button {{ background: {CARD}; color: {TEXT}; border: 1px solid {BORDER}; }}
</style>""", unsafe_allow_html=True)


def themed_axes(figsize):
    fig, ax = plt.subplots(figsize=figsize)
    fig.patch.set_facecolor(CARD)
    ax.set_facecolor(CARD)
    ax.tick_params(colors=TEXT)
    ax.xaxis.label.set_color(TEXT)
    ax.yaxis.label.set_color(TEXT)
    for side, spine in ax.spines.items():
        spine.set_visible(side in ("left", "bottom"))
        spine.set_color(BORDER)
    return fig, ax


def show(fig):
    st.pyplot(fig)
    plt.close(fig)


def bar_chart(data):
    fig, ax = themed_axes((9, 3.5))
    data.plot.bar(ax=ax, color=SERIES[:data.shape[1]], rot=0, width=0.75)
    ax.set_xlabel("")
    ax.legend(loc="upper left", bbox_to_anchor=(1, 1), frameon=False, labelcolor=TEXT)
    show(fig)

st.markdown(f'<div class="hero"><h1>📊 ML Score Predictor</h1><p>{NAME}</p></div>',
            unsafe_allow_html=True)
st.warning("Models are trained on a **synthetic dataset**. The metrics describe that "
           "data only and do not guarantee real-world accuracy.")

c = st.columns(3)
c[0].metric("Round 1", R1)
c[1].metric("Round 2", R2)
c[2].metric("Current average", f"{(R1 + R2) / 2:.1f}")

st.header("My Round 3 prediction")
st.metric("My own estimate (not ML)", MY_R3_ESTIMATE)

st.header("ML predictions")
c = st.columns(5)
c[0].metric("Round 3 (ML)", f"{p3:.1f}")
c[1].metric("Round 4", f"{p4:.1f}")
c[2].metric("Round 5", f"{p5:.1f}")
c[3].metric("Final average", f"{final_avg:.1f}")
c[4].metric("Category", category(final_avg))
st.caption(f"Scores from {best_reg}, selected by lowest 5-fold CV error. "
           f"{best_clf} (best CV F1) classifies me as: {cats[best_clf]}.")

st.subheader("Score trend")
fig, ax = themed_axes((9, 3.5))
ax.plot([1, 2], [R1, R2], "o-", color=ACCENT, linewidth=2.5, label="Actual")
ax.plot([2, 3, 4, 5], [R2, p3, p4, p5], "o--", color=ACCENT2, linewidth=2.5, label="Predicted")
for x, y in enumerate([R1, R2, p3, p4, p5], 1):
    ax.annotate(f"{y:.0f}", (x, y), xytext=(0, 8), textcoords="offset points", ha="center", color=TEXT)
ax.set_xticks(range(1, 6))
ax.set_xlabel("Round")
ax.set_ylabel("Score")
ax.margins(y=0.2)
ax.legend(frameon=False, labelcolor=TEXT)
show(fig)

tab1, tab2, tab3, tab4 = st.tabs(["Regression", "Classification", "What-if simulator", "Data & method"])

with tab1:
    st.subheader("Test-set comparison (average over Rounds 3–5)")
    st.table(reg.style.format("{:.3f}"))
    st.markdown("**Error by model (lower is better)**")
    bar_chart(reg[["MAE", "RMSE"]])
    st.markdown("**R² (higher is better)**")
    bar_chart(reg[["R²"]])
    st.markdown("**My predicted scores by model**")
    st.table(pd.DataFrame(preds, index=TARGETS).T.style.format("{:.1f}"))

with tab2:
    st.subheader("Test-set comparison (precision, recall, F1 are macro averages)")
    st.table(clf.style.format("{:.3f}"))
    bar_chart(clf[["Accuracy", "Precision", "Recall", "F1"]])
    st.markdown("**Predicted category for me:** " + ", ".join(f"{k}: {v}" for k, v in cats.items()))
    st.subheader("Confusion matrices (rows = actual, columns = predicted)")
    cols = st.columns(2)
    for i, (name, cm) in enumerate(cms.items()):
        cols[i % 2].markdown(f"**{name}**")
        cols[i % 2].table(pd.DataFrame(cm, index=LABELS, columns=LABELS))

with tab3:
    st.info("Plain arithmetic on scores you type in. No ML is used here.")
    cols = st.columns(3)
    w = [col.number_input(f"Round {i}", MIN_SCORE, MAX_SCORE, 50, key=f"w{i}")
         for i, col in zip((3, 4, 5), cols)]
    avg = (R1 + R2 + sum(w)) / 5
    a, b = st.columns(2)
    a.metric("Resulting final average", f"{avg:.1f}")
    b.metric("Category", category(avg))
    best = (R1 + R2 + 3 * MAX_SCORE) / 5
    st.caption(f"Highest possible final average (100 in all remaining rounds): {best:.1f}")

with tab4:
    st.markdown(f"""
- **Scoring rule:** 0 to 100 based on performance, or **-50 for not attempting** a round.
- **Data:** {len(df):,} synthetic students (seed {SEED}). Each has a hidden ability
  (mean 60, SD 20); each round's performance is ability plus noise (SD 15), limited to
  0-100. Each student also has a random chance of skipping a round, which scores -50.
- **Features:** Round 1, Round 2, their mean, the change between them, and how many of the two were skipped.
- **Targets:** Rounds 3, 4 and 5 (regression); category of the five-round average (classification).
- **Split:** {n_train:,} training and {n_test:,} test students, stratified by category.
- **Model selection:** 5-fold cross-validation on the training set only.
- **No leakage:** Rounds 3–5 are never inputs, and scaling is fitted inside each training fold.
- **Limits:** The predictions depend on the assumptions used to generate the data.
  Rounds 3, 4 and 5 are simulated alike, so differences between them are mostly noise.
""")
    st.markdown("**Category counts**")
    st.table(df["Category"].value_counts())
    st.download_button("Download synthetic dataset", df.to_csv(index=False),
                       "synthetic_scores.csv", "text/csv")
