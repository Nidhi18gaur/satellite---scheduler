import streamlit as st
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
import json
import os
import io
import warnings
warnings.filterwarnings('ignore')

# ── page config ──────────────────────────────────────────────────────────────
st.set_page_config(
    page_title="Self-Evolving Satellite Scheduler",
    page_icon="🛰️",
    layout="wide",
    initial_sidebar_state="expanded"
)

# ── custom CSS ────────────────────────────────────────────────────────────────
st.markdown("""
<style>
  body { background: #0a0e1a; }
  .main { background: #0a0e1a; }
  .block-container { padding-top: 1.5rem; }

  .hero {
    background: linear-gradient(135deg, #0d1b3e 0%, #1a237e 50%, #0d1b3e 100%);
    border: 1px solid #3949ab;
    border-radius: 16px;
    padding: 2rem 2.5rem;
    margin-bottom: 1.5rem;
    text-align: center;
  }
  .hero h1 { color: #90caf9; font-size: 2.2rem; margin: 0; }
  .hero p  { color: #b0bec5; margin: .4rem 0 0; font-size: 1.05rem; }

  .metric-card {
    background: #0d1b3e;
    border: 1px solid #1e3a5f;
    border-radius: 12px;
    padding: 1.1rem 1.3rem;
    text-align: center;
  }
  .metric-card .val { font-size: 2rem; font-weight: 700; color: #64b5f6; }
  .metric-card .lbl { font-size: .82rem; color: #78909c; margin-top: .2rem; }

  .status-box {
    background: #0d1b3e;
    border-left: 4px solid #1565c0;
    border-radius: 8px;
    padding: .8rem 1rem;
    margin: .4rem 0;
    font-size: .88rem;
    color: #cfd8dc;
  }
  .status-success { border-left-color: #43a047; }
  .status-warn    { border-left-color: #fb8c00; }
  .status-danger  { border-left-color: #e53935; }

  .section-title {
    color: #90caf9;
    font-size: 1.15rem;
    font-weight: 600;
    border-bottom: 1px solid #1e3a5f;
    padding-bottom: .4rem;
    margin: 1.2rem 0 .8rem;
  }
</style>
""", unsafe_allow_html=True)

# ══════════════════════════════════════════════════════════════════════════════
#  CORE LOGIC
# ══════════════════════════════════════════════════════════════════════════════

@st.cache_data
def load_data(path="satellite_tasks.csv"):
    if os.path.exists(path):
        return pd.read_csv(path)
    # fallback synthetic
    np.random.seed(42)
    n = 200
    return pd.DataFrame({
        "task_id":         range(1, n+1),
        "processing_time": np.random.randint(1, 20, n),
        "energy_required": np.random.uniform(0, 30, n).round(1),
        "resource_usage":  np.random.uniform(0, 1, n).round(2),
        "deadline":        np.random.randint(50, 1500, n),
        "deadline_urgency":np.random.uniform(0, 1, n).round(4),
        "priority_level":  np.random.randint(1, 4, n),
        "task_type":       np.random.randint(0, 3, n),
        "priority_score":  np.random.uniform(0, 1, n).round(4),
        "source_dataset":  np.random.choice(["RCPSP","JobShop"], n),
        "original_id":     range(1, n+1),
    })


def train_xgboost(df):
    """Train XGBoost model on satellite tasks."""
    try:
        from xgboost import XGBRegressor
        FEATURES = ["processing_time","energy_required","resource_usage",
                    "deadline_urgency","priority_level","task_type"]
        X = df[FEATURES].fillna(0)
        y = df["priority_score"].fillna(0.5)
        model = XGBRegressor(n_estimators=100, max_depth=4,
                             learning_rate=0.1, random_state=42, verbosity=0)
        model.fit(X, y)
        return model, FEATURES
    except ImportError:
        return None, None


def predict_priorities(model, features, df):
    """Return priority scores from model or heuristic fallback."""
    if model is not None:
        X = df[features].fillna(0)
        return model.predict(X)
    # heuristic: urgency * priority_level
    return (df["deadline_urgency"] * df["priority_level"] / 3).values


class SatelliteSimulator:
    def __init__(self, battery=100.0, solar_rate=5.0):
        self.battery      = battery
        self.max_battery  = battery
        self.solar_rate   = solar_rate
        self.time         = 0
        self.log          = []

    def recharge(self, minutes):
        gained = min(self.solar_rate * minutes, self.max_battery - self.battery)
        self.battery = min(self.battery + gained, self.max_battery)
        self.time   += minutes

    def execute_task(self, task):
        energy = float(task.get("energy_required", 5))
        duration = float(task.get("processing_time", 5))
        if self.battery >= energy:
            self.battery -= energy
            self.time    += duration
            self.recharge(2)          # small solar top-up between tasks
            outcome = "success"
        else:
            self.recharge(10)         # wait & charge
            outcome = "failed_energy"
        self.log.append({
            "task_id":  task["task_id"],
            "outcome":  outcome,
            "battery":  round(self.battery, 2),
            "time":     round(self.time, 2),
            "energy":   energy,
        })
        return outcome


def run_evolution(df, n_cycles=50, tasks_per_cycle=20, progress_cb=None):
    """
    Main self-evolution loop.
    Returns per-cycle metrics list and final outcome log.
    """
    model, features = train_xgboost(df)
    training_df     = df.copy()
    sim             = SatelliteSimulator(battery=100.0)
    cycle_metrics   = []
    all_outcomes    = []

    # ── baseline (earliest deadline first, no learning) ──────────────────────
    baseline_sim        = SatelliteSimulator(battery=100.0)
    baseline_success    = []
    df_sorted_deadline  = df.sort_values("deadline").reset_index(drop=True)

    for cycle in range(n_cycles):
        # predict priorities
        scores  = predict_priorities(model, features, training_df)
        top_idx = np.argsort(scores)[::-1][:tasks_per_cycle]
        batch   = training_df.iloc[top_idx]

        successes = 0
        total_energy = 0
        for _, task in batch.iterrows():
            outcome = sim.execute_task(task)
            all_outcomes.append({**task.to_dict(), "outcome": outcome, "cycle": cycle+1})
            if outcome == "success":
                successes    += 1
                total_energy += float(task.get("energy_required", 0))

        success_rate = successes / max(len(batch), 1)

        # baseline cycle
        b_start = cycle * tasks_per_cycle
        b_end   = min(b_start + tasks_per_cycle, len(df_sorted_deadline))
        b_batch = df_sorted_deadline.iloc[b_start:b_end]
        b_succ  = 0
        for _, task in b_batch.iterrows():
            if baseline_sim.execute_task(task) == "success":
                b_succ += 1
        baseline_rate = b_succ / max(len(b_batch), 1)

        cycle_metrics.append({
            "cycle":          cycle + 1,
            "success_rate":   round(success_rate, 4),
            "baseline_rate":  round(baseline_rate, 4),
            "battery":        round(sim.battery, 2),
            "total_energy":   round(total_energy, 2),
            "tasks_done":     successes,
        })

        # retrain every cycle with outcomes
        outcomes_df = pd.DataFrame(all_outcomes)
        outcomes_df["priority_score"] = (
            outcomes_df["outcome"].map({"success": 1.0, "failed_energy": 0.0})
            * outcomes_df.get("deadline_urgency", 0.5)
        )
        combined = pd.concat([df, outcomes_df[df.columns.intersection(outcomes_df.columns)]],
                             ignore_index=True).drop_duplicates(subset=["task_id"])
        training_df = combined.copy()
        model, features = train_xgboost(training_df)

        if progress_cb:
            progress_cb(cycle + 1, n_cycles)

    return cycle_metrics, all_outcomes


# ══════════════════════════════════════════════════════════════════════════════
#  PLOTTING HELPERS
# ══════════════════════════════════════════════════════════════════════════════

DARK_BG   = "#0a0e1a"
CARD_BG   = "#0d1b3e"
BLUE      = "#42a5f5"
GREEN     = "#66bb6a"
ORANGE    = "#ffa726"
RED       = "#ef5350"
GRID_CLR  = "#1e3a5f"

def _base_fig(figsize=(10, 4)):
    fig, ax = plt.subplots(figsize=figsize, facecolor=DARK_BG)
    ax.set_facecolor(CARD_BG)
    ax.tick_params(colors="#90a4ae", labelsize=9)
    for spine in ax.spines.values():
        spine.set_edgecolor(GRID_CLR)
    ax.yaxis.label.set_color("#90a4ae")
    ax.xaxis.label.set_color("#90a4ae")
    ax.title.set_color("#90caf9")
    ax.grid(color=GRID_CLR, linewidth=0.5, linestyle="--", alpha=0.6)
    return fig, ax


def plot_evolution(metrics):
    df = pd.DataFrame(metrics)
    fig, ax = _base_fig((11, 4))
    ax.plot(df["cycle"], df["success_rate"]*100,  color=BLUE,   lw=2,   label="Our System (XGBoost)", marker="o", markersize=3)
    ax.plot(df["cycle"], df["baseline_rate"]*100, color=ORANGE, lw=1.5, label="Baseline (EDF)",        linestyle="--", alpha=0.8)
    ax.fill_between(df["cycle"], df["success_rate"]*100, df["baseline_rate"]*100,
                    where=df["success_rate"] >= df["baseline_rate"],
                    alpha=0.12, color=GREEN, label="Advantage")
    ax.set_xlabel("Cycle"); ax.set_ylabel("Success Rate (%)"); ax.set_title("Self-Evolution: Task Success Rate Over Cycles")
    ax.legend(facecolor=CARD_BG, labelcolor="white", fontsize=9)
    plt.tight_layout()
    return fig


def plot_battery(metrics):
    df = pd.DataFrame(metrics)
    fig, ax = _base_fig((11, 3.5))
    colors = [GREEN if b >= 50 else (ORANGE if b >= 20 else RED) for b in df["battery"]]
    ax.bar(df["cycle"], df["battery"], color=colors, alpha=0.85, width=0.8)
    ax.axhline(50, color=ORANGE, lw=1, linestyle="--", label="50% threshold")
    ax.axhline(20, color=RED,    lw=1, linestyle="--", label="Critical 20%")
    ax.set_xlabel("Cycle"); ax.set_ylabel("Battery (%)"); ax.set_title("Battery Level After Each Cycle")
    ax.legend(facecolor=CARD_BG, labelcolor="white", fontsize=9)
    plt.tight_layout()
    return fig


def plot_energy(metrics):
    df = pd.DataFrame(metrics)
    fig, ax = _base_fig((11, 3.5))
    ax.fill_between(df["cycle"], df["total_energy"], alpha=0.35, color=BLUE)
    ax.plot(df["cycle"], df["total_energy"], color=BLUE, lw=2)
    roll = pd.Series(df["total_energy"]).rolling(5, min_periods=1).mean()
    ax.plot(df["cycle"], roll, color=GREEN, lw=1.5, linestyle="--", label="5-cycle avg")
    ax.set_xlabel("Cycle"); ax.set_ylabel("Energy Used"); ax.set_title("Total Energy Consumed Per Cycle")
    ax.legend(facecolor=CARD_BG, labelcolor="white", fontsize=9)
    plt.tight_layout()
    return fig


def plot_feature_importance(df):
    try:
        from xgboost import XGBRegressor
        FEATURES = ["processing_time","energy_required","resource_usage",
                    "deadline_urgency","priority_level","task_type"]
        X = df[FEATURES].fillna(0)
        y = df["priority_score"].fillna(0.5)
        m = XGBRegressor(n_estimators=100, max_depth=4, random_state=42, verbosity=0)
        m.fit(X, y)
        importance = m.feature_importances_
        fig, ax = _base_fig((8, 4))
        idx = np.argsort(importance)
        ax.barh([FEATURES[i] for i in idx], importance[idx], color=BLUE, alpha=0.85)
        ax.set_xlabel("Importance Score"); ax.set_title("XGBoost Feature Importance")
        plt.tight_layout()
        return fig
    except Exception:
        return None


def plot_task_distribution(df):
    fig, axes = plt.subplots(1, 3, figsize=(12, 3.5), facecolor=DARK_BG)
    cols  = ["priority_level", "task_type", "source_dataset"]
    names = ["Priority Level", "Task Type", "Source Dataset"]
    clrs  = [BLUE, GREEN, ORANGE]
    for ax, col, name, clr in zip(axes, cols, names, clrs):
        ax.set_facecolor(CARD_BG)
        counts = df[col].value_counts().sort_index()
        ax.bar(counts.index.astype(str), counts.values, color=clr, alpha=0.85)
        ax.set_title(name, color="#90caf9")
        ax.tick_params(colors="#90a4ae")
        for spine in ax.spines.values():
            spine.set_edgecolor(GRID_CLR)
        ax.grid(color=GRID_CLR, linewidth=0.5, linestyle="--", alpha=0.5, axis="y")
    plt.tight_layout()
    return fig


# ══════════════════════════════════════════════════════════════════════════════
#  SIDEBAR
# ══════════════════════════════════════════════════════════════════════════════

with st.sidebar:
    st.markdown("### 🛰️ Scheduler Settings")
    n_cycles        = st.slider("Evolution Cycles",       10, 100, 50, 5)
    tasks_per_cycle = st.slider("Tasks per Cycle",        5,  50,  20, 5)
    battery_start   = st.slider("Initial Battery (%)",    20, 100, 100, 5)
    solar_rate      = st.slider("Solar Recharge Rate",    1,  15,  5,  1)
    st.markdown("---")
    st.markdown("**Dataset**")
    uploaded = st.file_uploader("Upload satellite_tasks.csv", type="csv")
    st.markdown("---")
    st.markdown("**Team**")
    st.markdown("👤 Person 1 — Simulator  \n👤 Person 2 — Data  \n👤 Person 3 — ML Model")


# ══════════════════════════════════════════════════════════════════════════════
#  MAIN UI
# ══════════════════════════════════════════════════════════════════════════════

st.markdown("""
<div class="hero">
  <h1>🛰️ Self-Evolving Satellite Task Scheduler</h1>
  <p>XGBoost + Continuous Retraining &nbsp;|&nbsp; RCPSP &amp; Job Shop Datasets &nbsp;|&nbsp; 50-Cycle Evolution Loop</p>
</div>
""", unsafe_allow_html=True)

# ── load data ─────────────────────────────────────────────────────────────────
if uploaded:
    df = pd.read_csv(uploaded)
    st.sidebar.success(f"✅ Loaded {len(df):,} tasks")
else:
    df = load_data("satellite_tasks.csv")

# ── tabs ──────────────────────────────────────────────────────────────────────
tab1, tab2, tab3, tab4, tab5 = st.tabs([
    "📊 Dataset", "🤖 ML Model", "🔄 Evolution Loop", "📈 Results", "📥 Export"
])

# ─────────────────────────────────────────────────────────────────────────────
#  TAB 1 — DATASET
# ─────────────────────────────────────────────────────────────────────────────
with tab1:
    st.markdown('<div class="section-title">Dataset Overview</div>', unsafe_allow_html=True)
    c1, c2, c3, c4 = st.columns(4)
    c1.markdown(f'<div class="metric-card"><div class="val">{len(df):,}</div><div class="lbl">Total Tasks</div></div>', unsafe_allow_html=True)
    c2.markdown(f'<div class="metric-card"><div class="val">{df["source_dataset"].nunique()}</div><div class="lbl">Data Sources</div></div>', unsafe_allow_html=True)
    c3.markdown(f'<div class="metric-card"><div class="val">{df["priority_level"].nunique()}</div><div class="lbl">Priority Levels</div></div>', unsafe_allow_html=True)
    c4.markdown(f'<div class="metric-card"><div class="val">{df["energy_required"].mean():.1f}</div><div class="lbl">Avg Energy Req.</div></div>', unsafe_allow_html=True)

    st.markdown('<div class="section-title">Task Distribution</div>', unsafe_allow_html=True)
    st.pyplot(plot_task_distribution(df))

    st.markdown('<div class="section-title">Raw Data Preview</div>', unsafe_allow_html=True)
    st.dataframe(df.head(50), use_container_width=True, height=300)

    st.markdown('<div class="section-title">Descriptive Statistics</div>', unsafe_allow_html=True)
    st.dataframe(df.describe().round(3), use_container_width=True)

# ─────────────────────────────────────────────────────────────────────────────
#  TAB 2 — ML MODEL
# ─────────────────────────────────────────────────────────────────────────────
with tab2:
    st.markdown('<div class="section-title">XGBoost Model Training</div>', unsafe_allow_html=True)

    if st.button("🚀 Train XGBoost Model", use_container_width=True):
        with st.spinner("Training model on satellite tasks..."):
            try:
                from xgboost import XGBRegressor
                from sklearn.model_selection import train_test_split
                from sklearn.metrics import mean_squared_error, r2_score

                FEATURES = ["processing_time","energy_required","resource_usage",
                            "deadline_urgency","priority_level","task_type"]
                X = df[FEATURES].fillna(0)
                y = df["priority_score"].fillna(0.5)

                X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)
                model = XGBRegressor(n_estimators=100, max_depth=4, learning_rate=0.1,
                                     random_state=42, verbosity=0)
                model.fit(X_train, y_train)
                y_pred = model.predict(X_test)

                mse = mean_squared_error(y_test, y_pred)
                r2  = r2_score(y_test, y_pred)

                st.session_state["model_trained"] = True
                st.session_state["model_mse"]     = mse
                st.session_state["model_r2"]      = r2

                c1, c2, c3 = st.columns(3)
                c1.markdown(f'<div class="metric-card"><div class="val">{r2:.4f}</div><div class="lbl">R² Score</div></div>', unsafe_allow_html=True)
                c2.markdown(f'<div class="metric-card"><div class="val">{mse:.4f}</div><div class="lbl">MSE</div></div>', unsafe_allow_html=True)
                c3.markdown(f'<div class="metric-card"><div class="val">{len(X_train)}</div><div class="lbl">Training Samples</div></div>', unsafe_allow_html=True)

                st.success("✅ Model trained successfully!")

                fig = plot_feature_importance(df)
                if fig:
                    st.markdown('<div class="section-title">Feature Importance</div>', unsafe_allow_html=True)
                    st.pyplot(fig)

                # prediction vs actual scatter
                fig2, ax = _base_fig((8, 4))
                ax.scatter(y_test, y_pred, color=BLUE, alpha=0.4, s=20, label="Predictions")
                lims = [min(y_test.min(), y_pred.min()), max(y_test.max(), y_pred.max())]
                ax.plot(lims, lims, color=GREEN, lw=1.5, label="Perfect prediction")
                ax.set_xlabel("Actual Priority Score")
                ax.set_ylabel("Predicted Priority Score")
                ax.set_title("Predicted vs Actual Priority Scores")
                ax.legend(facecolor=CARD_BG, labelcolor="white", fontsize=9)
                plt.tight_layout()
                st.pyplot(fig2)

            except ImportError:
                st.warning("⚠️ XGBoost not installed. Run: pip install xgboost")
    else:
        st.info("👆 Click **Train XGBoost Model** to train on your satellite_tasks.csv dataset.")
        if "model_trained" in st.session_state:
            st.success("✅ Model already trained this session.")

# ─────────────────────────────────────────────────────────────────────────────
#  TAB 3 — EVOLUTION LOOP
# ─────────────────────────────────────────────────────────────────────────────
with tab3:
    st.markdown('<div class="section-title">Self-Evolution Loop</div>', unsafe_allow_html=True)

    st.markdown("""
    <div class="status-box">
      Each cycle: (1) XGBoost predicts task priorities → (2) Simulator executes top tasks → 
      (3) Outcomes recorded → (4) Model retrained → repeat.
    </div>
    """, unsafe_allow_html=True)

    col_a, col_b = st.columns([2, 1])
    with col_a:
        st.markdown(f"**Config:** {n_cycles} cycles · {tasks_per_cycle} tasks/cycle · "
                    f"Battery {battery_start}% · Solar rate {solar_rate}/min")
    with col_b:
        run_btn = st.button("▶️ Run Evolution Loop", use_container_width=True, type="primary")

    if run_btn:
        progress_bar  = st.progress(0)
        status_text   = st.empty()
        metrics_placeholder = st.empty()

        def update_progress(cycle, total):
            progress_bar.progress(cycle / total)
            status_text.markdown(
                f'<div class="status-box status-success">⚙️ Running cycle {cycle}/{total}...</div>',
                unsafe_allow_html=True
            )

        with st.spinner("Running self-evolution..."):
            metrics, outcomes = run_evolution(
                df, n_cycles=n_cycles,
                tasks_per_cycle=tasks_per_cycle,
                progress_cb=update_progress
            )

        progress_bar.progress(1.0)
        status_text.markdown(
            '<div class="status-box status-success">✅ Evolution complete!</div>',
            unsafe_allow_html=True
        )

        st.session_state["metrics"]  = metrics
        st.session_state["outcomes"] = outcomes

        # quick summary
        df_m = pd.DataFrame(metrics)
        c1, c2, c3, c4 = st.columns(4)
        c1.markdown(f'<div class="metric-card"><div class="val">{df_m["success_rate"].mean()*100:.1f}%</div><div class="lbl">Avg Success Rate</div></div>', unsafe_allow_html=True)
        c2.markdown(f'<div class="metric-card"><div class="val">{df_m["success_rate"].iloc[-1]*100:.1f}%</div><div class="lbl">Final Cycle Rate</div></div>', unsafe_allow_html=True)
        c3.markdown(f'<div class="metric-card"><div class="val">{df_m["tasks_done"].sum():,}</div><div class="lbl">Tasks Completed</div></div>', unsafe_allow_html=True)
        improvement = (df_m["success_rate"].iloc[-1] - df_m["success_rate"].iloc[0]) * 100
        c4.markdown(f'<div class="metric-card"><div class="val">{improvement:+.1f}%</div><div class="lbl">Improvement</div></div>', unsafe_allow_html=True)

    elif "metrics" not in st.session_state:
        st.info("👆 Click **Run Evolution Loop** to start the self-evolving scheduler.")

# ─────────────────────────────────────────────────────────────────────────────
#  TAB 4 — RESULTS
# ─────────────────────────────────────────────────────────────────────────────
with tab4:
    if "metrics" not in st.session_state:
        st.info("⬅️ Run the evolution loop first (Tab 3).")
    else:
        metrics  = st.session_state["metrics"]
        outcomes = st.session_state["outcomes"]
        df_m     = pd.DataFrame(metrics)
        df_o     = pd.DataFrame(outcomes)

        st.markdown('<div class="section-title">Evolution: Success Rate vs Baseline</div>', unsafe_allow_html=True)
        st.pyplot(plot_evolution(metrics))

        st.markdown('<div class="section-title">Battery Level Per Cycle</div>', unsafe_allow_html=True)
        st.pyplot(plot_battery(metrics))

        st.markdown('<div class="section-title">Energy Consumed Per Cycle</div>', unsafe_allow_html=True)
        st.pyplot(plot_energy(metrics))

        # outcome breakdown
        st.markdown('<div class="section-title">Task Outcome Breakdown</div>', unsafe_allow_html=True)
        outcome_counts = df_o["outcome"].value_counts()
        fig, ax = _base_fig((6, 3.5))
        colors_pie = [GREEN if o == "success" else RED for o in outcome_counts.index]
        ax.pie(outcome_counts.values, labels=outcome_counts.index, colors=colors_pie,
               autopct="%1.1f%%", textprops={"color": "white"}, startangle=140)
        ax.set_title("All Outcomes Across Evolution Cycles")
        plt.tight_layout()
        st.pyplot(fig)

        # metrics table
        st.markdown('<div class="section-title">Per-Cycle Metrics Table</div>', unsafe_allow_html=True)
        st.dataframe(df_m.style.format({
            "success_rate":  "{:.2%}",
            "baseline_rate": "{:.2%}",
            "battery":       "{:.1f}",
            "total_energy":  "{:.1f}",
        }), use_container_width=True, height=300)

# ─────────────────────────────────────────────────────────────────────────────
#  TAB 5 — EXPORT
# ─────────────────────────────────────────────────────────────────────────────
with tab5:
    st.markdown('<div class="section-title">Export Results</div>', unsafe_allow_html=True)

    if "metrics" not in st.session_state:
        st.info("⬅️ Run the evolution loop first (Tab 3).")
    else:
        metrics  = st.session_state["metrics"]
        outcomes = st.session_state["outcomes"]

        col1, col2 = st.columns(2)

        with col1:
            csv_metrics = pd.DataFrame(metrics).to_csv(index=False)
            st.download_button("📥 Download Cycle Metrics (CSV)",
                               data=csv_metrics,
                               file_name="evolution_metrics.csv",
                               mime="text/csv",
                               use_container_width=True)

        with col2:
            csv_outcomes = pd.DataFrame(outcomes).to_csv(index=False)
            st.download_button("📥 Download Task Outcomes (CSV)",
                               data=csv_outcomes,
                               file_name="task_outcomes.csv",
                               mime="text/csv",
                               use_container_width=True)

        st.markdown('<div class="section-title">Summary Report</div>', unsafe_allow_html=True)
        df_m = pd.DataFrame(metrics)
        improvement = (df_m["success_rate"].iloc[-1] - df_m["success_rate"].iloc[0]) * 100
        avg_our      = df_m["success_rate"].mean() * 100
        avg_baseline = df_m["baseline_rate"].mean() * 100

        report = f"""# Self-Evolving Satellite Scheduler — Results Report

## Configuration
- Cycles: {len(metrics)}
- Tasks per cycle: {metrics[0]['tasks_done'] if metrics else 'N/A'}
- Dataset: {len(df):,} satellite tasks (RCPSP + Job Shop)

## Key Results
| Metric | Value |
|---|---|
| Avg Success Rate (Our System) | {avg_our:.2f}% |
| Avg Success Rate (Baseline EDF) | {avg_baseline:.2f}% |
| Improvement over Baseline | {avg_our - avg_baseline:+.2f}% |
| Evolution Improvement (C1→Last) | {improvement:+.2f}% |
| Total Tasks Completed | {df_m['tasks_done'].sum():,} |
| Final Cycle Success Rate | {df_m['success_rate'].iloc[-1]*100:.2f}% |

## Novelty
1. XGBoost applied to satellite task scheduling
2. RCPSP + Job Shop datasets transformed to satellite tasks
3. Continuous retraining after every scheduling cycle
"""
        st.code(report, language="markdown")
        st.download_button("📥 Download Report (Markdown)",
                           data=report,
                           file_name="scheduler_report.md",
                           mime="text/markdown",
                           use_container_width=True)
