"""Power creep in Pokemon VGC: do older Pokemon win less often than newer ones?

Streamlit app for QM 389 final project. It loads team results from official
Reg M-C regionals, fits a binomial logistic regression (wins out of rounds
played) on team-average generation, base stat total and usage, and lets a
non-technical user explore the findings, evaluate their own team, and get a
plain-language explanation written by an LLM from a structured prompt.

Run locally:  streamlit run app.py
"""
from __future__ import annotations

import json
import os
from pathlib import Path

import altair as alt
import numpy as np
import pandas as pd
import requests
import statsmodels.api as sm
import streamlit as st
from scipy import stats

HERE = Path(__file__).parent
MON_COLS = [f"p{i}" for i in range(1, 7)]
FEATURES = {"gen": "Generation", "bst": "Base stat total", "usage": "Usage"}
Z_COLS = ["z_gen", "z_bst", "z_usage"]
MODEL_NAME_DEFAULT = "llama-3.3-70b-versatile"
GROQ_URL = "https://api.groq.com/openai/v1/chat/completions"

st.set_page_config(page_title="Power creep in Pokémon VGC", page_icon="📊", layout="wide")


# --------------------------------------------------------------------------
# Data and features
# --------------------------------------------------------------------------
@st.cache_data(show_spinner=False)
def load_data() -> tuple[pd.DataFrame, pd.DataFrame]:
    teams = pd.read_csv(HERE / "teams.csv")
    mons = pd.read_csv(HERE / "pokemon.csv")
    return teams, mons


@st.cache_data(show_spinner=False)
def build_features(teams: pd.DataFrame, mons: pd.DataFrame):
    """Return team-level frame, per-Pokemon usage table and standardisation stats."""
    gen = mons.set_index("pokemon")["generation"]
    bst = mons.set_index("pokemon")["base_stat_total"]
    df = teams.dropna(subset=MON_COLS).copy()
    df = df[df[MON_COLS].isin(gen.index).all(axis=1)].reset_index(drop=True)

    long = df[MON_COLS].reset_index().melt(id_vars="index", value_name="pokemon")
    long = long.drop_duplicates(["index", "pokemon"])
    usage = long.groupby("pokemon").size() / len(df)

    for name, series in (("gen", gen), ("bst", bst), ("usage", usage)):
        df[name] = df[MON_COLS].apply(lambda col: col.map(series)).mean(axis=1)

    stats_ = {}
    for name in FEATURES:
        stats_[name] = (df[name].mean(), df[name].std(ddof=0))
        df[f"z_{name}"] = (df[name] - stats_[name][0]) / stats_[name][1]
    df["win_rate"] = df["wins"] / df["rounds"]

    per_mon = long.merge(df[["wins", "rounds"]], left_on="index", right_index=True)
    table = (
        per_mon.groupby("pokemon")
        .agg(teams=("index", "size"), wins=("wins", "sum"), rounds=("rounds", "sum"))
        .assign(usage=lambda t: t["teams"] / len(df), win_rate=lambda t: t["wins"] / t["rounds"])
        .join(mons.set_index("pokemon")[["generation", "base_stat_total"]])
        .reset_index()
    )
    return df, table, stats_


def design_matrix(df: pd.DataFrame, events: list[str]) -> pd.DataFrame:
    """Intercept + three standardised predictors + event dummies (first event is the reference)."""
    X = df[Z_COLS].copy()
    for ev in events[1:]:
        X[f"event_{ev}"] = (df["event"] == ev).astype(float)
    return sm.add_constant(X, has_constant="add")


# --------------------------------------------------------------------------
# Model
# --------------------------------------------------------------------------
@st.cache_data(show_spinner=False)
def fit_model(df: pd.DataFrame):
    events = sorted(df["event"].unique())
    X = design_matrix(df, events)
    y = df[["wins", "losses"]]
    glm = sm.GLM(y, X, family=sm.families.Binomial())
    res = glm.fit()
    phi = float(res.pearson_chi2 / res.df_resid)
    if phi > 1:  # quasi-binomial: widen intervals when the data are over-dispersed
        res = glm.fit(scale="X2")

    base_cols = [c for c in X.columns if c not in Z_COLS]
    base = sm.GLM(y, X[base_cols], family=sm.families.Binomial()).fit()
    lr = max(base.deviance - res.deviance, 0.0) / max(phi, 1.0)
    lr_p = float(stats.chi2.sf(lr, df=len(Z_COLS)))

    ci = res.conf_int()
    coefs = pd.DataFrame(
        {
            "Predictor": [FEATURES[c[2:]] for c in Z_COLS],
            "OR": np.exp(res.params[Z_COLS]).values,
            "Low": np.exp(ci.loc[Z_COLS, 0]).values,
            "High": np.exp(ci.loc[Z_COLS, 1]).values,
            "p": res.pvalues[Z_COLS].values,
        }
    )
    quality = {
        "teams": int(len(df)),
        "rounds_total": int(df["rounds"].sum()),
        "deviance": float(res.deviance),
        "null_deviance": float(res.null_deviance),
        "mcfadden_r2": float(1 - res.deviance / res.null_deviance),
        "dispersion": phi,
        "joint_test_p": lr_p,
    }
    return res, coefs, quality, X, events


@st.cache_data(show_spinner=False)
def cross_validate(df: pd.DataFrame, k: int = 5, seed: int = 7) -> dict:
    """Out-of-sample check: does the predictor model beat an event-only baseline?"""
    events = sorted(df["event"].unique())
    X = design_matrix(df, events)
    base_cols = [c for c in X.columns if c not in Z_COLS]
    y = df[["wins", "losses"]]
    idx = np.random.default_rng(seed).permutation(len(df))
    out = {"model": [], "base": [], "w": []}
    for fold in np.array_split(idx, k):
        tr = np.setdiff1d(idx, fold)
        te = fold
        for key, cols in (("model", list(X.columns)), ("base", base_cols)):
            m = sm.GLM(y.iloc[tr], X.iloc[tr][cols], family=sm.families.Binomial()).fit()
            p = np.clip(m.predict(X.iloc[te][cols]).values, 1e-6, 1 - 1e-6)
            n = df["rounds"].iloc[te].values
            w = df["wins"].iloc[te].values
            ll = -(w * np.log(p) + (n - w) * np.log(1 - p)).sum()
            out[key].append((ll, n.sum()))
    ll_m = sum(a for a, _ in out["model"]) / sum(b for _, b in out["model"])
    ll_b = sum(a for a, _ in out["base"]) / sum(b for _, b in out["base"])
    return {"logloss_model": ll_m, "logloss_base": ll_b, "improvement_pct": 100 * (ll_b - ll_m) / ll_b}


def quartile_table(df: pd.DataFrame, feature: str) -> pd.DataFrame:
    q = pd.qcut(df[feature], 4, labels=["Q1 (lowest)", "Q2", "Q3", "Q4 (highest)"], duplicates="drop")
    g = df.groupby(q, observed=True).agg(
        teams=("wins", "size"), wins=("wins", "sum"), rounds=("rounds", "sum"), avg=(feature, "mean")
    )
    g["win_rate"] = g["wins"] / g["rounds"]
    return g.reset_index().rename(columns={feature: "Quartile"}).rename(columns={g.index.name or "index": "Quartile"})


def calibration_table(res, X, df) -> pd.DataFrame:
    d = df.copy()
    d["pred"] = res.predict(X).values
    d["bin"] = pd.qcut(d["pred"], 5, labels=False, duplicates="drop") + 1
    g = d.groupby("bin").agg(wins=("wins", "sum"), rounds=("rounds", "sum"), teams=("wins", "size"))
    g["Observed"] = g["wins"] / g["rounds"]
    g["Predicted"] = d.groupby("bin").apply(lambda x: np.average(x["pred"], weights=x["rounds"]), include_groups=False)
    return g.reset_index()


# --------------------------------------------------------------------------
# Plain-language interpretation (rule based, used on screen and as LLM fallback)
# --------------------------------------------------------------------------
def describe(row) -> str:
    name, orr, lo, hi = row["Predictor"], row["OR"], row["Low"], row["High"]
    gap_lo, gap_hi = (lo - 1) * 100, (hi - 1) * 100
    if lo <= 1 <= hi:
        return (
            f"**{name}:** no reliable difference. A team one standard deviation higher on this measure "
            f"had win odds between {gap_lo:+.1f}% and {gap_hi:+.1f}% of an average team (OR {orr:.3f})."
        )
    direction = "higher" if orr > 1 else "lower"
    return f"**{name}:** teams one standard deviation higher had {direction} win odds (OR {orr:.3f}, 95% interval {lo:.3f} to {hi:.3f})."


def rq_answers(coefs: pd.DataFrame) -> tuple[str, str]:
    c = coefs.set_index("Predictor")
    older_worse = [
        n for n in ("Generation", "Base stat total") if c.loc[n, "Low"] > 1
    ]
    newer_worse = [n for n in ("Generation", "Base stat total") if c.loc[n, "High"] < 1]
    if older_worse:
        rq1 = "Evidence consistent with power creep: " + " and ".join(older_worse).lower() + " are associated with higher win odds."
    elif newer_worse:
        rq1 = "The opposite of power creep: " + " and ".join(newer_worse).lower() + " are associated with lower win odds."
    else:
        rq1 = "No reliable evidence that older Pokémon win less. Newer or stronger teams do not win measurably more often."
    u = c.loc["Usage"]
    if u["Low"] > 1:
        rq2 = "Teams built from more popular Pokémon win slightly more often, beyond age and raw power."
    elif u["High"] < 1:
        rq2 = "Teams built from more popular Pokémon win less often, beyond age and raw power."
    else:
        rq2 = "Popularity adds no reliable predictive power beyond age and raw power."
    return rq1, rq2


def results_payload(coefs, quality, cv, quartiles, events) -> dict:
    return {
        "events_included": events,
        "teams": quality["teams"],
        "odds_ratios_per_1_sd": [
            {
                "predictor": r.Predictor,
                "odds_ratio": round(r.OR, 3),
                "ci95_low": round(r.Low, 3),
                "ci95_high": round(r.High, 3),
                "interval_includes_1": bool(r.Low <= 1 <= r.High),
            }
            for r in coefs.itertuples()
        ],
        "model_quality": {
            "mcfadden_pseudo_r2": round(quality["mcfadden_r2"], 4),
            "joint_test_p_value": round(quality["joint_test_p"], 3),
            "dispersion": round(quality["dispersion"], 2),
            "out_of_sample_logloss_improvement_vs_event_only_pct": round(cv["improvement_pct"], 3),
        },
        "win_rate_by_quartile_pct": {
            FEATURES[k]: [round(100 * v, 1) for v in tab["win_rate"]] for k, tab in quartiles.items()
        },
    }


# --------------------------------------------------------------------------
# LLM explainer
# --------------------------------------------------------------------------
def load_prompt() -> tuple[str, str]:
    text = (HERE / "prompt.txt").read_text(encoding="utf-8")
    system, user = text.split("### USER")
    return system.replace("### SYSTEM", "").strip(), user.strip()


def get_secret(name: str, default: str | None = None) -> str | None:
    if os.environ.get(name):
        return os.environ[name]
    try:
        return st.secrets.get(name, default)
    except Exception:
        return default


PREFERRED_MODELS = [
    "openai/gpt-oss-120b", "openai/gpt-oss-20b", "llama-3.3-70b-versatile",
    "llama-3.1-8b-instant", "moonshotai/kimi-k2-instruct-0905", "qwen/qwen3-32b",
]
SKIP_WORDS = ("whisper", "orpheus", "guard", "tts", "compound", "embed", "safeguard")


def pick_groq_model(key: str) -> str:
    """Ask Groq which models this key can use and pick the best chat model."""
    override = get_secret("GROQ_MODEL")
    if override:
        return override
    r = requests.get("https://api.groq.com/openai/v1/models", headers={"Authorization": f"Bearer {key}"}, timeout=20)
    r.raise_for_status()
    ids = [m["id"] for m in r.json().get("data", []) if not any(w in m["id"].lower() for w in SKIP_WORDS)]
    for m in PREFERRED_MODELS:
        if m in ids:
            return m
    if not ids:
        raise RuntimeError("no chat models available for this key")
    return sorted(ids)[0]


def ask_llm(results: dict, team: dict | None, question: str) -> tuple[str | None, str | None]:
    key = (get_secret("GROQ_API_KEY") or "").strip().strip('"').strip("'")
    if not key:
        return None, "No Groq API key is configured, so the AI explainer is switched off. The rule-based summary below still applies."
    system, user = load_prompt()
    user = (
        user.replace("{{RESULTS_JSON}}", json.dumps(results, indent=2))
        .replace("{{TEAM_JSON}}", json.dumps(team, indent=2) if team else "(none)")
        .replace("{{QUESTION}}", question.strip() or "Explain these results for a non-technical decision maker.")
    )
    try:
        r = requests.post(
            GROQ_URL,
            headers={"Authorization": f"Bearer {key}"},
            json={
                "model": pick_groq_model(key),
                "temperature": 0.2,
                "max_tokens": 700,
                "messages": [{"role": "system", "content": system}, {"role": "user", "content": user}],
            },
            timeout=45,
        )
        if not r.ok:
            try:
                detail = r.json().get("error", {}).get("message", r.text[:200])
            except Exception:
                detail = r.text[:200]
            return None, f"Groq returned HTTP {r.status_code}: {detail}"
        return r.json()["choices"][0]["message"]["content"], None
    except Exception as exc:  # network failure, timeout
        return None, f"The AI explainer could not be reached ({type(exc).__name__}). Use the rule-based summary instead."


# --------------------------------------------------------------------------
# Charts
# --------------------------------------------------------------------------
def odds_chart(coefs: pd.DataFrame):
    base = alt.Chart(coefs)
    rule = alt.Chart(pd.DataFrame({"x": [1.0]})).mark_rule(strokeDash=[5, 4], color="#888").encode(x="x:Q")
    bars = base.mark_rule(strokeWidth=3, color="#0F7B7B").encode(
        y=alt.Y("Predictor:N", sort=None, title=None),
        x=alt.X("Low:Q", title="Odds ratio per 1 SD (1.00 = no effect)", scale=alt.Scale(zero=False)),
        x2="High:Q",
    )
    pts = base.mark_point(filled=True, size=140, color="#14213D").encode(
        y=alt.Y("Predictor:N", sort=None), x="OR:Q", tooltip=["Predictor", "OR", "Low", "High", "p"]
    )
    return (rule + bars + pts).properties(height=170)


def quartile_chart(tab: pd.DataFrame, title: str, baseline: float):
    t = tab.copy()
    t["Win rate"] = t["win_rate"]
    bars = alt.Chart(t).mark_bar(color="#0F7B7B").encode(
        x=alt.X("Quartile:N", sort=None, title=title),
        y=alt.Y("Win rate:Q", scale=alt.Scale(domain=[0.46, 0.55]), axis=alt.Axis(format="%")),
        tooltip=["Quartile", alt.Tooltip("Win rate:Q", format=".1%"), "teams"],
    )
    rule = alt.Chart(pd.DataFrame({"y": [baseline]})).mark_rule(color="#D9622B", strokeDash=[5, 4]).encode(y="y:Q")
    return (bars + rule).properties(height=240)


# --------------------------------------------------------------------------
# App
# --------------------------------------------------------------------------
def main():
    try:
        teams, mons = load_data()
    except FileNotFoundError:
        st.error("teams.csv and pokemon.csv must sit next to app.py.")
        st.stop()

    df, species, zstats = build_features(teams, mons)
    res, coefs, quality, X, events = fit_model(df)
    cv = cross_validate(df)
    quartiles = {k: quartile_table(df, k) for k in FEATURES}
    baseline = df["wins"].sum() / df["rounds"].sum()
    results = results_payload(coefs, quality, cv, quartiles, events)
    rq1, rq2 = rq_answers(coefs)

    st.title("Are older Pokémon worse than newer ones?")
    st.caption("Power creep in Pokémon VGC, Regulation M-C regionals · QM 389 final project")

    with st.sidebar:
        st.header("About the data")
        st.write(
            f"**{quality['teams']:,}** teams from **{len(events)}** official regionals "
            f"({', '.join(e.title() for e in events)}), Masters division, Swiss rounds."
        )
        st.write(f"Average win rate: **{baseline:.1%}** (Swiss pairing pulls everyone toward 50%).")
        st.caption("Source: PokéBase tournament pages (RK9 event data); base stats and Pokédex numbers from PokéAPI.")
        st.divider()
        st.write("**Read this first**")
        st.caption(
            "Results are associations, not causes. Player skill is not controlled, and base stats "
            "exclude Mega Evolution boosts."
        )

    tab_find, tab_team, tab_ask, tab_about = st.tabs(
        ["Findings", "Evaluate a team", "Ask the analyst (AI)", "How it works"]
    )

    # ---------------- Findings
    with tab_find:
        st.subheader("Answer to the research questions")
        c1, c2 = st.columns(2)
        c1.info(f"**RQ1: Do older Pokémon win less?**\n\n{rq1}")
        c2.info(f"**RQ2: Does popularity add predictive power?**\n\n{rq2}")

        st.subheader("Effect of each measure on win odds")
        left, right = st.columns([3, 2])
        with left:
            st.altair_chart(odds_chart(coefs), width="stretch")
            st.caption("Dot = estimate. Line = 95% interval. If the line crosses 1.00 there is no reliable effect.")
        with right:
            for _, row in coefs.iterrows():
                st.markdown(describe(row))

        st.subheader("Win rate by quartile of each team average")
        cols = st.columns(3)
        for col, (key, tab) in zip(cols, quartiles.items()):
            with col:
                st.altair_chart(quartile_chart(tab, FEATURES[key], baseline), width="stretch")
        st.caption(f"Bars start at 46%. The dashed line is the overall win rate ({baseline:.1%}).")

        st.subheader("How good is the model?")
        m1, m2, m3, m4 = st.columns(4)
        m1.metric("McFadden pseudo-R²", f"{quality['mcfadden_r2']:.3f}")
        m2.metric("Joint test, p-value", f"{quality['joint_test_p']:.3f}")
        m3.metric("Out-of-sample gain vs event-only", f"{cv['improvement_pct']:+.2f}%")
        m4.metric("Dispersion (Pearson)", f"{quality['dispersion']:.2f}")
        st.caption(
            "Pseudo-R² and the out-of-sample log-loss gain show how much the three predictors explain beyond "
            "knowing the event. Values near zero mean team age, power and popularity explain little of who wins."
        )
        cal = calibration_table(res, X, df)
        cal_long = cal.melt(id_vars="bin", value_vars=["Observed", "Predicted"], var_name="Series", value_name="Win rate")
        st.altair_chart(
            alt.Chart(cal_long).mark_line(point=True).encode(
                x=alt.X("bin:O", title="Teams grouped by predicted win rate (1 = lowest)"),
                y=alt.Y("Win rate:Q", scale=alt.Scale(domain=[0.44, 0.56]), axis=alt.Axis(format="%")),
                color=alt.Color("Series:N", scale=alt.Scale(range=["#0F7B7B", "#D9622B"])),
            ).properties(height=240),
            width="stretch",
        )

        st.subheader("Pokémon explorer")
        min_teams = st.slider("Minimum teams carrying the Pokémon", 10, 300, 50, step=10)
        shown = species[species["teams"] >= min_teams].sort_values("win_rate", ascending=False)
        st.dataframe(
            shown.rename(
                columns={
                    "pokemon": "Pokémon",
                    "teams": "Teams",
                    "usage": "Usage",
                    "win_rate": "Win rate",
                    "generation": "Generation",
                    "base_stat_total": "Base stat total",
                }
            )[["Pokémon", "Generation", "Base stat total", "Teams", "Usage", "Win rate"]],
            hide_index=True,
            column_config={
                "Usage": st.column_config.NumberColumn(format="%.1f%%", help="Share of teams carrying it"),
                "Win rate": st.column_config.NumberColumn(format="%.1f%%"),
            },
            width="stretch",
        )

    # ---------------- Team evaluator
    team_payload = None
    with tab_team:
        st.subheader("Evaluate a six-Pokémon team")
        st.write("Pick exactly six Pokémon. The app computes the team averages and the model's estimated win rate.")
        options = sorted(species["pokemon"])
        default = list(species.sort_values("teams", ascending=False)["pokemon"].head(6))
        pick = st.multiselect("Your team", options, default=default, max_selections=6)
        if len(pick) != 6:
            st.warning(f"Select exactly six Pokémon ({len(pick)} selected).")
        else:
            info = species.set_index("pokemon").loc[pick]
            feats = {"gen": info["generation"].mean(), "bst": info["base_stat_total"].mean(), "usage": info["usage"].mean()}
            z = {f"z_{k}": (v - zstats[k][0]) / zstats[k][1] for k, v in feats.items()}
            row = {"const": 1.0, **z}
            for c in X.columns:
                if c.startswith("event_"):
                    row[c] = float((df["event"] == c.replace("event_", "")).mean())
            exog = pd.DataFrame([row])[list(X.columns)]
            pred = res.get_prediction(exog).summary_frame().iloc[0]
            avg_row = exog.copy()
            avg_row[Z_COLS] = 0.0
            avg = float(res.predict(avg_row).iloc[0])
            est, lo, hi = float(pred["mean"]), float(pred["mean_ci_lower"]), float(pred["mean_ci_upper"])
            a, b, c = st.columns(3)
            a.metric("Estimated win rate", f"{est:.1%}", f"{(est - avg) * 100:+.2f} pts vs average team")
            b.metric("95% interval", f"{lo:.1%} to {hi:.1%}")
            c.metric("Average team", f"{avg:.1%}")
            if lo <= avg <= hi:
                st.success("This team is not reliably different from an average team. That is typical: results here are close to 50% for nearly every team.")
            else:
                st.warning("The interval excludes the average team, but remember this is an association and skill is not controlled.")
            st.dataframe(
                info.reset_index()[["pokemon", "generation", "base_stat_total", "usage"]].rename(
                    columns={"pokemon": "Pokémon", "generation": "Generation", "base_stat_total": "Base stat total", "usage": "Usage"}
                ).assign(Usage=lambda t: t["Usage"] * 100),
                hide_index=True,
                column_config={"Usage": st.column_config.NumberColumn(format="%.1f%%")},
                width="stretch",
            )
            team_payload = {
                "pokemon": pick,
                "team_average_generation": round(feats["gen"], 2),
                "team_average_base_stat_total": round(feats["bst"], 1),
                "team_average_usage_pct": round(feats["usage"] * 100, 1),
                "estimated_win_rate_pct": round(est * 100, 1),
                "interval_pct": [round(lo * 100, 1), round(hi * 100, 1)],
                "average_team_win_rate_pct": round(avg * 100, 1),
            }

    # ---------------- LLM explainer
    with tab_ask:
        st.subheader("Ask the analyst")
        st.write(
            "An AI model rewrites the statistical results in plain language, using only the numbers produced by this app."
        )
        question = st.text_area(
            "Your question (optional)",
            placeholder="Should I favour newer Pokémon when building my team?",
        )
        if team_payload:
            st.caption("Your team from the previous tab will be included.")
        if st.button("Explain for a decision maker", type="primary"):
            with st.spinner("Writing the explanation…"):
                text, err = ask_llm(results, team_payload, question)
            if text:
                st.markdown(text)
            else:
                st.warning(err)
                st.markdown(f"**{rq1}**\n\n**{rq2}**")
        with st.expander("What the AI is given"):
            st.json(results)

    # ---------------- How it works
    with tab_about:
        st.subheader("How the solution works")
        st.markdown(
            """
**Problem.** Does power creep exist in competitive Pokémon, so that older Pokémon win less than newer ones?

**Data.** One row per team: event, Swiss record (wins and losses), six Pokémon. Each Pokémon has a generation and base stat total; usage is the share of teams carrying it.

**Method.** Binomial logistic regression of wins out of rounds played on three standardised team averages (generation, base stat total, usage), with event controls. Intervals are widened when the data are over-dispersed.

**Quality checks.** Pseudo-R², a joint test of the three predictors, a calibration chart and a five-fold out-of-sample log-loss comparison with an event-only baseline.

**Prompt.** `prompt.txt` has a system part (role, audience, context, rules, output format) and a user part (results JSON, optional team, question).

**Limits.** Skill is not controlled; Swiss pairing compresses results toward 50%; base stats exclude Mega boosts; only four regionals; teams from repeat players are kept on purpose.
"""
        )


main()
