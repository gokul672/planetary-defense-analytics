"""Planetary Defense Analytics: Streamlit app.

Run locally:  streamlit run app.py
"""
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import plotly.graph_objects as go
import shap
import streamlit as st
import xgboost

MODELS = Path(__file__).resolve().parent / "models"
ANGLES = ["om", "w", "ma"]
LUNAR_DISTANCES_PER_AU = 389.17
BLUE, ORANGE, RED, GREY = "#338ced", "#e76624", "#eb6263", "#9c9c9c"
INK, MUTED, GRID = "#efefef", "#a7afc0", "#2a3349"
PLANETS = {"Earth": 1.0, "Mars": 1.52, "Jupiter": 5.2, "Saturn": 9.58, "Neptune": 30.1}
LABELS = {"H": "Brightness (H)", "e": "Orbit stretch (e)", "i": "Orbit tilt (i)",
          "log_a": "Distance from Sun (a)", "log_albedo": "Surface albedo",
          "om": "Node angle (om)", "w": "Perihelion angle (w)", "ma": "Position in orbit (ma)"}

# Real asteroids from the dataset: H, albedo (None = not measured), a, e, i, om, w, ma, moid
EXAMPLES = {
    "Apophis": (19.70, 0.230, 0.9224, 0.1912, 3.33, 204.45, 126.40, 180.43, 0.000316),
    "Bennu": (20.19, 0.046, 1.1264, 0.2037, 6.03, 2.06, 66.22, 101.70, 0.003223),
    "Eros": (10.40, 0.250, 1.4580, 0.2230, 10.83, 304.30, 178.88, 271.07, 0.148623),
    "Ceres": (3.40, 0.090, 2.7692, 0.0760, 10.59, 80.31, 73.60, 77.37, 1.594780),
    "Hektor": (7.20, 0.025, 5.2623, 0.0228, 18.16, 342.79, 184.24, 202.51, 4.149850),
    "Eris": (-1.10, None, 67.8645, 0.4361, 44.04, 35.95, 151.64, 205.99, 37.326700),
}


@st.cache_resource
def load_models():
    classifier, regressor, clusterer = (
        joblib.load(MODELS / f"{name}.joblib") for name in ("classifier", "regressor", "clusterer"))
    return classifier, regressor, clusterer, shap.TreeExplainer(regressor["pipeline"][-1])


# ---------- Features: must match the notebooks exactly ----------
def make_features(data, with_albedo):
    out = data[["H", "e", "i"]].copy()
    if with_albedo:
        out["log_albedo"] = np.log10(data["albedo"])
    out["log_a"] = np.log10(data["a"])
    for col in ANGLES:
        out[col + "_sin"] = np.sin(np.deg2rad(data[col]))
        out[col + "_cos"] = np.cos(np.deg2rad(data[col]))
    return out.astype("float32")


def make_cluster_features(data):
    out = data[["e", "i"]].copy()
    for col in ["a", "per", "moid_ld"]:
        out["log_" + col] = np.log10(data[col].clip(lower=1e-6))
    return out.astype("float32")


# ---------- Predictions ----------
def predict_hazard(model, data):
    X = make_features(data, with_albedo=False)
    pipe = model["pipeline"]
    score = float(pipe.predict_proba(X)[0, 1])
    parts = pipe[-1].get_booster().predict(
        xgboost.DMatrix(pipe[:-1].transform(X)), pred_contribs=True)[0]
    explanation = shap.Explanation(parts[:-1], parts[-1], data=X.iloc[0].round(3).values,
                                   feature_names=list(X.columns))
    return score, explanation


def predict_diameter(model, explainer, data):
    """log10(diameter) = astronomy formula + correction learned by the model."""
    X = make_features(data, with_albedo=True)
    fill, averages, pipe = model["fill"], model["averages"], model["pipeline"]
    known = X[["H", "log_albedo"]].fillna(fill).iloc[0]

    def formula(values):
        return np.log10(1329) - 0.5 * values["log_albedo"] - 0.2 * values["H"]

    log_diameter = formula(known) + pipe.predict(X)[0]
    correction = explainer(pipe[:-1].transform(X))
    values = np.array(correction.values[0], dtype="float64")
    for col, coefficient in {"H": -0.2, "log_albedo": -0.5}.items():
        values[list(X.columns).index(col)] += coefficient * (known[col] - averages[col])
    base = float(np.ravel(correction.base_values)[0]) + formula(averages)
    shown = X.fillna({"log_albedo": fill["log_albedo"]}).iloc[0].round(3).values
    explanation = shap.Explanation(values, base, data=shown, feature_names=list(X.columns))
    return float(10 ** log_diameter), explanation


def cluster_names(profile):
    """Name the clusters from their profile, so names stay right if the model is retrained."""
    near = profile["neo_percent"].idxmax()
    far = profile["a"].idxmax()
    belt = profile.drop([near, far])["a"].sort_values().index
    return {near: "Near-Earth asteroids", far: "Distant objects",
            belt[0]: "Main belt, inner part", belt[1]: "Main belt, outer part"}


# ---------- Charts ----------
def style(fig, height):
    fig.update_layout(height=height, margin={"l": 0, "r": 10, "t": 30, "b": 0},
                      paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)",
                      font={"color": MUTED, "size": 13},
                      legend={"orientation": "h", "y": 1.12, "x": 0})
    fig.update_xaxes(gridcolor=GRID, zeroline=False, automargin=True, title_standoff=14)
    fig.update_yaxes(gridcolor=GRID, zeroline=False, automargin=True, title_standoff=14)
    return fig


def show(fig):
    st.plotly_chart(fig, theme=None, config={"displayModeBar": False})


def shap_waterfall(explanation):
    """SHAP waterfall. The sin and cos parts of an angle are added into one bar."""
    totals = {}
    for feature, value in zip(explanation.feature_names, explanation.values):
        label = LABELS[feature.removesuffix("_sin").removesuffix("_cos")]
        totals[label] = totals.get(label, 0) + float(value)
    bars = sorted(totals.items(), key=lambda item: abs(item[1]))
    base = float(explanation.base_values)
    fig = go.Figure(go.Waterfall(
        orientation="h", base=base, y=[b[0] for b in bars], x=[b[1] for b in bars],
        text=[f"{b[1]:+.2f}" for b in bars], textposition="outside", cliponaxis=False,
        textfont={"color": INK}, increasing={"marker": {"color": RED}},
        decreasing={"marker": {"color": BLUE}}, connector={"line": {"color": GRID, "width": 1}},
        hovertemplate="%{y}: %{text}<extra></extra>"))
    # Leave room on both sides for the labels outside the bars.
    steps = np.cumsum([base] + [b[1] for b in bars])
    pad = 0.16 * (steps.max() - steps.min()) + 0.05
    fig.update_xaxes(range=[steps.min() - pad, steps.max() + pad])
    fig.update_yaxes(tickfont={"color": INK}, showgrid=False)
    return style(fig, 340)


def hazard_chart(explanation, threshold):
    fig = shap_waterfall(explanation)
    level = float(np.log(threshold / (1 - threshold)))
    fig.add_vline(x=level, line={"color": MUTED, "dash": "dash", "width": 1},
                  annotation_text="alert level", annotation_position="top")
    low, high = fig.layout.xaxis.range
    fig.update_xaxes(range=[min(low, level - 1), max(high, level + 1)],
                     title="risk score (log-odds), further right is riskier")
    return fig


def diameter_chart(explanation):
    fig = shap_waterfall(explanation)
    low, high = fig.layout.xaxis.range
    steps = (1, 3) if high - low < 2 else (1,)  # add 3, 30, 300... when zoomed in
    sizes = [step * 10.0 ** power for power in range(-4, 5) for step in steps]
    fig.update_xaxes(title="predicted diameter", tickvals=np.log10(sizes),
                     ticktext=[f"{km:,.0f} km" if km >= 1 else f"{km * 1000:g} m" for km in sizes])
    return fig


def orbit_chart(a, e, i, om, w):
    """Orbit seen from above the Solar System, with the planets as simple circles."""
    fig = go.Figure()
    farthest = a * (1 + e)
    circle = np.linspace(0, 2 * np.pi, 200)
    for planet, radius in PLANETS.items():
        if planet != "Earth" and not 0.15 * farthest < radius < 1.4 * farthest:
            continue
        earth = planet == "Earth"
        fig.add_scatter(x=radius * np.cos(circle), y=radius * np.sin(circle), mode="lines",
                        line={"color": BLUE if earth else "#59627a", "width": 2 if earth else 1},
                        name=f"{planet}'s orbit", hoverinfo="name", showlegend=earth)
        if not earth:
            fig.add_annotation(x=0, y=radius, text=planet, showarrow=False, yshift=9)

    E = np.linspace(0, 2 * np.pi, 400)
    along, across = a * (np.cos(E) - e), a * np.sqrt(1 - e ** 2) * np.sin(E)
    i, om, w = np.deg2rad([i, om, w])
    x1, y1 = along * np.cos(w) - across * np.sin(w), along * np.sin(w) + across * np.cos(w)
    fig.add_scatter(x=x1 * np.cos(om) - y1 * np.sin(om) * np.cos(i),
                    y=x1 * np.sin(om) + y1 * np.cos(om) * np.cos(i), mode="lines",
                    line={"color": ORANGE, "width": 3}, name="Your asteroid", hoverinfo="name")
    fig.add_scatter(x=[0], y=[0], mode="markers", marker={"color": "#fbb315", "size": 14},
                    name="Sun", hoverinfo="name")
    fig.update_xaxes(title="distance from the Sun (AU)")
    fig.update_yaxes(scaleanchor="x")
    return style(fig, 430)


def cluster_chart(sample, cluster, name, a, e):
    fig = go.Figure()
    mine = sample["cluster"] == cluster
    for rows, label, color, opacity in ((sample[~mine], "Other groups", GREY, 0.35),
                                        (sample[mine], name, BLUE, 0.95)):
        fig.add_scatter(x=rows["a"], y=rows["e"], mode="markers", name=label,
                        marker={"color": color, "size": 5, "opacity": opacity},
                        hovertemplate="a = %{x:.2f} AU<br>e = %{y:.3f}<extra>" + label + "</extra>")
    fig.add_scatter(x=[a], y=[e], mode="markers", name="Your asteroid",
                    marker={"color": ORANGE, "size": 20, "symbol": "star",
                            "line": {"color": "white", "width": 2}},
                    hovertemplate="a = %{x:.2f} AU<br>e = %{y:.3f}<extra>Your asteroid</extra>")
    fig.update_xaxes(type="log", title="average distance from the Sun (AU, log scale)",
                     tickvals=[0.5, 1, 2, 5, 10, 30, 100, 1000])
    fig.update_yaxes(title="how stretched the orbit is (e)")
    return style(fig, 430)


# ---------- Page parts ----------
CSS = """
<style>
.block-container {padding-top: 4rem; max-width: 1300px;}
.hero {padding: 1.6rem 2rem; border-radius: 16px; margin-bottom: 1.2rem;
       background: linear-gradient(110deg, #17315c 0%, #141b2d 75%);
       border: 1px solid rgba(255,255,255,.10);}
.hero h1 {font-size: 2.1rem; padding: 0; margin: 0;}
.hero p {color: #c3cad9; margin: .5rem 0 0; font-size: 1.05rem;}
.cards {display: grid; grid-template-columns: repeat(auto-fit, minmax(240px, 1fr)); gap: 1rem;
        margin-bottom: 1.2rem;}
.card {background: #141b2d; border: 1px solid rgba(255,255,255,.10); border-top: 4px solid;
       border-radius: 14px; padding: 1.1rem 1.3rem;}
.card .label {color: #a7afc0; font-size: .95rem;}
.card .value {font-size: 1.5rem; font-weight: 700; line-height: 1.25; margin: .35rem 0;}
.card .note {color: #c3cad9; font-size: .95rem;}
</style>
"""


def card(label, value, note, color):
    return (f'<div class="card" style="border-top-color:{color}"><div class="label">{label}</div>'
            f'<div class="value">{value}</div><div class="note">{note}</div></div>')


def compare_size(km):
    if km < 0.05:
        return f"About {km * 1000 / 12:.1f} times the length of a bus"
    if km < 5:
        return f"About {km / 0.33:.1f} times the height of the Eiffel Tower"
    return f"About {km / 8.85:,.1f} times the height of Mount Everest"


def load_example():
    H, albedo, a, e, i, om, w, ma, moid = EXAMPLES[st.session_state["example"]]
    st.session_state.update(H=H, a=a, e=e, i=i, om=om, w=w, ma=ma, moid=moid,
                            albedo=albedo or 0.08, albedo_known=albedo is not None)


# ---------- Page ----------
def main():
    st.set_page_config(page_title="Planetary Defense Analytics", page_icon="☄️", layout="wide")
    st.markdown(CSS, unsafe_allow_html=True)
    st.markdown('<div class="hero"><h1>☄️ Planetary Defense Analytics</h1><p>Enter an asteroid\'s '
                'details to see if it is potentially hazardous, how big it is, and which orbit '
                'group it belongs to.</p></div>', unsafe_allow_html=True)

    if "H" not in st.session_state:
        st.session_state["example"] = "Apophis"
        load_example()

    with st.sidebar:
        st.header("Asteroid details")
        st.selectbox("Start from a real asteroid", list(EXAMPLES), key="example",
                     on_change=load_example)
        with st.expander("Brightness and surface", expanded=True):
            H = st.number_input("H: absolute magnitude", -2.0, 35.0, step=0.1, key="H",
                                help="Lower means brighter, and usually bigger.")
            albedo_known = st.checkbox("Albedo is known", key="albedo_known")
            albedo = st.number_input("Albedo", 0.001, 1.0, step=0.01, format="%.3f", key="albedo",
                                     disabled=not albedo_known,
                                     help="How much light the surface reflects.")
        with st.expander("Orbit size and shape", expanded=True):
            a = st.number_input("a: average distance from the Sun (AU)", 0.5, 2000.0, step=0.1,
                                format="%.4f", key="a", help="Earth is at 1 AU.")
            e = st.number_input("e: eccentricity", 0.0, 0.999, step=0.01, format="%.4f", key="e",
                                help="0 is a circle. Near 1 is a very long oval.")
            i = st.number_input("i: inclination (degrees)", 0.0, 180.0, step=1.0, key="i",
                                help="Tilt of the orbit compared to Earth's orbit.")
            moid = st.number_input("MOID: closest gap to Earth's orbit (AU)", 0.0, 2000.0,
                                   step=0.01, format="%.6f", key="moid",
                                   help="Used only for the orbit group. The hazard model does not "
                                        "get it, because it would reveal the answer.")
        with st.expander("Orbit direction angles"):
            om = st.number_input("om: ascending node (degrees)", 0.0, 360.0, step=1.0, key="om")
            w = st.number_input("w: argument of perihelion (degrees)", 0.0, 360.0, step=1.0, key="w")
            ma = st.number_input("ma: mean anomaly (degrees)", 0.0, 360.0, step=1.0, key="ma")

    asteroid = pd.DataFrame([{
        "H": H, "albedo": albedo if albedo_known else np.nan, "a": a, "e": e, "i": i,
        "om": om, "w": w, "ma": ma, "per": 365.25 * a ** 1.5,  # Kepler's third law
        "moid_ld": moid * LUNAR_DISTANCES_PER_AU}])

    classifier, regressor, clusterer, explainer = load_models()
    score, hazard_shap = predict_hazard(classifier, asteroid)
    diameter, diameter_shap = predict_diameter(regressor, explainer, asteroid)
    cluster = int(clusterer["pipeline"].predict(make_cluster_features(asteroid))[0])
    names = cluster_names(clusterer["profile"])
    hazardous = score >= classifier["threshold"]

    size_note = (compare_size(diameter) if albedo_known else
                 "⚠️ Rough estimate: albedo is unknown, so the real size can be several times different")
    st.markdown('<div class="cards">' + card(
        "Hazard status", "⚠️ Potentially hazardous" if hazardous else "✅ Not hazardous",
        f"Model score {score:.3f}, alert level {classifier['threshold']:.3f}",
        "#dc3c3d" if hazardous else "#0aac23") + card(
        "Predicted diameter", f"{diameter:,.2f} km" if diameter >= 1 else f"{diameter * 1000:,.0f} m",
        size_note, BLUE) + card(
        "Orbit group", names[cluster],
        f"{clusterer['profile'].loc[cluster, 'asteroids']:,.0f} known asteroids in this group",
        BLUE) + "</div>", unsafe_allow_html=True)

    left, right = st.columns(2)
    with left.container(border=True):
        st.subheader("Why this hazard result?")
        st.write("Red bars push towards **hazardous**, blue bars push away from it.")
        show(hazard_chart(hazard_shap, classifier["threshold"]))
        st.caption("The score ranks risk and is not a real-world probability. The alert level is set "
                   "low to miss few hazardous asteroids, so about 2 in 3 alerts are false alarms.")
    with right.container(border=True):
        st.subheader("Why this diameter?")
        st.write("Red bars make the predicted size **bigger**, blue bars make it smaller.")
        show(diameter_chart(diameter_shap))
        st.caption("The bars start from the average asteroid and end at the predicted size. "
                   "Bar values are in log10(km), so +1 means 10 times bigger.")

    left, right = st.columns(2)
    with left.container(border=True):
        st.subheader("The orbit, seen from above")
        show(orbit_chart(a, e, i, om, w))
        st.caption("Lines that cross here can still be far apart in height, because orbits are tilted.")
    with right.container(border=True):
        st.subheader("Where it sits among other asteroids")
        show(cluster_chart(clusterer["sample"], cluster, names[cluster], a, e))
        st.caption("Each dot is a real asteroid from a random sample.")

    with st.expander("Compare the four orbit groups"):
        table = clusterer["profile"].rename(index=names)[
            ["asteroids", "a", "e", "i", "neo_percent", "pha_percent"]]
        table.index.name = "Orbit group"
        table.columns = ["Asteroids", "Median a (AU)", "Median e", "Median i (degrees)",
                         "Near-Earth %", "Hazardous %"]
        st.dataframe(table.round(2))


if __name__ == "__main__":
    main()
