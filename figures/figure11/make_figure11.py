"""Figure 11 (Steps 1-4) — clean vector cards from the real CORN_P10 SpecAgent run."""
from __future__ import annotations

import json
import pathlib

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.patches import FancyBboxPatch, Rectangle

HERE = pathlib.Path(__file__).resolve().parent
PKG = HERE / "source_run"
RUN = PKG / "runs" / "agent_final"
OUT = HERE / "outputs"
OUT.mkdir(exist_ok=True)

NAVY = "#14243B"; TEAL = "#1F6F78"; GOLD = "#C9961A"; INK = "#1C2430"
MUTED = "#5B6B7C"; LIGHT = "#F4F7FA"; BORDER = "#D7E0E8"; GREEN = "#1E7D4C"
plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 9,
                     "axes.edgecolor": BORDER, "axes.labelcolor": INK,
                     "xtick.color": MUTED, "ytick.color": MUTED,
                     "svg.fonttype": "none"})

W, H = 13.2, 8.6


def load():
    res = json.loads((RUN / "RESULT.json").read_text(encoding="utf-8"))
    diag = json.loads((PKG / "evidence" / "diagnosis.json").read_text(encoding="utf-8"))
    pred = json.loads((PKG / "evidence" / "prediction.json").read_text(encoding="utf-8"))
    spec = pd.read_csv(RUN / "spectrum.csv")
    cont = pd.read_csv(RUN / "contribution.csv")
    return res, diag, pred, spec, cont


def canvas(title, subtitle, step):
    fig = plt.figure(figsize=(W, H), dpi=300)
    fig.patch.set_facecolor("white")
    ax = fig.add_axes([0, 0, 1, 1]); ax.set_axis_off()
    ax.set_xlim(0, W); ax.set_ylim(0, H)
    ax.add_patch(Rectangle((0, H - 0.92), W, 0.92, color=NAVY, lw=0))
    ax.text(0.36, H - 0.33, title, color="white", fontsize=17, fontweight="bold", va="center")
    ax.text(0.36, H - 0.65, subtitle, color="#B9C9D8", fontsize=9.2, va="center")
    ax.text(W - 0.36, H - 0.33, f"STEP {step} / 4", color=GOLD, fontsize=12, fontweight="bold", ha="right", va="center")
    ax.text(W - 0.36, H - 0.65, "SpecAgent · single-agent spectral workflow", color="#B9C9D8", fontsize=8.5, ha="right", va="center")
    return fig, ax


def card(ax, x, y, w, h, title=None):
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.02,rounding_size=0.10",
                                facecolor=LIGHT, edgecolor=BORDER, linewidth=1.0))
    if title:
        ax.text(x + 0.18, y + h - 0.28, title, color=TEAL, fontsize=10.4, fontweight="bold", va="center")


def rows(ax, x, y_top, data, row_h=0.36, fs=8.2, mono=False, colors=None):
    y = y_top
    for i, (a, b) in enumerate(data):
        ax.text(x, y, a, color=MUTED, fontsize=fs, va="center")
        ax.text(x + 1.75, y, b, color=(colors[i] if colors else INK), fontsize=fs,
                va="center", family="DejaVu Sans Mono" if mono else "DejaVu Sans")
        ax.plot([x, x + 5.9], [y - row_h * 0.44, y - row_h * 0.44], color=BORDER, lw=0.55)
        y -= row_h
    return y


def footer(ax, text):
    ax.text(0.36, 0.26, text, color=MUTED, fontsize=7.3, va="center")
    ax.plot([0.36, W - 0.36], [0.42, 0.42], color=BORDER, lw=0.8)


def inset(fig, x, y, w, h):
    return fig.add_axes([x / W, y / H, w / W, h / H])


def save(fig, name):
    fig.savefig(OUT / f"{name}.svg", format="svg", bbox_inches=None, facecolor="white")
    fig.savefig(OUT / f"{name}.png", format="png", dpi=300, bbox_inches=None, facecolor="white")
    plt.close(fig)


def step1(res, diag, pred, spec, cont):
    fig, ax = canvas("Input Spectrum Diagnostics", "CORN_P10 · Corn M5 moisture · structural validation before any model call", 1)
    d = diag["diagnose_tool_result"]
    card(ax, 0.36, 3.85, 4.35, 3.45, "Sample & input manifest")
    rows(ax, 0.58, 6.55, [
        ("Sample ID", "CORN_P10"), ("Instrument", "M5 (declared)"),
        ("Spectral channels", "700 × 100"), ("Wavelength range", "1100–2498 nm"),
        ("Axis step", "2 nm"), ("Input SHA-256", d["input_sha256"][:20] + "…"),
    ], row_h=0.42)
    card(ax, 4.95, 3.85, 7.55, 3.45, "Raw source-native spectrum")
    axp = inset(fig, 5.18, 4.15, 7.05, 2.75)
    axp.plot(spec["wavelength_nm"], spec["source_native"], color=TEAL, lw=1.05)
    axp.set_xlim(1100, 2498); axp.set_ylim(float(spec["source_native"].min()) - 0.01, float(spec["source_native"].max()) + 0.01)
    axp.set_xlabel("Wavelength (nm)", fontsize=8.2); axp.set_ylabel("Source-native signal", fontsize=8.2)
    axp.tick_params(labelsize=7.3); axp.grid(color=BORDER, lw=0.5, alpha=0.7)
    card(ax, 0.36, 0.75, 4.35, 2.7, "Structural checks")
    rows(ax, 0.58, 2.95, [
        ("Channel count = expected", "PASS"), ("Missing values", "0  ·  PASS"),
        ("Non-finite / non-numeric", "0  ·  PASS"), ("Axis unit declared", "nm  ·  PASS"),
        ("Label leakage", "NO LABELS"), ("Overall diagnosis", "PASS_STRUCTURAL"),
    ], row_h=0.33, colors=[GREEN] * 6)
    card(ax, 4.95, 0.75, 7.55, 2.7, "Provenance & scope")
    rows(ax, 5.17, 2.95, [
        ("Source manifest", "FROZEN_CARGILL_M5_HISTORICAL_MANIFEST"),
        ("Retrospective row", "row 9  ·  in_training_set = false"),
        ("Sample scope", "RETROSPECTIVE_NOT_INDEPENDENT"),
        ("Representation", "UNKNOWN_AS_STORED"),
        ("Execution", "real run  ·  model called after diagnostics"),
    ], row_h=0.36)
    footer(ax, "Diagnostics are structural only; a pass does not imply quantitative validity or deployment approval.")
    save(fig, "step1_input_diagnostics")


def step2(res, diag, pred, spec, cont):
    fig, ax = canvas("Executed Tools & Critic Review", "Deterministic sequence, frozen preprocessing and model prediction", 2)
    card(ax, 0.36, 3.85, 6.25, 3.45, "Execution sequence")
    data = []
    for t in res["trace"]:
        if t["type"] == "LLM_CALL":
            data.append((f"LLM  ·  {t['decision']['action']}", f"deepseek-flash  ·  {t['seconds']:.2f} s"))
        else:
            data.append((f"Tool  ·  {t['tool']}", str(t.get("result", {}).get("status") or "EXECUTED")))
    rows(ax, 0.58, 6.55, data, row_h=0.36, fs=7.9)
    card(ax, 6.8, 3.85, 5.7, 3.45, "Prediction & preprocessing")
    rows(ax, 7.02, 6.55, [
        ("Preprocessing", "SG0  ·  w=11  ·  p=2  ·  d=0"),
        ("Execution", "embedded in frozen model"),
        ("Prediction (source-native)", f"{res['prediction']:.6f}"),
        ("Unit", "UNVERIFIED"),
        ("Basis", "UNKNOWN"),
        ("OOD screen", "PASS (heuristic distribution screen)"),
    ], row_h=0.42, fs=7.7)
    card(ax, 0.36, 0.75, 6.25, 2.7, "Critic verdict")
    rows(ax, 0.58, 2.95, [
        ("Accepted", "true"), ("Issues", "none reported"),
        ("Status", "RESEARCH_REVIEW_ONLY"),
        ("Independence", "model-candidate critic, not a separate agent"),
    ], row_h=0.36, fs=7.8)
    card(ax, 6.8, 0.75, 5.7, 2.7, "Trace integrity")
    rows(ax, 7.02, 2.95, [
        ("Parent run", "FIG7_20261116T182752_dcd5c7ea"),
        ("Preview sub-run", "m5_0ae4d25fedaf4f118b2030173bfadeae"),
        ("Agent sub-run", "single_6d6335cd377a44e7a1eb7358e750cf7f"),
        ("Provider calls", "4  ·  REAL_PROVIDER_CALLED"),
        ("New fits / labels", "0  /  0"),
    ], row_h=0.36, fs=6.9)
    footer(ax, "All model outputs are research-candidate values. Unit and basis are not independently verified.")
    save(fig, "step2_execution_critic")


def step3(res, diag, pred, spec, cont):
    fig, ax = canvas("Analytical Report & Spectral Interpretation", "Structured report with coefficient-based band associations", 3)
    card(ax, 0.36, 3.85, 5.95, 3.45, "Structured findings")
    rows(ax, 0.58, 6.55, [
        ("Prediction", f"Moisture  ≈  {res['prediction']:.3f}  (source-native)"),
        ("Status", "COMPLETE_RESEARCH_CANDIDATE"),
        ("Scope", "RETROSPECTIVE_NOT_INDEPENDENT  ·  in_training_set = false"),
        ("OOD", "PASS (heuristic distribution screen)"),
        ("Units / basis", "UNVERIFIED  /  UNKNOWN"),
        ("Chemical assignment", "UNKNOWN  ·  causality NOT established"),
    ], row_h=0.40, fs=7.6)
    card(ax, 0.36, 0.75, 5.95, 2.7, "Interpretation boundaries")
    ax.text(0.58, 2.95,
            "The model associates infrared variation with moisture through scaled\n"
            "PLSR coefficients. Coefficients are model associations, not causal or\n"
            "chemically assigned bands. The reported value is a research-candidate\n"
            "output, not a validated quantitative result.",
            color=INK, fontsize=8.9, va="top", linespacing=1.65)
    card(ax, 6.55, 0.75, 5.95, 6.55, "PLSR coefficient profile")
    axp = inset(fig, 6.78, 1.55, 5.45, 4.95)
    x = cont["wavelength_nm"].to_numpy(); y = cont["local_model_contribution"].to_numpy()
    axp.plot(x, y, color=TEAL, lw=1.0); axp.axhline(0, color=MUTED, lw=0.6)
    top = np.argsort(-np.abs(y))[:6]
    for i in top:
        axp.plot([x[i]], [y[i]], "o", ms=3.4, color=GOLD, mec="white", mew=0.5)
    axp.set_xlim(1100, 2498)
    axp.set_xlabel("Wavelength (nm)", fontsize=8.0); axp.set_ylabel("Local coefficient", fontsize=8.0)
    axp.tick_params(labelsize=7.2); axp.grid(color=BORDER, lw=0.5, alpha=0.7)
    top_txt = "  ·  ".join(f"{x[i]:.0f} nm" for i in top[:5])
    ax.text(6.78, 1.18, "Top coefficient magnitudes: " + top_txt, color=MUTED, fontsize=7.4, va="top")
    footer(ax, "Band annotations are coefficient-based associations only; chemical identity and causality remain unestablished.")
    save(fig, "step3_analytical_report")


def step4(res, diag, pred, spec, cont):
    fig, ax = canvas("Final Output & Traceability Record", "Research-candidate prediction with complete run provenance", 4)
    ax.add_patch(FancyBboxPatch((0.36, 4.65), 5.55, 2.65, boxstyle="round,pad=0.02,rounding_size=0.10", facecolor=NAVY, edgecolor="none"))
    ax.text(0.62, 6.92, "Moisture (source-native)", color="#B9C9D8", fontsize=9.0)
    ax.text(0.62, 6.05, f"{res['prediction']:.6f}", color="white", fontsize=31, fontweight="bold")
    ax.text(0.62, 5.55, "research-candidate value  ·  unit / basis UNVERIFIED", color="#E3C77A", fontsize=8.0)
    ax.text(0.62, 5.18, "OOD: PASS (heuristic distribution screen)", color="#B9C9D8", fontsize=7.8)
    card(ax, 6.15, 4.65, 6.35, 2.65, "Status & validation")
    rows(ax, 6.37, 6.55, [
        ("Inference status", "COMPLETE_RESEARCH_CANDIDATE"),
        ("LLM status", "REAL_PROVIDER_CALLED"),
        ("Independent validation", "false"),
        ("Deployment approved", "false"),
    ], row_h=0.42, fs=7.8)
    card(ax, 0.36, 0.75, 7.0, 3.5, "Traceable run record")
    rows(ax, 0.58, 3.60, [
        ("Parent run ID", "FIG7_20261116T182752_dcd5c7ea"),
        ("Preview sub-run", "m5_0ae4d25fedaf4f118b2030173bfadeae"),
        ("Agent sub-run", "single_6d6335cd377a44e7a1eb7358e750cf7f"),
        ("Input SHA-256", res["input"]["input_sha256"]),
        ("Model SHA-256", res["model_sha256"]),
        ("LLM provider", "deepseek-flash  ·  4 calls"),
        ("New fits / labels", "0  /  0"),
        ("Code SHA-256", res["code_sha256"]),
    ], row_h=0.38, fs=6.5, mono=True)
    card(ax, 7.6, 0.75, 4.9, 3.5, "Artifact checksums")
    arts = res["artifacts"]; y = 3.60
    for k in ("REPORT.md", "spectrum.csv", "contribution.csv", "TRACE.jsonl"):
        ax.text(7.82, y, k, color=INK, fontsize=7.8, va="center")
        ax.text(7.82, y - 0.24, arts[k][:30] + "…", color=MUTED, fontsize=6.5, family="DejaVu Sans Mono")
        y -= 0.75
    footer(ax, "This card documents a real research-preview run; it is not a deployment certificate or an independent validation result.")
    save(fig, "step4_final_output")


def main():
    res, diag, pred, spec, cont = load()
    step1(res, diag, pred, spec, cont)
    step2(res, diag, pred, spec, cont)
    step3(res, diag, pred, spec, cont)
    step4(res, diag, pred, spec, cont)
    print("done")


if __name__ == "__main__":
    main()
