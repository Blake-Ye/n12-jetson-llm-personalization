"""Generate publication-quality vector figures for N12 full academic paper directly from verified CSVs/logs."""
import csv
import json
import math
from pathlib import Path
from statistics import mean

import matplotlib as mpl
import matplotlib.pyplot as plt
import numpy as np

ROOT = Path(__file__).resolve().parents[3]
CLOSURE = ROOT / "results" / "closure"
FIGDIR = Path(__file__).resolve().parents[1] / "figures"
FIGDIR.mkdir(parents=True, exist_ok=True)

# Tol colorblind-safe qualitative palette (per ARS statistical_visualization_standards.md)
C_BLUE = "#0077BB"
C_CYAN = "#33BBEE"
C_TEAL = "#009988"
C_ORANGE = "#EE7733"
C_RED = "#CC3311"
C_GREY = "#666666"
C_DARK = "#1A2530"

mpl.rcParams.update({
    "font.family": "DejaVu Sans",
    "font.size": 8.5,
    "axes.titlesize": 9.2,
    "axes.titleweight": "bold",
    "axes.labelsize": 8.5,
    "xtick.labelsize": 8.0,
    "ytick.labelsize": 8.0,
    "legend.fontsize": 7.6,
    "pdf.fonttype": 42,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "axes.edgecolor": "#7A8690",
    "axes.linewidth": 0.75,
    "grid.color": "#DCE2E6",
    "grid.linewidth": 0.6,
})


def load_csv(name):
    with (CLOSURE / f"{name}.csv").open(encoding="utf-8-sig") as f:
        return list(csv.DictReader(f))


prec = {(r["size"], r["method"], r["precision"]): r for r in load_csv("precision")}
pdelta = {(r["left"], r["right"]): r for r in load_csv("precision_delta")}
pcond = {(r["model"]): r for r in load_csv("precision_condition")}
train_j = {
    r["model"]: json.loads((ROOT / r["source"]).read_text())["energy"]["overall"]["energy_j"]
    for r in load_csv("training")
}


def make_fig1():
    """Fig 1: (a) Pareto frontier 4-bit -> 8-bit; (b) 8-bit minus 4-bit strict success delta with 95% CIs."""
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(7.15, 2.38), gridspec_kw={"width_ratios": [1.14, 1.0]})
    fig.subplots_adjust(left=0.075, right=0.98, top=0.87, bottom=0.20, wspace=0.33)

    # Panel (a): Balanced LoRA 4-bit -> 8-bit and Standard LoRA 4-bit reference
    palette = {"0.6B": C_TEAL, "1.7B": C_ORANGE, "4B": C_BLUE}
    markers = {"0.6B": "o", "1.7B": "s", "4B": "^"}
    ax1.grid(True, linestyle="--", alpha=0.7)

    for size in ("0.6B", "1.7B", "4B"):
        col, mk = palette[size], markers[size]
        r_std4 = prec[(size, "Standard LoRA", "4-bit")]
        r_bal4 = prec[(size, "Balanced LoRA", "4-bit")]
        r_bal8 = prec[(size, "Balanced LoRA", "8-bit")]

        x_s4, y_s4 = float(r_std4["j_per_success"]), 100 * float(r_std4["strict_fraction"])
        x_b4, y_b4 = float(r_bal4["j_per_success"]), 100 * float(r_bal4["strict_fraction"])
        x_b8, y_b8 = float(r_bal8["j_per_success"]), 100 * float(r_bal8["strict_fraction"])

        # Standard 4-bit (hollow) -> Balanced 4-bit (half/light) -> Balanced 8-bit (solid)
        ax1.scatter(x_s4, y_s4, s=34, marker=mk, facecolors="white", edgecolors=col, linewidths=1.2, zorder=3)
        ax1.annotate("", xy=(x_b4, y_b4), xytext=(x_s4, y_s4),
                     arrowprops=dict(arrowstyle="-|>", lw=1.0, ls=":", color=col, alpha=0.75, shrinkA=4, shrinkB=4))
        ax1.scatter(x_b4, y_b4, s=42, marker=mk, facecolors="#E9EEF2", edgecolors=col, linewidths=1.35, zorder=4)
        ax1.annotate("", xy=(x_b8, y_b8), xytext=(x_b4, y_b4),
                     arrowprops=dict(arrowstyle="-|>", lw=1.45, color=col, shrinkA=4, shrinkB=4))
        ax1.scatter(x_b8, y_b8, s=46, marker=mk, facecolors=col, edgecolors=C_DARK, linewidths=0.7, zorder=5)

    # Clear non-overlapping direct labels
    ax1.annotate("0.6B Bal 8b", (18.50, 91.75), xytext=(2, 8), textcoords="offset points", ha="center", color=C_TEAL, fontsize=7.2, weight="bold")
    ax1.annotate("0.6B Bal 4b", (19.80, 82.50), xytext=(7, -3), textcoords="offset points", color=C_TEAL, fontsize=6.9)
    ax1.annotate("0.6B Std 4b", (23.76, 74.25), xytext=(7, -3), textcoords="offset points", color=C_TEAL, fontsize=6.8, alpha=0.85)

    ax1.annotate("1.7B Bal 8b", (42.54, 93.75), xytext=(7, 3), textcoords="offset points", color=C_ORANGE, fontsize=7.2, weight="bold")
    ax1.annotate("1.7B Bal 4b", (36.07, 89.00), xytext=(-14, -15), textcoords="offset points", ha="center", color=C_ORANGE, fontsize=6.9,
                 bbox=dict(boxstyle="round,pad=0.08", fc="white", ec="none", alpha=0.85))
    ax1.annotate("1.7B Std 4b", (44.92, 81.00), xytext=(7, -3), textcoords="offset points", color=C_ORANGE, fontsize=6.8, alpha=0.85)

    ax1.annotate("4B Bal 4b", (76.04, 96.50), xytext=(-47, 3), textcoords="offset points", color=C_BLUE, fontsize=7.2, weight="bold")
    ax1.annotate("4B Bal 8b", (92.71, 95.75), xytext=(-22, -13), textcoords="offset points", color=C_BLUE, fontsize=6.9)
    ax1.annotate("4B Std 4b", (87.74, 90.25), xytext=(-45, -10), textcoords="offset points", color=C_BLUE, fontsize=6.8, alpha=0.85)

    # Legend proxies
    h1 = ax1.scatter([], [], s=32, marker="o", facecolors="white", edgecolors=C_GREY, lw=1.2, label="Std LoRA 4-bit")
    h2 = ax1.scatter([], [], s=36, marker="o", facecolors="#E9EEF2", edgecolors=C_GREY, lw=1.3, label="Bal LoRA 4-bit")
    h3 = ax1.scatter([], [], s=38, marker="o", facecolors=C_GREY, edgecolors=C_DARK, lw=0.7, label="Bal LoRA 8-bit")
    ax1.legend(handles=[h1, h2, h3], loc="lower right", frameon=True, facecolor="white", framealpha=0.92, edgecolor="#D0D7DE")
    ax1.set(xlim=(10, 102), ylim=(71, 100.5), xlabel="Module energy per strict pass (J)", ylabel="Strict task success (%)")
    ax1.set_title("(a) Main-test accuracy vs. energy per pass")

    # Panel (b): 8-bit minus 4-bit delta with 95% paired Bootstrap CI for LoRA variants
    items = [
        ("0.6B Std", "0.6B E0 Q8", "0.6B E0 Q4", C_TEAL),
        ("0.6B Br.", "0.6B E3 Q8", "0.6B E3 Q4", C_TEAL),
        ("0.6B Bal", "0.6B E4 Q8", "0.6B E4 Q4", C_TEAL),
        ("1.7B Std", "1.7B E0 Q8", "1.7B E0 Q4", C_ORANGE),
        ("1.7B Br.", "1.7B E3 Q8", "1.7B E3 Q4", C_ORANGE),
        ("1.7B Bal", "1.7B E4 Q8", "1.7B E4 Q4", C_ORANGE),
        ("4B Std",   "4B E0 Q8",   "4B E0 Q4",   C_BLUE),
        ("4B Br.",   "4B E3 Q8",   "4B E3 Q4",   C_BLUE),
        ("4B Bal",   "4B E4 Q8",   "4B E4 Q4",   C_BLUE),
    ]
    y_pos = np.arange(len(items))[::-1]
    ax2.axvline(0, color=C_DARK, lw=0.9, ls="-")
    ax2.grid(axis="x", linestyle="--", alpha=0.7)
    for y, (lbl, lkey, rkey, col) in zip(y_pos, items):
        row = pdelta[(lkey, rkey)]
        val = float(row["strict_pp"])
        lo, hi = float(row["strict_pp_low"]), float(row["strict_pp_high"])
        ax2.errorbar(val, y, xerr=[[val - lo], [hi - val]], fmt="o", color=col,
                     ecolor=col, elinewidth=1.4, capsize=2.8, markersize=4.5, zorder=4)
        txt_val = f"+{val:.2f}" if val >= 0 else f"\u2212{abs(val):.2f}"
        ax2.text(hi + 0.55, y, txt_val, va="center", ha="left", fontsize=7.1, color=col)
    ax2.set_yticks(y_pos)
    ax2.set_yticklabels([x[0] for x in items])
    ax2.set(xlim=(-5.5, 23.2), xlabel="8-bit minus 4-bit strict success (pp, 95% CI)")
    ax2.set_title("(b) Paired 8-bit minus 4-bit gain by scale")

    fig.savefig(FIGDIR / "fig1_pareto_precision.pdf", metadata={"CreationDate": None})
    plt.close(fig)


def make_fig2():
    """Fig 2: (a) Conditional pair success 4-bit vs 8-bit; (b) Matched-trajectory decode throughput reversal."""
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(7.15, 2.35), gridspec_kw={"width_ratios": [1.30, 1.0]})
    fig.subplots_adjust(left=0.075, right=0.985, top=0.87, bottom=0.22, wspace=0.29)

    # Panel (a): Conditional pair success (/100)
    cfgs = [
        ("0.6B\nBr.", "0.6B E3 Q4", "0.6B E3 Q8"),
        ("0.6B\nBal.", "0.6B E4 Q4", "0.6B E4 Q8"),
        ("1.7B\nBr.", "1.7B E3 Q4", "1.7B E3 Q8"),
        ("1.7B\nBal.", "1.7B E4 Q4", "1.7B E4 Q8"),
        ("4B\nStd.", "4B E0 Q4", "4B E0 Q8"),
        ("4B\nBr.", "4B E3 Q4", "4B E3 Q8"),
        ("4B\nBal.", "4B E4 Q4", "4B E4 Q8"),
    ]
    x = np.arange(len(cfgs))
    w = 0.37
    v4 = [int(pcond[c[1]]["pair_strict_count"]) for c in cfgs]
    v8 = [int(pcond[c[2]]["pair_strict_count"]) for c in cfgs]
    ax1.grid(axis="y", linestyle="--", alpha=0.7)
    b4 = ax1.bar(x - w / 2, v4, width=w, color=C_CYAN, edgecolor=C_DARK, linewidth=0.6, label="4-bit (Q4_K_M)")
    b8 = ax1.bar(x + w / 2, v8, width=w, color=C_BLUE, edgecolor=C_DARK, linewidth=0.6, hatch="//", label="8-bit (Q8_0)")
    for idx, (h4, h8) in enumerate(zip(v4, v8)):
        ax1.text(idx - w / 2 - 0.02, h4 + 1.5, f"{h4}", ha="center", va="bottom", fontsize=6.6)
        ax1.text(idx + w / 2 + 0.02, h8 + 1.5, f"{h8}", ha="center", va="bottom", fontsize=6.6)
    ax1.set_xticks(x)
    ax1.set_xticklabels([c[0] for c in cfgs], fontsize=7.4)
    ax1.set(ylim=(0, 108), ylabel="Complete pairs passed (/100)")
    ax1.legend(loc="upper left", frameon=True, facecolor="white", framealpha=0.92, edgecolor="#D0D7DE")
    ax1.set_title("(a) Conditional confirmation pair success")

    # Panel (b): Matched identical-trajectory decode throughput (Balanced LoRA)
    matched = []
    for size, p4, p8 in [
        ("0.6B", "results/sizes-v1/test/06-e4-q4/predictions.jsonl", "results/jetson-q8/0.6B-balanced/predictions.jsonl"),
        ("1.7B", "results/e4/17-e4-q4/predictions.jsonl", "results/jetson-q8/1.7B-balanced/predictions.jsonl"),
        ("4B", "results/sizes-v1/test/4b-e4-q4/predictions.jsonl", "results/jetson-q8/4B-balanced/predictions.jsonl"),
    ]:
        r4 = [json.loads(l) for l in (ROOT / p4).open()]
        r8 = [json.loads(l) for l in (ROOT / p8).open()]
        n4 = t4 = n8 = t8 = cnt = 0
        for a, b in zip(r4, r8):
            if a["final_raw_output"] == b["final_raw_output"] and a["observations"] == b["observations"] and len(a["server_turns"]) == len(b["server_turns"]):
                cnt += 1
                n4 += sum(max(0, t["timings"]["predicted_n"] - 1) for t in a["server_turns"])
                t4 += sum(t["timings"]["predicted_ms"] for t in a["server_turns"])
                n8 += sum(max(0, t["timings"]["predicted_n"] - 1) for t in b["server_turns"])
                t8 += sum(t["timings"]["predicted_ms"] for t in b["server_turns"])
        matched.append((size, cnt, n4 / (t4 / 1000), n8 / (t8 / 1000)))

    xm = np.arange(len(matched))
    ax2.grid(axis="y", linestyle="--", alpha=0.7)
    m4 = ax2.bar(xm - w / 2, [m[2] for m in matched], width=w, color=C_CYAN, edgecolor=C_DARK, lw=0.6, label="4-bit")
    m8 = ax2.bar(xm + w / 2, [m[3] for m in matched], width=w, color=C_ORANGE, edgecolor=C_DARK, lw=0.6, hatch="..", label="8-bit")
    for idx, (size, cnt, s4, s8) in enumerate(matched):
        pct = 100 * (s8 / s4 - 1)
        ax2.text(idx - w / 2, s4 + 1.0, f"{s4:.1f}", ha="center", va="bottom", fontsize=7.0)
        ax2.text(idx + w / 2, s8 + 1.0, f"{s8:.1f}", ha="center", va="bottom", fontsize=7.0)
        color_txt = C_TEAL if pct > 0 else C_RED
        pct_str = f"+{pct:.1f}%" if pct >= 0 else f"\u2212{abs(pct):.1f}%"
        x_txt = idx + (0.08 if idx == 0 else 0.0)
        ax2.text(x_txt, max(s4, s8) + 6.8, f"{pct_str} (n={cnt})", ha="center", va="bottom",
                 fontsize=6.9, weight="bold", color=color_txt)
    ax2.set_xticks(xm)
    ax2.set_xticklabels([m[0] for m in matched])
    ax2.set(xlim=(-0.55, 2.75), ylim=(0, 67), ylabel="Decode throughput (tokens/s)")
    ax2.legend(loc="upper right", frameon=True, facecolor="white", framealpha=0.92, edgecolor="#D0D7DE")
    ax2.set_title("(b) Matched-trajectory decode speed")

    fig.savefig(FIGDIR / "fig2_conditional_throughput.pdf", metadata={"CreationDate": None})
    plt.close(fig)


def make_fig4():
    """Fig 4: (a) Cumulative energy payback for Balanced LoRA (8-bit same-size + 1.7B sensitivity); (b) Same-size vs cross-size break-even."""
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(7.15, 2.38), gridspec_kw={"width_ratios": [1.08, 1.0]})
    fig.subplots_adjust(left=0.085, right=0.985, top=0.87, bottom=0.20, wspace=0.58)

    # Panel (a): Cumulative energy difference (MJ): Balanced LoRA 8-bit (+ train) minus same-size 8-bit Prompt
    # Also include 1.7B 8-bit sensitivity curve (excluding 25 budget-exhausted Prompt queries)
    ax1.grid(axis="y", linestyle="--", alpha=0.7)
    ax1.axhline(0, color=C_DARK, lw=0.95)
    xs = np.array([0, 150])  # thousands of requests

    p17 = [json.loads(l) for l in (ROOT / "results/jetson-q8/1.7B-prompt/predictions.jsonl").open()]
    b17 = [json.loads(l) for l in (ROOT / "results/jetson-q8/1.7B-balanced/predictions.jsonl").open()]
    keep = [i for i, r in enumerate(p17) if not r.get("budget_exhausted")]
    sav17_noex = mean(p17[i]["board_j"] - b17[i]["board_j"] for i in keep)

    series = [
        ("0.6B 8-bit", train_j["0.6B E4"], float(prec[("0.6B", "Prompt", "8-bit")]["j_per_query"]) - float(prec[("0.6B", "Balanced LoRA", "8-bit")]["j_per_query"]), C_TEAL, "-"),
        ("1.7B 8-bit", train_j["1.7B E4"], float(prec[("1.7B", "Prompt", "8-bit")]["j_per_query"]) - float(prec[("1.7B", "Balanced LoRA", "8-bit")]["j_per_query"]), C_ORANGE, "-"),
        ("1.7B 8-bit (no exh.)", train_j["1.7B E4"], sav17_noex, C_ORANGE, "--"),
        ("4B 8-bit", train_j["4B E4"], float(prec[("4B", "Prompt", "8-bit")]["j_per_query"]) - float(prec[("4B", "Balanced LoRA", "8-bit")]["j_per_query"]), C_BLUE, "-."),
    ]
    lbl_bbox = dict(boxstyle="round,pad=0.14", fc="white", ec="none", alpha=0.88)
    for label, et, sav, col, ls in series:
        ys = (et - sav * xs * 1000) / 1e6
        ax1.plot(xs, ys, ls=ls, lw=1.7, color=col, label=label)
        be_int = math.ceil(et / sav)
        be = be_int / 1000.0
        ax1.scatter([be], [0], s=26, color=col, zorder=5)
        if label == "1.7B 8-bit":
            ax1.annotate(f"{be_int:,}", (be, 0), xytext=(-2, -13), textcoords="offset points", ha="center", fontsize=6.7, color=col, weight="bold", bbox=lbl_bbox, zorder=8)
        elif label == "1.7B 8-bit (no exh.)":
            ax1.annotate(f"{be_int:,}", (be, 0), xytext=(4, 8), textcoords="offset points", ha="left", fontsize=6.6, color=col, bbox=lbl_bbox, zorder=8)
        elif label == "0.6B 8-bit":
            ax1.annotate(f"{be_int:,}", (be, 0), xytext=(2, -15), textcoords="offset points", ha="center", fontsize=6.7, color=col, weight="bold", bbox=lbl_bbox, zorder=8)
        elif label == "4B 8-bit":
            ax1.annotate(f"{be_int:,}", (be, 0), xytext=(2, 8), textcoords="offset points", ha="left", fontsize=6.7, color=col, weight="bold", bbox=lbl_bbox, zorder=8)

    ax1.set(xlim=(0, 150), ylim=(-1.15, 1.15), xlabel="Requests (thousands)", ylabel="Balanced LoRA \u2212 Prompt (MJ)")
    ax1.legend(loc="lower left", frameon=True, facecolor="white", framealpha=0.92, edgecolor="#D0D7DE", fontsize=6.3, labelspacing=0.22, borderpad=0.3)
    ax1.set_title("(a) 8-bit same-size cumulative payback")

    # Panel (b): Log-scale horizontal bar comparing same-size vs cross-size replacement (vs 4B Prompt)
    bars_data = [
        ("0.6B 8b / 4B Pr 8b", math.ceil(train_j["0.6B E4"] / (float(prec[("4B", "Prompt", "8-bit")]["j_per_query"]) - float(prec[("0.6B", "Balanced LoRA", "8-bit")]["j_per_query"]))), C_TEAL),
        ("0.6B 4b / 4B Pr 4b", math.ceil(train_j["0.6B E4"] / (float(prec[("4B", "Prompt", "4-bit")]["j_per_query"]) - float(prec[("0.6B", "Balanced LoRA", "4-bit")]["j_per_query"]))), C_CYAN),
        ("1.7B 8b / 4B Pr 8b", math.ceil(train_j["1.7B E4"] / (float(prec[("4B", "Prompt", "8-bit")]["j_per_query"]) - float(prec[("1.7B", "Balanced LoRA", "8-bit")]["j_per_query"]))), C_ORANGE),
        ("1.7B 4b / 4B Pr 4b", math.ceil(train_j["1.7B E4"] / (float(prec[("4B", "Prompt", "4-bit")]["j_per_query"]) - float(prec[("1.7B", "Balanced LoRA", "4-bit")]["j_per_query"]))), "#F3A661"),
        ("1.7B 8b / 1.7B Pr", int(prec[("1.7B", "Balanced LoRA", "8-bit")]["payback_requests"]), C_GREY),
        ("0.6B 4b / 0.6B Pr", int(prec[("0.6B", "Balanced LoRA", "4-bit")]["payback_requests"]), C_GREY),
        ("4B 4b / 4B Pr", int(prec[("4B", "Balanced LoRA", "4-bit")]["payback_requests"]), C_BLUE),
        ("1.7B 4b / 1.7B Pr", int(prec[("1.7B", "Balanced LoRA", "4-bit")]["payback_requests"]), C_GREY),
    ]
    yb = np.arange(len(bars_data))[::-1]
    ax2.grid(axis="x", linestyle="--", alpha=0.7)
    ax2.barh(yb, [b[1] for b in bars_data], height=0.62, color=[b[2] for b in bars_data], edgecolor=C_DARK, lw=0.55)
    ax2.set_xscale("log")
    for y, (_, val, _) in zip(yb, bars_data):
        ax2.text(val * 1.12, y, f"{val:,}", va="center", ha="left", fontsize=6.9)
    ax2.set_yticks(yb)
    ax2.set_yticklabels([b[0] for b in bars_data], fontsize=7.0)
    ax2.set(xlim=(2000, 550000), xlabel="Break-even requests (log scale)")
    ax2.set_title("(b) Cross-size vs. same-size payback")

    fig.savefig(FIGDIR / "fig4_energy_payback.pdf", metadata={"CreationDate": None})
    plt.close(fig)


def make_fig3():
    """Fig 3: (a) Overall strict success vs memory-growth recall blind spot; (b) 1.7B 4-bit per-task energy diff."""
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(7.15, 2.38), gridspec_kw={"width_ratios": [1.18, 1.0]})
    fig.subplots_adjust(left=0.075, right=0.985, top=0.87, bottom=0.22, wspace=0.31)

    # Panel (a): Overall strict success (%) vs Memory-growth recall (%)
    models = [
        ("0.6B\nBal 4b", "0.6B", "Balanced LoRA", "4-bit"),
        ("0.6B\nBal 8b", "0.6B", "Balanced LoRA", "8-bit"),
        ("1.7B\nBal 4b", "1.7B", "Balanced LoRA", "4-bit"),
        ("1.7B\nBal 8b", "1.7B", "Balanced LoRA", "8-bit"),
        ("4B\nBr 4b", "4B", "Branch LoRA", "4-bit"),
        ("4B\nBal 4b", "4B", "Balanced LoRA", "4-bit"),
        ("4B\nBal 8b", "4B", "Balanced LoRA", "8-bit"),
    ]
    x = np.arange(len(models))
    w = 0.36
    ov = [100 * float(prec[(m[1], m[2], m[3])]["strict_fraction"]) for m in models]
    mg = [100 * int(prec[(m[1], m[2], m[3])]["memory_growth_hits"]) / int(prec[(m[1], m[2], m[3])]["memory_growth_n"]) for m in models]
    ax1.grid(axis="y", linestyle="--", alpha=0.7)
    b1 = ax1.bar(x - w / 2, ov, width=w, color=C_BLUE, edgecolor=C_DARK, lw=0.6, label="Overall strict (%)")
    b2 = ax1.bar(x + w / 2, mg, width=w, color=C_RED, edgecolor=C_DARK, lw=0.6, hatch="\\\\", label="Memory-growth recall (%)")
    for idx, (o, m) in enumerate(zip(ov, mg)):
        oi = int(math.floor(o + 0.5))
        mi = int(math.floor(m + 0.5))
        ax1.text(idx - w / 2 - 0.04, o + 1.8, f"{oi}", ha="center", va="bottom", fontsize=6.1)
        ax1.text(idx + w / 2 + 0.04, m + (4.2 if abs(o - m) < 7 else 1.8), f"{mi}", ha="center", va="bottom", fontsize=6.1, color=C_RED, weight="bold")
    ax1.set_xticks(x)
    ax1.set_xticklabels([m[0] for m in models], fontsize=7.0)
    ax1.set(ylim=(0, 120), ylabel="Rate (%)")
    ax1.legend(loc="lower right", frameon=True, facecolor="white", framealpha=0.92, edgecolor="#D0D7DE", fontsize=7.1)
    ax1.set_title("(a) Aggregate accuracy hides fault blind spots")

    # Panel (b): 1.7B 4-bit per-task energy contribution relative to Prompt 4-bit (Standard vs Balanced)
    def task_means(path):
        rows = [json.loads(l) for l in (ROOT / path).open()]
        return {qt: mean(r["board_j"] for r in rows if r["query_type"] == qt) for qt in ("no_tool", "single", "parallel", "conditional")}

    mp = task_means("results/orin-weighted-v6/1.7B-neither/predictions.jsonl")
    ms = task_means("results/orin-weighted-v6/1.7B-lora/predictions.jsonl")
    mb = task_means("results/e4/17-e4-q4/predictions.jsonl")
    tasks = [("No tool", "no_tool"), ("Single", "single"), ("Parallel", "parallel"), ("Cond.", "conditional")]
    xt = np.arange(len(tasks))
    cs = [0.25 * (ms[k] - mp[k]) for _, k in tasks]
    cb = [0.25 * (mb[k] - mp[k]) for _, k in tasks]

    def fmt_s(v):
        return f"+{v:.2f}" if v >= 0 else f"\u2212{abs(v):.2f}"

    ax2.axhline(0, color=C_DARK, lw=0.9)
    ax2.grid(axis="y", linestyle="--", alpha=0.7)
    ax2.bar(xt - w / 2, cs, width=w, color=C_ORANGE, edgecolor=C_DARK, lw=0.6, label=f"Std \u2212 Prompt ({fmt_s(sum(cs))} J)")
    ax2.bar(xt + w / 2, cb, width=w, color=C_TEAL, edgecolor=C_DARK, lw=0.6, hatch="//", label=f"Bal \u2212 Prompt ({fmt_s(sum(cb))} J)")
    for idx, (vs, vb) in enumerate(zip(cs, cb)):
        if idx == 0:
            ax2.text(idx - w / 2 - 0.04, vs + 0.08, fmt_s(vs), ha="center", va="bottom", fontsize=6.0)
            ax2.text(idx + w / 2 + 0.06, vb + 0.24, fmt_s(vb), ha="center", va="bottom", fontsize=6.0)
        else:
            ax2.text(idx - w / 2 - 0.02, vs + (0.08 if vs >= 0 else -0.14), fmt_s(vs), ha="center", va="bottom" if vs >= 0 else "top", fontsize=6.2)
            ax2.text(idx + w / 2 + 0.02, vb + (0.08 if vb >= 0 else -0.14), fmt_s(vb), ha="center", va="bottom" if vb >= 0 else "top", fontsize=6.2)
    ax2.set_xticks(xt)
    ax2.set_xticklabels([t[0] for t in tasks])
    ax2.set(xlim=(-0.62, 3.55), ylim=(-2.45, 1.42), ylabel="Contribution to mean \u0394J (J/req.)")
    ax2.legend(loc="lower left", frameon=True, facecolor="white", framealpha=0.92, edgecolor="#D0D7DE", fontsize=6.9)
    ax2.set_title("(b) 1.7B 4-bit energy shift by task type")

    fig.savefig(FIGDIR / "fig3_fault_energy.pdf", metadata={"CreationDate": None})
    plt.close(fig)


if __name__ == "__main__":
    make_fig1()
    make_fig2()
    make_fig3()
    make_fig4()
    print("Generated 4 figures in", FIGDIR)
