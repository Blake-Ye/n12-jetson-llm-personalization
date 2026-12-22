"""Generate publication-quality vector plots for N12 academic paper directly from verified CSVs/logs."""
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

# Tol colorblind-safe qualitative palette
C_BLUE = "#0077BB"
C_CYAN = "#33BBEE"
C_TEAL = "#009988"
C_ORANGE = "#EE7733"
C_AMBER = "#F3A661"
C_RED = "#CC3311"
C_GREY = "#7A8690"
C_SLATE = "#CBD5E1"
C_DARK = "#1A2530"

mpl.rcParams.update({
    "font.family": "DejaVu Sans",
    "font.size": 8.4,
    "axes.titlesize": 8.8,
    "axes.titleweight": "bold",
    "axes.labelsize": 8.3,
    "xtick.labelsize": 7.8,
    "ytick.labelsize": 7.8,
    "legend.fontsize": 7.2,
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


def lint_figure(fig, name: str) -> None:
    """Automated canvas-containment & text-overlap check using rendered bounding boxes."""
    fig.canvas.draw()
    renderer = fig.canvas.get_renderer()
    fw, fh = fig.bbox.width, fig.bbox.height
    warnings = []

    for ax_i, ax in enumerate(fig.axes):
        # Check title containment within figure width
        t = ax.title
        if t.get_text():
            bb = t.get_window_extent(renderer=renderer)
            if bb.x0 < 0.003 * fw or bb.x1 > 0.997 * fw or bb.y1 > 0.997 * fh:
                warnings.append(f"ax{ax_i} title '{t.get_text()}' near/out of bounds: x=[{bb.x0/fw:.3f},{bb.x1/fw:.3f}]")
        # Check legend vs data patches (bars)
        leg = ax.get_legend()
        if leg is not None:
            lbb = leg.get_window_extent(renderer=renderer)
            for p in ax.patches:
                pbb = p.get_window_extent(renderer=renderer)
                if pbb.width > 1 and pbb.height > 1 and lbb.overlaps(pbb):
                    warnings.append(f"ax{ax_i} legend overlaps bar patch!")
                    break
        # Check direct text annotations against each other
        texts = [txt for txt in ax.texts if txt.get_visible() and txt.get_text().strip()]
        bbs = [txt.get_window_extent(renderer=renderer) for txt in texts]
        for i in range(len(bbs)):
            if bbs[i].x0 < 0.002 * fw or bbs[i].x1 > 0.998 * fw:
                warnings.append(f"ax{ax_i} text '{texts[i].get_text()}' near/out of x-bounds")
            for j in range(i + 1, len(bbs)):
                # Shrink slightly (1.5 px) to avoid false hits on adjacent tight annotations
                if bbs[i].shrunk(0.92, 0.88).overlaps(bbs[j].shrunk(0.92, 0.88)):
                    warnings.append(f"ax{ax_i} text overlap: '{texts[i].get_text()}' vs '{texts[j].get_text()}'")
    if warnings:
        print(f"[LINT WARN] {name}: " + " | ".join(warnings))
    else:
        print(f"[LINT OK]   {name}")


def make_fig3_pareto():
    """Fig 3: (a) Pareto frontier 4-bit -> 8-bit; (b) Paired 8-bit minus 4-bit strict success delta (95% CI)."""
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(7.05, 2.45), gridspec_kw={"width_ratios": [1.15, 1.0]})
    fig.subplots_adjust(left=0.075, right=0.965, top=0.86, bottom=0.19, wspace=0.33)

    palette = {"0.6B": C_TEAL, "1.7B": C_ORANGE, "4B": C_BLUE}
    markers = {"0.6B": "o", "1.7B": "s", "4B": "^"}
    ax1.grid(True, linestyle="--", alpha=0.65)

    for size in ("0.6B", "1.7B", "4B"):
        col, mk = palette[size], markers[size]
        r_std4 = prec[(size, "Standard LoRA", "4-bit")]
        r_bal4 = prec[(size, "Balanced LoRA", "4-bit")]
        r_bal8 = prec[(size, "Balanced LoRA", "8-bit")]

        x_s4, y_s4 = float(r_std4["j_per_success"]), 100 * float(r_std4["strict_fraction"])
        x_b4, y_b4 = float(r_bal4["j_per_success"]), 100 * float(r_bal4["strict_fraction"])
        x_b8, y_b8 = float(r_bal8["j_per_success"]), 100 * float(r_bal8["strict_fraction"])

        ax1.scatter(x_s4, y_s4, s=34, marker=mk, facecolors="white", edgecolors=col, linewidths=1.2, zorder=3)
        ax1.annotate("", xy=(x_b4, y_b4), xytext=(x_s4, y_s4),
                     arrowprops=dict(arrowstyle="-|>", lw=1.0, ls=":", color=col, alpha=0.75, shrinkA=4, shrinkB=4))
        ax1.scatter(x_b4, y_b4, s=42, marker=mk, facecolors="#E9EEF2", edgecolors=col, linewidths=1.35, zorder=4)
        ax1.annotate("", xy=(x_b8, y_b8), xytext=(x_b4, y_b4),
                     arrowprops=dict(arrowstyle="-|>", lw=1.45, color=col, shrinkA=4, shrinkB=4))
        ax1.scatter(x_b8, y_b8, s=46, marker=mk, facecolors=col, edgecolors=C_DARK, linewidths=0.7, zorder=5)

    # Non-overlapping labels cleanly inside axes
    ax1.annotate("0.6B Bal 8b", (18.50, 91.75), xytext=(0, 8), textcoords="offset points", ha="center", color=C_TEAL, fontsize=7.0, weight="bold")
    ax1.annotate("0.6B Bal 4b", (19.80, 82.50), xytext=(7, -3), textcoords="offset points", ha="left", color=C_TEAL, fontsize=6.7)
    ax1.annotate("0.6B Std 4b", (23.76, 74.25), xytext=(7, -3), textcoords="offset points", ha="left", color=C_TEAL, fontsize=6.6, alpha=0.88)

    ax1.annotate("1.7B Bal 8b", (42.54, 93.75), xytext=(6, 4), textcoords="offset points", ha="left", color=C_ORANGE, fontsize=7.0, weight="bold")
    ax1.annotate("1.7B Bal 4b", (36.07, 89.00), xytext=(-1, -15), textcoords="offset points", ha="center", color=C_ORANGE, fontsize=6.7,
                 bbox=dict(boxstyle="round,pad=0.08", fc="white", ec="none", alpha=0.88))
    ax1.annotate("1.7B Std 4b", (44.92, 81.00), xytext=(7, -3), textcoords="offset points", ha="left", color=C_ORANGE, fontsize=6.6, alpha=0.88)

    ax1.annotate("4B Bal 4b", (76.04, 96.50), xytext=(-7, 2), textcoords="offset points", ha="right", color=C_BLUE, fontsize=7.0, weight="bold")
    ax1.annotate("4B Bal 8b", (92.71, 95.75), xytext=(-2, -13), textcoords="offset points", ha="center", color=C_BLUE, fontsize=6.7)
    ax1.annotate("4B Std 4b", (87.74, 90.25), xytext=(-7, -8), textcoords="offset points", ha="right", color=C_BLUE, fontsize=6.6, alpha=0.88)

    # Explicit decoupled legend: fill = method/precision, shape/color = model size
    h_s4 = ax1.scatter([], [], s=28, marker="o", facecolors="white", edgecolors=C_GREY, lw=1.2, label="Std 4b")
    h_b4 = ax1.scatter([], [], s=32, marker="o", facecolors="#E9EEF2", edgecolors=C_GREY, lw=1.3, label="Bal 4b")
    h_b8 = ax1.scatter([], [], s=34, marker="o", facecolors=C_GREY, edgecolors=C_DARK, lw=0.7, label="Bal 8b")
    h_06 = ax1.scatter([], [], s=30, marker="o", facecolors=C_TEAL, edgecolors=C_DARK, lw=0.6, label="0.6B")
    h_17 = ax1.scatter([], [], s=30, marker="s", facecolors=C_ORANGE, edgecolors=C_DARK, lw=0.6, label="1.7B")
    h_4b = ax1.scatter([], [], s=32, marker="^", facecolors=C_BLUE, edgecolors=C_DARK, lw=0.6, label="4B")
    ax1.legend(handles=[h_s4, h_b4, h_b8, h_06, h_17, h_4b], ncol=2, columnspacing=0.9, handletextpad=0.35,
               loc="lower right", frameon=True, facecolor="white", framealpha=0.94, edgecolor="#D0D7DE", fontsize=6.6)
    ax1.set(xlim=(6, 104), ylim=(71, 100.8), xlabel="Module energy per strict pass (J)", ylabel="Strict task success (%)")
    ax1.set_title("(a) Selected accuracy\u2013energy trajectories")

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
    # Subtle row band behind 1.7B group (y = 3, 4, 5)
    ax2.axhspan(2.5, 5.5, color="#F4F7FA", zorder=0)
    ax2.axvline(0, color=C_DARK, lw=0.9, ls="-", zorder=1)
    ax2.grid(axis="x", linestyle="--", alpha=0.65)
    for y, (lbl, lkey, rkey, col) in zip(y_pos, items):
        row = pdelta[(lkey, rkey)]
        val = float(row["strict_pp"])
        lo, hi = float(row["strict_pp_low"]), float(row["strict_pp_high"])
        ax2.errorbar(val, y, xerr=[[val - lo], [hi - val]], fmt="o", color=col,
                     ecolor=col, elinewidth=1.4, capsize=2.8, markersize=4.4, zorder=4)
        txt_val = f"+{val:.2f}" if val >= 0 else f"\u2212{abs(val):.2f}"
        ax2.text(hi + 0.55, y, txt_val, va="center", ha="left", fontsize=6.9, color=col)
    ax2.set_yticks(y_pos)
    ax2.set_yticklabels([x[0] for x in items])
    ax2.set(xlim=(-5.5, 24.5), ylim=(-0.6, 8.6), xlabel="8-bit minus 4-bit strict success (pp, 95% CI)")
    ax2.set_title("(b) Paired 8-bit minus 4-bit gain by scale")

    lint_figure(fig, "fig3_pareto_precision")
    fig.savefig(FIGDIR / "fig3_pareto_precision.pdf", metadata={"CreationDate": None})
    plt.close(fig)


def make_fig4_conditional_throughput():
    """Fig 4: (a) Conditional pair success 4-bit vs 8-bit; (b) Strict matched-trajectory decode speed (unified encoding)."""
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(7.05, 2.42), gridspec_kw={"width_ratios": [1.28, 1.0]})
    fig.subplots_adjust(left=0.075, right=0.965, top=0.86, bottom=0.21, wspace=0.30)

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
    ax1.grid(axis="y", linestyle="--", alpha=0.65)
    ax1.axvline(1.5, color="#CBD5E1", lw=0.8, ls=":")
    ax1.axvline(3.5, color="#CBD5E1", lw=0.8, ls=":")
    ax1.bar(x - w / 2, v4, width=w, color=C_CYAN, edgecolor=C_DARK, linewidth=0.6, label="4-bit (Q4_K_M)")
    ax1.bar(x + w / 2, v8, width=w, color=C_BLUE, edgecolor=C_DARK, linewidth=0.6, hatch="//", label="8-bit (Q8_0)")
    for idx, (h4, h8) in enumerate(zip(v4, v8)):
        ax1.text(idx - w / 2 - 0.02, h4 + 1.5, f"{h4}", ha="center", va="bottom", fontsize=6.5)
        ax1.text(idx + w / 2 + 0.02, h8 + 1.5, f"{h8}", ha="center", va="bottom", fontsize=6.5)
    ax1.set_xticks(x)
    ax1.set_xticklabels([c[0] for c in cfgs], fontsize=7.2)
    ax1.set(ylim=(0, 112), ylabel="Complete pairs passed (/100)")
    ax1.legend(loc="upper left", frameon=True, facecolor="white", framealpha=0.94, edgecolor="#D0D7DE", fontsize=6.9)
    ax1.set_title("(a) Conditional confirmation pair success")

    # Panel (b): Strict matched-trajectory equality (turn_outputs, observations) matching energy_analysis.py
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
            if (a["turn_outputs"], a["observations"]) == (b["turn_outputs"], b["observations"]):
                cnt += 1
                n4 += sum(max(0, t["timings"]["predicted_n"] - 1) for t in a["server_turns"])
                t4 += sum(t["timings"]["predicted_ms"] for t in a["server_turns"])
                n8 += sum(max(0, t["timings"]["predicted_n"] - 1) for t in b["server_turns"])
                t8 += sum(t["timings"]["predicted_ms"] for t in b["server_turns"])
        matched.append((size, cnt, n4 / (t4 / 1000), n8 / (t8 / 1000)))

    xm = np.arange(len(matched))
    ax2.grid(axis="y", linestyle="--", alpha=0.65)
    # Unified 4-bit = C_CYAN solid, 8-bit = C_BLUE hatch="//" matching Panel (a)
    ax2.bar(xm - w / 2, [m[2] for m in matched], width=w, color=C_CYAN, edgecolor=C_DARK, lw=0.6, label="4-bit (Q4_K_M)")
    ax2.bar(xm + w / 2, [m[3] for m in matched], width=w, color=C_BLUE, edgecolor=C_DARK, lw=0.6, hatch="//", label="8-bit (Q8_0)")
    for idx, (size, cnt, s4, s8) in enumerate(matched):
        pct = 100 * (s8 / s4 - 1)
        ax2.text(idx - w / 2, s4 + 1.0, f"{s4:.1f}", ha="center", va="bottom", fontsize=6.8)
        ax2.text(idx + w / 2, s8 + 1.0, f"{s8:.1f}", ha="center", va="bottom", fontsize=6.8)
        color_txt = C_TEAL if pct > 0 else C_RED
        pct_str = f"+{pct:.1f}%" if pct >= 0 else f"\u2212{abs(pct):.1f}%"
        ax2.text(idx, max(s4, s8) + 6.5, f"{pct_str}\n(n={cnt})", ha="center", va="bottom",
                 fontsize=6.6, weight="bold", color=color_txt, linespacing=1.05)
    ax2.set_xticks(xm)
    ax2.set_xticklabels([m[0] for m in matched])
    ax2.set(xlim=(-0.55, 2.65), ylim=(0, 74), ylabel="Decode throughput (tokens/s)")
    ax2.legend(loc="upper right", frameon=True, facecolor="white", framealpha=0.94, edgecolor="#D0D7DE", fontsize=6.8)
    ax2.set_title("(b) Matched-trajectory decode speed")

    lint_figure(fig, "fig4_conditional_throughput")
    fig.savefig(FIGDIR / "fig4_conditional_throughput.pdf", metadata={"CreationDate": None})
    plt.close(fig)


def _true_rss_boundary_sets():
    """Identify exact RSS boundary sets from actual tool observations (avoids non-RSS -below cases like test-11-1-below)."""
    ref = [json.loads(l) for l in (ROOT / "results/jetson-q8/4B-branch/predictions.jsonl").open()]
    clear_ids, bnd_pos_ids, bnd_neg_ids = set(), set(), set()
    for r in ref:
        cid = r["case_id"]
        if "get_process_memory_history" not in r.get("expected_all_tools", []):
            continue
        obs = [o for o in r["observations"] if o["tool"] == "get_process_memory_history" and o["ok"]]
        if not obs:
            continue
        arr = obs[0]["data"]["rss_kib"]
        pct = (arr[-1] - arr[0]) / arr[0] * 100.0
        if r["gold_status"] == "memory_growth" and cid.endswith("-fault"):
            clear_ids.add(cid)
        elif r["gold_status"] == "memory_growth" and (cid.endswith("-equal") or cid.endswith("-above")):
            bnd_pos_ids.add(cid)
        elif cid.endswith("-below") and 14.5 <= pct < 15.0:
            bnd_neg_ids.add(cid)
    assert (len(clear_ids), len(bnd_pos_ids), len(bnd_neg_ids)) == (4, 18, 11), (len(clear_ids), len(bnd_pos_ids), len(bnd_neg_ids))
    return clear_ids, bnd_pos_ids, bnd_neg_ids


def make_fig5_memory_growth():
    """Fig 5 (§5.4): (a) Clear-fault (/4) vs Overall strict & Status recall; (b) Near-threshold TPR (/18) vs FPR (/11)."""
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(7.05, 2.52), gridspec_kw={"width_ratios": [1.22, 1.0]})
    fig.subplots_adjust(left=0.075, right=0.965, top=0.81, bottom=0.20, wspace=0.32)

    clear_ids, bnd_pos_ids, bnd_neg_ids = _true_rss_boundary_sets()

    specs = [
        ("0.6B\nBal 4b", "0.6B", "Balanced LoRA", "4-bit", "results/sizes-v1/test/06-e4-q4/predictions.jsonl", C_TEAL, "o", False),
        ("0.6B\nBal 8b", "0.6B", "Balanced LoRA", "8-bit", "results/jetson-q8/0.6B-balanced/predictions.jsonl", C_TEAL, "o", True),
        ("1.7B\nStd 8b", "1.7B", "Standard LoRA", "8-bit", "results/jetson-q8/1.7B-standard/predictions.jsonl", C_ORANGE, "s", True),
        ("1.7B\nBal 8b", "1.7B", "Balanced LoRA", "8-bit", "results/jetson-q8/1.7B-balanced/predictions.jsonl", C_ORANGE, "s", True),
        ("4B\nBr 4b",   "4B",   "Branch LoRA",   "4-bit", "results/sizes-v1/test/4b-e3-q4/predictions.jsonl", C_BLUE, "^", False),
        ("4B\nBal 4b",  "4B",   "Balanced LoRA", "4-bit", "results/sizes-v1/test/4b-e4-q4/predictions.jsonl", C_BLUE, "^", False),
        ("4B\nBal 8b",  "4B",   "Balanced LoRA", "8-bit", "results/jetson-q8/4B-balanced/predictions.jsonl", C_BLUE, "^", True),
    ]

    stats = []
    for lbl, sz, meth, pr, path, col, mk, is8 in specs:
        rows = {r["case_id"]: r for r in map(json.loads, (ROOT / path).open())}
        mg = [r for r in rows.values() if r["gold_status"] == "memory_growth"]
        ov = 100 * float(prec[(sz, meth, pr)]["strict_fraction"])
        cl_r = 100 * sum(1 for c in clear_ids if rows[c].get("pred_status") == "memory_growth") / len(clear_ids)
        mg_r = 100 * sum(1 for r in mg if r.get("pred_status") == "memory_growth") / len(mg)
        tpr = 100 * sum(1 for c in bnd_pos_ids if rows[c].get("pred_status") == "memory_growth") / len(bnd_pos_ids)
        fpr = 100 * sum(1 for c in bnd_neg_ids if rows[c].get("pred_status") == "memory_growth") / len(bnd_neg_ids)
        stats.append((lbl, ov, cl_r, mg_r, tpr, fpr, col, mk, is8))

    # Panel (a): Overall strict vs Clear-fault recall (/4) vs All memory_growth recall (/22)
    x = np.arange(len(stats))
    w = 0.27
    ax1.grid(axis="y", linestyle="--", alpha=0.65)
    ax1.axvline(1.5, color="#CBD5E1", lw=0.8, ls=":")
    ax1.axvline(3.5, color="#CBD5E1", lw=0.8, ls=":")
    ax1.bar(x - w, [s[1] for s in stats], width=w, color=C_BLUE, edgecolor=C_DARK, lw=0.55, label="Overall strict")
    ax1.bar(x,     [s[2] for s in stats], width=w, color=C_TEAL, edgecolor=C_DARK, lw=0.55, label="Clear faults (/4)")
    ax1.bar(x + w, [s[3] for s in stats], width=w, color=C_RED,  edgecolor=C_DARK, lw=0.55, hatch="\\\\", label="All recall (/22)")

    # Highlight critical 0/4 & 1/22 collapse at 0.6B Bal 4b
    ax1.annotate("0/4 clear\n1/22 all", (0.12, 6), xytext=(0.14, 34), ha="center", fontsize=6.2, weight="bold", color=C_RED,
                 arrowprops=dict(arrowstyle="-|>", color=C_RED, lw=0.9),
                 bbox=dict(boxstyle="round,pad=0.12", fc="#FDEEEB", ec=C_RED, lw=0.5))
    ax1.annotate("3/4", (1.0, 75), xytext=(2, 3), textcoords="offset points", ha="center", fontsize=6.2, color=C_TEAL, weight="bold")
    ax1.annotate("45%", (1 + w, 45.5), xytext=(4.5, 3), textcoords="offset points", ha="center", fontsize=6.2, color=C_RED, weight="bold",
                 bbox=dict(boxstyle="round,pad=0.05", fc="white", ec="none", alpha=0.86))
    ax1.annotate("68%", (6 + w, 68.2), xytext=(3.5, 3), textcoords="offset points", ha="center", fontsize=6.2, color=C_RED, weight="bold")

    ax1.set_xticks(x)
    ax1.set_xticklabels([s[0] for s in stats], fontsize=6.8)
    ax1.set(ylim=(0, 114), ylabel="Rate (%)")
    ax1.legend(loc="lower center", bbox_to_anchor=(0.5, 1.01), ncol=3, frameon=False, fontsize=6.6, columnspacing=0.8, handletextpad=0.35)
    ax1.set_title("(a) Clear-fault collapse vs. overall accuracy", pad=17)

    # Panel (b): Boundary TPR (15.0-15.1%, n=18) vs Boundary FPR (14.9%, n=11) with chance diagonal (J=0)
    ax2.grid(True, linestyle="--", alpha=0.65)
    ax2.plot([0, 105], [0, 105], ls="--", color=C_GREY, lw=1.0, zorder=1)
    ax2.fill_between([0, 105], [0, 105], [0, 0], color="#FDEEEB", alpha=0.32, zorder=0)
    ax2.text(68, 15, "Observed J < 0\n(TPR \u2212 FPR < 0)", fontsize=6.3, color=C_RED, ha="center", style="italic")
    ax2.text(26, 86, "Chance diagonal\n(J = 0)", fontsize=6.3, color=C_GREY, ha="center")
    ax2.annotate("", xy=(54, 54), xytext=(37, 79), arrowprops=dict(arrowstyle="-|>", color=C_GREY, lw=0.75))

    extra = [
        ("0.6B Std 8b", "results/jetson-q8/0.6B-standard/predictions.jsonl", C_TEAL, "o", True),
        ("1.7B Br 8b",  "results/jetson-q8/1.7B-branch/predictions.jsonl", C_ORANGE, "s", True),
    ]
    pts = [(s[0].replace("\n", " "), s[4], s[5], s[6], s[7], s[8]) for s in stats]
    for nm, path, col, mk, is8 in extra:
        rows = {r["case_id"]: r for r in map(json.loads, (ROOT / path).open())}
        tpr = 100 * sum(1 for c in bnd_pos_ids if rows[c].get("pred_status") == "memory_growth") / len(bnd_pos_ids)
        fpr = 100 * sum(1 for c in bnd_neg_ids if rows[c].get("pred_status") == "memory_growth") / len(bnd_neg_ids)
        pts.append((nm, tpr, fpr, col, mk, is8))

    # Custom non-overlapping label offsets for exact 11-negative coordinates (x=FPR, y=TPR)
    offsets = {
        "0.6B Bal 4b": (6, 2, "left"),
        "0.6B Bal 8b": (-4, 8, "center"),
        "0.6B Std 8b": (-2, -11, "center"),
        "1.7B Br 8b":  (-8, 1, "right"),
        "1.7B Bal 8b": (-9, 1, "right"),
        "4B Br 4b":    (-8, 1, "right"),
        "4B Bal 4b":   (-9, -6, "right"),
        "4B Bal 8b":   (-8, -9, "right"),
    }
    for nm, tpr, fpr, col, mk, is8 in pts:
        if nm == "1.7B Std 8b":  # identical point to 1.7B Bal 8b (100.0, 88.9)
            ax2.scatter(fpr, tpr, s=56, marker=mk, facecolors="none", edgecolors=col, lw=1.1, zorder=4)
            continue
        fc = col if is8 else "#FFFFFF"
        ax2.scatter(fpr, tpr, s=38, marker=mk, facecolors=fc, edgecolors=col if not is8 else C_DARK, lw=1.1 if not is8 else 0.7, zorder=5)
        dx, dy, ha = offsets[nm]
        lbl_txt = "1.7B Std/Bal 8b" if nm == "1.7B Bal 8b" else nm
        ax2.annotate(lbl_txt, (fpr, tpr), xytext=(dx, dy), textcoords="offset points", ha=ha, fontsize=6.2, color=col,
                     weight="bold" if nm in ("0.6B Bal 4b", "1.7B Bal 8b", "4B Br 4b", "4B Bal 8b") else "normal",
                     bbox=dict(boxstyle="round,pad=0.06", fc="white", ec="none", alpha=0.86) if fpr >= 85 else None)

    ax2.set(xlim=(-5, 108), ylim=(-5, 108), xlabel="Boundary FPR at 14.9% (%, n=11)", ylabel="Boundary TPR at 15.0–15.1% (%, n=18)")
    ax2.set_title("(b) Near-threshold RSS (18 pos., 11 neg.)", pad=17, fontsize=8.3)

    lint_figure(fig, "fig5_memory_growth")
    fig.savefig(FIGDIR / "fig5_memory_growth.pdf", metadata={"CreationDate": None})
    plt.close(fig)


def make_fig6_energy_mechanics():
    """Fig 6 (§6.1): (a) 1.7B 4-bit per-task energy shift; (b) Static (~4.64 W) vs dynamic board power & Race-to-Idle."""
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(7.05, 2.42), gridspec_kw={"width_ratios": [1.02, 1.15]})
    fig.subplots_adjust(left=0.08, right=0.965, top=0.83, bottom=0.20, wspace=0.34)

    # Panel (a): 1.7B 4-bit per-task energy contribution relative to Prompt 4-bit
    def task_means(path):
        rows = [json.loads(l) for l in (ROOT / path).open()]
        return {qt: mean(r["board_j"] for r in rows if r["query_type"] == qt) for qt in ("no_tool", "single", "parallel", "conditional")}

    mp = task_means("results/orin-weighted-v6/1.7B-neither/predictions.jsonl")
    ms = task_means("results/orin-weighted-v6/1.7B-lora/predictions.jsonl")
    mb = task_means("results/e4/17-e4-q4/predictions.jsonl")
    tasks = [("No tool", "no_tool"), ("Single", "single"), ("Parallel", "parallel"), ("Cond.", "conditional")]
    xt = np.arange(len(tasks))
    w = 0.36
    cs = [0.25 * (ms[k] - mp[k]) for _, k in tasks]
    cb = [0.25 * (mb[k] - mp[k]) for _, k in tasks]

    def fmt_s(v):
        return f"+{v:.2f}" if v >= 0 else f"\u2212{abs(v):.2f}"

    ax1.axhline(0, color=C_DARK, lw=0.9)
    ax1.grid(axis="y", linestyle="--", alpha=0.65)
    ax1.bar(xt - w / 2, cs, width=w, color=C_ORANGE, edgecolor=C_DARK, lw=0.6, label=f"Std \u2212 Pr ({fmt_s(sum(cs))} J)")
    ax1.bar(xt + w / 2, cb, width=w, color=C_TEAL, edgecolor=C_DARK, lw=0.6, hatch="//", label=f"Bal \u2212 Pr ({fmt_s(sum(cb))} J)")
    for idx, (vs, vb) in enumerate(zip(cs, cb)):
        if idx == 0:
            ax1.text(idx - w / 2 - 0.06, vs + 0.09, fmt_s(vs), ha="center", va="bottom", fontsize=6.3)
            ax1.text(idx + w / 2 + 0.08, vb + 0.09, fmt_s(vb), ha="center", va="bottom", fontsize=6.3)
        else:
            dx_s = -0.05 if idx == 2 else -0.02
            ax1.text(idx - w / 2 + dx_s, vs + (0.09 if vs >= 0 else -0.14), fmt_s(vs), ha="center", va="bottom" if vs >= 0 else "top", fontsize=6.3)
            ax1.text(idx + w / 2 + 0.02, vb + (0.09 if vb >= 0 else -0.14), fmt_s(vb), ha="center", va="bottom" if vb >= 0 else "top", fontsize=6.3)
    ax1.set_xticks(xt)
    ax1.set_xticklabels([t[0] for t in tasks])
    ax1.set(xlim=(-0.62, 3.55), ylim=(-2.50, 1.38), ylabel="Contribution to mean \u0394J (J/req.)")
    ax1.legend(loc="lower left", frameon=True, facecolor="white", framealpha=0.94, edgecolor="#D0D7DE", fontsize=6.7)
    ax1.set_title("(a) 1.7B 4-bit energy shift by task type", pad=12)

    # Panel (b): Indicative static (~4.64 W) vs dynamic board power for Balanced LoRA (4-bit vs 8-bit) + Energy labels
    idle_rows = [r for r in load_csv("live") if r["scenario"] in ("healthy", "down", "idle_gpu")]
    p_idle = mean(float(r["control_w"]) for r in idle_rows)  # ~4.642 W

    groups = [
        ("0.6B\n4b", "0.6B", "4-bit", "#66CCBB"),
        ("0.6B\n8b", "0.6B", "8-bit", C_TEAL),
        ("1.7B\n4b", "1.7B", "4-bit", C_AMBER),
        ("1.7B\n8b", "1.7B", "8-bit", C_ORANGE),
        ("4B\n4b",   "4B",   "4-bit", C_CYAN),
        ("4B\n8b",   "4B",   "8-bit", C_BLUE),
    ]
    xb = np.arange(len(groups))
    tot_w = [float(prec[(g[1], "Balanced LoRA", g[2])]["mean_w"]) for g in groups]
    dyn_w = [tw - p_idle for tw in tot_w]
    j_req = [float(prec[(g[1], "Balanced LoRA", g[2])]["j_per_query"]) for g in groups]

    ax2.grid(axis="y", linestyle="--", alpha=0.65)
    ax2.axvline(1.5, color="#CBD5E1", lw=0.8, ls=":")
    ax2.axvline(3.5, color="#CBD5E1", lw=0.8, ls=":")
    ax2.bar(xb, [p_idle] * len(groups), width=0.58, color=C_SLATE, edgecolor=C_DARK, lw=0.55, label=f"Indicative idle floor (~{p_idle:.2f} W)")
    ax2.bar(xb, dyn_w, bottom=[p_idle] * len(groups), width=0.58, color=[g[3] for g in groups], edgecolor=C_DARK, lw=0.55,
            hatch=["", "//", "", "//", "", "//"], label="Dynamic power (4b solid / 8b //)")
    ax2.axhline(15.0, color=C_RED, lw=0.85, ls="--", alpha=0.75)
    ax2.text(5.42, 15.2, "15 W mode cap", ha="right", va="bottom", fontsize=6.2, color=C_RED)

    for idx, (tw, jr) in enumerate(zip(tot_w, j_req)):
        ax2.text(idx, tw + 0.32, f"{tw:.1f}W\n{jr:.1f}J", ha="center", va="bottom", fontsize=6.1, linespacing=1.05, color=C_DARK)

    ax2.set_xticks(xb)
    ax2.set_xticklabels([g[0] for g in groups], fontsize=7.0)
    ax2.set(ylim=(0, 17.3), ylabel="Mean board power (W)")
    ax2.legend(loc="lower center", bbox_to_anchor=(0.5, 1.01), ncol=2, frameon=False, fontsize=6.3, columnspacing=0.6, handletextpad=0.35)
    ax2.set_title("(b) Static floor vs. dynamic power (Bal. LoRA)", pad=17)

    lint_figure(fig, "fig6_energy_mechanics")
    fig.savefig(FIGDIR / "fig6_energy_mechanics.pdf", metadata={"CreationDate": None})
    plt.close(fig)


def make_fig7_payback():
    """Fig 7 (§6.2): (a) 8-bit cumulative payback + 25/35 six-call sensitivity; (b) Cross-size vs same-size payback."""
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(7.05, 2.45), gridspec_kw={"width_ratios": [1.08, 1.0]})
    fig.subplots_adjust(left=0.085, right=0.965, top=0.86, bottom=0.19, wspace=0.56)

    ax1.grid(axis="y", linestyle="--", alpha=0.65)
    ax1.axhline(0, color=C_DARK, lw=0.95)
    xs = np.array([0, 155])

    p17 = [json.loads(l) for l in (ROOT / "results/jetson-q8/1.7B-prompt/predictions.jsonl").open()]
    b17 = [json.loads(l) for l in (ROOT / "results/jetson-q8/1.7B-balanced/predictions.jsonl").open()]
    sav17_no25 = mean(p17[i]["board_j"] - b17[i]["board_j"] for i, r in enumerate(p17) if not r.get("budget_exhausted"))
    sav17_no35 = mean(p17[i]["board_j"] - b17[i]["board_j"] for i, r in enumerate(p17) if len(r.get("observations", [])) < 6)

    series = [
        ("0.6B 8b", train_j["0.6B E4"], float(prec[("0.6B", "Prompt", "8-bit")]["j_per_query"]) - float(prec[("0.6B", "Balanced LoRA", "8-bit")]["j_per_query"]), C_TEAL, "-"),
        ("1.7B 8b (all 400)", train_j["1.7B E4"], float(prec[("1.7B", "Prompt", "8-bit")]["j_per_query"]) - float(prec[("1.7B", "Balanced LoRA", "8-bit")]["j_per_query"]), C_ORANGE, "-"),
        ("1.7B 8b (excl. 25 exh.)", train_j["1.7B E4"], sav17_no25, C_ORANGE, "--"),
        ("1.7B 8b (excl. 35 6-call)", train_j["1.7B E4"], sav17_no35, C_RED, ":"),
        ("4B 8b", train_j["4B E4"], float(prec[("4B", "Prompt", "8-bit")]["j_per_query"]) - float(prec[("4B", "Balanced LoRA", "8-bit")]["j_per_query"]), C_BLUE, "-."),
    ]
    lbl_bbox = dict(boxstyle="round,pad=0.12", fc="white", ec="none", alpha=0.90)
    for label, et, sav, col, ls in series:
        ys = (et - sav * xs * 1000) / 1e6
        ax1.plot(xs, ys, ls=ls, lw=1.6, color=col, label=label)
        be_int = math.ceil(et / sav)
        be = be_int / 1000.0
        ax1.scatter([be], [0], s=24, color=col, zorder=5)
        if label == "1.7B 8b (all 400)":
            ax1.annotate(f"{be_int:,}", (be, 0), xytext=(-14, -14), textcoords="offset points", ha="center", fontsize=6.4, color=col, weight="bold",
                         arrowprops=dict(arrowstyle="-", color=col, lw=0.7), bbox=lbl_bbox, zorder=8)
        elif label == "1.7B 8b (excl. 25 exh.)":
            ax1.annotate(f"{be_int:,}", (be, 0), xytext=(2, 16), textcoords="offset points", ha="center", fontsize=6.3, color=col,
                         arrowprops=dict(arrowstyle="-", color=col, lw=0.7), bbox=lbl_bbox, zorder=8)
        elif label == "0.6B 8b":
            ax1.annotate(f"{be_int:,}", (be, 0), xytext=(-12, -23), textcoords="offset points", ha="center", fontsize=6.4, color=col, weight="bold",
                         arrowprops=dict(arrowstyle="-", color=col, lw=0.7), bbox=lbl_bbox, zorder=8)
        elif label == "1.7B 8b (excl. 35 6-call)":
            ax1.annotate(f"{be_int:,}", (be, 0), xytext=(15, -20), textcoords="offset points", ha="center", fontsize=6.3, color=col,
                         arrowprops=dict(arrowstyle="-", color=col, lw=0.7), bbox=lbl_bbox, zorder=8)
        elif label == "4B 8b":
            ax1.annotate(f"{be_int:,}", (be, 0), xytext=(10, 15), textcoords="offset points", ha="center", fontsize=6.4, color=col, weight="bold",
                         arrowprops=dict(arrowstyle="-", color=col, lw=0.7), bbox=lbl_bbox, zorder=8)

    ax1.set(xlim=(0, 155), ylim=(-1.25, 1.18), xlabel="Requests (thousands)", ylabel="Balanced LoRA \u2212 Prompt (MJ)")
    ax1.legend(loc="lower left", frameon=True, facecolor="white", framealpha=0.94, edgecolor="#D0D7DE", fontsize=6.0, labelspacing=0.18, borderpad=0.24)
    ax1.set_title("(a) 8-bit same-size cumulative payback")

    # Panel (b): Cross-size vs same-size horizontal bars (ALL same-size bars uniform slate-grey!)
    bars_data = [
        ("0.6B 8b / 4B Pr 8b", math.ceil(train_j["0.6B E4"] / (float(prec[("4B", "Prompt", "8-bit")]["j_per_query"]) - float(prec[("0.6B", "Balanced LoRA", "8-bit")]["j_per_query"]))), C_TEAL),
        ("0.6B 4b / 4B Pr 4b", math.ceil(train_j["0.6B E4"] / (float(prec[("4B", "Prompt", "4-bit")]["j_per_query"]) - float(prec[("0.6B", "Balanced LoRA", "4-bit")]["j_per_query"]))), C_CYAN),
        ("1.7B 8b / 4B Pr 8b", math.ceil(train_j["1.7B E4"] / (float(prec[("4B", "Prompt", "8-bit")]["j_per_query"]) - float(prec[("1.7B", "Balanced LoRA", "8-bit")]["j_per_query"]))), C_ORANGE),
        ("1.7B 8b / 4B Pr 4b", math.ceil(train_j["1.7B E4"] / (float(prec[("4B", "Prompt", "4-bit")]["j_per_query"]) - float(prec[("1.7B", "Balanced LoRA", "8-bit")]["j_per_query"]))), C_AMBER),
        ("1.7B 8b / 1.7B Pr 8b", int(prec[("1.7B", "Balanced LoRA", "8-bit")]["payback_requests"]), C_GREY),
        ("0.6B 4b / 0.6B Pr 4b", int(prec[("0.6B", "Balanced LoRA", "4-bit")]["payback_requests"]), C_GREY),
        ("0.6B 8b / 0.6B Pr 8b", int(prec[("0.6B", "Balanced LoRA", "8-bit")]["payback_requests"]), C_GREY),
        ("4B 4b / 4B Pr 4b",     int(prec[("4B", "Balanced LoRA", "4-bit")]["payback_requests"]), C_GREY),
        ("1.7B 4b / 1.7B Pr 4b", int(prec[("1.7B", "Balanced LoRA", "4-bit")]["payback_requests"]), C_GREY),
    ]
    yb = np.arange(len(bars_data))[::-1]
    ax2.grid(axis="x", linestyle="--", alpha=0.65)
    ax2.barh(yb, [b[1] for b in bars_data], height=0.58, color=[b[2] for b in bars_data], edgecolor=C_DARK, lw=0.55)
    ax2.axhline(4.5, color=C_DARK, lw=0.85, ls="--", alpha=0.7)
    ax2.text(550000, 7.1, "Cross-size\n(vs. 4B Pr)", ha="right", va="center", fontsize=6.2, color=C_TEAL, weight="bold")
    ax2.text(550000, 3.8, "Same-size", ha="right", va="center", fontsize=6.2, color=C_GREY, weight="bold")
    ax2.set_xscale("log")
    for y, (_, val, _) in zip(yb, bars_data):
        ax2.text(val * 1.12, y, f"{val:,}", va="center", ha="left", fontsize=6.6)
    ax2.set_yticks(yb)
    ax2.set_yticklabels([b[0] for b in bars_data], fontsize=6.7)
    ax2.set(xlim=(2000, 620000), xlabel="Break-even requests (log scale)")
    ax2.set_title("(b) Cross-size vs. same-size payback")

    lint_figure(fig, "fig7_energy_payback")
    fig.savefig(FIGDIR / "fig7_energy_payback.pdf", metadata={"CreationDate": None})
    plt.close(fig)


if __name__ == "__main__":
    make_fig3_pareto()
    make_fig4_conditional_throughput()
    make_fig5_memory_growth()
    make_fig6_energy_mechanics()
    make_fig7_payback()
    print("Generated 5 quantitative figures in", FIGDIR)
