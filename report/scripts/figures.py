"""Recreate vector figures and print energy thresholds from the verified N12 tables.
Run with Python 3 and matplotlib. The .tex file builds with the supplied PDFs alone.
"""
import csv
import json
import math
from pathlib import Path

import matplotlib as mpl
import matplotlib.pyplot as plt
from matplotlib.ticker import StrMethodFormatter

ROOT = Path(__file__).resolve().parents[2]
HERE = ROOT / "report/figures"


def records(name):
    with (ROOT / 'results/closure' / (name + '.csv')).open(encoding='utf-8-sig') as f:
        return list(csv.DictReader(f))


board = {r['model']: r for r in records('metrics') if r['platform'] == 'Jetson'}
training = {r['model']: json.loads((ROOT / r['source']).read_text())['energy']['overall']['energy_j']
            for r in records('training')}
sizes = ['0.6B', '1.7B', '4B']
colors = ['#006c70', '#b35115', '#344f91']
mpl.rcParams.update({'font.size': 9, 'pdf.fonttype': 42, 'axes.spines.top': False,
                     'axes.spines.right': False, 'axes.spines.left': False,
                     'axes.edgecolor': '#8b98a2', 'axes.labelcolor': '#273847',
                     'text.color': '#182e3b', 'xtick.color': '#394d58', 'ytick.color': '#394d58'})


def saving(size, version, metric):
    return float(board[size+' Neither Q4'][metric])-float(board[size+' '+version][metric])


def threshold(size, version, metric):
    delta = saving(size, version, metric)
    return math.ceil(training[size+' '+version.split()[0]]/delta) if delta > 0 else None


fig, ax = plt.subplots(figsize=(6.25, 2.35))
fig.subplots_adjust(left=.123, bottom=.23, right=.885, top=.93)
ax.grid(axis='y',color='#e2e7eb',lw=.6)
ax.axhline(0,color='#253b49',lw=.95)
for size, color, style in zip(sizes, colors, ['-', '--', '-.']):
    cost=training[size+' E0']/1e6
    delta=saving(size,'E0 Q4','j_per_query')
    x=threshold(size,'E0 Q4','j_per_query')
    end=cost-.32*delta
    ax.plot([0,320],[cost,end],style,lw=1.9,color=color)
    ax.text(325,end,size,va='center',color=color,weight='bold')
    if x:
        ax.scatter(x/1000,0,s=28,color=color,zorder=4)
        ax.annotate(f'{x:,}',(x/1000,0),xytext=(3,9 if size=='0.6B' else -15),
                    textcoords='offset points',ha='left' if size=='0.6B' else 'right',color=color)
ax.set(xlim=(0,320),ylim=(-1.28,1.1),yticks=[-1,-.5,0,.5,1],
       ylabel='Standard LoRA minus Prompt (MJ)',xlabel='Requests (thousands)',xticks=range(0,321,40))
ax.yaxis.set_major_formatter(StrMethodFormatter('{x:g}'))
ax.tick_params(axis='y',length=0)
fig.savefig(HERE/'payback.pdf', metadata={'CreationDate': None})
plt.close(fig)

fig, ax = plt.subplots(figsize=(6.25, 2.25))
fig.subplots_adjust(left=.123, bottom=.245, right=.965, top=.925)
ax.grid(axis="y", color="#e2e7eb", lw=.6)
for size, color in zip(sizes, colors):
    points = []
    for version in ("E0 Q4", "E4 Q4"):
        r = board[f"{size} {version}"]
        points.append((float(r["j_per_success"]), 100*float(r["strict_fraction"])))
    start, end = points
    ax.annotate("", xy=end, xytext=start, arrowprops=dict(
        arrowstyle="-|>", lw=1.7, color=color, mutation_scale=12, shrinkA=3, shrinkB=0))
    ax.scatter(*start, s=32, facecolors="white", edgecolors=color, linewidths=1.4, zorder=3)
    ax.annotate(size, end, xytext=(9, 3), textcoords="offset points",
                va="center", color=color, weight="bold")
ax.set(xlim=(10,95), ylim=(72,99.5), yticks=[75,80,85,90,95],
       ylabel="Strict success (%)", xlabel="Module energy per strict success (J)")
ax.tick_params(axis="y", length=0)
fig.savefig(HERE/"deployments.pdf", metadata={"CreationDate": None})
plt.close(fig)
# Only machine-readable keys below refer to the archived run names.
print("Model | Training | Precision | Prompt size | Training J | J saved/request | Requests | Passes")
for size in sizes:
    for v in ('E0 Q4','E4 Q4'):
        if size+' '+v in board:
            cost = training[size+' '+v.split()[0]]
            label = 'Standard LoRA' if v.startswith('E0') else 'Balanced LoRA'
            for base in dict.fromkeys([size, '4B'] if label == 'Balanced LoRA' else [size]):
                deltas = [float(board[base+' Neither Q4'][k])-float(board[size+' '+v][k])
                          for k in ('j_per_query','j_per_success')]
                counts = [math.ceil(cost/d) if d > 0 else 'None' for d in deltas]
                print(size, label, v[-1]+'-bit', base, round(cost), round(deltas[0], 3), *counts, sep=' | ')
