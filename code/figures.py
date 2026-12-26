# Two charts for the README, drawn from the saved results. Run topic_model.py and robustness.py first.
import os
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import pandas as pd

OUT = os.path.join(os.path.dirname(__file__), '..', 'results')
BLUE, GRAY, INK, SOFT = '#257de0', '#b5b5b5', '#191919', '#666666'
plt.rcParams.update({'font.size': 11, 'text.color': INK, 'axes.labelcolor': SOFT,
                     'xtick.color': SOFT, 'ytick.color': INK})


def clean(ax):
    for side in ['top', 'right', 'left']:
        ax.spines[side].set_visible(False)
    ax.spines['bottom'].set_color('#c2c2c2')
    ax.tick_params(length=0)


def title(fig, big, small):
    fig.text(0.02, 0.965, big, fontsize=14, fontweight='bold', va='top')
    fig.text(0.02, 0.895, small, fontsize=10.5, color=SOFT, va='top')


# 1. How much of each group's talk goes to the judicial-role topic (topic 4)
who = pd.read_csv(os.path.join(OUT, 'topic_share_by_speaker.csv'), index_col='speaker')['topic_4']
labels = {'nominee': 'Nominees', 'co-party senator': "Senators from the\npresident's party",
          'opposition senator': 'Senators from the\nother party', 'chair': 'Committee chairs'}
vals = [who[k] for k in labels][::-1]
fig, ax = plt.subplots(figsize=(8, 4))
fig.subplots_adjust(left=0.24, right=0.96, top=0.78, bottom=0.06)
bars = ax.barh(list(labels.values())[::-1], vals, height=0.55, color=[GRAY, GRAY, GRAY, BLUE])
for b, v in zip(bars, vals):
    ax.text(v + 0.3, b.get_y() + b.get_height() / 2, f'{v:.1f}%', va='center')
ax.set_xticks([])
clean(ax)
ax.spines['bottom'].set_visible(False)
title(fig, 'Nominees talk about the role of judges the most',
      'Average share of long statements that goes to the judicial-role topic')
fig.savefig(os.path.join(OUT, 'who_talks_about_judging.png'), dpi=200)

# 2. Does the gap survive when the model changes? (full-data and subset runs only)
r = pd.read_csv(os.path.join(OUT, 'robustness.csv'))
r = r[~r.run.str.startswith('Random sample')].iloc[::-1]
fig, ax = plt.subplots(figsize=(8, 5))
fig.subplots_adjust(left=0.30, right=0.95, top=0.82, bottom=0.12)
base = r.run.str.startswith('Baseline')
ax.hlines(r.run, 1, r.ratio, color='#dcdcdc', lw=2, zorder=1)
ax.scatter(r.ratio, r.run, s=70, color=[BLUE if b else '#8a8a8a' for b in base], zorder=2)
for x, y in zip(r.ratio, r.run):
    ax.text(x + 0.035, y, f'{x:.2f}', va='center', fontsize=10)
ax.axvline(1, color=INK, lw=1)
ax.set_xlim(0.95, 2.3)
ax.set_xticks([1, 1.5, 2])
ax.set_xticklabels(['1 (no gap)', '1.5', '2'])
clean(ax)
title(fig, 'The gap always points the same way, but its size moves a lot',
      "Nominees' share of judicial-role talk divided by senators' share, one model change at a time")
fig.savefig(os.path.join(OUT, 'robustness.png'), dpi=200)
