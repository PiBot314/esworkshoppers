"""Figures for the final report and slides, from saved results: python3 reports/make_figures.py"""
import json, pathlib
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

R = pathlib.Path(__file__).resolve().parent
F = R / 'figures'
F.mkdir(exist_ok=True)
plt.rcParams.update({'font.size': 13, 'axes.spines.top': False, 'axes.spines.right': False, 'figure.dpi': 150})
GREY, BLUE, PURPLE, TEAL = '#b8bcc4', '#1a1a2e', '#3a86ff', '#2a9d8f'

# 1. Accuracy: STATUS.md / forecast_2025/README.md, blocked test weeks
groups = [('best simple baseline', [.866, .654, .772, .679], GREY), ('new LSTM', [.914, .774, .841, .813], BLUE),
          ('LightGBM', [.931, .873, .846, .818], PURPLE)]
fig, ax = plt.subplots(figsize=(9, 4.3))
for i, (lab, v, c) in enumerate(groups):
    for j, x in enumerate(v):
        px = j - .4 + .8 / 3 * (i + .5)
        ax.bar(px, x, .25, color=c, label=lab if j == 0 else None)
        ax.text(px, x + .008, f'{x:.2f}', ha='center', fontsize=10)
ax.set_xticks(range(4), ['Grid 1 h', 'Grid 24 h', 'Solar 1 h', 'Solar 24 h'])
ax.set_ylim(.5, 1.0); ax.set_ylabel('R² (axis starts at 0.5)')
ax.legend(frameon=False, ncol=3, loc='upper center', bbox_to_anchor=(.5, 1.16))
fig.tight_layout(); fig.savefig(F / 'accuracy.png'); plt.close(fig)

# 2. Processor mapping: STATUS.md items 4a, 4b, 8, 9 (measured on the board)
lab = ['Grid trees, CPU', 'Any network, NPU floor', 'Grid trees, NPU', 'Solar 1 h + 24 h: 2 NPU calls',
       'Solar 1 h + 24 h: 1 fused call', '6 plants: 6 NPU calls', '6 plants: 1 fused batch']
v = [.0035, .75, 1.5, 7.8, 4.9, 29.5, 11.5]
c = [TEAL, GREY, PURPLE, GREY, PURPLE, GREY, PURPLE]
y = list(range(len(v)))[::-1]
fig, ax = plt.subplots(figsize=(9, 4.3))
ax.barh(y, v, color=c); ax.set_xscale('log'); ax.set_yticks(y, lab); ax.set_xlim(.002, 150)
ax.set_xlabel('ms on the board (log scale)')
for a, b in zip(y, v):
    ax.text(b * 1.15, a, f'{b:g} ms', va='center', fontsize=11)
fig.tight_layout(); fig.savefig(F / 'mapping.png'); plt.close(fig)

# 3. Battery study (g1)
d = json.load(open(R.parent / 'forecast_2025/results/g1_peak_shaving.json'))['batteries']['500kWh_125kW']['plans']
k = ['same time yesterday', 'deployed guided_24h', 'same time last week', 'LSTM', 'LightGBM']
n = ['Same time\nyesterday', 'Deployed\n24 h LSTM', 'Same time\nlast week', 'New\nLSTM', 'LightGBM']
m = [d[x]['cut_kW'] for x in k]
e = [[a - d[x]['ci'][0] for a, x in zip(m, k)], [d[x]['ci'][1] - a for a, x in zip(m, k)]]
fig, ax = plt.subplots(figsize=(7.2, 4.3))
ax.bar(range(5), m, color=[GREY, GREY, GREY, BLUE, PURPLE], yerr=e, capsize=4, ecolor='#444')
ax.axhline(0, color='k', lw=.8); ax.set_xticks(range(5), n, fontsize=11)
ax.set_ylabel('mean daily peak cut (kW), 95 % CI')
fig.tight_layout(); fig.savefig(F / 'peak_shaving.png'); plt.close(fig)
