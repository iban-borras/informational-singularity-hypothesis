"""Render saved B6ed counts only; no historical payload access."""
import json
from pathlib import Path
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

base = Path(__file__).resolve().parents[2] / 'results/hsi_v2/seam_global_context'
data = json.loads((base / 'B22_F1_global_H_P_20261110/normalization.json').read_text())
rows = data['rows'][1:]
rank = [r['rank'] for r in rows]
fig, axes = plt.subplots(2, 1, figsize=(12, 9), sharex=True,
                         gridspec_kw={'height_ratios': [1.25, 1]})
fig.suptitle('B6ed · Una passada sobre el mateix F0 històric', fontsize=17)
ax = axes[0]
ax.plot(rank, [r['H_groups'] for r in rows], 'o-', color='#176b9a', label='H: fragmentació + retall (F1 guardat)', markersize=4)
pr = [r for r in rows if r['P_groups']]
ax.plot([r['rank'] for r in pr], [r['P_groups'] for r in pr], 's--', color='#be6422', label='P: una reducció global sense fragmentar', markersize=4)
ax.set_yscale('log')
ax.set_ylabel('Ocurrències de grups finits · escala log')
ax.legend(loc='upper right', frameon=False)
ax.text(.02, .05, 'Totals: H = 165.576.519; P = 165.580.141\nH − P = −3.622 (diferència neta, no recompte de naixements)', transform=ax.transAxes, fontsize=10)
ax.annotate('P = 0 als rangs 22–27', xy=(24, 1), xytext=(18, 20), arrowprops={'arrowstyle':'->'}, fontsize=10)
ax = axes[1]
ax.plot(rank, [r['seam_groups']/r['H_groups'] for r in rows], 'o-', color='#6046a1', markersize=4)
ax.set_ylim(-.04, 1.24)
ax.set_yticks([0,.25,.5,.75,1], ['0%','25%','50%','75%','100%'])
ax.set_ylabel('Grups supervivents que travessen unions / H')
ax.set_xlabel('Rang estructural del grup (no índex d’iteració)')
ax.set_xticks(rank)
for r in rows:
    if r['rank'] >= 13:
        y = r['seam_groups']/r['H_groups']
        offset = 40 if r['rank'] == 14 else (9 if r['rank']%2 else 24)
        ax.annotate(f"{r['seam_groups']}/{r['H_groups']}", (r['rank'], y), xytext=(0, offset), textcoords='offset points', ha='center', fontsize=8)
ax.text(.02,.63, 'Conjunt: 461 / 165.576.519 = 2,784 ppm\nRangs 17–27: 40 / 40 grups\nLes etiquetes mostren numerador / denominador.', transform=ax.transAxes, fontsize=10)
for ax in axes:
    ax.grid(alpha=.18)
    ax.spines[['top','right']].set_visible(False)
fig.text(.08,.025, 'Ocurrències niades, no rèpliques independents. 461 no és el cens de tots els grups afectats.\nH − P combina fragmentació i retall; no aïlla la causa ni reconstrueix una història alternativa només amb P.', fontsize=10)
fig.tight_layout(rect=(0,.08,1,.95))
for ext in ('png','svg'):
    dest = base / f'B6ed_global_context_20261110.{ext}'
    fig.savefig(dest, dpi=180)
