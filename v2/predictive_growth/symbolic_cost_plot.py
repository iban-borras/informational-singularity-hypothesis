"""Presentation-only B6z figure from saved verified evaluation; no H execution."""
import hashlib
import json
from pathlib import Path
import sys

import matplotlib
matplotlib.use('Agg')
from matplotlib import pyplot as plt


def render(source, folder):
    raw = source.read_bytes()
    report = json.loads(raw)
    if report['status'] != 'verified':
        raise ValueError('A verified evaluation is required')
    by = {r['case']['name']:r for r in report['cases']}

    def overhead(name, h):
        r = by[name]
        control = by[f"main-known0-q{r['case']['q']}"]
        return r['metrics'][h]['state_bytes']-control['metrics'][h]['state_bytes']

    sizes, copies = [4, 8, 16, 32, 64], [1, 2, 4, 8]
    left = {order:[overhead(f'main-n{n}-k1-{order}', 2) for n in sizes]
            for order in ('contiguous', 'scattered')}
    right = {h:[overhead(f'main-n64-k{k}-scattered', h) for k in copies] for h in range(3)}
    folder.mkdir(parents=True, exist_ok=False)
    data = dict(source=str(source.resolve()), source_sha256=hashlib.sha256(raw).hexdigest().upper(),
                active_variables=[n//2 for n in sizes], final_overhead_bytes=left,
                copies=copies, n64_scattered_overhead_bytes=right,
                baseline='same-q known-zero context, same HSISYM01 codec',
                matplotlib_version=matplotlib.__version__, generator_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest().upper())
    (folder/'figure_data.json').write_text(json.dumps(data, indent=2)+'\n', encoding='utf-8')
    plt.rcParams.update({'font.family':'DejaVu Sans', 'font.size':10, 'axes.spines.top':False,
                         'axes.spines.right':False, 'axes.titleweight':'bold', 'pdf.fonttype':42})
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.7), layout='constrained')
    colors = ['#6943a8', '#c47a16', '#318477']
    for order, label, color in zip(('contiguous','scattered'), ('Un rang','Rangs dispersos'), colors):
        ys = left[order]
        axes[0].plot(data['active_variables'], ys, 'o-', color=color, label=label)
        for x, y in zip(data['active_variables'], ys):
            axes[0].annotate(str(y), (x,y), xytext=(0,7 if order=='scattered' else -16),
                             textcoords='offset points', ha='center', fontsize=9, color=color)
    axes[0].set(title='Mateixa incertesa, distinta codificació', xlabel='Variables actives (N/2)',
                ylabel='Bytes per damunt del control conegut', ylim=(-25,380))
    axes[0].set_xscale('log', base=2)
    axes[0].set_xticks(data['active_variables'], [str(v) for v in data['active_variables']])
    axes[0].legend(loc='upper left', frameon=False)
    for h, label, color in zip(range(3), ('Inicial','Després de H¹','Després de H²'), colors):
        axes[1].plot(copies, right[h], 'o-', color=color, label=label)
    axes[1].set(title='Més còpies de 32 variables actives', xlabel='Còpies de la mateixa seqüència',
                ylabel='Bytes per damunt del control conegut', ylim=(200,1270))
    axes[1].set_xscale('log', base=2)
    axes[1].set_xticks(copies, [str(v) for v in copies])
    axes[1].legend(loc='center left', frameon=False)
    for ax in axes:
        ax.grid(axis='y', alpha=.2)
        ax.set_axisbelow(True)
    fig.suptitle('B6z · Cost observat del graf simbòlic', fontsize=15, fontweight='bold')
    fig.supxlabel('Casos construïts · Esquerra: H² i una còpia · Dreta: identificadors dispersos · Sense ajust asimptòtic', fontsize=9)
    fig.savefig(folder/'b6z_cost.png', dpi=170)
    fig.savefig(folder/'b6z_cost.pdf')
    plt.close(fig)


if __name__ == '__main__':
    render(Path(sys.argv[1]), Path(sys.argv[2]))
