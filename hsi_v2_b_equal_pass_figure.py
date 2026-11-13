"""Plot the full B6ai common domain, with stopping totals shown separately."""
import argparse
from pathlib import Path
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from hsi_v2_b_equal_pass_readout import read, require, sha


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--input', required=True, type=Path)
    parser.add_argument('--input-sha256', required=True)
    parser.add_argument('--output', required=True, type=Path)
    args = parser.parse_args()
    require(not args.output.exists() and sha(args.input) == args.input_sha256.upper(), 'Figure input/output identity')
    data = read(args.input)
    require(data['scientific_status'] == 'completed-retrospective-descriptive', 'Incomplete analysis')
    fig, axes = plt.subplots(2, 4, figsize=(14, 7.1), sharey='row', layout='constrained')
    controls = [('A', 'rotate'), ('A', 'reverse'), ('B', 'rotate'), ('B', 'reverse')]
    for column, (cohort, control) in enumerate(controls):
        for axis, depth in zip(axes[:, column], (23, 24)):
            rows = [r for r in data['rows'] if (r['cohort'], r['control'], r['depth']) == (cohort, control, depth)]
            for policy, color, style, label in [('original', '#12689b', '-', 'H original'),
                                                ('shifted', '#b34c19', '--', 'M + 512')]:
                axis.plot([r['k'] for r in rows], [r[policy]['effect']['decimal']*1e6 for r in rows],
                          color=color, linestyle=style, linewidth=2, label=label)
                axis.scatter([30 if policy == 'original' else 32],
                             [rows[-1][policy]['stopped_effect']['decimal']*1e6],
                             color=color, marker='D', s=27)
            axis.axhline(0, color='#555555', linewidth=.8)
            axis.axvline(28, color='#999999', linestyle=':', linewidth=.9)
            axis.set_xticks([1, 8, 16, 26, 31], ['1', '8', '16', '26', 'aturada'])
            axis.set_xlim(.5, 33.5)
            axis.grid(axis='y', alpha=.18)
            axis.set_title(f'B{depth-1} → B{depth} · {cohort} · {"gir" if control == "rotate" else "inversió"}', fontsize=11)
            if column == 0:
                axis.set_ylabel('Diferència de G × 10⁶')
            if depth == 24:
                axis.set_xlabel('Passades acumulades k')
    handles, labels = axes[0, 0].get_legend_handles_labels()
    fig.legend(handles, labels, loc='outside upper right', frameon=False)
    fig.suptitle('B6ai · Mateix nombre de passades: la dependència de la partició persisteix', fontsize=15)
    fig.text(.5, -.035, 'Línies: tots els k comuns (1–26). Diamants a la dreta: totals fins a l’aturada, sense un k comú.\n'
             'Referència pròpia de cada política; escala comuna dins de cada fila, diferent entre files.\n'
             'Anàlisi retrospectiva. B24 conserva les predecessores B23 completes; massa de bits ≠ informació independent.',
             ha='center', va='top', fontsize=9)
    fig.savefig(args.output, dpi=160, bbox_inches='tight', metadata={'Software': 'matplotlib'})
    plt.close(fig)
    print(args.output)


if __name__ == '__main__':
    main()
