"""Reconcile B6al artifacts and render the bounded scientific readout."""
import argparse
import json
from pathlib import Path
import time

import hsi_v2_b_inventory_cut_context as run
from v2.predictive_growth import inventory_cut_context_readout as check


def figure(report,destination):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    from matplotlib.lines import Line2D
    fig,axes=plt.subplots(1,2,figsize=(12,5.4))
    for result in report['results']:
        family,policy=result['control'],result['policy'];color='#206fa2' if family=='interior' else '#bd6722'
        style='-' if policy=='original' else '--';rows=result['comparison']['rows'][:-1]
        for ax,key in zip(axes,('total_difference','excess_difference')):
            ax.plot([r['k'] for r in rows],[float(check.fraction(r[key]))*1e6 for r in rows],color=color,ls=style,lw=2)
    for ax,title in zip(axes,('Resposta acumulada ΔG(k)','Excés transitori ΔE(k)')):
        ax.set_title(title,fontsize=12);ax.set_xlabel('Passades internes k');ax.set_ylabel('Diferència / N₀ × 10⁶')
        ax.axhline(0,color='#888',lw=.6);ax.grid(alpha=.18);ax.set_xlim(1,26)
    fig.suptitle('B6al · El mateix inventari i context inicial no fixen la resposta',fontsize=14)
    fig.legend(handles=[Line2D([0],[0],color='#206fa2',lw=2,label='Interior: D1 idèntic'),
        Line2D([0],[0],color='#bd6722',lw=2,label='Vora: D1 diferent'),
        Line2D([0],[0],color='#555',label='Política O'),Line2D([0],[0],color='#555',ls='--',label='Política S')],
        loc='lower center',bbox_to_anchor=(.5,.06),ncol=4,frameon=False)
    fig.text(.5,.025,'Una font B23, dos intercanvis fixos. E usa el residu final: és un contrast retrospectiu, no una predicció.',ha='center',fontsize=9)
    fig.subplots_adjust(left=.08,right=.98,top=.84,bottom=.24,wspace=.28)
    for suffix in ('png','svg'):fig.savefig(destination/('inventory_context_response.'+suffix),dpi=160)
    plt.close(fig)


def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--run-dir',required=True,type=Path)
    p.add_argument('--manifest-sha256',required=True);p.add_argument('--output-dir',required=True,type=Path)
    a=p.parse_args();run.require(not a.output_dir.exists(),'Preserve readout directory')
    a.output_dir.mkdir(parents=True);b=run.Budget(a.output_dir)
    report=check.reconcile(run.ROOT,a.run_dir,a.manifest_sha256.upper(),b)
    report['verification_cost']=dict(seconds=time.monotonic()-b.start,sampled_peak_rss_bytes=b.peak,workers=1)
    b.save('descriptive_checks.json',report);figure(report,a.output_dir)
    b.save('manifest.json',dict(status='completed',source_manifest_sha256=a.manifest_sha256.upper(),
        code={p.relative_to(run.ROOT).as_posix():check.sha(p) for p in (Path(__file__),Path(check.__file__))},
        artifacts={p.name:check.sha(p) for p in a.output_dir.iterdir() if p.is_file()}))
    print('Readout verified:',report['checked_fractions'],'fractions;',report['independently_matched_saved_pass_rows'],'saved pass rows.',flush=True)
    print('Output:',a.output_dir,flush=True)


if __name__=='__main__':main()
