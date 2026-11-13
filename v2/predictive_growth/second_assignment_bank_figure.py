"""B6cg equal-inventory comparison with loss of support explicitly visible."""
import argparse,hashlib,json
from pathlib import Path
from .assignment_distributions import exact,DEPTHS


def main():
    p=argparse.ArgumentParser(description=__doc__)
    for name in ('comparison','old-analysis','output-dir'):p.add_argument('--'+name,type=Path,required=True)
    for name in ('comparison-sha256','old-sha256'):p.add_argument('--'+name,required=True)
    a=p.parse_args();data=[]
    for path,h in ((a.comparison,a.comparison_sha256),(a.old_analysis,a.old_sha256)):
        raw=path.read_bytes()
        if hashlib.sha256(raw).hexdigest().upper()!=h.upper():raise ValueError('Input identity')
        data.append(json.loads(raw))
    comparison,full=data;output=a.output_dir.resolve();base=Path(__file__).resolve().parents[2]/'results/hsi_v2/second_assignment_bank'
    if not output.is_relative_to(base.resolve()) or output.exists():raise ValueError('New bounded output directory')
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    matplotlib.rcParams.update({'font.family':'DejaVu Sans','font.size':10,'svg.hashsalt':'B6cg-20261103'})
    fig,axes=plt.subplots(2,3,figsize=(13,8),sharex=True,sharey=True)
    selected=[i for i,b in enumerate(comparison['blocks']) if b['coverage']['old']]
    if len(selected)!=6:raise ValueError('Six original occupied blocks')
    for ax,i in zip(axes.flat,selected):
        c=comparison['blocks'][i]['coverage']
        series=[full['blocks'][i],comparison['old_retained_analysis']['blocks'][i],comparison['new_retained_analysis']['blocks'][i]]
        for b,color,style,marker,label in zip(series,('#888888','#0072B2','#D55E00'),(':','-','--'),('.','o','s'),
                ('Banc antic: suport complet','Banc antic: suport compartit','Banc nou: suport compartit')):
            if b['status']=='complete':ax.plot([22,23,24],[float(exact(b['by_depth'][d]['modes']['equal']['mean_q'])) for d in DEPTHS],color=color,ls=style,marker=marker,lw=1.8,ms=5,label=label)
        region={'copy1':'còpia 1','copy2':'còpia 2','outside-two-direct-copies':'fora de les dues còpies'}[c['region']]
        ax.set_title(f"Q{c['quarter']} · {region}\n{c['retained']}/{c['old']} inventaris antics retinguts",fontsize=11)
        if not c['retained']:ax.text(.5,.25,'Sense suport compartit',ha='center',transform=ax.transAxes)
        ax.axhline(.5,color='#777777',ls=(0,(3,4)),lw=.9);ax.set_ylim(-.02,1.02);ax.set_xticks([22,23,24],['B22','B23','B24']);ax.grid(axis='y',alpha=.18);ax.spines[['top','right']].set_visible(False)
    for ax in axes[:,0]:ax.set_ylabel('Fracció alineada mitjana, q')
    fig.suptitle('B6cg · Segona selecció, mateixos inventaris entre bancs',fontsize=16,y=.97)
    fig.text(.5,.925,'Pes igual per inventari. Mateixes fonts; selector nou fixat abans dels resultats.',ha='center')
    legend={}
    for ax in axes.flat:
        handles,labels=ax.get_legend_handles_labels();legend.update(zip(labels,handles))
    fig.legend(legend.values(),legend.keys(),loc='lower center',bbox_to_anchor=(.5,.065),ncol=3,frameon=False)
    fig.text(.5,.035,'q = 1/2: referència uniforme de dues assignacions. Còpies i repeticions explícites; cap independència històrica.',ha='center',fontsize=9)
    fig.text(.5,.014,'Les altres dues ponderacions i els dotze blocs, inclosos els buits, es conserven al readout.',ha='center',fontsize=9)
    fig.subplots_adjust(left=.075,right=.98,top=.855,bottom=.16,hspace=.38,wspace=.16);output.mkdir(parents=True)
    fig.savefig(output/'second_assignment_bank.png',dpi=180,metadata={'Software':'B6cg deterministic matplotlib figure'})
    fig.savefig(output/'second_assignment_bank.svg',metadata={'Date':None,'Creator':'B6cg deterministic matplotlib figure'});plt.close(fig)
    print(output,flush=True)


if __name__=='__main__':main()
