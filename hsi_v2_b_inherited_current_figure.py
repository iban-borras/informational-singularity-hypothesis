"""Draw the complete B6aj factorial at common K and at stopping, and all-prefix contrasts."""
import argparse
from pathlib import Path
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

from hsi_v2_b_inherited_current_readout import read, require, sha


def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--input',type=Path,required=True)
    p.add_argument('--input-sha256',required=True);p.add_argument('--output-dir',type=Path,required=True);a=p.parse_args()
    require(sha(a.input)==a.input_sha256.upper(),'Figure source identity')
    data=read(a.input);require(data['scientific_status']=='completed-descriptive','Complete factorial required')
    a.output_dir.mkdir(parents=True,exist_ok=True)
    targets=[a.output_dir/'policy_factorial.png',a.output_dir/'prefix_contrasts.png']
    require(not any(t.exists() for t in targets),'Preserve previous figures')
    subjects=['A_rotate','A_reverse','B_rotate','B_reverse']
    labels=['A · gir','A · inversió','B · gir','B · inversió']; k=data['common_k']
    indexed={(r['subject'],r['k']):r for r in data['rows']}
    fig,axes=plt.subplots(2,4,figsize=(13.5,7),sharey='row',layout='constrained')
    for column,(subject,label) in enumerate(zip(subjects,labels)):
        for axis,horizon in zip(axes[:,column],(k,'stopped')):
            row=indexed[subject,horizon]
            for inherited,color,style,legend in [('O','#146a9d','-','B23 heretada amb H'),
                                                 ('S','#b4551b','--','B23 heretada amb M+512')]:
                ys=[row['cells'][inherited+current]['effect']['decimal']*1e6 for current in ('O','S')]
                axis.plot([0,1],ys,marker='o',color=color,linestyle=style,linewidth=2,label=legend)
            axis.axhline(0,color='#666666',linewidth=.8);axis.grid(axis='y',alpha=.2)
            axis.set_xticks([0,1],['H','M+512']);axis.set_xlim(-.12,1.12)
            title=f'{label} · {k} passades' if horizon==k else f'{label} · fins a l’aturada'
            axis.set_title(title,fontsize=11)
            if column==0:axis.set_ylabel('Resposta al control ΔG × 10⁶')
            if horizon=='stopped':axis.set_xlabel('Partició aplicada a B24')
    handles,legends=axes[0,0].get_legend_handles_labels()
    fig.legend(handles,legends,loc='outside upper right',frameon=False)
    fig.suptitle('B6aj · Context heretat i partició actual',fontsize=16)
    fig.text(.5,-.035,'Cada punt usa la referència amb la mateixa història i partició actual.\n'
             'Les línies mantenen fixa la predecessora de cada control i de la seua referència. Escala comuna dins de cada fila.\n'
             'Contrastos finits sobre una font ancestral; massa de bits ≠ informació independent.',ha='center',va='top',fontsize=9)
    fig.savefig(targets[0],dpi=160,bbox_inches='tight');plt.close(fig)
    fig,axes=plt.subplots(1,4,figsize=(14,4.8),sharey=True,layout='constrained')
    specifications=[('inherited_O','#146a9d','-','Context heretat, actual H'),
                    ('current_O','#b4551b','--','Partició actual, herència H'),
                    ('interaction','#735098',':','Interacció')]
    for axis,subject,label in zip(axes,subjects,labels):
        rows=[indexed[subject,j] for j in range(1,k+1)]
        for name,color,style,legend in specifications:
            axis.plot(range(1,k+1),[r['contrasts'][name]['decimal']*1e6 for r in rows],
                      color=color,linestyle=style,linewidth=2,label=legend)
        axis.axhline(0,color='#666666',linewidth=.8);axis.grid(axis='y',alpha=.2)
        axis.set_title(label);axis.set_xlabel('Passades acumulades k');axis.set_xlim(1,k)
    axes[0].set_ylabel('Contrast × 10⁶')
    handles,legends=axes[0].get_legend_handles_labels()
    fig.legend(handles,legends,loc='upper center',bbox_to_anchor=(.5,-.03),ncol=3,frameon=False)
    fig.suptitle('Descomposició exacta del contrast diagonal en tots els prefixos comuns',fontsize=14)
    fig.text(.5,-.14,'Diagonal = context heretat amb H + partició actual amb herència H + interacció.\n'
             'Descomposició referida a H, no atribució percentual única. Tots els prefixos provenen de les mateixes corbes.',
             ha='center',va='top',fontsize=9)
    fig.savefig(targets[1],dpi=160,bbox_inches='tight');plt.close(fig)
    print('\n'.join(str(t) for t in targets))


if __name__=='__main__':main()
