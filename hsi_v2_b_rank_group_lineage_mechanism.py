"""B6ay post-run arithmetic deduction and figure from frozen interval certificates."""
import json

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

import hsi_v2_b_rank_group_lineage as p


def main():
    run=p.BASE/'F2_F3_F4_one_group_20261101';out=p.BASE/'readout_20261101/mechanism'
    out.mkdir(exist_ok=False)
    def read(f):return json.loads(f.read_text(encoding='utf-8'))
    c=read(run/'certificate.json');h=read(run/'F2_F3_H.json');a,b=c['target_F3']
    back=c['backward'];gaps=[]
    for left,right in zip(back,back[1:]):
        before,after=h['chunks'][left['chunk']],h['chunks'][right['chunk']]
        assert right['chunk']==left['chunk']+1 and after['drop']==10000
        assert left['source'][1]==before['input'][1] and before['input'][1]-after['input'][0]==10000
        assert right['local_support']['output'][0]==after['drop']
        x,y=left['source'][1],right['source'][0]
        assert x<y
        gaps.append(dict(start=x,stop=y,chars=y-x,next_chunk=right['chunk'],
                         discarded_output_prefix=after['drop'],input_overlap=10000,
                         trimmed_input_prefix_chars=y-after['input'][0]))
    ancestor=c['ancestor_pair'];hull=ancestor['stop']-ancestor['start']
    assert sum(r['chars'] for r in gaps)+c['backward_unique_input_chars']==hull
    assert ancestor['open_symbol']=='(' and ancestor['close_symbol']==')' and not ancestor['matched']
    # P consumes balanced leaves, hence preserves signed parenthesis balance.
    # The concatenated complete preimages have the balance of the matched F3 target (0).
    # The difference between the enclosing source hull and these preimages is precisely the gaps.
    gap_net_open=ancestor['interior_delta']
    retained=[r for r in c['forward'] if r['retained']]
    image=p.study.merge([r['output'] for r in retained])
    descendant=[r for r in c['descendant_pairs'] if r['matched']]
    assert len(descendant)==1 and image==[[descendant[0]['start'],descendant[0]['stop']]]
    surv=c['survival'];mass=surv['occurrence_accounting']['retained']
    assert mass['mixed_output_chars']==0
    assert mass['query_copied_chars']+mass['query_collapsed_chars']+surv['unique_lost_origin_counts']['chars']==b-a
    and_outputs=mass['output_chars']-mass['query_copied_chars']
    deduction=dict(status='saved-record-deduction',incoming_gaps=gaps,source_endpoint_hull_chars=hull,
        excluded_gap_chars=sum(r['chars'] for r in gaps),excluded_gaps_net_open_parentheses=gap_net_open,
        balance_proof='P preserves signed parenthesis balance; the matched F3 target and concatenated full preimages have balance 0; original endpoint hull has balance +3; their three missing intervals therefore have combined balance +3.',
        individual_gap_balances_measured=False,removed_open_parentheses_count_claimed=False,
        incoming_AND_outputs=c['backward_totals']['L'],incoming_copied_output_chars=c['backward_totals']['copied_input_chars'],
        forward_group_exactly_equals_retained_query_image=True,forward_AND_outputs=and_outputs,
        forward_copied_output_chars=mass['query_copied_chars'],forward_AND_parent_chars=mass['query_collapsed_chars'],
        forward_unique_lost_chars=surv['unique_lost_origin_counts']['chars'],counterfactual_executed=False,
        new_source_decoding=False,new_H_or_P_execution=False)
    with (out/'accounting.json').open('x',encoding='utf-8') as f:json.dump(deduction,f,indent=2);f.write('\n')
    fig=plt.figure(figsize=(12,7));grid=fig.add_gridspec(2,1,height_ratios=[1,1.5]);ax=fig.add_subplot(grid[0]);bx=fig.add_subplot(grid[1]);ax.axis('off')
    cards=[('H² · antecedents','Els extrems encara no formen\nun grup complet\nBalanç interior: +3'),
           ('H³ · grup seleccionat','Rang 32\n680.342.798 caràcters\nBalanç interior: 0'),
           ('H⁴ · descendent certificat','Rang 31\n294.225.478 caràcters\nEls dos extrems es conserven')]
    for x,(title,body) in zip((.15,.50,.85),cards):
        ax.text(x,.7,title,ha='center',va='center',fontsize=12,fontweight='bold',transform=ax.transAxes)
        ax.text(x,.38,body,ha='center',va='center',fontsize=11,transform=ax.transAxes,
                bbox=dict(boxstyle='round,pad=.65',facecolor='#eef3f6',edgecolor='#9daeb8'))
    for x,y in ((.29,.36),(.64,.71)):ax.annotate('',xy=(y,.4),xytext=(x,.4),xycoords='axes fraction',arrowprops=dict(arrowstyle='->',lw=2,color='#405a6a'))
    ax.text(.5,-.05,'Entrada H²→H³: tres buits interns, 37.434 caràcters; saldo conjunt eliminat de +3 obertures.',ha='center',transform=ax.transAxes,fontsize=10)
    copied=mass['query_copied_chars']/1e6;parents=mass['query_collapsed_chars']/1e6;lost=surv['unique_lost_origin_counts']['chars']/1e6
    bx.barh(1,copied,color='#3976a8',label='Caràcters copiats literalment')
    bx.barh(1,parents,left=copied,color='#d49b3c',label='Caràcters consumits dins d’AND conservats')
    bx.barh(1,lost,left=copied+parents,color='#bb3c44',label='Origen perdut en totes les còpies')
    bx.barh(0,copied,color='#3976a8')
    bx.barh(0,and_outputs/1e6,left=copied,color='#6b5694',label='Nous símbols AND conservats')
    bx.text(copied/2,1,'290.822.744\ncopiats',ha='center',va='center',color='white',fontsize=10)
    bx.text(copied+parents/2,1,'389.493.894\nconsumits en AND',ha='center',va='center',fontsize=10)
    bx.text(copied/2,0,'290.822.744 copiats',ha='center',va='center',color='white',fontsize=10)
    bx.annotate('26.160 perduts',xy=(copied+parents,1),xytext=(560,1.65),arrowprops=dict(arrowstyle='->'),fontsize=10)
    bx.annotate('3.402.734 AND',xy=(copied+and_outputs/2e6,0),xytext=(355,-.15),arrowprops=dict(arrowstyle='->'),fontsize=10)
    bx.set_yticks([0,1],['Eixida H⁴','Origen únic H³']);bx.set_xlabel('Milions de caràcters estructurals');bx.set_xlim(0,720);bx.set_ylim(-.7,2)
    bx.set_title('Supervivència del grup H³ → H⁴: origen i eixida tenen denominadors diferents',loc='left',fontsize=11)
    bx.grid(axis='x',alpha=.2);bx.set_axisbelow(True)
    fig.suptitle('B6ay · Formació d’un aparellament i supervivència del grup',fontsize=15)
    fig.text(.5,.025,'Certificat d’un cas històric. Suport d’un AND ≠ còpia literal ni influència causal mínima. No s’ha executat cap contrafactual.',ha='center',fontsize=9)
    fig.tight_layout(rect=(0,.06,1,.95),h_pad=2.5)
    for ext in ('png','svg'):fig.savefig(out/('group_transition.'+ext),dpi=160)
    plt.close(fig)
    with (out/'manifest.json').open('x',encoding='utf-8') as f:
        json.dump(dict(status='completed',generator_sha256=p.sha(p.Path(__file__)),inputs={str(f):p.sha(f) for f in (run/'certificate.json',run/'F2_F3_H.json')},artifacts={f.name:p.sha(f) for f in out.iterdir() if f.is_file()}),f,indent=2);f.write('\n')
    print(json.dumps(deduction,indent=2))


if __name__=='__main__':main()
