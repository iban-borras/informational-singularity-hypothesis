"""B6ar: ordered one-pass ancestry of historical removed prefixes."""
from . import certified_trim as prior

trace=prior.trace
FIELDS=trace.FIELDS
CONTROLS=prior.CONTROLS
KINDS=('overlap','outside','mixed')
require=trace.require


def zero():return dict.fromkeys(FIELDS,0)


def classify(e,root,a,p,b,node,drop):
    """Source support is ordered; at most one simultaneous leaf crosses p."""
    require(a<p<b and 0<=drop<=e.summary(node).chars,'Ancestry domain')
    left=e.summary(e.sub(root,a,p));right=e.summary(e.sub(root,p,b))
    seam=prior.seam(e,root,a,p,b);cross=seam['crosses']
    support=[p-left.tail-1,p+right.head+1] if cross else None
    anchor=support[0] if cross else p
    q=e.summary(e.prune(e.sub(root,a,anchor))).chars;w=int(cross)
    require(0<=q<=q+w<=e.summary(node).chars,'Ordered image bounds')
    leaf=None
    if cross:
        require(a<=support[0]<p<support[1]<=b,'Crossing support bounds')
        source=e.sub(root,*support);s=e.summary(source)
        require(s.first=='(' and s.last==')' and s.chars==s.bits+2 and s.bits>0,'Single nonempty crossing leaf')
        value=int(s.ones==s.bits)
        require(e.text(e.sub(node,q,q+1),1)==str(value),'Crossing leaf image')
        leaf=dict(counts=e.counts(source),value=value)
    x=min(drop,q);y=min(drop,q+w)
    intervals=dict(overlap=[0,x],mixed=[x,y],outside=[y,drop])
    categories={k:e.counts(e.sub(node,*intervals[k])) for k in KINDS}
    require(all(sum(categories[k][f] for k in KINDS)==e.counts(e.sub(node,0,drop))[f] for f in FIELDS),'Removed partition')
    return dict(point=p,seam=seam,support=support,leaf=leaf,pruned_offset=q,
        intervals=intervals,categories=categories)


def census(e,root,saved,certified,guard=lambda:None,notify=lambda *a:None):
    schedule=saved['dispatch'];o=schedule['geometry'][2]
    require(0<o<=10000 and e.counts(root)==saved['input'] and schedule['input_chars']==e.summary(root).chars,'Fixed input domain')
    require(certified['dispatch']==schedule and certified['input']==saved['input'],'B6aq cell binding')
    require(len(saved['chunks'])==len(schedule['inner'])==len(certified['rows']),'Complete chunk coverage')
    rows=[];parts=[];prev=None;totals={k:zero() for k in KINDS};subset=zero();eligible=trimmed=crossings=removed_mixed=0
    for i,((a,b,nonfirst),old,aq) in enumerate(zip(schedule['inner'],saved['chunks'],certified['rows'])):
        guard();require(old['id']==aq['id']==i and old['input_chars']+[old['nonfirst']]==[a,b,nonfirst],'Chunk identity')
        source=e.sub(root,a,b);node=e.prune(source);n=e.summary(node).chars
        drop=o if nonfirst and n>o else 0
        removed=e.counts(e.sub(node,0,drop));retained=e.sub(node,drop,n)
        require(e.counts(source)==old['input'] and e.counts(node)==old['pruned'] and removed==old['removed'] and e.counts(retained)==old['retained'],'Historical chunk replay')
        proof=None;cats={k:zero() for k in KINDS}
        if nonfirst:
            require(prev is not None and prev[0]<=a<prev[1]<b and prev[1]-a==o,'Exact overlap')
            proof=classify(e,root,a,prev[1],b,node,drop);cats=proof['categories']
            require(proof['seam']==aq['proof']['right_seam'],'B6aq seam binding')
            crossings+=int(proof['support'] is not None)
        require(drop==aq['old_drop'],'Historical B6aq trim')
        if aq['eligible']:
            require(proof is not None and proof['support'] is None and proof['pruned_offset']==aq['new_drop'] and cats['outside']==aq['restored'],'B6aq certified subset')
            eligible+=1
            for f in FIELDS:subset[f]+=cats['outside'][f]
        trimmed+=int(drop>0);removed_mixed+=cats['mixed']['chars']
        for k in KINDS:
            for f in FIELDS:totals[k][f]+=cats[k][f]
        rows.append(dict(id=i,input_chars=[a,b],nonfirst=nonfirst,drop=drop,proof=proof,categories=cats,was_b6aq_eligible=aq['eligible']))
        parts.append(retained);prev=(a,b)
        if (i+1)%64==0 or i+1==len(schedule['inner']):notify(i+1,len(schedule['inner']))
    output=e.counts(e.store.join(parts))
    require(output==saved['output'] and subset==certified['restored'] and eligible==certified['eligible_unions'],'Whole historical/subset binding')
    require(all(sum(totals[k][f] for k in KINDS)==saved['removed'][f] for f in FIELDS),'Full ancestry coverage')
    adjusted={f:output[f]+totals['outside'][f] for f in FIELDS}
    return dict(input=saved['input'],dispatch=schedule,historical_output=output,removed=saved['removed'],categories=totals,
        outside_restored_counts=adjusted,trimmed_unions=trimmed,crossing_unions=crossings,removed_mixed_tokens=removed_mixed,
        classified_removed_chars=sum(totals[k]['chars'] for k in KINDS),b6aq_eligible_unions=eligible,b6aq_restored_subset=subset,rows=rows)


def factorial(reports):
    require(set(reports)=={'00','01','10','11'},'Complete factorial')
    require(reports['00']['input']==reports['01']['input']==reports['10']['input']==reports['11']['input'],'Equal input counts')
    require(reports['00']['dispatch']==reports['10']['dispatch'] and reports['01']['dispatch']==reports['11']['dispatch'],'Exact crossed plans')
    links=dict(plan_on_reference=('00','01'),plan_on_control=('10','11'),input_on_reference_plan=('00','10'),input_on_control_plan=('01','11'),factual=('00','11'))
    parts=('historical_output','outside_restored_counts','overlap','outside','mixed')
    def get(r,part):return r['categories'][part] if part in KINDS else r[part]
    effects={};envelopes={}
    for name,(a,b) in links.items():
        effects[name]={part:{f:get(reports[b],part)[f]-get(reports[a],part)[f] for f in FIELDS} for part in parts}
        d=effects[name]['outside_restored_counts']['bits']
        envelopes[name]=[d-reports[a]['categories']['mixed']['bits'],d+reports[b]['categories']['mixed']['bits']]
    interaction={part:{f:get(reports['11'],part)[f]-get(reports['10'],part)[f]-get(reports['01'],part)[f]+get(reports['00'],part)[f] for f in FIELDS} for part in parts}
    return dict(effects=effects,mixed_treatment_envelopes=envelopes,interaction=interaction)


def score(rows):
    require(len(rows)==8 and {(r['control'],r['policy']) for r in rows}=={(c,p) for c in CONTROLS for p in ('original','shifted')},'Fixed cohort')
    checks=[]
    for r in rows:
        if r['label'] not in ('d05_original','d09_original'):continue
        for name in ('plan_on_reference','plan_on_control'):
            e=r['effects'][name];old=e['historical_output']['bits'];new=e['outside_restored_counts']['bits'];lo,hi=r['mixed_treatment_envelopes'][name]
            require(old>0 and lo<=new<=hi,'Event/envelope domain')
            nearest=0 if lo<=0<=hi else min(abs(lo),abs(hi))
            checks.append(dict(label=r['label'],path=name,historical_bits=old,outside_restored_bits=new,mixed_envelope=[lo,hi],
                attenuation_80pct=5*abs(new)<=old,all_mixed_choices_attenuate=5*max(abs(lo),abs(hi))<=old,no_mixed_choice_attenuates=5*nearest>old))
    return dict(event_checks=checks,all_four_attenuate=all(c['attenuation_80pct'] for c in checks),
        all_four_robust_to_mixed_treatment=all(c['all_mixed_choices_attenuate'] for c in checks),
        interpretation='Count-only outside restoration; mixed envelope does not bound global deduplication or other fragmentation effects')
