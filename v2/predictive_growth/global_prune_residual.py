"""B6as: exact decomposition from saved counts only, no evolution imports."""
from .first_divergence_readout import require,FIELDS

CONTROLS=('d01','d02','d05','d09')
LINKS=dict(plan_on_reference=('00','01'),plan_on_control=('10','11'),
    input_on_reference_plan=('00','10'),input_on_control_plan=('01','11'),factual=('00','11'))
PARTS=('T','A','G','F')


def leaves(before,after):
    for v in (before,after):
        require(all(type(v[f]) is int for f in FIELDS) and 0<=v['ones']<=v['bits']<=v['chars'],'Count domain')
    c=before['chars']-after['chars'];d=before['bits']-after['bits']
    require(c>=d>=0 and (c-d)%2==0,'Global leaf domain')
    require(before['ones']>=after['ones'],'Global AND ones contraction')
    return dict(leaves=(c-d)//2,leaf_bits=(c+d)//2)


def cell(old,ancestry):
    require(old['input']==ancestry['input'] and old['dispatch']==ancestry['dispatch'] and old['output']==ancestry['historical_output'],'Saved cell binding')
    t=old['output'];g=old['whole_prune'];a=ancestry['outside_restored_counts']
    require(all(a[f]==t[f]+ancestry['categories']['outside'][f] for f in FIELDS),'Outside restoration binding')
    return dict(input=old['input'],T=t,A=a,G=g,F={f:a[f]-g[f] for f in FIELDS},anatomy=leaves(old['input'],g))


def factorial(cells,old,ancestry):
    require(set(cells)=={'00','01','10','11'} and old['files']==ancestry['files'],'Factorial/alias binding')
    a,b,c,d=(cells[k] for k in ('00','01','10','11'))
    require(a['input']==b['input']==c['input']==d['input'],'Matched input counts')
    require(a['G']==b['G'] and c['G']==d['G'],'Whole P independent of current plan')
    effects={name:{part:{f:cells[y][part][f]-cells[x][part][f] for f in FIELDS} for part in PARTS} for name,(x,y) in LINKS.items()}
    for name,e in effects.items():
        require(e['T']=={f:old['effects'][name][f]['T'] for f in FIELDS} and e['G']=={f:old['effects'][name][f]['B'] for f in FIELDS},'B6ap decomposition binding')
        require(e['A']==ancestry['effects'][name]['outside_restored_counts'],'B6ar effect binding')
        require(all(e['A'][f]==e['G'][f]+e['F'][f] for f in FIELDS),'Effect decomposition')
    interaction={part:{f:d[part][f]-c[part][f]-b[part][f]+a[part][f] for f in FIELDS} for part in PARTS}
    require(all(v==0 for v in interaction['G'].values()),'Whole P has no current-plan interaction')
    delta={k:c['anatomy'][k]-a['anatomy'][k] for k in ('leaves','leaf_bits')}
    require(effects['factual']['G']['bits']==delta['leaves']-delta['leaf_bits'] and effects['factual']['G']['chars']==-delta['leaves']-delta['leaf_bits'],'Leaf response identity')
    return dict(cells=cells,effects=effects,interaction=interaction,source_leaf_delta=delta)


def sign(n):return (n>0)-(n<0)


def summary(rows):
    require(len(rows)==8 and {(r['control'],r['policy']) for r in rows}=={(c,p) for c in CONTROLS for p in ('original','shifted')},'Fixed cohort')
    sources=[dict(label=r['label'],control=r['control'],policy=r['policy'],global_bits=r['effects']['factual']['G']['bits'],
        global_chars=r['effects']['factual']['G']['chars'],**r['source_leaf_delta']) for r in rows]
    by={r['label']:r for r in sources};pairs=[]
    for c in CONTROLS:
        x,y=(by[c+'_'+p]['global_bits'] for p in ('original','shifted'))
        pairs.append(dict(control=c,original=x,shifted=y,same_nonzero_sign=sign(x)==sign(y)!=0,
            opposite_sign=sign(x)*sign(y)==-1,either_zero=x==0 or y==0))
    contrasts=[]
    for row in rows:
        for name in ('input_on_reference_plan','input_on_control_plan','factual'):
            e=row['effects'][name];a,g,f=(e[k]['bits'] for k in ('A','G','F'))
            category='global_zero' if g==0 else 'adjusted_zero' if a==0 else 'same_nonzero_sign' if sign(a)==sign(g) else 'opposite_sign'
            contrasts.append(dict(label=row['label'],path=name,A=a,G=g,F=f,relation=category,global_strictly_larger=abs(g)>abs(f)))
    fixed=[r for r in contrasts if r['path']!='factual']
    return dict(sources=sources,policy_pairs=pairs,input_contrasts=contrasts,
        nonzero_global_pairs=sum(r['global_bits']!=0 for r in sources),
        fixed_plan_input_contrasts=len(fixed),fixed_plan_same_nonzero_sign=sum(r['relation']=='same_nonzero_sign' for r in fixed),
        fixed_plan_opposite_sign=sum(r['relation']=='opposite_sign' for r in fixed),
        fixed_plan_global_strictly_larger=sum(r['global_strictly_larger'] for r in fixed),
        status='descriptive-retrospective; no scientific pass gate')


def verify(result,old_rows,ar_rows,history,ancestry):
    """Independent arithmetic over raw saved reports and produced records."""
    count=0;prior={r['label']:r for r in old_rows};ar={r['label']:r for r in ar_rows}
    require(len(result['rows'])==8 and {r['label'] for r in result['rows']}==set(prior),'Result cohort')
    for row in result['rows']:
        p=prior[row['label']];q=ar[row['label']];require(row['files']==p['files']==q['files'],'Result file binding')
        for key,name in p['files']['Graph'].items():
            raw=history[name];old=ancestry[name];c=row['cells'][key]
            require(c['input']==raw['input'] and c['T']==raw['output'] and c['G']==raw['whole_prune'] and c['A']==old['outside_restored_counts'],'Raw count binding')
            l,w=c['anatomy']['leaves'],c['anatomy']['leaf_bits']
            require(type(l) is int and type(w) is int and 0<=l<=w,'Anatomy domain')
            require(c['input']['chars']-c['G']['chars']==w+l and c['input']['bits']-c['G']['bits']==w-l,'Literal reduction losses');count+=2
            for f in FIELDS:
                require(c['F'][f]==c['T'][f]+old['categories']['outside'][f]-c['G'][f] and c['A'][f]==c['G'][f]+c['F'][f],'Raw residual balance');count+=2
        cells=row['cells'];require(cells['00']['G']==cells['01']['G'] and cells['10']['G']==cells['11']['G'],'Current-plan invariance')
        for name,(x,y) in LINKS.items():
            for f in FIELDS:
                e=row['effects'][name]
                require(e['T'][f]==p['effects'][name][f]['T'] and e['G'][f]==p['effects'][name][f]['B'] and e['A'][f]==q['effects'][name]['outside_restored_counts'][f],'Prior effects');count+=3
                require(e['F'][f]==cells[y]['F'][f]-cells[x]['F'][f]==e['A'][f]-e['G'][f],'Effect residual');count+=1
        for part in PARTS:
            for f in FIELDS:
                expected=row['effects']['plan_on_control'][part][f]-row['effects']['plan_on_reference'][part][f]
                require(row['interaction'][part][f]==expected,'Interaction');count+=1
        delta=row['source_leaf_delta'];g=row['effects']['factual']['G']
        require(delta['leaves']==cells['10']['anatomy']['leaves']-cells['00']['anatomy']['leaves'] and delta['leaf_bits']==cells['10']['anatomy']['leaf_bits']-cells['00']['anatomy']['leaf_bits'],'Leaf deltas')
        require(delta['leaves']-delta['leaf_bits']==g['bits'] and -delta['leaves']-delta['leaf_bits']==g['chars'],'Delta anatomy');count+=2
    require(result['summary']==summary(result['rows']),'Descriptive summary')
    return count
