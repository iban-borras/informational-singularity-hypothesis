"""B6bs: one spatially balanced compatible cohort and five fixed permutations."""
from collections import Counter,defaultdict
from fractions import Fraction
import hashlib
from . import historical_weight_exchange as prior

vectors,joint,codec=prior.vectors,prior.joint,prior.codec
require,Limit=prior.require,prior.Limit
KEY=prior.KEY
PER_QUARTER=4
PARENT_CAP=65536
LABELS=('minimum','maximum','cycle1','cycle5','reverse')


def select(g,planning,total,guard=lambda:None,notify=lambda done:None):
    candidates=[r for r in vectors.pool(planning) if r['rank']==2];size=g.summaries[g.root].chars
    literals=vectors.prior.prior.Literals(g,guard);ctx=vectors.Context(g,total,guard)
    banks=defaultdict(list);records=[];reasons=Counter()
    for i,row in enumerate(candidates):
        guard();word=literals.get(row);f=vectors.features(word,row,guard)
        if len(g.nodes)>8000000:raise Limit('Selection query graph node ceiling')
        item=dict(candidate_index=i,source=row,features=f,quarter=min(3,4*row['start']//size))
        reason=f.get('reason')
        if f['eligible']:
            c=ctx.reach(row);item['context']=c;reason=c['reason']
            if c['eligible'] and c['stop_parent']['stop']-c['stop_parent']['start']>PARENT_CAP:reason='cohort-parent-cap'
            elif c['eligible'] and (4*c['stop_parent']['start']//size!=item['quarter'] or 4*(c['stop_parent']['stop']-1)//size!=item['quarter']):reason='parent-crosses-quarter'
            elif c['eligible']:
                key=(f['bottom'],c['termination'],f['children'],f['child_ones']);banks[key].append(item);reason='eligible'
        item['admission_reason']=reason;records.append(item);reasons[reason]+=1;notify(i+1)
    classes=[];chosen=None;chosen_key=None
    for key,rows in sorted(banks.items()):
        selected=[];counts=[]
        for quarter in range(4):
            part=sorted((r for r in rows if r['quarter']==quarter),key=lambda r:hashlib.sha256(f'B6bs-v1:{r["source"]["start"]}'.encode('ascii')).digest())
            unique={}
            for row in part:
                p=row['context']['stop_parent'];unique.setdefault((p['start'],p['stop']),row)
            counts.append(len(unique));selected.extend(list(unique.values())[:PER_QUARTER])
        admitted=all(n>=PER_QUARTER for n in counts);classes.append(dict(key=list(key),distinct_parents_by_quarter=counts,balanced_cohort_available=admitted))
        if admitted and chosen is None:chosen=sorted(selected,key=lambda r:r['source']['start']);chosen_key=list(key)
    status='bounded-no-cohort';cohort=[]
    if chosen:
        for i,row in enumerate(chosen):cohort.append(dict(row,id=f's{i:02d}',word=literals.get(row['source'])))
        require(all(a['source']['stop']<=b['source']['start'] for a,b in zip(cohort,cohort[1:])),'Disjoint same-rank targets')
        status='ready' if len({r['features']['W'] for r in cohort})>1 and len({r['context']['reach'] for r in cohort})>1 else 'degenerate-cohort'
    return dict(status=status,cohort=cohort,selected_class=chosen_key,classes=classes,candidates=candidates,records=records,
        coverage=dict(saved_rank2_candidates=len(candidates),processed=len(records),remaining=0,reasons=dict(reasons),
            selected=len(cohort),required_per_quarter=PER_QUARTER,population_census=False,random_sample=False),
        literal_search_bytes=literals.bytes,directed_queries=ctx.calls)


def assignments(cohort):
    n=len(cohort);dest=sorted(range(n),key=lambda i:(cohort[i]['context']['reach'],i))
    plans={}
    for label,sign in [('minimum',-1),('maximum',1)]:
        source=sorted(range(n),key=lambda i:(sign*cohort[i]['features']['W'],i));p=[None]*n
        for d,s in zip(dest,source):p[d]=s
        plans[label]=p
    plans.update(cycle1=[(i-1)%n for i in range(n)],cycle5=[(i-5)%n for i in range(n)],reverse=list(reversed(range(n))))
    return plans


def metrics(cohort):
    rows=[dict(rank=r['features']['rank'],bottom=r['features']['bottom'],reach=r['context']['reach'],
        termination=r['context']['termination'],L=1,W=r['features']['W'],Z=r['features']['Z']) for r in cohort]
    s=joint.stats(rows);w,u=s['mean_R_W'],s['mean_R']
    gap=Fraction(w['numerator'],w['denominator'])-Fraction(u['numerator'],u['denominator'])
    return dict(**s,sum_WR=sum(r['W']*r['reach'] for r in rows),sum_ZR=sum(r['Z']*r['reach'] for r in rows),
        gap_W=joint.ratio(gap.numerator,gap.denominator))


def predictions(cohort,plans):
    base=metrics(cohort);out={}
    for label,p in plans.items():
        require(sorted(p)==list(range(len(cohort))),'Complete vector assignment')
        assigned=[dict(r,features=dict(r['features'],W=cohort[p[i]]['features']['W'],Z=cohort[p[i]]['features']['Z'])) for i,r in enumerate(cohort)]
        m=metrics(assigned)
        out[label]=dict(assignment=p,cohort=m,delta_sum_WR=m['sum_WR']-base['sum_WR'],delta_sum_ZR=m['sum_ZR']-base['sum_ZR'],
            assigned_slots=sum(i!=s for i,s in enumerate(p)),content_changed_slots=sum([g['sha256'] for g in cohort[i]['features']['gaps']]!=[g['sha256'] for g in cohort[s]['features']['gaps']] for i,s in enumerate(p)),
            transported_bits=sum(cohort[s]['features']['direct_bits'] for i,s in enumerate(p) if i!=s))
    return dict(reference=base,controls=out,extrema_are_algebraic_not_surprising=True,p_value=False)


def layout(cohort,p,size):
    require(sorted(p)==list(range(len(cohort))),'Permutation of every cohort vector');edits=[]
    for i,row in enumerate(cohort):
        dest=row['features']['gaps'];src=cohort[p[i]]['features']['gaps'];require(len(dest)==len(src),'Equal d+1')
        for k,(x,y) in enumerate(zip(dest,src)):edits.append(dict(slot=i,gap=k,destination=[x['start'],x['stop']],source=[y['start'],y['stop']]))
    edits.sort(key=lambda e:e['destination']);segments=[];cursor=pos=0
    def take(a,b):
        nonlocal pos
        require(0<=a<=b<=size,'Source bounds')
        if a<b:segments.append(dict(source=[a,b],output=[pos,pos+b-a]));pos+=b-a
    for e in edits:
        a,b=e['destination'];require(cursor<=a<=b<=size,'Disjoint gap sites');take(cursor,a);take(*e['source']);cursor=b
    take(cursor,size);require(pos==size,'Full length conserved')
    return dict(assignment=p,edits=edits,segments=segments)


def intervene(g,cohort,p,guard=lambda:None):
    old=g.root;plan=layout(cohort,p,g.summaries[old].chars)
    root=g.join([g.sub(old,*s['source']) for s in plan['segments']]);guard()
    require(len(g.nodes)<=8000000 and g.summaries[old]==g.summaries[root],'Construction ceiling and original full summary')
    return g.encode(128<<20,root),plan


def relocate(g,cohort,plan,total,guard=lambda:None):
    ctx=vectors.Context(g,total,guard);out=[]
    def interval(a,b):return prior.whole.mapped(a,plan['segments']),prior.whole.mapped(b-1,plan['segments'])+1
    for item in cohort:
        old=item['source'];a,b=interval(old['start'],old['stop']);s=g.summaries[g.sub(g.root,a,b)]
        row=dict(start=a,stop=b,chars=s.chars,bits=s.bits,ones=s.ones,rank=old['rank'],value=old['value'],
            ancestors=[[*interval(x,y),r] for x,y,r in old['ancestors']],boundary=old['boundary'])
        word=vectors.prior.prior.model_text(g,g.sub(g.root,a,b),ceiling=16384);f=vectors.features(word,row,guard)
        require(f['eligible'],'Treated cohort target eligible')
        out.append(dict(id=item['id'],quarter=item['quarter'],source=row,word=word,features=f,context=ctx.reach(row)))
    return out


def certify(g,cohort,total,guard=lambda:None,treated=False):
    import hsi_v2_b_maximum_chains_readout as replay
    q=vectors.Context(g,total,guard);out=[];byte_count=calls=0
    for item in cohort:
        guard()
        if len(g.nodes)>8000000:raise Limit('Certificate query graph node ceiling')
        row=item['source'];ctx=q.reach(row);require(ctx==item['context'] and ctx['eligible'],'Original global internal context')
        p=ctx['stop_parent'];text=vectors.prior.prior.model_text(g,g.sub(g.root,p['start'],p['stop']),ceiling=1<<20)
        byte_count+=len(text)
        if byte_count>4<<20:raise Limit('Cohort literal certificate ceiling')
        profile,tree,c=replay.reconstruct(text,guard=guard);calls+=profile['probe'];offset=row['start']-p['start'];root=tree[offset]
        require(root['stop']==row['stop']-p['start'],'Exact target endpoints')
        node=next(n for n in c['nodes'] if n['start']==offset);path=next(v for v in c['paths'] if v['id']==node['chain'])
        children=[tree[k] for k in root['children']];starts=[offset+1]+[v['stop'] for v in children];ends=[v['start'] for v in children]+[root['stop']-1]
        gaps=[vectors.gap(text,a,b,p['start']) for a,b in zip(starts,ends)];blocks=[text[a:b] for a,b in zip(starts,ends)]
        word=text[offset:root['stop']]
        f=dict(eligible=True,rank=root['rank'],bottom=path['bottom_rank'],children=len(children),child_ones=sum(v['value'] for v in children),
            W=root['W'],Z=root['Z'],value=root['value'],direct_bits=sum(map(len,blocks)),direct_ones=sum(v.count('1') for v in blocks),gaps=gaps,source_sha256=vectors.prior.digest(word))
        require(word==item['word'] and f==item['features'],'Every independent literal cohort feature')
        require(f['value']==0 and f['child_ones']<f['children'] and node['remaining_edges']==ctx['reach'] and path['termination']==ctx['termination'],'Neutral child and literal global reach')
        out.append(dict(id=item['id'],quarter=item['quarter'],features=f,reach=node['remaining_edges'],termination=path['termination'],blocks=blocks,
            context_chars=len(text),context_sha256=vectors.prior.digest(text),stop_parent=p,literal_profile=profile))
    require(len({(s['features']['rank'],s['features']['bottom'],s['termination'],s['features']['children'],s['features']['child_ones']) for s in out})==1,'One compatible class')
    return dict(status='certified-treated-cohort' if treated else 'certified-original-cohort',slots=out,literal_context_bytes=byte_count,literal_P_calls=calls,
        historical_exchange_executed=treated,unique_target_words=len({s['features']['source_sha256'] for s in out}),unique_parent_words=len({s['context_sha256'] for s in out}),
        source_interval_queries=[dict(start=a,stop=b,summary=s) for (a,b),s in sorted(q.records.items())])


def independent(raw,treated,cohort,p,plan,guard=lambda:None):
    exact=prior.whole.exact;arena=exact.Arena(guard,limit=8000000)
    _,old,oi=prior.whole.binary(raw,arena,128<<20);_,new,ni=prior.whole.binary(treated,arena,128<<20)
    before,after=old[oi],new[ni];size=arena.sums[before][exact.N];assigned={}
    require(sorted(p)==list(range(len(cohort))) and plan['assignment']==p,'Independent complete assignment')
    for i,slot in enumerate(cohort):
        dest=slot['features']['gaps'];src=cohort[p[i]]['features']['gaps'];require(len(dest)==len(src),'Independent vector arity')
        for k,(x,y) in enumerate(zip(dest,src)):
            site=x['start'],x['stop'];require(site not in assigned,'Unique gap site');assigned[site]=((y['start'],y['stop']),i,k)
            s=arena.sums[arena.sub(before,*site)];require(s[exact.N]==s[exact.B]==x['bits'] and s[exact.O]==x['ones'],'Only certified bits reassigned')
    wanted=[];cursor=0;edits=[]
    for (a,b),(src,i,k) in sorted(assigned.items()):
        require(cursor<=a<=b<=size,'Ordered disjoint sites');wanted.extend(((cursor,a),src));cursor=b
        edits.append(dict(slot=i,gap=k,destination=[a,b],source=list(src)))
    wanted.append((cursor,size));wanted=[v for v in wanted if v[0]<v[1]]
    require(plan['edits']==edits and [tuple(s['source']) for s in plan['segments']]==wanted,'Independent exact permutation plan')
    position=0
    for row,(a,b) in zip(plan['segments'],wanted):
        require(row['output']==[position,position+b-a],'Output cover');arena.equal(arena.sub(before,a,b),arena.sub(after,position,position+b-a));position+=b-a
    cover=sorted(wanted);require(cover[0][0]==0 and cover[-1][1]==size and all(a[1]==b[0] for a,b in zip(cover,cover[1:])),'Full original coverage once')
    require(position==size and arena.sums[before]==arena.sums[after],'Independent full summary')
    return dict(status='verified-exact-cohort-permutation',segments=len(wanted),gap_sites=len(assigned),arena_nodes=len(arena.nodes),parenthesis_order_preserved=True)


def outcome(cohort,after,p,baseline,treated,prediction,reference_profile,treated_profile):
    keys=lambda rows:{tuple(r[k] for k in KEY):r for r in rows};a,b=keys(baseline),keys(treated)
    expected=Counter();changes=[]
    for i,row in enumerate(cohort):
        f=row['features'];ctx=row['context'];key=(f['bottom'],f['rank'],ctx['reach'],ctx['termination'])
        for name in ('W','Z'):expected[key,name]+=cohort[p[i]]['features'][name]-f[name]
    for key in sorted(set(a)|set(b)):
        d={k:b.get(key,{}).get(k,0)-a.get(key,{}).get(k,0) for k in ('L','W','Z')}
        if any(d.values()):changes.append(dict(zip(KEY,key),**d))
    observed={(tuple(r[k] for k in KEY),name):r[name] for r in changes for name in ('L','W','Z') if r[name]}
    m=metrics(after);base=metrics(cohort)
    dw=sum(r['reach']*r['W'] for r in treated)-sum(r['reach']*r['W'] for r in baseline)
    dz=sum(r['reach']*r['Z'] for r in treated)-sum(r['reach']*r['Z'] for r in baseline)
    flags=dict(all_joint_changes_expected=observed=={k:v for k,v in expected.items() if v},unweighted_cells_fixed=set(a)==set(b) and all(a[k]['L']==b[k]['L'] for k in a),
        full_profiles_identical=reference_profile==treated_profile,cohort_prediction=m==prediction['cohort'],weighted_numerators=dw==prediction['delta_sum_WR'] and dz==prediction['delta_sum_ZR'])
    for i,row in enumerate(after):
        flags[row['id']]=all(row['features'][k]==cohort[i]['features'][k] for k in ('rank','bottom','children','child_ones','value')) and row['context']['reach']==cohort[i]['context']['reach'] and row['context']['termination']==cohort[i]['context']['termination'] and all(row['features'][k]==cohort[p[i]]['features'][k] for k in ('W','Z'))
    domain=lambda rows:[r for r in rows if r['rank']==2 and r['termination'] in joint.INTERNAL]
    return dict(verdict='prediction-matched' if all(flags.values()) else 'prediction-refuted',checks=flags,cohort_before=base,cohort_after=m,
        quarters_before={str(q):metrics([r for r in cohort if r['quarter']==q]) for q in range(4)},quarters_after={str(q):metrics([r for r in after if r['quarter']==q]) for q in range(4)},
        joint_cell_changes=changes,delta_sum_WR=dw,delta_sum_ZR=dz,population_before=joint.stats(domain(baseline)),population_after=joint.stats(domain(treated)))
