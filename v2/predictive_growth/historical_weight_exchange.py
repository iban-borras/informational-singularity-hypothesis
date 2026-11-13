"""B6br: one fixed direct-gap vector exchange, exact words and measured joint cells."""
from collections import Counter
from fractions import Fraction
from . import historical_weight_vectors as vectors, global_pair_interventions as whole

require,Limit=vectors.require,vectors.Limit
codec,joint=whole.codec,vectors.joint
KEY=('bottom','rank','reach','termination')


def plan(pair,size):
    a,b=(pair[k]['features']['gaps'] for k in ('left','right'))
    require(len(a)==len(b),'Equal ordered gap count')
    edits=[]
    for role,dest,src in [('left',a,b),('right',b,a)]:
        for i,(x,y) in enumerate(zip(dest,src)):
            edits.append(dict(role=role,gap=i,destination=[x['start'],x['stop']],source=[y['start'],y['stop']]))
    edits.sort(key=lambda e:e['destination']);segments=[];cursor=position=0
    def take(lo,hi):
        nonlocal position
        require(0<=lo<=hi<=size,'Source segment bounds')
        if lo<hi:segments.append(dict(source=[lo,hi],output=[position,position+hi-lo]));position+=hi-lo
    for e in edits:
        lo,hi=e['destination'];require(cursor<=lo<=hi<=size,'Disjoint ordered gap destinations')
        take(cursor,lo);take(*e['source']);cursor=hi
    take(cursor,size);require(position==size,'Exact permutation length')
    return dict(edits=edits,segments=segments)


def intervene(g,pair,guard=lambda:None):
    old=g.root;s=g.summaries[old];layout=plan(pair,s.chars)
    root=g.join([g.sub(old,*v['source']) for v in layout['segments']]);guard()
    require(len(g.nodes)<=8000000,'Source construction node ceiling')
    require(s==g.summaries[root],'Complete source summary conserved')
    return g.encode(128<<20,root),layout


def relocate(g,pair,layout,total,guard=lambda:None):
    """Measure each original target at its transported parenthesis endpoints."""
    out=dict(words={});segments=layout['segments']
    ctx=vectors.Context(g,total,guard)
    def interval(a,b):return whole.mapped(a,segments),whole.mapped(b-1,segments)+1
    for role in ('left','right'):
        old=pair[role]['source'];a,b=interval(old['start'],old['stop']);s=g.summaries[g.sub(g.root,a,b)]
        row=dict(start=a,stop=b,chars=s.chars,bits=s.bits,ones=s.ones,rank=old['rank'],value=old['value'],
            ancestors=[[*interval(x,y),r] for x,y,r in old['ancestors']],boundary=old['boundary'])
        word=vectors.prior.prior.model_text(g,g.sub(g.root,a,b),ceiling=16384)
        f=vectors.features(word,row,guard);require(f['eligible'],'Treated target still admitted')
        out[role]=dict(source=row,features=f,context=ctx.reach(row));out['words'][role]=word
    return out


def treated_certificate(g,pair,total,guard=lambda:None):
    cert=vectors.certify(g,pair,total,guard)
    return dict(cert,status='certified-treated-pair',historical_swaps=1,
        scope='bounded literal certificate of an already transformed word; global runs counted separately')


def independent(raw,treated,pair,layout,guard=lambda:None):
    """Separate arena verifies every original character once and only bit gaps moved."""
    arena=whole.exact.Arena(guard,limit=8000000)
    _,old,oi=whole.binary(raw,arena,128<<20);_,new,ni=whole.binary(treated,arena,128<<20)
    before,after=old[oi],new[ni];size=arena.sums[before][whole.exact.N]
    assignment={}
    for role,other in [('left','right'),('right','left')]:
        dest=pair[role]['features']['gaps'];source=pair[other]['features']['gaps']
        require(len(dest)==len(source),'Independent vector arity')
        for i,(x,y) in enumerate(zip(dest,source)):
            site=(x['start'],x['stop']);require(site not in assignment,'Unique independent gap site')
            assignment[site]=((y['start'],y['stop']),role,i)
            s=arena.sums[arena.sub(before,*site)];require(s[whole.exact.N]==s[whole.exact.B]==x['bits'] and s[whole.exact.O]==x['ones'],'Only original direct bits transported')
    expected=[];cursor=0
    for (a,b),(src,role,i) in sorted(assignment.items()):
        require(cursor<=a<=b<=size,'Independent disjoint sites')
        expected.extend(((cursor,a),src));cursor=b
    expected.append((cursor,size));expected=[v for v in expected if v[0]<v[1]]
    require([tuple(s['source']) for s in layout['segments']]==expected,'Independent ordered whole-source permutation')
    require(layout['edits']==[dict(role=role,gap=i,destination=list(site),source=list(src)) for site,(src,role,i) in sorted(assignment.items())],'Every frozen gap assignment')
    position=0
    for row,(a,b) in zip(layout['segments'],expected):
        require(row['output']==[position,position+b-a],'Continuous output cover')
        arena.equal(arena.sub(before,a,b),arena.sub(after,position,position+b-a));position+=b-a
    cover=sorted(expected)
    require(cover[0][0]==0 and cover[-1][1]==size and all(a[1]==b[0] for a,b in zip(cover,cover[1:])),'Original source covered exactly once')
    require(position==size==arena.sums[after][whole.exact.N] and arena.sums[before]==arena.sums[after],'Independent full summaries and length')
    return dict(status='verified-exact-whole-word-gap-permutation',segments=len(expected),gap_sites=len(assignment),
        only_bit_gaps_moved=True,parenthesis_order_preserved=True,source_covered_once=True,equality_split_pairs=len(arena.equal_pairs),arena_nodes=len(arena.nodes))


def outcome(before,after,prediction,pair,source_cert,treated_cert,reference_profile,treated_profile):
    def index(rows):return {tuple(row[k] for k in KEY):row for row in rows}
    a,b=index(before),index(after);changes=[];expected=Counter()
    for role,other in [('left','right'),('right','left')]:
        record=pair[role];f=record['features'];ctx=record['context'];key=(f['bottom'],f['rank'],ctx['reach'],ctx['termination'])
        for name in ('W','Z'):expected[key,name]+=pair[other]['features'][name]-f[name]
    for k in sorted(set(a)|set(b)):
        delta={name:b.get(k,{}).get(name,0)-a.get(k,{}).get(name,0) for name in ('L','W','Z')}
        if any(delta.values()):changes.append(dict(zip(KEY,k),**delta))
    observed={(tuple(row[k] for k in KEY),name):row[name] for row in changes for name in ('L','W','Z') if row[name]}
    expected={k:v for k,v in expected.items() if v}
    rank=prediction['rank'];domain=lambda rows:[row for row in rows if row['rank']==rank and row['termination'] in joint.INTERNAL]
    x,y=domain(before),domain(after);stats=[joint.stats(rows) for rows in (x,y)]
    dw=sum(row['reach']*row['W'] for row in y)-sum(row['reach']*row['W'] for row in x)
    dz=sum(row['reach']*row['Z'] for row in y)-sum(row['reach']*row['Z'] for row in x)
    def difference(field):
        x,y=(s[field] for s in stats)
        if x is None or y is None:return None
        delta=Fraction(y['numerator'],y['denominator'])-Fraction(x['numerator'],x['denominator'])
        return joint.ratio(delta.numerator,delta.denominator)
    mean_w,mean_z=difference('mean_R_W'),difference('mean_R_Z')
    flags=dict(all_joint_changes_match_two_sites=observed==expected,all_unweighted_cells_equal=set(a)==set(b) and all(a[k]['L']==b[k]['L'] for k in a),
        full_profiles_identical=reference_profile==treated_profile,rank_totals_preserved=all(stats[0][k]==stats[1][k] for k in ('L','W','Z')),
        original_denominator_bound=stats[0]==prediction['before'],delta_WR=dw==prediction['delta_sum_WR'],delta_ZR=dz==prediction['delta_sum_ZR'],
        weighted_mean_changes=mean_w==prediction['delta_mean_R_W'] and mean_z==prediction['delta_mean_R_Z'],unweighted_mean_fixed=stats[0]['mean_R']==stats[1]['mean_R'])
    for role,other in [('left','right'),('right','left')]:
        original=source_cert['sides'][role];target=treated_cert['sides'][role];incoming=source_cert['sides'][other]
        flags[role+'_gap_vector_exchanged']=target['blocks']==incoming['blocks']
        flags[role+'_intrinsics_fixed']=all(target['features'][k]==original['features'][k] for k in ('rank','bottom','children','child_ones','value')) and all(target[k]==original[k] for k in ('reach','termination'))
        flags[role+'_weights_transferred']=all(target['features'][k]==incoming['features'][k] for k in ('W','Z'))
    return dict(verdict='prediction-matched' if all(flags.values()) else 'prediction-refuted',checks=flags,joint_cell_changes=changes,
        before=stats[0],after=stats[1],delta_sum_WR=dw,delta_sum_ZR=dz,
        delta_mean_R_W=mean_w,delta_mean_R_Z=mean_z,historical_exchange_executed=True,
        reach_is_structural_not_measured_rank_propagation=True)
