"""B6bj: exact compressed swaps and all-ancestor measurements for fixed pairs."""
from collections import Counter
from . import reduction_profile_scales as codec
from . import profile_policy_robustness as profiles
from . import source_provenance_verify as exact
from .interiteration_lineages_binary import binary
from .historical_bridge_certificate import require

LABELS=('control_unique','control_redundant','continuing_unique','continuing_redundant')
FIELDS=('chars','bits','ones','delta','low')


def plan(pair,role,size):
    """Output-order source segments. Balanced complete roots are exchanged once."""
    x,d=sorted((pair[role],pair['donor']),key=lambda r:r['start'])
    a,b,c,e=x['start'],x['stop'],d['start'],d['stop']
    require(0<=a<b<=c<e<=size,'Disjoint bounded complete groups')
    intervals=((0,a),(c,e),(b,c),(a,b),(e,size));out=[];pos=0
    for lo,hi in intervals:
        if lo==hi:continue
        out.append(dict(source=[lo,hi],output=[pos,pos+hi-lo]));pos+=hi-lo
    require(pos==size,'Whole-word permutation length')
    return out


def mapped(position,segments):
    for s in segments:
        a,b=s['source']
        if a<=position<b:return s['output'][0]+position-a
    raise ValueError('Source token missing from permutation')


def predicted(pair,role,continuing=False):
    changes=[]
    if role=='unique':
        p=pair[role]['parent'];changes.append([p['start'],p['rank'],p['rank']-1])
        if continuing:
            q=pair['continuation']['upper'];changes.append([q['start'],q['rank'],q['rank']-1])
    delta=Counter()
    for _,before,after in changes:delta[after]+=1;delta[before]-=1
    return dict(changed_source_ids=sorted(x[0] for x in changes),rank_steps=sorted(changes),M=len(changes),
        L_delta={str(k):v for k,v in sorted(delta.items()) if v},D=sum(abs(v) for v in delta.values()))


def ancestors(pair,role):
    rows={}
    for x in (pair[role],pair['donor']):
        for a,b,rank in x['ancestors']:
            if a in rows:require(rows[a]==[a,b,rank],'Shared source ancestor identity')
            rows[a]=[a,b,rank]
    require(len(rows)==pair['A'],'Complete affected ancestor union')
    return [rows[a] for a in sorted(rows)]


def group(g,root,a,b):
    s=g.summaries[g.sub(root,a,b)];inside=g.summaries[g.sub(root,a+1,b-1)]
    require(g.summaries[g.sub(root,a,a+1)].delta==1 and g.summaries[g.sub(root,b-1,b)].delta==-1 and
        inside.delta==inside.low==0 and s.bits>0,'Source-identity matched group endpoints/interior')
    return dict(rank=s.high,chars=s.chars,bits=s.bits,ones=s.ones,value=int(s.bits==s.ones))


def intervene(g,pair,role,guard=lambda:None):
    original=g.root;s=g.summaries[original];segments=plan(pair,role,s.chars)
    root=g.join([g.sub(original,*row['source']) for row in segments]);guard()
    require(all(getattr(s,k)==getattr(g.summaries[root],k) for k in FIELDS),'Initial counts and global balance conserved')
    rows=[]
    for a,b,rank in ancestors(pair,role):
        guard();left,right=mapped(a,segments),mapped(b-1,segments)+1
        before=group(g,original,a,b);after=group(g,root,left,right)
        require(before['rank']==rank and before['value']==after['value'],'Original rank and equal-value substitution')
        rows.append(dict(source=[a,b],output=[left,right],before=before,after=after))
    moved=[]
    for name in (role,'donor'):
        row=pair[name];a,b=row['start'],row['stop'];left,right=mapped(a,segments),mapped(b-1,segments)+1
        before=group(g,original,a,b);after=group(g,root,left,right)
        require(before==after and before['rank']==row['rank'],'Moved group intrinsic identity/rank preserved')
        moved.append(dict(role=name,source=[a,b],output=[left,right],summary=before))
    changed=[r for r in rows if r['before']['rank']!=r['after']['rank']]
    delta=Counter()
    for r in changed:delta[r['after']['rank']]+=1;delta[r['before']['rank']]-=1
    certificate=dict(status='measured-directed-ancestors',all_A_ancestors_measured=True,A=len(rows),M=len(changed),
        affected=rows,moved=moved,changed_source_ids=[r['source'][0] for r in changed],
        rank_steps=[[r['source'][0],r['before']['rank'],r['after']['rank']] for r in changed],
        L_delta={str(k):v for k,v in sorted(delta.items()) if v},D=sum(abs(v) for v in delta.values()),
        source_summary={k:getattr(s,k) for k in FIELDS},output_summary={k:getattr(g.summaries[root],k) for k in FIELDS},
        rank_from_height_requires_all_matched_groups_finite=True)
    return g.encode(128<<20,root),segments,certificate


def outcome(cert,prediction,treated,reference):
    contrast=profiles.contrast(treated,reference)
    observed={str(r['rank']):r['L'] for r in contrast['per_rank'] if r['L']}
    require(cert['L_delta']==observed,'All-ancestor reconstruction equals measured global L delta')
    require(treated['initial']==reference['initial'] and treated['ranks'][0]==reference['ranks'][0],'Initial/P1 admission preserved')
    t=sum(r['L'] for r in treated['ranks']);s=cert['output_summary'];matched=(s['chars']-s['bits']-s['delta']+2*s['low'])//2
    require(t==matched==sum(r['L'] for r in reference['ranks']),'All matched groups remain finite in complete global P profiles')
    flags={k:cert[k]==prediction[k] for k in ('changed_source_ids','rank_steps','M','L_delta','D')}
    return dict(verdict='prediction-matched' if all(flags.values()) else 'prediction-refuted',prediction_checks=flags,
        M=cert['M'],A=cert['A'],D=cert['D'],changed_source_ids=cert['changed_source_ids'],rank_steps=cert['rank_steps'],
        normalized_L_TV=contrast['normalized_L_TV'],contrast=contrast)


def independent(raw,treated,pair,role,segments,certificate,guard=lambda:None):
    """Separate integer algebra and exact word equality, no producer graph calls."""
    arena=exact.Arena(guard,limit=8000000);_,old,oi=binary(raw,arena,128<<20);_,new,ni=binary(treated,arena,128<<20)
    before,after=old[oi],new[ni];size=arena.sums[before][exact.N]
    x,y=sorted((pair[role],pair['donor']),key=lambda r:r['start']);a,b=x['start'],x['stop'];c,d=y['start'],y['stop']
    wanted=[(0,a),(c,d),(b,c),(a,b),(d,size)];wanted=[v for v in wanted if v[0]!=v[1]]
    require([tuple(s['source']) for s in segments]==wanted,'Independent fixed transposition order')
    pos=0
    for row in segments:
        lo,hi=row['source'];require(row['output']==[pos,pos+hi-lo],'Continuous output cover')
        arena.equal(arena.sub(before,lo,hi),arena.sub(after,pos,pos+hi-lo));pos+=hi-lo
    require(pos==size==arena.sums[after][exact.N],'Exact whole-word permutation')
    ordered=sorted(row['source'] for row in segments)
    require(ordered[0][0]==0 and ordered[-1][1]==size and all(l[1]==r[0] for l,r in zip(ordered,ordered[1:])),'Source cover once without gaps or overlap')
    def move(i):
        matches=[s['output'][0]+i-s['source'][0] for s in segments if s['source'][0]<=i<s['source'][1]]
        require(len(matches)==1,'Unique independent token identity');return matches[0]
    def describe(root,a,b):
        s=arena.sums[arena.sub(root,a,b)];inside=arena.sums[arena.sub(root,a+1,b-1)]
        require(arena.sums[arena.sub(root,a,a+1)][exact.D]==1 and arena.sums[arena.sub(root,b-1,b)][exact.D]==-1 and
            inside[exact.D]==inside[exact.LOW]==0 and s[exact.B]>0,'Independent matched source identity')
        return dict(rank=s[exact.HIGH],chars=s[exact.N],bits=s[exact.B],ones=s[exact.O],value=int(s[exact.B]==s[exact.O]))
    expected=sorted({tuple(v) for name in (role,'donor') for v in pair[name]['ancestors']})
    require(len(expected)==pair['A']==certificate['A'] and len(certificate['affected'])==len(expected),'All potential ancestors covered')
    for (a,b,rank),row in zip(expected,certificate['affected']):
        guard();left,right=move(a),move(b-1)+1
        require(row['source']==[a,b] and row['output']==[left,right] and row['before']==describe(before,a,b) and
            row['after']==describe(after,left,right) and row['before']['rank']==rank,'Independent all-ancestor measurements')
    for row in certificate['moved']:
        x=pair[row['role']];a,b=x['start'],x['stop'];left,right=move(a),move(b-1)+1
        require(row['source']==[a,b] and row['output']==[left,right] and
            row['summary']==describe(before,a,b)==describe(after,left,right),'Independent moved identity')
    require(sorted(r['role'] for r in certificate['moved'])==sorted((role,'donor')),'Exactly two moved groups')
    changed=[row for row in certificate['affected'] if row['before']['rank']!=row['after']['rank']];delta=Counter()
    for row in changed:delta[row['after']['rank']]+=1;delta[row['before']['rank']]-=1
    require(certificate['M']==len(changed) and certificate['changed_source_ids']==[r['source'][0] for r in changed] and
        certificate['rank_steps']==[[r['source'][0],r['before']['rank'],r['after']['rank']] for r in changed] and
        certificate['L_delta']=={str(k):v for k,v in sorted(delta.items()) if v} and certificate['D']==sum(abs(v) for v in delta.values()),'Independent changed identities and profile accounting')
    for name,root in (('source_summary',before),('output_summary',after)):
        require(certificate[name]=={k:arena.sums[root][exact.FIELDS.index(k)] for k in FIELDS},'Independent full summary')
    return dict(status='verified-exact-permutation-and-ancestor-identities',ancestor_count=len(expected),
        equality_split_pairs=len(arena.equal_pairs),arena_nodes=len(arena.nodes),M=len(changed))
