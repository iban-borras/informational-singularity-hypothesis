"""B6eb independent literal/domain checker; shared endpoint primitives disclosed."""
from collections import Counter


def require(ok,message):
    if not ok:raise ValueError(message)


def rank(word):
    stack=[];root=None
    for pos,ch in enumerate(word):
        if ch=='(':stack.append([pos,0,[],True])
        elif ch==')':
            require(stack,'Literal unmatched close');a,bits,children,valid=stack.pop()
            value=1+max(children,default=0) if (bits or children) and valid else 0
            if stack:stack[-1][2].append(value);stack[-1][3]&=value>0
            else:
                require(a==0 and pos==len(word)-1 and root is None,'One whole matched literal')
                root=value
        else:
            require(ch in '01' and stack,'Bits inside selected group');stack[-1][1]+=1
    require(not stack and root is not None,'Complete matched literal')
    return root


def aggregate(cohort,rows):
    pairs=Counter((r['open_origin']['source'],r['close_origin']['source']) for r in rows)
    return dict(complete=cohort['complete'],seams=len(cohort['seams']),completed_selectors=sum(s['complete'] for s in cohort['selectors']),
        empty_selectors=sum(s['complete'] and not s['site_keys'] for s in cohort['selectors']),
        physical_sites=len(rows),memberships=sum(len(r['memberships']) for r in rows),
        output_types=dict(Counter(r['output_type'] for r in rows)),ranks=dict(Counter(str(r['output_rank']) for r in rows)),
        rank_pair_statuses={str(k):dict(Counter(r['pair_status'] for r in rows if r['output_rank']==k)) for k in sorted({r['output_rank'] for r in rows})},
        pair_statuses=dict(Counter(r['pair_status'] for r in rows)),distinct_source_endpoint_pairs=len(pairs),
        repeated_pair_excess=sum(n-1 for n in pairs.values()),
        both_endpoints_ancestral=sum(r['open_in_ancestral_base'] and r['close_in_ancestral_base'] for r in rows),
        literal_coverage=dict(Counter(r['literal_status'] for r in rows)),
        pairing_only=True,full_transport_certified=False,independent_replicates=False)


def validate(cohort,rows,report,base,guard=lambda:None):
    seams=[r['output'][1] for r in report['chunks'][:-1]]
    require(len(seams)==len(set(seams))==65 and cohort['seams']==seams,'All65 fixed actual seams')
    selectors=cohort['selectors'];sites=cohort['sites'];bykey={s['key']:s for s in sites}
    require(cohort['complete'] and len(selectors)==65 and all(s['complete'] and s['status']=='complete' for s in selectors),'Complete domain certificate')
    require(len(bykey)==len(sites)==len(rows)<=4096,'Physical site uniqueness and complete rows')
    require(sites==sorted(sites,key=lambda s:(s['start'],s['stop'])),'Fixed coordinate order')
    require([r['key'] for r in rows]==[s['key'] for s in sites],'No dropped or extra certificate')
    for ordinal,(point,s) in enumerate(zip(seams,selectors)):
        require(s['ordinal']==ordinal and s['point']==point,'Fixed selector ordering')
        require(s['outer_context']=='not-certified-outside-matched-domain','Unmatched outside-domain coverage explicit')
        expected=[x['key'] for x in sites if x['start']<point<x['stop']]
        require(s['site_keys']==expected,'Complete selected interval memberships')
    budget=0;checked=0
    for site,row in zip(sites,rows):
        guard();a,b=site['start'],site['stop'];n=b-a
        require(0<=a<b<=report['output_counts']['chars'],'Output interval domain')
        require(site['key']==f'{a}:{b}' and row['output_span']==[a,b],'Physical interval identity')
        membership=[i for i,x in enumerate(seams) if a<x<b]
        require(membership and site['memberships']==row['memberships']==membership,'All physical memberships')
        require(type(site['rank']) is int and 0<=site['rank']<=64 and row['output_rank']==site['rank'],'Bounded rank')
        require(row['output_type']==('finite' if site['rank'] else 'blocked'),'Blocked retained separately')
        for name,pos,symbol in [('open_origin',a,'('),('close_origin',b-1,')')]:
            o=row[name];c=report['chunks'][o['chunk']]
            require(c['id']==o['chunk'] and c['output'][0]<=pos<c['output'][1],'Endpoint output chunk')
            require(o['output']==pos and o['symbol']==symbol and c['input'][0]<=o['source']<c['input'][1],'Endpoint source provenance domain')
        u,v=row['open_origin']['source'],row['close_origin']['source'];m=row['source_pair_check']
        if u>=v:
            require(m is None and row['pair_status']=='source-endpoints-not-ordered','Reversed source endpoint classification')
        else:
            require(m['start']==u and m['stop']==v+1 and m['open_symbol']=='(' and m['close_symbol']==')','Source pair endpoints')
            matched=m['interior_delta']==0 and m['interior_low']>=0
            require(m['matched'] is matched,'Source pair balance verdict')
            require(row['pair_status']==('same-source-pair' if matched else 're-paired-source-endpoints'),'Pairing-only classification')
        require(row['open_in_ancestral_base']==(1<=u<1+base) and row['close_in_ancestral_base']==(1<=v<1+base),'Individual ancestral flags')
        expected='over-site-cap' if n>1<<20 else 'over-total-cap' if budget+n>16<<20 else 'available'
        require(row['literal_status']==expected,'Deterministic literal coverage, no selection filtering')
        if expected=='available':
            require(len(row['word'])==n and rank(row['word'])==site['rank'],'Independent whole literal rank')
            budget+=n;checked+=1
        else:require('word' not in row,'Unverified large interval is not silently expanded')
    return dict(status='verified',summary=aggregate(cohort,rows),literal_groups_checked=checked,literal_bytes=budget,
        independent_literal_parser=True,compressed_decoder_independent=False,source_pair_primitive_independent=False,
        historical_domain_completeness_recomputed=False,scope='All selected matched groups; unmatched outer contexts not certified')
