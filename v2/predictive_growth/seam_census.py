"""B6eb fixed-seam endpoint-pair census; no full transport claim."""
from collections import Counter
from .joint_cohort import Index
from .compressed_chains import Census
from . import rank_group_lineage as lineage
from .historical_bridge_certificate import Limit,require,model_text

SITE_CAP=4096
LITERAL_CAP=1<<20
TOTAL_LITERAL_CAP=16<<20


def select(raw,report,guard=lambda:None):
    c=Census(guard=guard);fragment,initial,records=c.parse(raw);index=Index(c,fragment,guard)
    seams=[r['output'][1] for r in report['chunks'][:-1]]
    require(len(seams)==65 and len(set(seams))==65,'Fixed65 distinct actual seams')
    selectors=[dict(ordinal=i,point=p,site_keys=[],complete=False,status='pending',outer_context='not-certified-outside-matched-domain') for i,p in enumerate(seams)]
    sites={};complete=True;reason=None
    for selector in selectors:
        ordinal,point=selector['ordinal'],selector['point'];selector['status']='in-progress'
        try:
            for row in index.groups(point,point+1,contains=point):
                guard();key=f"{row['start']}:{row['stop']}"
                if key not in sites:
                    if len(sites)>=SITE_CAP:raise Limit('4096 unique physical sites')
                    sites[key]=dict(key=key,start=row['start'],stop=row['stop'],rank=row['rank'],memberships=[])
                sites[key]['memberships'].append(ordinal);selector['site_keys'].append(key)
            selector['complete']=True;selector['status']='complete'
        except Limit as exc:complete=False;reason=str(exc);selector['status']='incomplete';break
    return dict(complete=complete,reason=reason,seams=seams,selectors=selectors,sites=sorted(sites.values(),key=lambda s:(s['start'],s['stop'])),
                source_initial=initial,source_records=records,work=index.work)


def certificate(site,rope,r0,report,base):
    left=lineage.inverse_endpoint(rope,r0,report,site['start'],'(')
    right=lineage.inverse_endpoint(rope,r0,report,site['stop']-1,')')
    a,b=left['source'],right['source'];match=None
    if a>=b:status='source-endpoints-not-ordered'
    else:
        match=lineage.matched(rope,r0,a,b+1);status='same-source-pair' if match['matched'] else 're-paired-source-endpoints'
    return dict(key=site['key'],output_span=[site['start'],site['stop']],output_rank=site['rank'],
                output_type='finite' if site['rank']>0 else 'blocked',memberships=site['memberships'],
                open_origin=left,close_origin=right,pair_status=status,source_pair_check=match,
                open_in_ancestral_base=1<=a<1+base,close_in_ancestral_base=1<=b<1+base)


def aggregate(cohort,rows):
    pairs=Counter((r['open_origin']['source'],r['close_origin']['source']) for r in rows)
    return dict(complete=cohort['complete'],seams=len(cohort['seams']),completed_selectors=sum(s['complete'] for s in cohort['selectors']),
                empty_selectors=sum(s['complete'] and not s['site_keys'] for s in cohort['selectors']),
                physical_sites=len(rows),memberships=sum(len(r['memberships']) for r in rows),
                output_types=dict(Counter(r['output_type'] for r in rows)),pair_statuses=dict(Counter(r['pair_status'] for r in rows)),
                ranks={str(k):n for k,n in sorted(Counter(r['output_rank'] for r in rows).items())},
                rank_pair_statuses={str(k):dict(Counter(r['pair_status'] for r in rows if r['output_rank']==k)) for k in sorted({r['output_rank'] for r in rows})},
                distinct_source_endpoint_pairs=len(pairs),repeated_pair_excess=sum(n-1 for n in pairs.values()),
                both_endpoints_ancestral=sum(r['open_in_ancestral_base'] and r['close_in_ancestral_base'] for r in rows),
                literal_coverage=dict(Counter(r['literal_status'] for r in rows)),
                pairing_only=True,full_transport_certified=False,independent_replicates=False)
