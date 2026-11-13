"""B6bv: exact quarter versus quarter/provenance references on frozen cohorts."""
from collections import Counter,defaultdict
from fractions import Fraction
from math import prod
from . import conditional_weight_permutation as prior
from .historical_cohort_feasibility import provenance

require,Limit=prior.require,prior.Limit
LAWS=('quarters','quarters_provenance')
REGIONS=('copy1','copy2','outside-two-direct-copies')


def extract(selection,certificates,copy):
    require(len(selection['cohorts'])==len(certificates)==2,'Two frozen cohorts')
    out=[];all_sites=set()
    for k,(selected,cert) in enumerate(zip(selection['cohorts'],certificates)):
        require(cert['status']=='certified-original-cohort' and not cert['historical_exchange_executed'],'Original support certificate')
        slots={s['id']:s for s in cert['slots']};require(len(slots)==len(cert['slots']),'Unique certificate IDs');rows=[]
        require(len(selected)==32,'Exactly 32 selected targets; mates excluded')
        for i,r in enumerate(selected):
            require(r['id']==f'c{k}s{i:02d}' and r['stratum']==i and r['quarter']==i//8,'Frozen spatial identities')
            s=slots[r['id']];f=s['features'];p=r['provenance'];context=r['context'];blocks=s['blocks']
            require(s['quarter']==r['quarter'] and f==r['features'] and s['reach']==context['reach'] and
                s['termination']==context['termination'] and s['stop_parent']==context['stop_parent'],'Selected support certificate agrees')
            require((f['rank'],f['bottom'],f['children'],f['child_ones'],f['value'],s['termination'])==(2,1,1,0,0,'subordinate'),'Fixed compatibility class')
            require(len(blocks)==2 and all(not set(x)-set('01') for x in blocks),'Whole ordered d+1 gap vectors')
            require(f['W']==1+sum(map(len,blocks)) and f['Z']==sum(x.count('1') for x in blocks),'Certified W/Z accounting')
            require(type(s['reach']) is int and s['reach']>=0,'Nonnegative reach')
            require(provenance(r['source'],context,copy['predecessor_chars'])==p and p['region'] in REGIONS,'Source copy labels')
            require(p['protected']==(p['region']!='outside-two-direct-copies'),'Current selected copy targets all protected')
            site=r['source']['start'],r['source']['stop'];require(site not in all_sites,'Distinct selected physical targets');all_sites.add(site)
            rows.append(dict(id=r['id'],quarter=r['quarter'],stratum=i,region=p['region'],protected=p['protected'],
                canonical_target=p['canonical_target'],source=list(site),W=f['W'],Z=f['Z'],R=s['reach'],blocks=blocks))
        require(Counter(r['region'] for r in rows)==dict(copy1=11,copy2=11,**{'outside-two-direct-copies':10}),'Frozen provenance counts')
        out.append(rows)
    return out


def groups(rows,law):
    require(law in LAWS,'Declared reference law');bank=defaultdict(list)
    for r in rows:bank[r['quarter'],r['region'] if law=='quarters_provenance' else 'all'].append(r)
    return [dict(key=list(key),rows=part) for key,part in sorted(bank.items())]


def cardinality(blocks):
    fields=('labelled_permutations','distinct_content_assignments','content_alias_factor','reach_partitions','reach_alias_factor')
    metas=[prior.cardinality(b['rows']) for b in blocks]
    result={k:prod(m[k] for m in metas) for k in fields}
    require(result['labelled_permutations']==result['distinct_content_assignments']*result['content_alias_factor']==
        result['reach_partitions']*result['reach_alias_factor'],'Two constant multiplicity quotients')
    return dict(result,blocks=len(blocks),slots=sum(m['slots'] for m in metas),block_sizes=[m['slots'] for m in metas],
        enumerated_block_partitions=sum(m['reach_partitions'] for m in metas))


def law(rows,name,guard=lambda:None,notify=lambda phase,done,total:None):
    blocks=groups(rows,name);require(all(1<=len(b['rows'])<=8 for b in blocks),'At most eight targets per block')
    results=[]
    for i,block in enumerate(blocks):
        result=prior.enumerate_reaches(block['rows'],guard,lambda d,t:notify(f'Block {i+1}/{len(blocks)} partitions',d,t))
        results.append(dict(key=block['key'],ids=[r['id'] for r in block['rows']],**result))
    histograms={};analysis={};calibration={}
    for j,k in enumerate(('W','Z')):
        notify(k+' exact histogram convolution',0,len(blocks))
        h=prior.convolve([b['histograms'][k] for b in results],guard);notify(k+' exact histogram convolution',len(blocks),len(blocks))
        histograms[k]=h;analysis[k]=prior.describe(h,rows,k);calibration[k]=prior.calibration(h)
        moments=[prior.reference_moments(b['rows'],k) for b in blocks]
        require(analysis[k]['mean']==prior.rational(sum(m[0] for m in moments)) and analysis[k]['variance']==prior.rational(sum(m[1] for m in moments)),
            'Exact conditional moments')
        require(analysis[k]['position']['tied']>0,'Original assignment belongs to its reference law')
    meta=cardinality(blocks)
    require(all(sum(r['count'] for r in h)==meta['reach_partitions'] for h in histograms.values()),'Full product mass without enumerating the product')
    return dict(law=name,blocks=results,cardinality=meta,histograms=histograms,analysis=analysis,calibration=calibration,
        historical_p_values=False,independent_observations_claimed=False)


def decomposition(rows,results):
    out={}
    for k in ('W','Z'):
        means={law:sum((prior.reference_moments(b['rows'],k)[0] for b in groups(rows,law)),Fraction()) for law in LAWS}
        observed=sum(r[k]*r['R'] for r in rows);den=sum(r[k] for r in rows)
        residual=Fraction(observed)-means['quarters_provenance'];shift=means['quarters_provenance']-means['quarters']
        original=Fraction(observed)-means['quarters'];require(original==residual+shift,'Exact nested conditioning balance')
        for law in LAWS:require(results[law]['analysis'][k]['mean']==prior.rational(means[law]),'Saved law means')
        terms=dict(original_minus_quarter_mean=original,residual_after_provenance=residual,provenance_mean_shift=shift)
        out[k]=dict(observed=observed,denominator=den,mean_R=prior.rational(Fraction(sum(r['R'] for r in rows),len(rows))),
            S={name:prior.rational(v) for name,v in terms.items()},G={name:prior.rational(v/den) if den else None for name,v in terms.items()},
            causal=False)
    return out


def summarize(rows,cases):
    contents=Counter(tuple(r['blocks']) for r in rows);protected=[tuple(r['canonical_target']) for r in rows if r['protected']]
    return dict(laws={name:result['analysis'] for name,result in cases.items()},decomposition=decomposition(rows,cases),
        blocks={name:[dict(key=b['key'],cardinality=b['cardinality'],constant_statistics=[k for k,h in b['histograms'].items() if len(h)==1]) for b in result['blocks']] for name,result in cases.items()},
        repeats=dict(distinct_gap_vectors=len(contents),multiplicities=sorted(contents.values(),reverse=True),protected_targets=len(protected),
            distinct_direct_copy_keys=len(set(protected)),genealogical_independence=False),
        historical_p_values=False,primary='W',secondary='Z',cohorts_are_independent_replicates=False)
