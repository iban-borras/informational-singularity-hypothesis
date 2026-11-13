"""B6ev saved full-span and fixed-weight capacity certificates."""
from collections import Counter
from itertools import product
import re
from .historical_bridge_certificate import require


def mask(word):
    return ''.join('b' if c in '01' else c for c in word)


def bounds(n,w,r):
    require(0<=w<=n and 0<=r<=n,'Feasible count parameters')
    return max(0,r-w),min(r,n-w)


def certify(case,plan,frame,prefix,response,support,guard=lambda:None):
    ctl=case['control'];require(case['case']==2 and ctl['origin_indices']==[4,103],'Fixed target')
    word=ctl['words'][0];n=len(word)-2;w=word.count('1')
    require(word[0]=='(' and word[-1]==')' and set(word[1:-1])==set('01'),'Certified flat leaf')
    require(frame['frame']=='(W0)1' and frame['site_shift']==1 and frame['state']==0,'Actual initial frame')
    require(plan['geometry']==[30000000000,500000000,10000] and plan['input_chars']==frame['frame_chars'],'Fixed geometry')
    site=next(s for s in ctl['sites'] if s['origin']==0 and s['copy']==1)
    require(site['word']==word and [site['start'],site['stop']]==ctl['origins'][0],'Source leaf binding')
    a,z=site['start']+1,site['stop']+1;c=plan['chunks'][0];cut=c['stop']
    require(c['id']==0 and c['ordinal']==0 and c['start']==0 and a<cut<z-1,'Unclosed terminal primitive leaf')
    require(prefix['status']=='certified' and response['status']=='erasure-certified' and response['covering_chunks']==[0],'Saved H2 coverage')
    seg=prefix['segments'][0];require(seg['chunk']==0 and seg['drop']==0 and seg['output']==[0,seg['pruned_chars']],'First output coordinates')
    leaf=response['ledger'][0];require(len(response['ledger'])==1 and leaf['kind']=='and','Fixed H2 primitive leaf')
    L=seg['pruned_chars'];out_a=L-(cut-a);r=cut-a-1
    require(out_a==leaf['input'][0] and out_a<L<leaf['input'][1]-1,'Full partial prefix inside target leaf')
    require(n==127 and w==54 and r==91 and leaf['input']==[229072718,229072825],'Fixed known target dimensions')
    offsets=list(range(1,r+1));require(len(offsets)==len(set(offsets))==r,'Distinct upstream positions')
    checks=[]
    for row in case['ledger']:
        if row['origin']==0 and row['copy']==1 and row['chunk']==0:
            require(row['mode']=='retained-copy' and row['drop']==0 and row['pruned_chars']==L,'Saved partial check')
            require(row['input_position']==a+row['local_offset'] and row['retained_offset']==out_a+row['local_offset'],'Full-span agreement')
            checks.append(row['input_position'])
    require(len(checks)==4,'Four legacy checks; not full-span interpolation')
    bits=word[1:r+1];require(len(bits)==r and set(bits)<=set('01'),'Full copied prefix')
    minimum,maximum=bounds(n,w,r);optimistic='1'*min(w,r)+'0'*(r-min(w,r))+'1'*max(0,w-r)+'0'*(n-r-max(0,w-r))
    require(len(optimistic)==n and optimistic.count('1')==w and optimistic[:r].count('0')==minimum,'Sharp relaxed bound')
    rest=leaf['input'][1]-leaf['input'][0]-2-r
    geometry=dict(origin=4,source_frame_span=[a,z],source_copied_span=[a,cut],source_bit_offsets=[1,r+1],
        output_copied_span=[out_a,L],target_leaf=leaf['input'],target_bits=leaf['input'][1]-leaf['input'][0]-2,
        copied_distinct_bits=r,other_target_bits=rest,source_prefix=bits,source_prefix_zeros=bits.count('0'),
        original_other_zeros=leaf['zeros_original']-bits.count('0'),legacy_map_checks=len(checks),
        span_proof='unclosed flat leaf is entire terminal suffix of first chunk; P copies it verbatim')
    capacity=dict(source_bits=n,source_ones=w,required_distinct_bits=r,min_required_zeros=minimum,max_required_zeros=maximum,
        synthetic_best_word=optimistic,other_bits_granted_one=rest,optimistic_target_AND=int(minimum==0),
        individually_fixed_zero_required=False,scope='relaxed fixed-weight superset, not historical admissible family')
    physical=support['physical'];require(len(physical)==169,'Fixed complete saved physical bank')
    selected=[]
    for i,s in enumerate(physical):
        guard()
        if mask(s['word'])!=mask(word):continue
        require(s['stop']-s['start']==len(s['word']),'Donor size')
        selected.append(dict(index=i,start=s['start'],stop=s['stop'],word=s['word']))
    require(selected and any(x['word']==word for x in selected),'Original donor present')
    counts=Counter(s['word'] for s in selected);texts=[]
    for text,count in sorted(counts.items()):
        texts.append(dict(word=text,physical_multiplicity=count,total_ones=text.count('1'),required_prefix_zeros=text[1:r+1].count('0')))
    mx=max(t['total_ones'] for t in texts);mn=min(t['required_prefix_zeros'] for t in texts)
    screen=dict(physical_bank_size=len(physical),compatible_physical_records=len(selected),distinct_texts=len(texts),
        selected=selected,texts=texts,max_full_ones=mx,min_required_prefix_zeros=mn,
        capacity_zero_lower_bound=max(0,r-mx),any_text_all_required_ones=mn==0,
        target_activation='excluded-in-saved-donor-envelope' if mn>0 else 'individual-text-eligible-joint-feasibility-unresolved',
        copy_eligibility_filter=False,ones_filter=False,full_source_census=False)
    return dict(status='certified',geometry=geometry,capacity=capacity,donor_screen=screen,
        scope=dict(target_AND_only=True,whole_H2_equality_claim=False,new_source_reads=0,new_H_passes=0,
                   global_historical_existence='unresolved outside declared envelopes',probability_measure=None))


def fixtures():
    groups=0;literal=0
    for n in range(1,9):
        strings=[''.join(v) for v in product('01',repeat=n)]
        for w in range(n+1):
            words=[s for s in strings if s.count('1')==w]
            for r in range(n+1):
                actual=[s[:r].count('0') for s in words]
                require((min(actual),max(actual))==bounds(n,w,r),'Exhaustive sharp capacity')
                groups+=1
        for s in strings:
            for r in range(1,n):
                for before in ['(01)','((11)0)']:
                    chunk=before+'('+s[:r]
                    out=re.sub(r'\(([01]+)\)',lambda m:str(int('0' not in m[1])),chunk)
                    require(out[-r-1:]=='('+s[:r],'Unclosed suffix copied')
                    literal+=1
    # Repeated copy token counts once for the necessary source capacity.
    require(len(set([1,1,2]))==2 and bounds(3,2,2)[0]==0,'Alias capacity')
    return dict(status='passed',capacity_groups=groups,literal_suffix_cases=literal,alias_checks=1)
