"""B6af fixed-window contrasts; input overlap and output trim are separate."""
from collections import Counter

from . import cut_windows as maps
from .historical_bridge_certificate import require


CASES=(('baseline',500000000,10000),('no_trim',500000000,0),
       ('m_plus_512',500000512,10000),('m_plus_512_no_trim',500000512,0))


def chunks(outer,inner,overlap):
    require(0<=overlap<inner,'Invalid input overlap')
    result=[]
    for block,(start,_,stop,_) in enumerate(outer):
        a,j=start,0
        while a<stop:
            b=min(a+inner,stop)
            result.append(dict(id=len(result),block=block,ordinal=j,start=a,stop=b))
            a=b-overlap if b<stop else b;j+=1
    return result


def intersects(window,chunk):
    return max(window['start'],chunk['start'])<min(window['stop'],chunk['stop'])


def retrim(rows,chunk,pruned_chars,trim):
    require(trim>=0,'Negative output trim')
    drop=trim if chunk['ordinal'] and pruned_chars>trim else 0
    return [maps.row(dict(id=r['window']),chunk,*r['input_chars'],r['support'],
        r['kind']=='partial-leaf-copy',r['pre_offset'],drop,r['zeros']) for r in rows]


def signature(window,rows):
    """Unique input positions: C any retained copy, A AND only, X no image."""
    result=['.' if c not in '01' else 'X' for c in window['text']];base=window['start']
    for r in rows:
        if not r['retained']:continue
        a,b=r['input_chars']
        for p in range(a if r['kind']=='and' else r['kept_from'],b):
            q=p-base
            require(result[q]!='.','Map includes a parenthesis')
            if r['kind']!='and':result[q]='C'
            elif result[q]=='X':result[q]='A'
    return ''.join(result)


def compare(window,rows):
    result=maps.compare(window,rows);s=signature(window,rows)
    r=result['reference']
    require((s.count('C'),s.count('A'),s.count('X'))==
        (r['retained_copy_bits'],r['retained_AND_only_bits'],r['no_retained_image_bits']),
        'Input signature/count mismatch')
    return dict(result,input_signature=s)


def trim_invariants(trimmed,untrimmed):
    require(trimmed['window']==untrimmed['window'],'Trim pair window mismatch')
    require(untrimmed['reference']['no_retained_image_bits']==0,'No-trim loses an input bit')
    require(len(trimmed['controls'])==len(untrimmed['controls']),'Control cardinality')
    for left,right in zip([trimmed['reference']]+trimmed['controls'],
                          [untrimmed['reference']]+untrimmed['controls']):
        require(set(left['sensitive_offsets'])<=set(right['sensitive_offsets']),'Trim sensitivity not monotone')
        if 'label' in left:
            require((left['label'],left['text'],left['sha256'])==
                    (right['label'],right['text'],right['sha256']),'Control identity mismatch')
            require(left['changed_output_tokens']<=right['changed_output_tokens'],'Trim response not monotone')


def contrast(baseline,result):
    require(len(baseline['input_signature'])==len(result['input_signature']),'Signature lengths differ')
    transitions=Counter(a+b for a,b in zip(baseline['input_signature'],result['input_signature']) if a!='.')
    before=set(baseline['reference']['sensitive_offsets']);after=set(result['reference']['sensitive_offsets'])
    return dict(transitions=dict(sorted(transitions.items())),sensitivity_gained=sorted(after-before),
                sensitivity_lost=sorted(before-after),same_signature=baseline['input_signature']==result['input_signature'])


def aggregate(results):
    fields=('bits','retained_copy_bits','retained_AND_only_bits','no_retained_image_bits',
            'sensitive_bits','copied_image_count','retained_AND_tokens')
    total={k:sum(r['reference'][k] for r in results) for k in fields}
    return dict(total,windows=len(results),controls=sum(len(r['controls']) for r in results),
        controls_changing_output=sum(c['changed_output_tokens']>0 for r in results for c in r['controls']),
        controls_changing_sensitivity=sum(c['sensitive_offsets']!=r['reference']['sensitive_offsets']
                                         for r in results for c in r['controls']),
        changed_output_tokens_sum=sum(c['changed_output_tokens'] for r in results for c in r['controls']))
