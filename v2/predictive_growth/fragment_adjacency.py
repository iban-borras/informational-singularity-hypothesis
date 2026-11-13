"""Exact composition of retained chunk fragments, keeping structural separators."""
import hashlib
import re
from .historical_bridge_certificate import require


def analyze(record):
    runs=[];offset=0;previous='#';pending=None
    for chunk in record['chunks']:
        tokens=chunk['tokens'];drop=chunk['drop']
        word=''.join(t['value'] for t in tokens[drop:])
        for match in re.finditer(r'[01]+|[()]',word):
            part=match[0];a,z=match.span()
            if part[0] in '01':
                piece=dict(chunk=chunk['id'],local=[drop+a,drop+z],word=part,images=tokens[drop+a:drop+z])
                if pending is None:pending=dict(span=[offset+a,offset+z],word=part,left=previous,pieces=[piece])
                else:
                    pending['span'][1]=offset+z;pending['word']+=part;pending['pieces'].append(piece)
            else:
                if pending is not None:
                    pending['right']=part;pending['primitive']=(pending['left'],part)==('(',')');runs.append(pending);pending=None
                previous=part
        offset+=len(word)
    if pending is not None:
        pending['right']='#';pending['primitive']=False;runs.append(pending)
    actual=''.join(t['value'] for c in record['chunks'] for t in c['tokens'][c['drop']:])
    require(actual==record['actual'],'Retained text reconciliation')
    groups={}
    for run in runs:
        if not run['primitive']:groups.setdefault((len(run['word']),run['word'].count('1')),set()).add(run['word'])
    depth=minimum=0
    for char in actual:
        depth+=(char=='(')-(char==')');minimum=min(minimum,depth)
    summary=dict(runs=len(runs),nonprimitive_runs=sum(not r['primitive'] for r in runs),seam_runs=sum(len(r['pieces'])>1 for r in runs),seam_nonprimitive_runs=sum(len(r['pieces'])>1 and not r['primitive'] for r in runs),collision_classes=sum(len(s)>1 for s in groups.values()),balanced=depth==0 and minimum>=0,word_sha256=hashlib.sha256(actual.encode()).hexdigest().upper())
    return dict(runs=runs,summary=summary)


def select(record,analysis):
    groups={}
    for run in analysis['runs']:
        if not run['primitive']:groups.setdefault((len(run['word']),run['word'].count('1')),{}).setdefault(run['word'],run)
    for (length,ones),words in sorted(groups.items()):
        if len(words)>1:
            return dict(length=length,ones=ones,runs=[words[w] for w in sorted(words)[:2]],balanced=analysis['summary']['balanced'])
    return None
