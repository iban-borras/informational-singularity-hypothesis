"""B6fc literal H trace with exact source-span provenance."""
import re
from collections import defaultdict
from .historical_bridge_certificate import require
from .nonprimitive_uniqueness import construct


def sources(guard=lambda:None):
    _,frames,_=construct('111111',guard)
    return [(n,frames[n-1]) for n in (4,5,6)]


def tokenize(source,a,z,chunk):
    out=[];cursor=a
    for m in re.finditer(r'\([01]+\)',source[a:z]):
        lo,hi=a+m.start(),a+m.end()
        out.extend(dict(value=source[i],kind='copy',source=[i,i+1],chunk=chunk) for i in range(cursor,lo))
        out.append(dict(value=str(int('0' not in m[0])),kind='and',source=[lo,hi],chunk=chunk));cursor=hi
    out.extend(dict(value=source[i],kind='copy',source=[i,i+1],chunk=chunk) for i in range(cursor,z))
    return out


def describe(word):
    runs=[];groups=defaultdict(dict);depth=0;minimum=0
    for c in word:
        depth+=(c=='(')-(c==')');minimum=min(minimum,depth)
    for m in re.finditer('[01]+',word):
        a,z=m.span();left=word[a-1] if a else '#';right=word[z] if z<len(word) else '#'
        r=dict(span=[a,z],word=m[0],left=left,right=right,primitive=(left,right)==('(',')'));runs.append(r)
        if not r['primitive']:groups[(len(m[0]),m[0].count('1'))].setdefault(m[0],[]).append([a,z])
    collisions=[dict(length=l,ones=o,words=[dict(word=w,spans=spans) for w,spans in sorted(ws.items())]) for (l,o),ws in sorted(groups.items()) if len(ws)>1]
    return dict(runs=runs,collisions=collisions,balance=dict(final=depth,minimum=minimum,balanced=depth==0 and minimum>=0))


def trace(source,geometry,guard=lambda:None):
    outer,inner,overlap=(geometry[k] for k in ('outer','inner','overlap'));require(0<overlap<inner and outer>0 and len(source)<=4096,'Geometry/source cap')
    full=tokenize(source,0,len(source),-1);pword=''.join(t['value'] for t in full);leaves=[t['source'] for t in full if t['kind']=='and'];blocks=[];chunks=[];pos=0
    while pos<len(source):
        guard();end=min(pos+outer,len(source));cut=end-pos
        if cut==outer:
            depth=0;last=0
            for i,c in enumerate(source[pos:end],1):
                depth+=(c=='(')-(c==')')
                if depth==0:last=i
            cut=last or cut
        stop=pos+cut;blocks.append(dict(start=pos,read_stop=end,stop=stop));a=pos;ordinal=0;previous_stop=None
        while a<stop:
            guard();z=min(a+inner,stop);cid=len(chunks);tokens=tokenize(source,a,z,cid);drop=overlap if ordinal and len(tokens)>overlap else 0
            ov=0 if previous_stop is None else len(tokenize(source,a,previous_stop,-1))
            chunks.append(dict(id=cid,block=len(blocks)-1,ordinal=ordinal,start=a,stop=z,drop=drop,transformed_overlap_chars=ov,tokens=tokens));require(len(chunks)<=512,'Chunk cap')
            previous_stop=z;a=z-overlap if z<stop else z;ordinal+=1
        pos=stop
    boundaries=sorted({v for c in chunks for v in (c['start'],c['stop'])});unsafe=[dict(position=x,leaf=[a,z]) for x in boundaries for a,z in leaves if a<x<z]
    kept=[];raw=[];joins=[]
    for c in chunks:
        raw.extend(c['tokens'])
        if kept and c['tokens'][c['drop']:]:joins.append(len(kept))
        kept.extend(c['tokens'][c['drop']:])
    actual=''.join(t['value'] for t in kept);no_trim=''.join(t['value'] for t in raw);lookup={(tuple(t['source']),t['kind'],t['value']):i for i,t in enumerate(full)}
    indices=[lookup.get((tuple(t['source']),t['kind'],t['value'])) for t in kept];trim_bad=[c['id'] for c in chunks if c['drop']!=c['transformed_overlap_chars']]
    protected=not unsafe and not trim_bad
    if protected:require(indices==list(range(len(full))) and actual==pword,'Protected H=P theorem')
    return dict(geometry=geometry,blocks=blocks,chunks=chunks,unsafe_boundaries=unsafe,trim_mismatch_chunks=trim_bad,global_P=pword,actual=actual,no_trim=no_trim,actual_description=describe(actual),no_trim_description=describe(no_trim),global_description=describe(pword),joins=joins,global_indices=indices,protected=protected,same_word_as_global_P=actual==pword)


def witness(record):
    if not record['actual_description']['collisions']:return None
    c=record['actual_description']['collisions'][0];chosen=[(r['word'],r['spans'][0]) for r in c['words'][:2]];tokens=[t for chunk in record['chunks'] for t in chunk['tokens'][chunk['drop']:]];out=[]
    for w,(a,z) in chosen:
        run=next(r for r in record['actual_description']['runs'] if r['span']==[a,z]);out.append(dict(**run,images=tokens[a:z],crossed_joins=[j for j in record['joins'] if a<j<z],adjacent_joins=[j for j in record['joins'] if a-1<=j<=z+1],positions_without_global_P_image=[i for i in range(a,z) if record['global_indices'][i] is None]))
    rawwords={r['word'] for r in record['no_trim_description']['runs'] if not r['primitive']}
    return dict(length=c['length'],ones=c['ones'],runs=out,both_words_nonprimitive_without_trim=all(w in rawwords for w,_ in chosen),output_balance=record['actual_description']['balance'])


def fixtures():
    safe=trace('1(01)1(10)1',dict(outer=100,inner=6,overlap=1))
    require(safe['protected'] and safe['actual']=='10101','Safe overlap cancellation')
    split=trace('(01)1',dict(outer=100,inner=3,overlap=1))
    require(split['unsafe_boundaries'] and not split['protected'] and split['actual']=='(01)1' and split['global_P']=='01','Split primitive prevents local collapse')
    collision=describe('(0)01(0)10(0)')['collisions']
    require(len(collision)==1 and collision[0]['length']==2 and collision[0]['ones']==1 and [w['word'] for w in collision[0]['words']]==['01','10'],'Maximal nonprimitive collision')
    return dict(status='passed',checks=3)
