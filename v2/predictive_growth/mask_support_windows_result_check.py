"""Separate B6ei verifier: binary arrays, literal delimiter pairs, exact buckets."""
from array import array
from collections import Counter, defaultdict
import datetime
import gc
import hashlib
import json
from pathlib import Path
import struct
import time
import psutil


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest().upper()


def check(ok, message):
    if not ok:
        raise ValueError(message)


class LiteralDAG:
    def __init__(self, raw, guard=lambda: None):
        magic, version, count, root, flags = struct.unpack_from('<8sIIII', raw)
        check((magic,version,root,flags)==(b'HSIOPSD2',1,count-1,0), 'DAG header')
        check(0<count<=8000000 and len(raw)<=128<<20, 'DAG budget')
        self.tags=bytearray(); self.a=array('Q'); self.b=array('Q'); self.length=array('Q')
        bits=array('Q'); ones=array('Q'); used=bytearray(count); pos=24
        for i in range(count):
            if i%4096==0: guard()
            tag=raw[pos];pos+=1;x=y=nb=no=0
            if tag==0: n=0
            elif tag in (1,2): n=1
            elif tag==3:
                x,y=struct.unpack_from('<QQ',raw,pos);pos+=16
                check(x>0 and y in (0,x),'Homogeneous run');n=nb=x;no=y
            elif tag==5:
                x,y=struct.unpack_from('<II',raw,pos);pos+=8
                check(x<i and y<i and self.length[x]>0 and self.length[y]>0,'Backward children')
                used[x]=used[y]=1;n=self.length[x]+self.length[y];nb=bits[x]+bits[y];no=ones[x]+ones[y]
            else: raise ValueError('Nonliteral DAG tag')
            check(n<2**63,'Length bound')
            self.tags.append(tag);self.a.append(x);self.b.append(y);self.length.append(n);bits.append(nb);ones.append(no)
        check(pos==len(raw) and all(used[:root]),'Complete reachable DAG')
        self.root=root;self.summary=dict(chars=self.length[root],bits=bits[root],ones=ones[root])

    def text(self, start, stop, guard=lambda: None):
        check(0<=start<=stop<=self.length[self.root] and stop-start<=16384,'Slice bound')
        pending=[(self.root,start,stop)];out=[];steps=0
        while pending:
            node,a,z=pending.pop();steps+=1
            if steps%1024==0:guard()
            if a==z:continue
            tag=self.tags[node]
            if tag==5:
                x,y=self.a[node],self.b[node];n=self.length[x]
                if z>n:pending.append((y,max(0,a-n),z-n))
                if a<n:pending.append((x,a,min(z,n)))
            elif tag in (1,2):out.append('(' if tag==1 else ')')
            elif tag==3:out.append(('1' if self.b[node] else '0')*(z-a))
            else:raise ValueError('Empty node reached by nonempty interval')
        result=''.join(out);check(len(result)==stop-start,'Exact slice length');return result


def parse(text):
    stack=[];pairs=[];children=defaultdict(list);prefix_bits=[0];prefix_ones=[0];left=0
    for i,c in enumerate(text):
        check(c in '01()','Literal alphabet')
        prefix_bits.append(prefix_bits[-1]+(c in '01'));prefix_ones.append(prefix_ones[-1]+(c=='1'))
        if c=='(':stack.append(i)
        elif c==')':
            if not stack:left+=1;continue
            a=stack.pop();pairs.append((a,i+1))
            if stack:children[stack[-1]].append(a)
    ranks={};groups=[];coverage=Counter()
    if left:coverage['left_boundary_closings']=left
    for a,z in pairs:
        childranks=[ranks[c] for c in children[a]]
        nb=prefix_bits[z]-prefix_bits[a];no=prefix_ones[z]-prefix_ones[a]
        r=0 if (not nb and not childranks) or 0 in childranks else 1+max(childranks,default=0)
        check(r<=64,'Rank ceiling');ranks[a]=r;coverage['complete_groups']+=1
        reason='blocked-rank0' if r==0 else 'rank1' if r==1 else 'over1024chars' if z-a>1024 else 'under8bits' if nb<8 else 'admitted'
        coverage[reason]+=1
        if reason=='admitted':groups.append(dict(start=a,stop=z,rank=r,bits=nb,ones=no,word=text[a:z]))
    coverage['right_boundary_opens']=len(stack)
    return groups,dict(coverage)


def classify(windows):
    words={};records=[];seen=set();duplicates=0
    for w in windows:
        for g in w['scan']['groups']:
            key=(w['depth'],w['start']+g['start'],w['start']+g['stop'])
            if key in seen:duplicates+=1;continue
            seen.add(key);words[g['word']]={k:g[k] for k in ('rank','bits','ones')};records.append((key,g['word']))
    ordered=sorted(words);ids={w:i for i,w in enumerate(ordered)}
    types=[dict(id=ids[w],word=w,mask=''.join('b' if c in '01' else c for c in w),**words[w]) for w in ordered]
    buckets=defaultdict(list)
    for t in types:buckets[t['mask']].append(t['id'])
    classes=[dict(mask=m,type_ids=buckets[m]) for m in sorted(buckets)]
    def counts(selected):
        local=defaultdict(list)
        for w in selected:local[types[ids[w]]['mask']].append(w)
        return dict(distinct_words=len(selected),mask_classes=len(local),nontrivial_classes=sum(len(v)>1 for v in local.values()),
                    equal_ones_nontrivial_classes=sum(max(Counter(w.count('1') for w in v).values())>1 for v in local.values()))
    bydepth={str(d):dict(occurrences=sum(k[0]==d for k,w in records),**counts({w for k,w in records if k[0]==d})) for d in (22,23,24)}
    total=counts(set(words))
    return dict(types=types,classes=classes,occurrences=[dict(depth=k[0],start=k[1],stop=k[2],type_id=ids[w]) for k,w in records],
                duplicate_coordinates=duplicates,by_depth=bydepth,nontrivial_classes=total['nontrivial_classes'],
                equal_ones_nontrivial_classes=total['equal_ones_nontrivial_classes'],compatible_historical_cohort_certified=False,repeated_text_is_not_ancestry=True)


def verify(root, run, config):
    start=time.monotonic();process=psutil.Process();peak=0
    load=lambda p:json.loads(p.read_text(encoding='utf8'))
    manifest=load(run/'manifest.json');cfg=load(config);prior=manifest['cumulative_seconds']
    def guard():
        nonlocal peak
        peak=max(peak,process.memory_info().rss)
        check(time.monotonic()-start<=120 and prior+time.monotonic()-start<=870 and peak<=4<<30,'Verification resource ceiling; 30s closure reserve')
        check(datetime.datetime.now(datetime.timezone.utc)<datetime.datetime.fromisoformat(cfg['checkpoint']),'Human checkpoint')
    check(manifest['status']=='completed' and sha(config)==manifest['validation_sha256'] and cfg['status']=='approved','Approved completed run')
    check(manifest['inputs']==cfg['inputs'],'Manifest inputs')
    for row in cfg['inputs']:
        guard();p=root/row['path'];check(p.stat().st_size==row['bytes'] and sha(p)==row['sha256'],'Input '+row['path'])
    for name,row in manifest['artifacts'].items():
        guard();p=run/name;check(p.stat().st_size==row['bytes'] and sha(p)==row['sha256'],'Artifact '+name)
    bindings=load(root/cfg['bindings']);copies=load(root/cfg['copies']);copy22=load(root/cfg['copy22'])
    selection=load(run/'selection_before_payload.json');expected=[]
    for d in (22,23,24):
        src=bindings[str(d)];n=src['summary']['chars']
        for i in range(16):
            a,z=i*n//16,(i+1)*n//16;h=int(hashlib.sha256(f'B6ei-v1:{d}:{i}:{src["sha256"]}'.encode('ascii')).hexdigest(),16)
            a+=h%(z-a-16384+1);expected.append(dict(depth=d,stratum=i,start=a,stop=a+16384))
    check(selection['windows']==expected and selection['source_bindings']==bindings,'Fixed complete plan')
    windows=[];coverage={};stored=0
    for d in (22,23,24):
        guard();src=bindings[str(d)];raw=(root/src['path']).read_bytes();check(hashlib.sha256(raw).hexdigest().upper()==src['sha256'],'Source hash')
        dag=LiteralDAG(raw,guard);check(dag.summary=={k:src['summary'][k] for k in dag.summary},'Complete source counts')
        n=copy22['predecessor_chars'] if d==22 else copies[str(d)]['predecessor_chars'];aggregate=Counter()
        for p in (p for p in expected if p['depth']==d):
            guard();w=load(run/f'B{d}_window{p["stratum"]:02d}.json');check(all(w[k]==v for k,v in p.items()),'Window coordinates')
            text=dag.text(p['start'],p['stop'],guard);check(w['text']==text and w['predecessor_chars']==n,'Source literal membership')
            groups,cov=parse(text)
            for g in groups:
                a,z=p['start']+g['start'],p['start']+g['stop'];loc=dict(region='outside-or-crossing-direct-copies',predecessor_interval=None)
                for label,offset in (('copy1',0),('copy2',n+2)):
                    if offset<=a<z<=offset+n:loc=dict(region=label,predecessor_interval=[a-offset,z-offset])
                g['copy_location']=loc
            check(w['scan']==dict(groups=groups,coverage=cov,enclosing_groups_without_delimiters_unobservable=True),'All parsed groups and exclusions')
            aggregate.update(cov);windows.append(w);stored+=sum(len(g['word']) for g in groups)
        coverage[str(d)]=dict(aggregate);del dag,raw;gc.collect()
        print(f'B6ei independent check | B{d} 16/16 source slices and all groups verified | {time.monotonic()-start:.2f}s',flush=True)
    support=classify(windows);check(load(run/'support.json')==support,'All exact mask memberships and multiplicities')
    summary=load(run/'summary.json');expected_summary=dict(status='completed',windows=48,literal_chars=786432,admitted_occurrences=len(support['occurrences']),
        stored_group_chars=stored,distinct_types=len(support['types']),mask_classes=len(support['classes']),nontrivial_classes=support['nontrivial_classes'],
        equal_ones_nontrivial_classes=support['equal_ones_nontrivial_classes'],by_depth=support['by_depth'],coverage=coverage,
        duplicate_coordinates=support['duplicate_coordinates'],new_H_P_passes=0,association_scores=0,historical_cohort_certified=False,full_census=False)
    check(summary==expected_summary,'Exact summary');guard()
    return dict(status='verified',inputs=len(cfg['inputs']),artifacts=len(manifest['artifacts']),windows=48,summary=summary,
                elapsed_seconds=time.monotonic()-start,cumulative_seconds=prior+time.monotonic()-start,rss_peak_bytes=peak,
                main_manifest_sha256=sha(run/'manifest.json'),checker_sha256=sha(Path(__file__)),independent_source_identity=False,
                independent_decoder_and_literal_reconstruction=True,genealogy_certified=False)


if __name__=='__main__':
    import sys
    root,run,config,output=map(Path,sys.argv[1:])
    result=verify(root,run,config)
    with output.open('x',encoding='utf8') as f:json.dump(result,f,indent=2)
    print('B6ei result check VERIFIED',flush=True)
