"""B6ex independent Graph reconstruction, forward spans and donor matching."""
import argparse
from collections import Counter
import datetime
import json
import itertools
from pathlib import Path
import re
import time
import psutil
from . import operation_state_graph as graph
from .historical_frame_response_check import dispatch
from .seam_capacity_search_check import ROOT, read, sha, text, verify_span, matching, literal_into, fixtures as prior_fixtures

OLD = ([229072718,229072825], [458014631,458014746])
COPY_SHIFT = 90362617150
ANCESTOR_SIZE = COPY_SHIFT-2


def reconstruct(cfg, guard):
    binding = read(ROOT/cfg['bindings'])['23']
    assert binding['path'] == cfg['source'] and sha(ROOT/cfg['source']) == binding['sha256']
    bridge = read(ROOT/cfg['bridge'])
    obs23 = next(x for x in bridge['observations'] if x['depth'] == 23)
    obs24 = next(x for x in bridge['observations'] if x['depth'] == 24)
    assert obs23['terminal_ones'] < obs23['terminal_bits']
    assert obs24['pass_curve'][0]['output_chars'] > 30000000000
    g = graph.decode((ROOT/cfg['source']).read_bytes(),16<<20)
    assert all(tag != graph.OPAQUE and (tag != graph.RUN or data[1] in (0,data[0])) for tag,data in g.nodes)
    native = g.add
    def add(tag,data=None):
        if len(g.nodes)%1024 == 0: guard()
        assert len(g.nodes) < 8000000
        return native(tag,data)
    g.add = add
    frame = g.join([g.add(graph.OPEN),g.root,g.add(graph.RUN,(1,0)),g.add(graph.CLOSE),g.add(graph.RUN,(1,1))])
    blocks,chunks = dispatch(g,frame,(30000000000,500000000,10000),guard)
    prior = read(ROOT/cfg['prior_schedule'])
    assert chunks == prior['chunks'] and [[b['start'],b['read_stop'],b['process_stop']] for b in blocks] == prior['blocks']
    prefix,segments,roots = 0,[],{}
    for c in chunks[:16]:
        guard(); root = g.sub(frame,c['start'],c['stop']); roots[c['id']] = root
        p = g.prune(root); n = g.summaries[p].chars
        drop = 10000 if c['ordinal'] and n>10000 else 0
        start = g.summaries[prefix].chars
        prefix = g.cat(prefix,g.sub(p,drop,n))
        segments.append(dict(chunk=c['id'],pruned_chars=n,drop=drop,output=[start,g.summaries[prefix].chars]))
    n = g.summaries[prefix].chars
    assert n < 30000000000
    last = g.last_depth(prefix)
    bound = n if last in (None,0) else last
    return g,frame,prefix,chunks,roots,segments,n,last,bound


def source_leaf(g,frame,x):
    left = g.summaries[g.sub(frame,0,x)]
    right = g.summaries[g.sub(frame,x+1,g.summaries[frame].chars)]
    if left.last != '(' or right.first != ')': return None,None
    a,z = x-left.tail-1,x+right.head+2
    shift = next((v for v in (1,COPY_SHIFT+1) if v<=a<z<=v+ANCESTOR_SIZE),None)
    return [a,z],None if shift is None else [a-shift,z-shift]


def target_images(g,prefix,a,z,bound,inner=500000000,overlap=10000):
    images=[]
    for j in range(bound//(inner-overlap)+1):
        start=j*(inner-overlap); stop=start+inner
        if stop>bound or not start<=a<z<=stop: continue
        root=g.sub(prefix,start,stop); p=g.prune(root); n=g.summaries[p].chars
        q=g.summaries[g.prune(g.sub(root,0,a-start))].chars
        drop=overlap if j and n>overlap else 0
        if q>=drop: images.append(dict(chunk=j,start=start,stop=stop,pre_offset=q,drop=drop,retained_offset=q-drop))
    return images


def verify(cfg,run,guard):
    report=read(run/'report.json'); pool=read(run/'pool_before_assignments.json')
    g,frame,prefix,chunks,roots,segments,n,last,bound=reconstruct(cfg,guard)
    cert=report['prefix_certificate']
    assert report['source']==read(ROOT/cfg['bindings'])['23'] and report['geometry']==[30000000000,500000000,10000]
    assert cert['segments']==segments and cert['prefix_chars']==n and cert['last_zero']==last and cert['coverage_bound']==bound
    assert cert['coverage_reason']==('no-positive-zero-through-prefix' if last in (None,0) else 'last-positive-zero-lower-bound')
    assert cert['segments'][:3]==read(ROOT/cfg['prior_prefix'])['segments']
    assert read(run/'selection_before_response.json')==dict(chunk_ids=list(range(16)),seams=[s['output'][0] for s in segments[1:]],excluded_targets=list(OLD),prefix_certificate=cert)
    screening=read(run/'screen_before_pool.json')
    assert len(screening)==len(report['contexts'])
    for before,after in zip(screening,report['contexts']):
        for key,value in before.items():
            if key=='tokens':
                assert len(value)==len(after[key])
                for a,b in zip(value,after[key]): assert all(b[k]==v for k,v in a.items())
            elif key=='status' and value=='ready-for-pool':
                assert after[key] in ('blocked-before-joint-search','joint-infeasible','joint-feasible','unresolved-state-cap')
            else: assert after[key]==value
    assert report['pool_origins']==len(pool) and 117<=len(pool)<=149
    old=read(ROOT/cfg['support'])['origins']; assert len(old)==117
    expected_origins={tuple(o['origin']):o['word'] for o in old}
    assert len(report['contexts'])==15
    checked=[]; survivor_rows=[]; expected_new=set()
    for row,segment in zip(report['contexts'],segments[1:]):
        guard(); seam=segment['output'][0]; assert row['seam']==seam
        left=g.summaries[g.sub(prefix,0,seam)]; right=g.summaries[g.sub(prefix,seam,n)]
        crossing=left.last=='(' and right.first==')' and left.tail>0 and right.head>0
        if not crossing:
            assert row['status']=='no-primitive-bit-interior-crossing'; checked.append(dict(seam=seam,status=row['status'])); continue
        a,z=seam-left.tail-1,seam+right.head+1; assert row['leaf']==[a,z]
        if [a,z] in OLD:
            assert row['status']=='excluded-old-target'; checked.append(dict(seam=seam,status=row['status'])); continue
        if z-a-2>512:
            assert row['status'].startswith('unresolved'); checked.append(dict(seam=seam,status=row['status'])); continue
        images=target_images(g,prefix,a,z,bound)
        assert row['H2_images']==images
        if not images:
            assert row['status'].startswith('unresolved'); checked.append(dict(seam=seam,status=row['status'])); continue
        word=text(g,prefix,a,z,514); assert re.fullmatch(r'\([01]+\)',word) and row['word']==word
        assert row['original_AND']==int('0' not in word)
        if row['original_AND']:
            assert row['status']=='already-active'; checked.append(dict(seam=seam,status=row['status'])); continue
        assert [t['position'] for t in row['tokens']]==list(range(a+1,z-1))
        invariant=[]
        for t in row['tokens']:
            guard(); p=t['position']; s=next(s for s in segments if s['output'][0]<=p<s['output'][1]); c=chunks[s['chunk']]
            q=p-s['output'][0]+s['drop']; x,y=t['source']
            assert t['chunk']==c['id'] and t['q']==q and str(t['value'])==word[p-a]
            verify_span(g,roots[c['id']],q,x-c['start'],y-c['start'],t['kind'],str(t['value']))
            if t['kind']=='and' and t['value']==0: invariant.append(p)
        assert row['invariant_AND0']==len(invariant)
        if invariant:
            assert row['status']=='blocked-invariant-AND0'; checked.append(dict(seam=seam,status=row['status'],invariant_zero_terms=len(invariant))); continue
        oversized=False
        for t in row['tokens']:
            if t['kind']=='copy':
                leaf,origin=source_leaf(g,frame,t['source'][0]); assert t['source_leaf']==leaf and t['source_origin']==origin
                oversized |= leaf is not None and leaf[1]-leaf[0]>512
        if oversized:
            assert row['status']=='unresolved-source-leaf-cap'; checked.append(dict(seam=seam,status=row['status'])); continue
        survivor_rows.append(row)
        for t in row['tokens']:
            if t['kind']=='copy' and t['source_origin'] is not None:
                a0,z0=t['source_origin']
                if z0-a0<=512 and (a0,z0) not in expected_origins: expected_new.add((a0,z0))
    assert len(expected_new)<=32
    expected_keys=list(expected_origins)+sorted(expected_new)
    assert len(pool)==len(expected_keys)
    sites=[]
    for i,(o,key) in enumerate(zip(pool,expected_keys)):
        guard(); a,z=key; w=text(g,frame,a+1,z+1,512)
        assert re.fullmatch(r'\([01]+\)',w) and o['word']==w and o['id']==i and o['added']==(i>=117)
        expected_sites=[[a+1,z+1],[a+COPY_SHIFT+1,z+COPY_SHIFT+1]]
        assert o['sites']==expected_sites
        if i<117: assert w==expected_origins[key]
        for lo,hi in expected_sites:
            assert text(g,frame,lo,hi,512)==w; sites.append((lo,hi,i))
        allowed=sorted({p['word'] for p in pool if len(p['word'])==len(w) and p['word'].count('1')==w.count('1')})
        assert o['allowed']==allowed
    sites.sort(); assert all(a[1]<=b[0] for a,b in zip(sites,sites[1:]))
    for row in survivor_rows:
        required={}; constants=[]
        for t in row['tokens']:
            x,y=t['source']; oid=off=None
            if t['kind']=='copy':
                hits=[(lo,hi,i) for lo,hi,i in sites if lo<x<hi-1]
                assert len(hits)<=1
                if hits:
                    lo,hi,oid=hits[0]; off=x-lo; required.setdefault(oid,set()).add(off)
                else: constants.append(dict(position=t['position'],value=t['value'],reason='fixed-complement'))
            else:
                assert all(not(max(lo,x)<min(hi,y)) or (lo,hi)==(x,y) for lo,hi,i in sites)
                constants.append(dict(position=t['position'],value=t['value'],reason='invariant-AND1'))
            assert t['origin']==oid and t['offset']==off
        required={i:sorted(v) for i,v in required.items()}
        assert row['requirements']=={str(i):v for i,v in sorted(required.items())} and row['constants']==constants
        filters=[]
        for i,offsets in sorted(required.items()):
            o=pool[i]; allowed=[w for w in o['allowed'] if all(w[p]=='1' for p in offsets)]
            filters.append(dict(origin=i,distinct_required=len(offsets),available_ones=o['word'].count('1'),capacity_pass=len(offsets)<=o['word'].count('1'),eligible_texts=allowed))
        assert row['filters']==filters
        zeros=sum(c['value']==0 for c in constants); cap=all(f['capacity_pass'] for f in filters); exact=all(f['eligible_texts'] for f in filters)
        assert (row['fixed_zero_terms'],row['capacity_pass'],row['exact_text_pass'],row['original_AND'])==(zeros,cap,exact,int('0' not in row['word']))
        if row['original_AND']: assert row['status']=='already-active'
        elif zeros or not cap or not exact: assert row['status']=='blocked-before-joint-search'
        else:
            candidate=matching(pool,required)
            if row['status']=='joint-infeasible': assert candidate is None
            elif row['status']=='joint-feasible':
                assert candidate is not None
                chosen=row['joint']['assignment']; assert len(chosen)==len(pool) and Counter(chosen)==Counter(o['word'] for o in pool)
                for i,w in enumerate(chosen): assert w in pool[i]['allowed'] and all(w[p]=='1' for p in required.get(i,[]))
                replacements=[(lo,hi,chosen[i]) for lo,hi,i in sites if chosen[i]!=pool[i]['word']]
                pieces=[]; cursor=0
                for lo,hi,w in replacements: pieces.extend([g.sub(frame,cursor,lo),literal_into(g,w)]); cursor=hi
                pieces.append(g.sub(frame,cursor,g.summaries[frame].chars)); alt=g.join(pieces); parts=[]
                for s in segments:
                    guard(); c=chunks[s['chunk']]; p=g.prune(g.sub(alt,c['start'],c['stop'])); assert g.summaries[p].chars==s['pruned_chars']; parts.append(g.sub(p,s['drop'],s['pruned_chars']))
                ap=g.join(parts); a,z=row['leaf']; target=text(g,ap,a,z,514); assert target=='('+'1'*(z-a-2)+')'
                assert row['physical_witness']['target_word']==target
                assert row['physical_witness']['changed_sites']==len(replacements)
                for im in row['H2_images']:
                    p=g.prune(g.sub(ap,im['start'],im['stop'])); assert text(g,p,im['pre_offset'],im['pre_offset']+1)=='1'
            else: assert row['status']=='unresolved-state-cap'
        checked.append(dict(seam=row['seam'],status=row['status'],full_source_tokens=len(row['tokens']),fixed_zero_terms=zeros))
    rows=report['contexts']
    assert read(run/'summary.json')==dict(status='completed',selected_seams=len(rows),statuses=dict(Counter(c['status'] for c in rows)),added_origins=len(expected_new),pool_origins=len(pool),contexts_with_requirements=sum(bool(c.get('requirements')) for c in rows),joint_searches=sum('joint' in c for c in rows),physical_activations=sum('physical_witness' in c for c in rows),new_complete_H_passes=0,source_depth=23,full_source_census=False,target_response_only=True,probability_measure=None)
    return dict(status='passed',contexts=checked,prefix_chars=n,pool_origin_count=len(pool),added_origins=len(expected_new),engine='Graph forward span checks and donor matching; producer not imported')


def fixtures():
    out=prior_fixtures()
    from .historical_frame_response_check import literal_graph
    for value in ('((01)1)0','(101)0','0011'):
        g=literal_graph(value)
        for x,ch in enumerate(value):
            if ch not in '01': continue
            leaf,_=source_leaf(g,g.root,x)
            literal=next(([m.start(),m.end()] for m in re.finditer(r'\([01]+\)',value) if m.start()<x<m.end()-1),None)
            assert leaf==literal
    out['source_leaf_cases']=12
    cases=0
    for chars in itertools.product('()0',repeat=5):
        word=''.join(chars); g=literal_graph(word); whole=g.last_depth(g.root) or len(word)
        for k in range(1,len(word)):
            last=g.last_depth(g.sub(g.root,0,k)); bound=k if last in (None,0) else last
            assert bound<=whole; cases+=1
    images=0
    for word in ('(01)000(11)00','00(01)000(11)','(0)(1)(0)(1)'):
        g=literal_graph(word)
        for m in re.finditer(r'\([01]+\)',word):
            actual=target_images(g,g.root,m.start(),m.end(),len(word),8,2)
            expected=[]
            for j,start in enumerate(range(0,len(word),6)):
                stop=start+8
                if stop>len(word) or not start<=m.start()<m.end()<=stop: continue
                prune=lambda s:re.sub(r'\([01]+\)',lambda m:str(int('0' not in m[0])),s)
                reduced=prune(word[start:stop]); q=len(prune(word[start:m.start()])); drop=2 if j and len(reduced)>2 else 0
                if q>=drop: expected.append(dict(chunk=j,start=start,stop=stop,pre_offset=q,drop=drop,retained_offset=q-drop))
            assert actual==expected; images+=1
    out.update(coverage_bound_cases=cases,retention_cases=images)
    return out


def main():
    p=argparse.ArgumentParser(); p.add_argument('--validation',type=Path); p.add_argument('--run',type=Path); p.add_argument('--output',type=Path,required=True); p.add_argument('--fixtures',action='store_true'); args=p.parse_args()
    if args.fixtures: result=fixtures()
    else:
        started=time.monotonic(); cfg=read(args.validation); manifest=read(args.run/'manifest.json'); process=psutil.Process(); peak=0
        assert cfg['status']=='approved' and manifest['status']=='completed' and manifest['validation_sha256']==sha(args.validation)
        def guard():
            nonlocal peak
            peak=max(peak,process.memory_info().rss)
            assert peak<4<<30 and datetime.datetime.now(datetime.timezone.utc)<datetime.datetime.fromisoformat(cfg['main_cutoff'])
            assert sum(f.stat().st_size for f in args.run.parent.rglob('*') if f.is_file())<128<<20
        for e in cfg['inputs']: assert sha(ROOT/e['path'])==e['sha256'] and (ROOT/e['path']).stat().st_size==e['bytes']
        for name,e in manifest['artifacts'].items(): assert sha(args.run/name)==e['sha256'] and (args.run/name).stat().st_size==e['bytes']
        guard(); result=verify(cfg,args.run,guard); guard()
        result.update(elapsed_seconds=time.monotonic()-started,rss_peak_bytes=peak,run_manifest_sha256=sha(args.run/'manifest.json'),checker_sha256=sha(__file__),validation_sha256=sha(args.validation),source_validity='reused historical certification')
    with args.output.open('x',encoding='utf8') as f: json.dump(result,f,indent=2); f.write('\n')
    print('B6ex independent Graph check:',result['status'],flush=True)


if __name__=='__main__': main()
