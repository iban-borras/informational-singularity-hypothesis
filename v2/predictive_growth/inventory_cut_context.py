"""B6al source-only descriptors, fixed block swaps and exact response contrasts."""
from fractions import Fraction
import hashlib
from itertools import combinations

from . import interiteration_lineages as evolution
from .cut_windows import measure
from .global_h_core import embedding
from .historical_bridge_certificate import model_text, require
from .equal_pass import rational


def mask(text):return text.replace('0','*').replace('1','*')


def schedule(g,root,geometry,guard=lambda:None):
    outer,inner,overlap=geometry
    require(outer>0 and 0<overlap<inner,'Geometry')
    size=g.summaries[root].chars;pos=0;blocks=[];chunks=[]
    while pos<size:
        guard();require(len(blocks)<128,'Outer schedule ceiling')
        end=min(pos+outer,size);part=g.sub(root,pos,end)
        last=g.last_depth(part) if end-pos==outer else None
        stop=pos+((last or end-pos) if end-pos==outer else end-pos)
        blocks.append([pos,end,stop,last]);local=pos;ordinal=0
        while local<stop:
            require(len(chunks)<4096,'Inner schedule ceiling')
            finish=min(local+inner,stop);chunks.append([local,finish,ordinal>0])
            local=finish-overlap if finish<stop else finish;ordinal+=1
        pos=stop
    return dict(input_chars=size,geometry=list(geometry),outer=blocks,inner=chunks)


def points(s):return sorted({0,s['input_chars'],*(p for b in s['outer'] for p in b[:3]),*(p for c in s['inner'] for p in c[:2])})


def descriptor(g,root,geometry,half,guard=lambda:None):
    s=schedule(g,root,geometry,guard);contexts=[]
    for i,p in enumerate(points(s)):
        if i%64==0:guard()
        a,b=max(0,p-half),min(s['input_chars'],p+half)
        contexts.append(dict(point=p,depth=measure(g,root,0,p).delta,start=a,stop=b,
            mask=mask(model_text(g,g.sub(root,a,b),ceiling=2*half))))
    return dict(schedule=s,contexts=contexts)


def rope_descriptor(rope,root,geometry,half):
    """Separate dispatch with arithmetic chunk indices and Rope prefix navigation."""
    outer,inner,overlap=geometry;size=rope.nodes[root].chars;pos=0;blocks=[];chunks=[]
    while pos<size:
        rope.guard();end=min(pos+outer,size);node=rope.sub(root,pos,end)
        last=rope.last_prefix_depth(node) if end-pos==outer else None
        stop=pos+((last or end-pos) if end-pos==outer else end-pos)
        blocks.append([pos,end,stop,last]);stride=inner-overlap
        final=max(0,(stop-pos-inner+stride-1)//stride)
        chunks.extend([[pos+j*stride,min(pos+j*stride+inner,stop),j>0] for j in range(final+1)])
        pos=stop
    s=dict(input_chars=size,geometry=list(geometry),outer=blocks,inner=chunks);rows=[]
    for p in points(s):
        a,b=max(0,p-half),min(size,p+half)
        rows.append(dict(point=p,depth=rope.nodes[rope.sub(root,0,p)].delta,start=a,stop=b,
            mask=mask(rope.expand(rope.sub(root,a,b),limit=2*half))))
    return dict(schedule=s,contexts=rows)


def allowed_starts(lo,hi,width,forbidden):
    """Inclusive integer start intervals for windows within [lo,hi)."""
    spans=[(lo,hi-width)] if hi-lo>=width else []
    for a,b in sorted(forbidden):
        left,right=a-width+1,b-1
        spans=[piece for x,y in spans for piece in ((x,min(y,left-1)),(max(x,right+1),y)) if piece[0]<=piece[1]]
    return spans


def windows(size,descriptors,width=1<<20,count=16,half=512):
    seams=[c[0] for c in descriptors['original']['schedule']['inner'] if c[2]]
    require(count>=2 and len(seams)>=count,'Insufficient initial seams')
    boundary=[]
    for i in range(count):
        anchor=seams[i*(len(seams)-1)//(count-1)]
        start=anchor-1-width//2
        require(0<=start<start+width<=size,'Boundary window outside source')
        boundary.append(dict(start=start,stop=start+width,family='boundary',selection_index=i,anchor_frame=anchor))
    require(all(a['stop']<=b['start'] for a,b in zip(boundary,boundary[1:])),'Boundary windows overlap')
    protected=[(max(0,p-half-1),min(size,p+half-1)) for d in descriptors.values() for p in points(d['schedule'])]
    protected=[(a,b) for a,b in protected if a<b]+[(w['start'],w['stop']) for w in boundary]
    chosen=list(boundary)
    for i in range(count):
        lo,hi=i*size//count,(i+1)*size//count
        spans=allowed_starts(lo,hi,width,protected);total=sum(b-a+1 for a,b in spans)
        require(total>0,'No admissible interior window start')
        rank=int.from_bytes(hashlib.sha256(f'B6al-v1:interior:{size}:{width}:{i}'.encode()).digest(),'big')%total
        for a,b in spans:
            if rank<=b-a:start=a+rank;break
            rank-=b-a+1
        chosen.append(dict(start=start,stop=start+width,family='interior',selection_index=i))
    chosen.sort(key=lambda w:w['start'])
    require(all(a['stop']<=b['start'] for a,b in zip(chosen,chosen[1:])),'Selected windows overlap')
    return [dict(w,id=i) for i,w in enumerate(chosen)]


def admit(g,state,geometries,half=512,width=1<<20,count=16,max_pairs=16,guard=lambda:None,notify=lambda *a:None):
    initial=evolution.summary(g);root,_=embedding(g,g.root,state)
    baseline={p:descriptor(g,root,geo,half,guard) for p,geo in geometries.items()}
    ws=windows(initial['chars'],baseline,width,count,half);samples=[];masks=[]
    for w in ws:
        guard();node=g.sub(g.root,w['start'],w['stop']);text=model_text(g,node,ceiling=width);masked=mask(text)
        masks.append(masked);s=g.summaries[node]
        samples.append(dict(w,source_node=node,chars=s.chars,bits=s.bits,ones=s.ones,delta=s.delta,low=s.low,
                            word_sha256=hashlib.sha256(text.encode()).hexdigest().upper(),
                            mask_sha256=hashlib.sha256(masked.encode()).hexdigest().upper()))
    accepted={};attempts=[]
    for family in ('interior','boundary'):
        candidates=[w['id'] for w in ws if w['family']==family];trials=0
        for a,b in combinations(candidates,2):
            if samples[a]['delta']!=samples[b]['delta'] or masks[a]==masks[b]:continue
            if trials==max_pairs:break
            trials+=1;notify(family,trials)
            assignment=list(range(len(ws)));assignment[a],assignment[b]=b,a
            altered,ledger=evolution.permute(g,ws,assignment);s=g.summaries[altered]
            require((s.chars,s.bits,s.ones,s.delta)==tuple(initial[k] for k in ('chars','bits','ones','delta')),'Inventory totals')
            item=dict(family=family,pair=[a,b],trial=trials,admissible=s.low>=0)
            if s.low<0:item['reason']='negative-prefix';attempts.append(item);continue
            frame,_=embedding(g,altered,state)
            ds={p:descriptor(g,frame,geo,half,guard) for p,geo in geometries.items()}
            same_schedule={p:ds[p]['schedule']==baseline[p]['schedule'] for p in geometries}
            same_context={p:ds[p]['contexts']==baseline[p]['contexts'] for p in geometries}
            match=all(same_schedule.values()) and all(v==(family=='interior') for v in same_context.values())
            item.update(same_schedule=same_schedule,same_context=same_context,accepted=match)
            attempts.append(item)
            if match:
                accepted[family]=dict(root=altered,assignment=assignment,ledger=ledger,descriptors=ds,
                    changed_slots=[a,b],summary={k:getattr(s,k) for k in initial},
                    mask_witness=[dict(slot=i,offset=next(j for j,(x,y) in enumerate(zip(masks[i],masks[assignment[i]])) if x!=y)) for i in (a,b)])
                break
    return dict(baseline_descriptors=baseline,windows=samples,attempts=attempts,accepted=accepted,
        status='admitted' if set(accepted)=={'interior','boundary'} else 'bounded-feasibility-stop',
        partition='selected windows and all unchanged intervening gaps; exact inventory preserved by bijection')


def compare(observation,baseline,descriptor_equal,horizon=26):
    n=observation['predecessor_bits'];require(n==baseline['predecessor_bits']>0,'Matched predecessor inventory')
    def validate(o):
        curve=o['pass_curve'];require(len(curve)==o['passes'] and len(curve)>1,'Curve length')
        require([r['pass_number'] for r in curve]==list(range(1,len(curve)+1)),'Pass numbers')
        require(all(r['had_changes'] and r['output_chars']>1 for r in curve[:-1]) and
                (not curve[-1]['had_changes'] or curve[-1]['output_chars']<=1),'Stopping rule')
        require(all(a['output_chars']==b['input_chars'] for a,b in zip(curve,curve[1:])),'Curve chain')
        require(all(type(r['output_bits']) is int and 0<=r['output_ones']<=r['output_bits']<=r['output_chars'] for r in curve),'Output counts')
        require(o['terminal_bits']==curve[-1]['output_bits'] and o['terminal_ones']==curve[-1]['output_ones'],'Terminal counts')
        require(o['transformed_bits']==sum(r['output_bits'] for r in curve[:-1]) and o['bits']==2*n+3+o['transformed_bits'],'Accumulated mass')
    validate(observation);validate(baseline)
    a,b=observation['pass_curve'][:-1],baseline['pass_curve'][:-1];ta,tb=observation['terminal_bits'],baseline['terminal_bits']
    rows=[];missing=[]
    for k in [*range(1,horizon+1),'stopped']:
        ka,kb=(len(a),len(b)) if k=='stopped' else (k,k)
        if ka>len(a) or kb>len(b):missing.append(k);continue
        ga=sum(r['output_bits'] for r in a[:ka]);gb=sum(r['output_bits'] for r in b[:kb])
        floor=ka*ta-kb*tb;total=ga-gb;excess=total-floor
        rows.append(dict(k=k,control_included=ka,baseline_included=kb,total_difference=rational(Fraction(total,n)),
                         terminal_reference_difference=rational(Fraction(floor,n)),excess_difference=rational(Fraction(excess,n))))
    terminal=ta-tb
    return dict(descriptor_equal=descriptor_equal,terminal_bit_difference=terminal,
        terminal_rate_difference=rational(Fraction(terminal,n)),rows=rows,missing_prefixes=missing,
        inventory_terminal_counterexample=terminal!=0,context_terminal_counterexample=descriptor_equal and terminal!=0,
        context_transient_counterexample=descriptor_equal and any(r['excess_difference']['numerator']!=0 for r in rows if r['k']!='stopped'))
