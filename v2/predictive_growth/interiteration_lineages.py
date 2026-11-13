"""B6ag ancestral block controls and two-engine trajectory observables."""
from collections import defaultdict
import hashlib

from . import operation_state_graph as graph
from .historical_bridge_certificate import require
from .historical_rope import Rope,legacy_hybrid_pass
from .historical_first_pass import frame_after_prefix
from .ordered_composition_source import next_snapshot,GEOMETRY


def selection(size,width=1<<20,count=16):
    """One hash-fixed window in each equal stratum, independent of H cuts."""
    windows=[]
    for i in range(count):
        lo,hi=i*size//count,(i+1)*size//count
        require(hi-lo>=width,'Stratum smaller than sample')
        h=int.from_bytes(hashlib.sha256(f'B6ag-v1:{size}:{width}:{count}:{i}'.encode()).digest(),'big')
        start=lo+h%(hi-lo-width+1)
        windows.append(dict(id=i,start=start,stop=start+width,stratum=[lo,hi]))
    return windows


def controls(g,windows):
    groups=defaultdict(list)
    for w in windows:
        s=g.summaries[g.sub(g.root,w['start'],w['stop'])]
        groups[s.delta].append(w['id'])
    result=[]
    for name in ('rotate','reverse','hash0','hash1'):
        assignment=list(range(len(windows)))
        for ids in groups.values():
            order=ids[1:]+ids[:1] if name=='rotate' else list(reversed(ids)) if name=='reverse' else sorted(ids,
                key=lambda i:hashlib.sha256(f'B6ag-v1:{name}:{i}'.encode()).digest())
            for target,origin in zip(ids,order):assignment[target]=origin
        result.append(dict(name=name,assignment=assignment))
    return result


def permute(g,windows,assignment):
    require(sorted(assignment)==list(range(len(windows))),'Non-bijective ancestral assignment')
    pieces=[g.sub(g.root,w['start'],w['stop']) for w in windows];parts=[];cursor=0;ledger=[]
    for w,origin in zip(windows,assignment):
        src=windows[origin];node=pieces[origin]
        require(g.summaries[node].chars==w['stop']-w['start'] and
                g.summaries[node].delta==g.summaries[pieces[w['id']]].delta,'Control stratum mismatch')
        parts.extend((g.sub(g.root,cursor,w['start']),node));cursor=w['stop']
        ledger.append(dict(slot=w['id'],origin=origin,source_chars=[src['start'],src['stop']],
                           assigned_chars=[w['start'],w['stop']]))
    parts.append(g.sub(g.root,cursor,g.summaries[g.root].chars));root=g.join(parts)
    a,b=g.summaries[g.root],g.summaries[root]
    require((a.chars,a.bits,a.ones,a.delta)==(b.chars,b.bits,b.ones,b.delta),'Inventory totals changed')
    return root,ledger


def rope_to_graph(rope,root,guard=lambda:None):
    g=graph.Graph();ids={0:0};todo=[(root,False)]
    while todo:
        i,done=todo.pop()
        if i in ids:continue
        n=rope.nodes[i]
        if n.symbol:ids[i]=g.add(graph.RUN,(1,int(n.symbol))) if n.symbol in '01' else g.add(graph.OPEN if n.symbol=='(' else graph.CLOSE)
        elif done:ids[i]=g.cat(ids[n.left],ids[n.right])
        else:todo.extend(((i,True),(n.right,False),(n.left,False)))
        if len(ids)%4096==0:guard()
    g.root=ids[root];return g


def graph_to_rope(g,rope):
    ids={0:0}
    for i in g.order():
        tag,data=g.nodes[i]
        if tag==graph.EMPTY:ids[i]=0
        elif tag in (graph.OPEN,graph.CLOSE):ids[i]=rope.literals['(' if tag==graph.OPEN else ')']
        elif tag==graph.RUN:
            n,ones=data;require(ones in (0,n),'Non-exact source run')
            atom=rope.literals['1' if ones else '0'];root=0
            while n:
                if n&1:root=rope.cat(root,atom)
                n//=2
                if n:atom=rope.cat(atom,atom)
            ids[i]=root
        else:require(tag==graph.CONCAT,'Opaque source');ids[i]=rope.cat(*(ids[k] for k in data))
        if i%4096==0:rope.guard()
    return ids[g.root]


def rope_next(rope,original,state_bit,geometry=GEOMETRY,notify=lambda row:None):
    base=rope.cat(original,rope.literals[str(state_bit)])
    frame=rope.join([rope.literals['('],base,rope.literals[')'],rope.literals['1']])
    parts=[base];rows=[]
    for number in range(1,101):
        parts.append(frame);following,changed,_=legacy_hybrid_pass(rope,frame,*geometry)
        s=rope.nodes[following]
        row=dict(pass_number=number,input_chars=rope.nodes[frame].chars,output_chars=s.chars,
                 output_bits=s.bits,output_ones=s.ones,had_changes=changed)
        rows.append(row);notify(row)
        if not changed or s.chars<=1:return rope.join(parts),rows,int(s.ones==s.bits)
        frame=following
    raise RuntimeError('100-pass ceiling')


def recover_b22(rope,notify=lambda row:None):
    blocks,frame=frame_after_prefix(21);frame=rope.import_blocks(blocks,frame)
    # Exactly the base of the first historical hybrid frame, no extra B21 suffix.
    base=rope.sub(frame,1,rope.nodes[frame].chars-2)
    parts=[base];rows=[]
    for number in range(1,101):
        parts.append(frame);following,changed,_=legacy_hybrid_pass(rope,frame)
        s=rope.nodes[following]
        row=dict(pass_number=number,input_chars=rope.nodes[frame].chars,output_chars=s.chars,
                 output_bits=s.bits,output_ones=s.ones,had_changes=changed)
        rows.append(row);notify(row)
        if not changed or s.chars<=1:return rope.join(parts),rows,int(s.ones==s.bits)
        frame=following
    raise RuntimeError('B22 recovery pass ceiling')


def observed(summary,rows,predecessor_bits):
    # Snapshot stores base + frame0 + H(frame0) + ...; the final stopping output is NOT appended.
    transformed=sum(r['output_bits'] for r in rows[:-1])
    require(summary['bits']==2*predecessor_bits+3+transformed,'Accumulation mass decomposition')
    return dict(**summary,passes=len(rows),predecessor_bits=predecessor_bits,
        direct_inherited_bits=2*predecessor_bits,literal_bits=3,transformed_bits=transformed,
        transformed_gain=transformed/predecessor_bits if predecessor_bits else None,terminal_bits=rows[-1]['output_bits'],
        terminal_ones=rows[-1]['output_ones'],pass_curve=rows)


def summary(g):
    s=g.summaries[g.root]
    return dict(chars=s.chars,bits=s.bits,ones=s.ones,delta=s.delta,low=s.low)
