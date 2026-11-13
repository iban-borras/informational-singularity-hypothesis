"""B6fa paired terminal policies, exact construction and bounded genealogy."""
from .block_probe import Blocks
from .historical_bridge_certificate import require
from . import bit_run_uniqueness as runs


def build(policy,guard=lambda:None,depth=21):
    require(policy in ('factual','always') and 0<=depth<=21,'Fixed domain')
    class Guarded(Blocks):
        def _add(self,*args):
            guard();require(len(self.nodes)<100000,'Node cap');return super()._add(*args)
    g=Guarded();s=g.empty;roots=[g.concat(g.wrap(g.zero),g.one)];history=[]
    for n in range(1,depth+1):
        base=g.concat(s,g.zero);frame=g.concat(g.wrap(base),g.one);initial=g.nodes[frame].chars;stages=[];f=frame
        while True:
            guard();stages.append(f);after=g.prune(f)
            if after==f or g.nodes[after].chars==1:break
            f=after
        require(len(stages)==n+1,'Rank and stopping rule')
        append=policy=='always' or initial<=100000000;parts=[base,*stages]+([g.zero] if append else [])
        s=g.concat(*parts);history.append(dict(step=n,base=base,frame=frame,stages=stages,initial_chars=initial,append_zero=append,snapshot=s))
        roots.append(g.concat(g.wrap(g.concat(s,g.zero)),g.one))
    return g,roots,history


def text(g,i,a,z):
    require(0<=a<=z<=g.nodes[i].chars and z-a<=16384,'Bounded slice')
    if a==z:return ''
    n=g.nodes[i]
    if n.kind in ('0','1'):return n.kind
    children=n.children;offset=1 if n.kind=='wrap' else 0;out='(' if n.kind=='wrap' and a==0 else ''
    for c in children:
        end=offset+g.nodes[c].chars
        if a<end and z>offset:out+=text(g,c,max(0,a-offset),min(g.nodes[c].chars,z-offset))
        offset=end
    if n.kind=='wrap' and z==n.chars:out+=')'
    return out


def predicted_R(n,schedule):
    return '0'+''.join('0'+'10'*k+('0' if schedule[k-2]['append_zero'] else '') for k in range(2,n+1))


def genealogy(g,roots,h):
    out=[]
    for n in (18,19,20):
        r=predicted_R(n,h);base=h[n-1]['base'];reduced=base
        for _ in range(n-1):reduced=g.prune(reduced)
        baseword=text(g,reduced,0,g.nodes[reduced].chars);leaf=h[n-1]['stages'][n-1];leafword=text(g,leaf,0,g.nodes[leaf].chars)
        nextrow=h[n];stage=nextrow['stages'][n-1];prefix=text(g,stage,0,len(r)+2)
        offset=g.nodes[nextrow['base']].chars+sum(g.nodes[i].chars for i in nextrow['stages'][:n-1]);start=offset+2
        actual=text(g,roots[n+1],start-1,start+len(r)+1)
        require(baseword==r and leafword=='('+r+')1' and prefix=='('+r+'(' and actual==prefix,'Exact genealogy identity')
        out.append(dict(n=n,word=r,length=len(r),ones=r.count('1'),base_reduced=baseword,primitive_stage=leafword,nonprimitive_prefix=prefix,stored_snapshot_step=n+1,stored_pass=n-1,root_depth=n+1,span=[start,start+len(r)],flanks=['(','(']))
    return out


def fixtures():
    import re,itertools
    checked=0
    for zeros in itertools.product((False,True),repeat=4):
        s='';t=''
        for n,z in enumerate(zeros,1):
            f='('+s+'0)1';parts=[s+'0']
            while True:
                parts.append(f);a=re.sub(r'\([01]+\)',lambda m:str(int('0' not in m[0])),f)
                if a==f:break
                f=a
            s=''.join(parts)+('0' if z else '');projected=s
            for _ in range(n):projected=re.sub(r'\([01]+\)',lambda m:str(int('0' not in m[0])),projected)
            t=t+'0'+'01'*(n+1)+('0' if z else '')
            require(t==projected,'Arbitrary terminal policy identity');checked+=1
    g=Blocks();root=g.concat(g.wrap(g.concat(g.zero,g.one)),g.one);word='(01)1'
    for a in range(len(word)+1):
        for z in range(a,len(word)+1):require(text(g,root,a,z)==word[a:z],'All bounded slices')
    return dict(status='passed',arbitrary_policy_projection_cases=checked,slice_cases=21)
