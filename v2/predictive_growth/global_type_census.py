"""B6du: intrinsic complete-stop types on a literal-preserving compressed forest."""
from .compressed_chains import Census, Forest, require
from .joint_chain_weights import Frontier

CAP = 281
ZERO = (0,) * 27


class ExactCensus(Census):
    def __init__(self, contents, paths, **kwargs):
        super().__init__(**kwargs)
        self.contents = list(contents)
        self.paths = tuple(tuple(tuple(s) for s in p) for p in paths)
        self.prefixes = sorted({p[:i] for p in self.paths for i in range(len(p))}, key=lambda p:(len(p),p))
        require(len(self.contents)==8 and len(set(contents))==8 and max(map(len,contents))<=CAP, 'Fixed eight literals')
        require(self.prefixes==[(),((2,3,1,True),),((2,3,1,True),(3,4,2,True))], 'Three fixed unique prefixes')
        require(len(self.paths)==5 and all(p[-1][2]>p[-1][0] and p[-1][3] is False for p in self.paths), 'Strict intrinsic stops')
        self.lookup = {word:i for i,word in enumerate(contents)}
        self.words = ['']; self.sizes = [0]; self.second = [0]; self.direct = [ZERO]

    def add(self, node):
        i = super().add(node)
        self.words.append(None); self.sizes.append(0); self.second.append(0); self.direct.append(ZERO)
        return i

    def _run(self, bits, ones, word):
        if not bits: return 0
        require((word is None)==(bits>CAP), 'Exact bounded run literal')
        key = bits,ones,word
        if key not in self.runs:
            i = self.add(Forest(tag=1,bits=bits,ones=ones)); self.runs[key]=i
            self.words[i]=word; self.sizes[i]=bits
        return self.runs[key]

    def run(self, bits, ones):
        require(ones in (0,bits), 'Only homogeneous source runs')
        return self._run(bits,ones,('1' if ones else '0')*bits if bits<=CAP else None)

    def cat(self, a, b):
        if not a:return b
        if not b:return a
        x,y=self.nodes[a],self.nodes[b]; size=self.sizes[a]+self.sizes[b]
        word=self.words[a]+self.words[b] if size<=CAP else None
        if x.children==y.children==0:return self._run(x.bits+y.bits,x.ones+y.ones,word)
        old=len(self.nodes); i=super().cat(a,b)
        if i>=old:
            n=self.nodes[i]; self.sizes[i]=size; self.words[i]=word
            self.second[i]=n.maximum if n.multiplicity>=2 else max(self.second[a] if x.maximum==n.maximum else x.maximum,self.second[b] if y.maximum==n.maximum else y.maximum)
            self.direct[i]=tuple(u+v for u,v in zip(self.direct[a],self.direct[b])) if self.direct[a] is not ZERO or self.direct[b] is not ZERO else ZERO
        return i

    def group(self, content):
        old=len(self.nodes); i=super().group(content)
        if i<old:return i
        n,f=self.nodes[i],self.nodes[content]; size=self.sizes[content]+2
        self.sizes[i]=size; self.words[i]='('+self.words[content]+')' if size<=CAP else None
        d=[0]*27
        if eligible(self,i):
            d[8]=1
            if self.words[i] in self.lookup:d[self.lookup[self.words[i]]]=1
        for k,p in enumerate(self.prefixes[1:],1):
            child,parent,rival,unique=p[-1]
            if n.rank==parent and f.maximum==child and f.multiplicity==1 and self.second[content]==rival:
                prev=self.prefixes.index(p[:-1])*9
                d[k*9:k*9+9]=self.direct[content][prev:prev+9]
        self.direct[i]=tuple(d) if any(d) else ZERO
        return i


def eligible(c,i):
    n=c.nodes[i]; f=c.nodes[n.a]
    return n.tag==3 and n.rank==2 and n.bottom==1 and f.children==1 and f.q==0 and n.value==0


def local(c,i):
    n=c.nodes[i]; f=c.nodes[n.a]; rows=[]
    for p in c.paths:
        child,parent,rival,_=p[-1]
        if n.rank==parent and f.maximum==rival:
            k=c.prefixes.index(p[:-1])*9; rows.append(c.direct[n.a][k:k+9])
        else:rows.append((0,)*9)
    return rows


def measure(c,fragment):
    table=[[0]*8 for _ in c.paths]; paths=[0]*5; contents=[0]*8; rank2=dict(L=0,W=0,Z=0); total=0
    q=Frontier(c,fragment,None,None,'global complete-stop occurrences')
    for i,n,weights in q.groups():
        weight=sum(weights.values())
        if n.rank==2:
            rank2['L']+=weight;rank2['W']+=weight*n.W;rank2['Z']+=weight*n.Z
            if eligible(c,i):total+=weight
            if c.words[i] in c.lookup:
                require(eligible(c,i),'Fixed literal class');contents[c.lookup[c.words[i]]]+=weight
        for g,row in enumerate(local(c,i)):
            paths[g]+=weight*row[8]
            for j,v in enumerate(row[:8]):table[g][j]+=weight*v
        q.add(n.a,None,weight)
    return dict(table=table,path_counts=paths,content_counts=contents,rank2=rank2,eligible_rank2=total)


def coverage(result):
    a=result; t=a['table']; cols=[sum(row[j] for row in t) for j in range(8)]
    require(all(sum(row)<=n for row,n in zip(t,a['path_counts'])) and all(v<=n for v,n in zip(cols,a['content_counts'])), 'Typed subset partitions')
    require(sum(a['path_counts'])<=a['eligible_rank2']<=a['rank2']['L'] and sum(a['content_counts'])<=a['eligible_rank2'], 'Disjoint intrinsic paths and literals')
    return dict(outside_vocabulary_by_path=[n-sum(row) for row,n in zip(t,a['path_counts'])],outside_paths_by_content=[n-v for n,v in zip(a['content_counts'],cols)],eligible_outside_paths=a['eligible_rank2']-sum(a['path_counts']),eligible_outside_vocabulary=a['eligible_rank2']-sum(a['content_counts']),rank2_outside_class=a['rank2']['L']-a['eligible_rank2'])


def residual(before,after):
    def sub(a,b):
        if isinstance(a,dict):return {k:sub(v,b[k]) for k,v in a.items()}
        if isinstance(a,list):return [sub(v,w) for v,w in zip(a,b)]
        require(type(a) is int and type(b) is int and b>=2*a,'Protected intrinsic-copy nonnegative residual')
        return b-2*a
    return sub(before,after)
