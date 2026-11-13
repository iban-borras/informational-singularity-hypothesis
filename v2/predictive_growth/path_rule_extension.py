"""B6dv: fixed seven complete-stop types on a literal-preserving compressed forest."""
from .compressed_chains import Census, Forest, require
from .joint_chain_weights import Frontier
from fractions import Fraction

CAP = 281
ZERO = (0,) * 36


class ExactCensus(Census):
    def __init__(self, contents, paths, **kwargs):
        super().__init__(**kwargs)
        self.contents = list(contents)
        self.paths = tuple(tuple(tuple(s) for s in p) for p in paths)
        self.prefixes = sorted({p[:i] for p in self.paths for i in range(len(p))}, key=lambda p:(len(p),p))
        require(len(self.contents)==8 and len(set(contents))==8 and max(map(len,contents))<=CAP, 'Fixed eight literals')
        require(self.prefixes==[(),((2,3,1,True),),((2,3,1,True),(3,4,2,True)),((2,3,1,True),(3,4,2,True),(4,5,3,True))], 'Four fixed unique prefixes')
        require(len(self.paths)==7 and len(set(self.paths))==7 and all(p[-1][2]>p[-1][0] and p[-1][3] is False for p in self.paths), 'Strict intrinsic stops')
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
        d=[0]*36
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
    table=[[0]*8 for _ in c.paths]; paths=[0]*7; contents=[0]*8; rank2=dict(L=0,W=0,Z=0); total=0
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


def transform(path):
    return [[2,3,1,True]]+[[child+1,parent+1,rival+1,unique] for child,parent,rival,unique in path]


def contract(view,counts):
    paths=view['paths']+[transform(view['paths'][i]) for i in (0,2)]
    require(len({tuple(map(tuple,p)) for p in paths})==7,'Exactly two new path images')
    cases=[]
    for d in ('23','24'):
        source=str(int(d)-1)
        for g,h in ((0,5),(2,6)):
            p=counts[source]['table'][g]
            require(len(p)==8 and all(type(v) is int and v>0 for v in p),'All frozen predictions positive')
            cases.append(dict(id=f'B{source}_B{d}_g{g}_h{h}',source_depth=source,target_depth=d,source_path=g,target_path=h,prediction=p,class_prediction=counts[source]['path_counts'][g]))
    return dict(schema='hsi-v2-path-rule-prediction-contract-v1',contents=view['contents'],paths=paths,cases=cases,primary=dict(relative_L1_numerator=1,relative_L1_denominator=10000,strictly_beat_two_copy_baseline=True,required_cases=4),direction=dict(all_target_minus_prediction_nonpositive=True,required_cells=32),independent_historical_validation=False)


def fraction(a,b):
    require(b>0,'Positive relative-error denominator')
    v=Fraction(a,b);return dict(numerator=v.numerator,denominator=v.denominator)


def evaluate(predictions,counts):
    require(predictions['primary']==dict(relative_L1_numerator=1,relative_L1_denominator=10000,strictly_beat_two_copy_baseline=True,required_cases=4),'Frozen primary rule')
    require(predictions['direction']==dict(all_target_minus_prediction_nonpositive=True,required_cells=32) and len(predictions['cases'])==4,'Frozen directional rule')
    rows=[]
    for case in predictions['cases']:
        d,s,h=case['target_depth'],case['source_depth'],case['target_path'];pred=case['prediction'];den=sum(pred)
        require(len(pred)==8 and all(type(x) is int and x>0 for x in pred),'All eight positive predictions')
        observed=counts[d]['table'][h];copy=[2*x for x in counts[s]['table'][h]]
        require(len(observed)==len(copy)==8 and all(type(x) is int and x>=0 for x in observed+copy),'Full target and baseline domain')
        delta=[y-x for x,y in zip(pred,observed)];err=sum(map(abs,delta));copyerr=sum(abs(y-x) for x,y in zip(copy,observed))
        precision=10000*err<=den;better=err<copyerr
        classes=counts[d]['path_counts'][h];cp=case['class_prediction']
        rows.append(dict(id=case['id'],source_depth=s,target_depth=d,source_path=case['source_path'],target_path=h,prediction=pred,observed=observed,copy_prediction=copy,delta=delta,source_total=den,L1_error=err,copy_L1_error=copyerr,relative_L1=fraction(err,den),copy_relative_L1_same_denominator=fraction(copyerr,den),precision_pass=precision,strictly_beats_copy=better,primary_pass=precision and better,negative=sum(v<0 for v in delta),zero=sum(v==0 for v in delta),positive=sum(v>0 for v in delta),direction_pass=all(v<=0 for v in delta),individual_relative_errors=[fraction(abs(v),x) for v,x in zip(delta,pred)],zero_observed_cells=sum(v==0 for v in observed),class_diagnostic=dict(prediction=cp,observed=classes,delta=classes-cp,relative_absolute_difference=fraction(abs(classes-cp),cp))))
    return dict(primary_verdict='passes-four-prespecified-cases' if all(r['primary_pass'] for r in rows) else 'does-not-pass-prespecified-criterion',directional_verdict='all32-nonpositive' if all(r['direction_pass'] for r in rows) else 'nonpositive-direction-does-not-hold',cases=rows,primary_pass_count=sum(r['primary_pass'] for r in rows),direction_counts={k:sum(r[k] for r in rows) for k in ('negative','zero','positive')},new_cases=4,new_literal_differences=32,threshold_changed=False,independent_historical_validation=False,global_S_computed=False)
