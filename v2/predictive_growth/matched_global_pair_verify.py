"""Independent directed balance/height and literal certificates for one witness."""
from dataclasses import asdict
import hashlib

from .historical_bridge_certificate import require,Limit,model_text


def literal_tree(text):
    tree={};stack=[]
    for i,char in enumerate(text):
        if char=='(':
            tree[i]=dict(start=i,parent=stack[-1] if stack else None,children=[],rank=0,stop=None)
            if stack:tree[stack[-1]]['children'].append(i)
            stack.append(i)
        elif char==')':
            require(bool(stack),'Literal balanced witness');k=stack.pop();g=tree[k];g['stop']=i+1
            children=[tree[c]['rank'] for c in g['children']]
            direct_bits=sum(c in '01' for c in text[k+1:i])-sum(sum(c in '01' for c in text[j:tree[j]['stop']]) for j in g['children'])
            g['rank']=1+max(children,default=0) if direct_bits+len(children)>0 and all(children) else 0
    require(not stack and text.startswith('(') and tree[0]['stop']==len(text),'One complete literal group')
    return tree


def certify(graph,pair,total_reductions,guard=lambda:None):
    source=graph.summaries[graph.root];matched=(source.chars-source.bits-source.delta+2*source.low)//2
    require(total_reductions==matched,'Prior complete P census proves every matched pair finite')
    records={};literal_bytes=0
    def summary(a,b):
        guard();require(0<=a<=b<=source.chars,'Directed interval in source')
        s=graph.summaries[graph.sub(graph.root,a,b)];records[a,b]=asdict(s);return s
    def balanced(a,b):
        s=summary(a,b);require(s.delta==0 and s.low==0,'Exact balanced direct-child gap')
    def group(row):
        a,b,rank=row['start'],row['stop'],row['rank'];s=summary(a,b)
        require(summary(a,a+1).delta==1 and summary(b-1,b).delta==-1,'Original group endpoints')
        balanced(a+1,b-1);require(s.high==rank and s.bits>0,'Independent nesting-height rank of finite group')
        for k in ('chars','bits','ones'):
            if k in row:require(row[k]==getattr(s,k),'Original group counts '+k)
        if 'value' in row:require(row['value']==int(s.bits==s.ones),'Independent AND value')
    def child(parent,row):
        require(parent['start']<row['start']<row['stop']<parent['stop'],'Strict group containment')
        balanced(parent['start']+1,row['start']);balanced(row['stop'],parent['stop']-1)
    def ancestry(row):
        group(row);anc=[dict(start=a,stop=b,rank=k) for a,b,k in row['ancestors']]
        last=row
        for p in reversed(anc):group(p);child(p,last);last=p
        boundary=row['boundary']
        if boundary[0]=='top':
            prefix=summary(0,last['start']);require(prefix.delta==prefix.low,'No unclosed enclosing opening at global prefix')
        else:
            require(boundary[0]=='unmatched' and len(boundary)==2,'Certified terminal context')
            b=boundary[1];require(summary(b,b+1).delta==1,'Enclosing unmatched opening token')
            balanced(b+1,last['start']);require(summary(b+1,source.chars).low==0,'Enclosing opening has no matching close')
        return {p['start'] for p in anc}
    def literal(row,cap):
        nonlocal literal_bytes
        if row['stop']-row['start']>cap:raise Limit('Parent literal certificate ceiling')
        literal_bytes+=row['stop']-row['start']
        if literal_bytes>4<<20:raise Limit('Total literal certificate ceiling')
        return model_text(graph,graph.sub(graph.root,row['start'],row['stop']),ceiling=cap)
    rank=pair['rank'];require(rank in (2,3,4,5),'Fixed target rank domain');anc={};words={}
    for role in ('unique','redundant','donor'):
        row=pair[role];require(row['chars']==row['stop']-row['start']<=8192,'Fixed group size')
        require(row['rank']==rank-int(role=='donor'),'Same target / lower donor rank')
        anc[role]=ancestry(row);words[role]=literal(row,8192);t=literal_tree(words[role])
        require(t[0]['rank']==row['rank'],'Bounded literal rank')
        require(words[role]==pair['words'][role],'Saved literal binding')
        if 'sha256' in row:require(row['sha256']==hashlib.sha256(words[role].encode('ascii')).hexdigest().upper(),'Literal digest binding')
        if role!='donor':
            parent=row['parent'];group(parent);child(parent,row)
            require(row['ancestors'] and list(row['ancestors'][-1])==[parent['start'],parent['stop'],parent['rank']],'Immediate recorded parent')
            require([list(x) for x in parent['ancestors']]==[list(x) for x in row['ancestors'][:-1]] and parent['boundary']==row['boundary'],'Parent path metadata')
            require(parent['rank']==rank+1,'Matched parent rank')
            text=literal(parent,1<<20);tree=literal_tree(text);offset=row['start']-parent['start']
            require(offset in tree[0]['children'] and tree[offset]['rank']==rank,'Literal direct target child')
            maxima=sum(tree[k]['rank']==rank for k in tree[0]['children'])
            require(tree[0]['rank']==rank+1 and maxima==parent['maximal_children'] and (maxima==1 if role=='unique' else maxima>=2),'Independent literal unique/redundant context')
    require(words['unique']==words['redundant'],'Literal target equality, not a summary alias')
    require(pair['unique']['value']==pair['redundant']['value']==pair['donor']['value'],'Common AND value')
    pu,pr=pair['unique']['parent'],pair['redundant']['parent'];d=pair['donor']
    require(pu['stop']<=pr['start'] or pr['stop']<=pu['start'],'Disjoint target parents')
    require(all(d['stop']<=p['start'] or p['stop']<=d['start'] for p in (pu,pr)),'Common donor outside both parents')
    au,ar=anc['unique']|anc['donor'],anc['redundant']|anc['donor']
    require(len(au)==len(ar)==pair['A'] and sorted(au)==pair['ancestors_unique'] and sorted(ar)==pair['ancestors_redundant'],'Exact equal affected ancestor cardinality')
    require(pair['moved_chars']==pair['unique']['chars']+d['chars'],'Equal transported character mass')
    return dict(status='certified-witness',method='global balance/height plus bounded literal parent trees',
                every_matched_group_finite_from_prior_profile=True,global_ancestor_sets_complete=True,
                A=pair['A'],literal_bytes=literal_bytes,queries=[dict(start=a,stop=b,summary=s) for (a,b),s in sorted(records.items())],
                historical_interventions=0,treated_response_measured=False)
