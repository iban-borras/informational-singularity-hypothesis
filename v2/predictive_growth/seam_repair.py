"""B6ea: bounded source-fragment join and first-return context certificate."""
from .historical_bridge_certificate import require

CAP=1<<20
CASES=(('8499831877:8499840832',16),('12999745534:12999754489',25))


def scan(word,seam,marked,guard=lambda:None):
    """Consume once until the opening at0 first closes; no target-length oracle."""
    require(word.startswith('(') and 0<seam<len(word)<=CAP,'Fixed bounded joined prefix')
    stack=[];nodes=[];state=None
    for pos,char in enumerate(word):
        if pos%8192==0:guard()
        if pos==seam:
            state=[dict(start=nodes[i]['start'],has_bits=nodes[i]['has_bits'],completed_children=list(nodes[i]['children']),
                        completed_max=max((nodes[j]['rank'] for j in nodes[i]['children']),default=0)) for i in stack]
        if char=='(':
            nodes.append(dict(start=pos,stop=None,parent=stack[-1] if stack else None,children=[],rank=None,has_bits=False))
            stack.append(len(nodes)-1)
        elif char==')':
            require(stack,'Closing below selected opening')
            i=stack.pop();n=nodes[i];require(n['has_bits'] or n['children'],'Empty group blocks finite rank')
            n['stop']=pos+1;n['rank']=1+max((nodes[j]['rank'] for j in n['children']),default=0)
            if stack:nodes[stack[-1]]['children'].append(i)
            else:
                if pos<seam:return dict(status='closed-before-seam',close=pos,seam=seam)
                found=[i for i,n in enumerate(nodes) if n['start']==marked]
                require(len(found)==1,'Tracked parent retained inside derived context')
                i=found[0];path=[];witnesses=[]
                while nodes[i]['parent'] is not None:
                    parent=nodes[i]['parent'];rivals=[j for j in nodes[parent]['children'] if j!=i]
                    rival=max((nodes[j]['rank'] for j in rivals),default=0)
                    path.append([nodes[i]['rank'],nodes[parent]['rank'],rival,nodes[i]['rank']>rival])
                    witnesses.append([dict(start=nodes[j]['start'],stop=nodes[j]['stop'],rank=nodes[j]['rank']) for j in rivals if nodes[j]['rank']==rival])
                    if nodes[i]['rank']<=rival:break
                    i=parent
                return dict(status='derived',close=pos,chars=pos+1,seam=seam,seam_state=state,
                            root_rank=nodes[0]['rank'],marked=marked,path=path,max_rival_witnesses=witnesses,
                            word=word[:pos+1],scanned_chars=pos+1)
        else:
            require(char in '01','Binary alphabet')
            if stack:nodes[stack[-1]]['has_bits']=True
    return dict(status='unresolved',reason='no-first-return-within-cap',scanned_chars=len(word),seam=seam,seam_state=state)

