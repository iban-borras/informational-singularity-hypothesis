"""B6ea separate literal first-return, seam frontier and rival certificate."""
from . import joint_content_context_validation as tree


def validate(result, queried_prefix):
    def require(ok, message):
        if not ok:raise ValueError(message)
    seam=result['seam'];require(0<seam<len(queried_prefix)<=1<<20,'Bounded queried prefix')
    require(queried_prefix[0]=='(' and set(queried_prefix)<=set('01()'),'Prefix alphabet and opening')
    levels=[];balance=0;first=None
    for at,char in enumerate(queried_prefix):
        balance += int(char=='(')-int(char==')');levels.append(balance)
        if balance==0:first=at;break
    if first is None:
        require(result['status']=='unresolved' and result['reason']=='no-first-return-within-cap','Missing return is unresolved')
        require(result['scanned_chars']==len(queried_prefix),'All bounded prefix scanned')
        return dict(status='verified-unresolved',scanned_chars=len(queried_prefix),prediction_independent=False)
    if first<seam:
        require(result==dict(status='closed-before-seam',close=first,seam=seam),'Prior closing not a seam-crossing certificate')
        return dict(status='verified-before-seam',close=first)
    word=queried_prefix[:first+1]
    require(result['status']=='derived' and result['word']==word,'Source-side first-return word')
    require(result['close']==first and result['chars']==result['scanned_chars']==len(word),'First-return coordinates')
    require(min(levels[:-1])>0 and levels[-1]==0,'Strict first-return minimality')
    groups,roots=tree.parse(word)
    require(roots==[0] and groups[0]['rank']==result['root_rank'],'Finite root rank')
    marked=result['marked'];found=[i for i,g in enumerate(groups) if g['start']==marked]
    require(len(found)==1,'Tracked group identity')
    path=tree.marked(word,marked)['path'];require(path==result['path'],'Independent path')
    current=found[0];witnesses=[]
    for edge in path:
        parent=groups[current]['parent'];siblings=[j for j in groups[parent]['children'] if j!=current]
        witnesses.append([dict(start=groups[j]['start'],stop=groups[j]['stop'],rank=groups[j]['rank'])
                          for j in siblings if groups[j]['rank']==edge[2]])
        current=parent
    require(witnesses==result['max_rival_witnesses'],'Every maximal sibling witness, in source order')
    frontier=[]
    for g in groups:
        if g['start']<seam<g['stop']:
            children=[j for j in g['children'] if groups[j]['stop']<=seam]
            cursor=g['start']+1;bits=False
            for j in g['children']:
                child=groups[j]
                if child['start']>=seam:break
                bits=bits or any(c in '01' for c in word[cursor:child['start']])
                cursor=min(seam,child['stop'])
            bits=bits or any(c in '01' for c in word[cursor:seam])
            frontier.append(dict(start=g['start'],completed_children=children,
                                 completed_max=max((groups[j]['rank'] for j in children),default=0),has_bits=bits))
    require(frontier==result['seam_state'],'Exact seam frontier from separate complete tree')
    require(len(frontier)==levels[seam-1],'Seam-open stack equals net prefix depth')
    def relative(a,b):return 'before' if b<=seam else 'after' if a>=seam else 'crossing'
    decomposition=[]
    for row in witnesses:
        decomposition.append([dict(w,location=relative(w['start'],w['stop'])) for w in row])
    completions=[]
    for g in groups:
        if g['start']<seam<g['stop']:
            completed=[groups[j]['rank'] for j in g['children'] if groups[j]['stop']<=seam]
            pending=[groups[j]['rank'] for j in g['children'] if groups[j]['stop']>seam]
            a,b=max(completed,default=0),max(pending,default=0)
            require(g['rank']==1+max(a,b),'Frontier rank completion')
            completions.append(dict(start=g['start'],stop=g['stop'],before_max=a,completed_later_max=b,rank=g['rank']))
    return dict(status='verified',first_return=True,root_rank=groups[0]['rank'],path=path,
                seam_depth=len(frontier),max_rivals_by_seam=decomposition,frontier_completions=completions,
                literal_parser_separate=True,compressed_decoder_independent=False,prediction_independent=False)
