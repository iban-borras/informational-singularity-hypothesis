"""Execute, never reselect, the two source-bound B6be chain controls."""
from . import maximum_chains as chains

prior,require=chains.prior,chains.require


def assignments(pair,role):
    a,d=pair[role]['start'],pair['donor']['start']
    return sorted([[a,d],[d,a]])


def bind(text,prepared,guard=lambda:None):
    require(prepared['status']=='prepared-not-executed' and prepared['source_sha256']==prior.digest(text),
            'Frozen source binding and preparation status')
    p=prepared['control'];require(p and not p['historical_intervention_executed'],'Unexecuted fixed pair')
    g=prior.forest(text,guard);c=chains.census(g,guard=guard);nodes={n['start']:n for n in c['nodes']};paths={q['id']:q for q in c['paths']}
    require(c['summary']['T']==p['T'] and p['rank']>=2,'Source finite inventory')
    for role in ('short','long','donor'):
        d=p[role];item=g[d['start']];n=nodes[d['start']]
        expected=dict(start=item['start'],stop=item['stop'],rank=item['rank'],parent=item['parent'],value=item['value'],
            chars=item['stop']-item['start'],sha256=prior.digest(text[item['start']:item['stop']]),
            chain=n['chain'],remaining_edges=n['remaining_edges'],termination=paths[n['chain']]['termination'])
        require(d==expected,'Exact frozen slot descriptor '+role)
    a,b,d=(p[k]['start'] for k in ('short','long','donor'))
    require(text[a:g[a]['stop']]==text[b:g[b]['stop']] and g[a]['rank']==g[b]['rank']==p['rank'] and
            g[d]['rank']==p['rank']-1 and g[a]['value']==g[d]['value'] and
            0<p['short']['remaining_edges']<p['long']['remaining_edges'],'Fixed identical short/long targets and donor')
    dp=g[d]['parent'];require(dp is None or g[dp]['rank'] is None or g[dp]['rank']>=p['rank']+1,'Neutral donor')
    require(p['donor_parent_rank']==(g[dp]['rank'] if dp is not None else None) and p['donor_ancestors']==prior.ancestors(g,[d]),'Donor ancestry')
    for role in ('short','long'):
        k=p[role]['start'];n=nodes[k];parent=g[g[k]['parent']];prediction=p['predictions'][role]
        require(n['role']=='unique_maximum' and parent['rank']==p['rank']+1 and
                paths[n['chain']]['termination'] in ('subordinate','tied_maximum'),'Internal maximal path '+role)
        require(not(max(d,parent['start'])<min(g[d]['stop'],parent['stop'])),'Donor outside target parent '+role)
        require(prediction['ancestors']==prior.ancestors(g,[k,d]) and len(prediction['ancestors'])==p['A'],'Frozen ancestor union '+role)
        require(prediction['changed_source_ids']==paths[n['chain']]['nodes'][n['index']+1:],'Frozen source path '+role)
    require(p['moved_chars']==g[a]['stop']-a+g[d]['stop']-d,'Fixed transported mass')
    return g,p


def outcome(pair,role,cert,delta,before,after,segments,size):
    pred=pair['predictions'][role];changed=[r for r in cert['affected'] if r['before'][0]!=r['after'][0]]
    ids=[r['source'][0] for r in changed];move=prior.mapper(segments,size)
    stop=before[pred['changed_source_ids'][-1]]['parent'];old,new=before[stop],after[move(stop)]
    barrier=dict(source=[stop,old['stop']],output=[move(stop),new['stop']],before_rank=old['rank'],after_rank=new['rank'])
    first=before[pair[role]['start']]['parent']
    while first is not None and before[first]['rank'] is not None and before[first]['rank']!=after[move(first)]['rank']:
        first=before[first]['parent']
    flags=dict(ids=ids==sorted(pred['changed_source_ids']),one_step=all(r['after'][0]==r['before'][0]-1 for r in changed),
        M=cert['M']==pred['M'],D=cert['D']==pred['D'],TV=cert['TV']==pred['TV'],
        all_weighted_deltas=delta['per_rank']==pred['per_rank_delta'],
        barrier=old['rank']==new['rank'] and first==stop,
        individual_WZ_value=all(r['before'][1:]==r['after'][1:] for r in cert['affected']))
    return dict(changed_source_ids=ids,rank_steps=[[r['source'][0],r['before'][0],r['after'][0]] for r in changed],
        first_unchanged_ancestor=first,barrier=barrier,prediction_checks=flags,
        verdict='prediction-matched' if all(flags.values()) else 'prediction-refuted',
        **{k:v for k,v in cert.items() if k!='affected'},contrast=delta)
