"""B6bd: exact matched source roles and max-tree propagation certificates."""
from collections import defaultdict
import hashlib

from . import profile_intensity as prior

require = prior.require
RANKS = (2, 3, 4, 5)
MAX_GROUP = 8192
TRIAL_CAP = 250000


def order(role, rank, key):
    return hashlib.sha256(f'B6bd-v1:{role}:{rank}:{key}'.encode('ascii')).digest(), key


def catalogue(text, groups):
    result = {}
    for rank in RANKS:
        roles = dict(unique=[], redundant=[], donor=[])
        for key, g in groups.items():
            if g['rank'] is None or g['stop']-key > MAX_GROUP: continue
            role = None; parent = g['parent']; maxima = None
            if g['rank'] == rank-1: role = 'donor'
            elif g['rank'] == rank and parent is not None and groups[parent]['rank'] == rank+1:
                maxima = sum(groups[c]['rank'] == rank for c in groups[parent]['children'])
                role = 'unique' if maxima == 1 else 'redundant'
            if role:
                roles[role].append(dict(start=key, stop=g['stop'], parent=parent, rank=g['rank'],
                    value=g['value'], chars=g['stop']-key, sha256=prior.digest(text[key:g['stop']]),
                    parent_maximal_children=maxima))
        for role, rows in roles.items(): rows.sort(key=lambda row:order(role,rank,row['start']))
        result[str(rank)] = roles
    return result


def select(text, groups, guard=lambda:None, cap=TRIAL_CAP):
    cat = catalogue(text,groups); selected=[]; strata=[]; cache={}
    def anc(key):
        if key not in cache: cache[key]=set(prior.ancestors(groups,[key]))
        return cache[key]
    for rank in RANKS:
        rows=cat[str(rank)]; stats=dict(rank=rank,counts={k:len(v) for k,v in rows.items()},
            identical_pairs_seen=0,triples_examined=0,donor_outside_parents=0,equal_A=0,status='no-match')
        indexed=defaultdict(list)
        for row in rows['redundant']: indexed[row['sha256']].append(row)
        found=None; capped=False
        for u in rows['unique']:
            for r in indexed[u['sha256']]:
                if text[u['start']:u['stop']] != text[r['start']:r['stop']]: continue
                stats['identical_pairs_seen']+=1
                pu,pr=groups[u['parent']],groups[r['parent']]
                require(pu['stop']<=pr['start'] or pr['stop']<=pu['start'],'Distinct equal-rank parents disjoint')
                for donor in rows['donor']:
                    if donor['value'] != u['value']: continue
                    if stats['triples_examined']>=cap: capped=True; break
                    stats['triples_examined']+=1
                    if stats['triples_examined']%1024==0: guard()
                    if any(not (donor['stop']<=p['start'] or p['stop']<=donor['start']) for p in (pu,pr)):continue
                    stats['donor_outside_parents']+=1
                    au,ar=anc(u['start'])|anc(donor['start']),anc(r['start'])|anc(donor['start'])
                    if len(au)!=len(ar):continue
                    stats['equal_A']+=1
                    found=dict(rank=rank,unique=u,redundant=r,donor=donor,A=len(au),
                        moved_chars=u['chars']+donor['chars'],ancestors_unique=sorted(au),ancestors_redundant=sorted(ar),
                        target_ancestors_unique=sorted(anc(u['start'])),target_ancestors_redundant=sorted(anc(r['start'])),
                        donor_ancestors=sorted(anc(donor['start'])))
                    break
                if found or capped:break
            if found or capped:break
        if found:stats['status']='admitted';selected.append(found)
        elif capped:stats['status']='search-censored'
        elif not rows['unique']:stats['status']='no-unique'
        elif not rows['redundant']:stats['status']='no-redundant'
        elif not rows['donor']:stats['status']='no-donor'
        elif not stats['identical_pairs_seen']:stats['status']='no-identical-target'
        strata.append(stats);guard()
    return dict(source_sha256=prior.digest(text),catalogue=cat,strata=strata,pairs=selected,
                trial_cap_per_rank=cap,selection_uses_treated_outcomes=False)


def assignments(pair, role):
    a,b=pair[role]['start'],pair['donor']['start']
    return sorted([[a,b],[b,a]])


def predict(groups,pair,role):
    replacement=dict(assignments(pair,role));affected=pair['ancestors_'+role];ranks={}
    for key in sorted(affected,key=lambda k:(groups[k]['rank'],k)):
        children=[replacement.get(c,c) for c in groups[key]['children']]
        ranks[key]=1+max((ranks.get(c,groups[c]['rank']) for c in children),default=0)
    parent=pair[role]['parent']
    require(ranks[parent]==pair['rank']+int(role=='redundant'),'Analytic immediate-parent consequence')
    by_rank=defaultdict(lambda:dict(L=0,W=0,Z=0))
    for key,g in groups.items():
        if g['rank'] is None:continue
        row=by_rank[ranks.get(key,g['rank'])];row['L']+=1;row['W']+=g['W'];row['Z']+=g['Z']
    return dict(affected_ranks=[[k,ranks[k]] for k in sorted(ranks)],
                ranks=[dict(rank=k,**by_rank[k]) for k in sorted(by_rank)])


def propagation(groups,pair,certificates):
    observed={role:{row['source'][0]:row['after'][0] for row in certificates[role]['affected']}
              for role in ('unique','redundant')}
    parent=pair['unique']['parent'];chain=[];key=parent
    while key is not None:
        if groups[key]['rank'] is not None:chain.append(key)
        key=groups[key]['parent']
    differences=[];changed=[]
    for key in sorted(set(observed['unique'])|set(observed['redundant'])):
        u=observed['unique'].get(key,groups[key]['rank']);r=observed['redundant'].get(key,groups[key]['rank'])
        if u!=r:
            require(key in chain and u==r-1,'Paired difference only on unique chain, minus one')
            differences.append(dict(source=key,unique_rank=u,redundant_rank=r,
                steps_above_parent=chain.index(key),shared_with_donor=key in pair['donor_ancestors']))
            changed.append(key)
    require(parent in changed and set(changed)==set(chain[:len(changed)]),'Contiguous propagation from immediate parent')
    arm_counts={}
    for role,cert in certificates.items():
        target=set(pair['target_ancestors_'+role]);donor=set(pair['donor_ancestors'])
        changed_ids={r['source'][0] for r in cert['affected'] if r['before'][0]!=r['after'][0]}
        arm_counts[role]=dict(target_only=len(changed_ids & (target-donor)),donor_only=len(changed_ids & (donor-target)),
                              shared=len(changed_ids & target & donor),total=len(changed_ids))
    return dict(paired_changed=len(changed),beyond_immediate_parent=len(changed)-1,
                maximum_steps=len(changed)-1,chain=chain,first_unchanged=chain[len(changed)] if len(changed)<len(chain) else None,
                differences=sorted(differences,key=lambda r:r['steps_above_parent']),arm_changed=arm_counts)


def fixture(wrappers=0):
    target='((0)1)';u='('+target+'1)';r='('+target+target+'1)'
    return '('*wrappers+u+')'*wrappers+'('*wrappers+r+')'*wrappers+'(0)'
