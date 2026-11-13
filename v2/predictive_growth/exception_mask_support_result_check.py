"""B6ej independent finite replay from saved certificates; no producer import."""
import argparse
from collections import Counter, defaultdict
import datetime
import hashlib
import json
from pathlib import Path
import time

ROOT = Path(__file__).resolve().parents[3]

def digest(p): return hashlib.sha256(p.read_bytes()).hexdigest().upper()
def need(ok, message):
    if not ok: raise ValueError(message)
def read(p): return json.loads(p.read_text(encoding='utf-8-sig'))

def verify(config_path, run):
    started=time.monotonic(); cfg=read(config_path); manifest=read(run/'manifest.json')
    need(manifest['status']=='completed' and manifest['validation_sha256']==digest(config_path),'Completed bound run')
    need(manifest['inputs']==cfg['inputs'],'Run input map')
    for row in cfg['inputs']: need(digest(ROOT/row['path'])==row['sha256'],'Input '+row['path'])
    for name,record in manifest['artifacts'].items():
        need(Path(name).name==name,'Artifact basename')
        need((run/name).stat().st_size==record['bytes'] and digest(run/name)==record['sha256'],'Output '+name)
    prior=ROOT/cfg['prior_run']; need(digest(prior/'manifest.json')==cfg['prior_manifest_sha256'],'Prior manifest')
    pm=read(prior/'manifest.json'); data={}
    for name in ('catalogue','selection','global_binding','recovery_replay','summary'):
        path=prior/(name+'.json');need(path.stat().st_size<=2<<20 and digest(path)==pm['artifacts'][path.name],'Prior '+name);data[name]=read(path)
    need(pm['status']=='completed' and data['global_binding']['status']=='verified' and data['global_binding']['supports']==35,'Historical source receipt')
    need(data['recovery_replay']==dict(status='verified-from-saved-rows',classes=34,exact_control=True,b6q_reconciled=True),'Recovery receipt')
    need(data['summary']['status']=='completed' and data['summary']['scientific_claims_valid'],'Prior validity')
    cat=data['catalogue']; cases=data['selection']['cases']; ps=cat['physical']; slots=cat['slots']
    need(not cat['pending'] and not cat['support_edges'],'No unresolved/overlapping certificate')
    need((len(cases),sum(len(c['members']) for c in cases),len(slots),len(ps))==(34,61,65,35),'Fixed cohort')
    ids={p['id']:p for p in ps}; need(len(ids)==35,'Unique supports')
    members={(c['descriptor']['key'],m['member']):(c['descriptor'],m) for c in cases for m in c['members']}
    need(len(members)==61 and len({c['descriptor']['key'] for c in cases})==34,'Unique selected domain')
    need(sum(c['descriptor']['mismatched_cores'] for c in cases)==36,'Class positions')
    need(all(s['physical_id'] in ids for s in slots),'Slot IDs')
    need(Counter((s['class_key'],s['member']) for s in slots)==Counter({key:d['mismatched_cores'] for key,(d,m) in members.items()}),'Member multiplicity')
    need(len({(s['class_key'],s['member'],s['score_id']) for s in slots})==65,'Unique labelled cores')
    label=lambda s:(s['class_key'],s['member'],s['ell'])
    for p in ps:
        x,y=p['actual'],p['ideal']; need(len(x)==len(y)==p['stop_char']-p['start_char'],'Complete literal length')
        need(x.startswith('(') and x.endswith(')') and y.startswith('(') and y.endswith(')') and set(x[1:-1]+y[1:-1])<=set('01'),'Complete leaf mask')
        need(x!=y and '0' in x and '0' in y,'Historical exception')
        for name in ('actual','ideal'): need(hashlib.sha256(p[name].encode()).hexdigest().upper()==p[name+'_sha256'],'Literal hash')
        ss=[s for s in slots if s['physical_id']==p['id']]
        need(Counter(map(label,ss))==Counter(map(label,p['labels'])),'Physical label closure')
        for s in ss:
            d,m=members[s['class_key'],s['member']]
            need(s['ell']==d['ell'] and all(s[k]==p[k] for k in ('start_char','stop_char','start_bit')),'Slot coordinates')
            need(int(m['start_char'])<=p['start_char']<p['stop_char']<=int(m['stop_char']),'Macro containment')
    need(sum(len(p['actual'])+len(p['ideal']) for p in ps)<=1<<20,'Literal ceiling')
    mask=lambda x:''.join('*' if c in '01' else c for c in x)
    groups=defaultdict(lambda:defaultdict(list)); pair_rows=[]; words=set(); equal=set()
    for p in ps: groups[mask(p['actual'])][p['actual']].append(p['id'])
    for i,a in enumerate(ps):
        for b in ps[i+1:]:
            need(a['stop_char']<=b['start_char'] or b['stop_char']<=a['start_char'],'Physical disjointness')
            x,y=a['actual'],b['actual']
            if mask(x)==mask(y) and x!=y:
                same=sum(c=='1' for c in x)==sum(c=='1' for c in y)
                pair_rows.append(dict(left=a['id'],right=b['id'],chars=len(x),equal_ones=same)); key=tuple(sorted((x,y)));words.add(key)
                if same:equal.add(key)
    classes=[dict(mask=m.replace('*','b'),contents=[dict(actual=w,physical_ids=sorted(v)) for w,v in sorted(g.items())]) for m,g in sorted(groups.items(),key=lambda item:len(item[0]))]
    expected_summary=dict(selected_classes=34,labelled_rows=61,labelled_slots=65,physical_supports=35,distinct_actual_texts=len({p['actual'] for p in ps}),mask_classes=len(groups),nontrivial_mask_classes=sum(len(g)>1 for g in groups.values()),physical_pairs=len(pair_rows),distinct_content_pairs=len(words),equal_ones_physical_pairs=sum(r['equal_ones'] for r in pair_rows),equal_ones_content_pairs=len(equal),actual_only=True,rank=1,genealogical_control_certified=False)
    expected=dict(classes=classes,physical_pairs=pair_rows,distinct_content_pairs=[list(x) for x in sorted(words)],equal_ones_content_pairs=[list(x) for x in sorted(equal)],summary=expected_summary)
    need(read(run/'support.json')==expected,'Every support result')
    need(read(run/'summary.json')==dict(status='completed',**expected_summary,source_sha256=data['global_binding']['source_sha256'],new_source_queries=0,association_scores=0),'Complete summary')
    return dict(status='verified',checker_sha256=digest(Path(__file__)),run_manifest_sha256=digest(run/'manifest.json'),summary=expected_summary,pairs_checked=35*34//2,elapsed_seconds=time.monotonic()-started,new_source_queries=0,scope='Independent finite regrouping of existing certificates, not fresh source certification or external validation')

if __name__=='__main__':
    ap=argparse.ArgumentParser();ap.add_argument('--validation',required=True,type=Path);ap.add_argument('--run',required=True,type=Path);ap.add_argument('--output',required=True,type=Path);a=ap.parse_args()
    result=verify(a.validation,a.run)
    with a.output.open('x',encoding='utf-8') as f:json.dump(result,f,indent=2);f.write('\n')
    print(json.dumps(result))
