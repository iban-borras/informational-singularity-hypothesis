"""B6bd A: matched unique/redundant maxima, same crop and common donor."""
import argparse
from datetime import datetime,timezone
import gc
import json
from pathlib import Path
import sys
import time

import hsi_v2_b_profile_intensity as previous
from v2.predictive_growth import rank_redundancy as study

ROOT,REPO=previous.ROOT,previous.REPO
BASE=REPO/'results/hsi_v2/rank_redundancy'
PACKAGE=previous.BASE/'readout_20261101/package_index.json'
PACKAGE_SHA='90F870FED7B90240C87DC966D0498C835809BC8EEBC700EE8BFA6DA97A9E01E0'
SOURCE=previous.BASE/'central_1MiB_20261101/reference.txt'
SOURCE_SHA='26E05AE460E69135306BF84C34C66CE596454F4EA8104C1452190D64C9C6DAF5'
PLAN=ROOT/'docs/prereg/HSI_v2_B6bd_Rank_Redundancy_v0.1.md'
AUTH=ROOT/'msgs/20261101T2314_iban_to-ariadna_b6bd-unique-redundant-a.md'
VALIDATION=BASE/'validation_20261101.json'
LIMITS=dict(previous.LIMITS,engine_cases=18,max_group_chars=8192,triples_per_rank=250000,target_ranks=[2,3,4,5])
CODE=list(dict.fromkeys([Path(__file__),Path(study.__file__),REPO/'hsi_v2_b_rank_redundancy_readout.py',
    REPO/'tests/test_rank_redundancy.py',*previous.CODE]))
sha,require,profile,compact=previous.sha,previous.require,previous.profile,previous.compact


def code():return {p.relative_to(ROOT).as_posix():sha(p) for p in CODE}


class Budget(previous.Budget):
    def guard(self):
        rss=self.process.memory_info().rss;self.peak=max(self.peak,rss);self.case_peak=max(getattr(self,'case_peak',0),rss)
        if time.monotonic()-self.start>900 or rss>4<<30:raise profile.Limit('B6bd time/RSS ceiling')
        if time.monotonic()-self.last>15:self.event(self.phase,self.done,True)


def pilot(b,text):
    b.event('Source role census and comparable triples / ranks 2..5',0)
    groups=study.prior.forest(text,b.guard);planning=study.select(text,groups,b.guard)
    b.save('reference.txt',text.encode('ascii'));b.save('planning.json',planning)
    for row in planning['strata']:
        print(f'Rank {row["rank"]}: {row["status"]}; pools {row["counts"]}; triples {row["triples_examined"]}',flush=True)
    if not planning['pairs']:
        status='censored-selection' if any(s['status']=='search-censored' for s in planning['strata']) else 'infeasible'
        b.save('feasibility.json',dict(status=status,admitted_pairs=0,strata=planning['strata'],
            response='unmeasured: no admitted comparable pair',replacement_or_relaxation=False))
        return dict(status=status,admitted_pairs=0,words=0,engine_cases=0,elapsed_seconds=time.monotonic()-b.start,
                    sampled_peak_rss_bytes=b.peak,workers=1,new_H_calls=0,external_review=False)
    admission=study.prior.admission(text);cases=[];identities={'reference':study.prior.digest(text)}
    b.save('reference_admission.json',admission)
    for pair in planning['pairs']:
        for role in ('unique','redundant'):
            label=f'r{pair["rank"]}_{role}';word,segments=study.prior.permute(text,groups,study.assignments(pair,role))
            require(study.prior.admission(word)==admission,'Matched initial inventory and P1 '+label)
            b.save(label+'.txt',word.encode('ascii'));b.save(label+'_segments.json',segments)
            b.save(label+'_prediction.json',study.predict(groups,pair,role));identities[label]=study.prior.digest(word)
            cases.append(dict(label=label,pair=pair,role=role));b.guard()
    b.save('admission.json',dict(status='admitted',all_plans_predictions_before_treated_profiles=True,word_sha256=identities))
    profiles={};costs=[];certs={};arms={}
    for index,case in enumerate([dict(label='reference')]+cases,1):
        label=case['label'];b.event(f'Word {index}/{len(cases)+1}: '+label,0)
        word=(b.folder/(label+'.txt')).read_text(encoding='ascii');require(study.prior.digest(word)==identities[label],'Admitted word')
        def load():return previous.literal_graph(word,b.guard)
        expected=dict(initial=admission['initial'])
        gp,gcst=compact.cell(b,label,load,expected);rp,rcst=profile.cell(b,label,'Rope',load,expected)
        require(gp==rp and gp['fixed_point_certified'],'Full Graph/Rope agreement '+label)
        profiles[label]=gp;costs.extend([gcst,rcst])
        if label!='reference':
            pair,role=case['pair'],case['role'];after=study.prior.forest(word,b.guard)
            segments=json.loads((b.folder/(label+'_segments.json')).read_text())
            cert=study.prior.certificate(groups,after,segments,len(text),pair['ancestors_'+role],b.guard)
            require(cert['A']==pair['A'] and all(r['before'][1:]==r['after'][1:] for r in cert['affected']),
                    'Equal A and unchanged individual W/Z/value '+label)
            prediction=json.loads((b.folder/(label+'_prediction.json')).read_text())
            require(prediction['ranks']==[{k:r[k] for k in ('rank','L','W','Z')} for r in gp['ranks']] and
                prediction['affected_ranks']==[[r['source'][0],r['after'][0]] for r in cert['affected']],
                'Full structural max-recursion prediction '+label)
            b.save(label+'_certificate.json',cert);certs[label]=cert
            arms[label]=dict(summary=previous.previous.study.summarize(gp),contrast=previous.previous.study.contrast(gp,profiles['reference']),
                **{k:v for k,v in cert.items() if k!='affected'},moved_chars=pair['moved_chars'])
            del after
        b.save(label+'_agreement.json',dict(status='verified',Graph_Rope_equal=True));gc.collect();b.guard()
    pairs={}
    for pair in planning['pairs']:
        key=f'r{pair["rank"]}';u,r=key+'_unique',key+'_redundant'
        pairs[key]=dict(propagation=study.propagation(groups,pair,dict(unique=certs[u],redundant=certs[r])),
                       contrast=previous.previous.study.contrast(profiles[u],profiles[r]))
    b.save('comparison.json',dict(reference=previous.previous.study.summarize(profiles['reference']),arms=arms,pairs=pairs))
    b.save('measurements.json',costs)
    return dict(status='completed',admitted_pairs=len(planning['pairs']),words=len(profiles),engine_cases=len(costs),
                beyond_parent={k:v['propagation']['beyond_immediate_parent'] for k,v in pairs.items()},
                elapsed_seconds=time.monotonic()-b.start,sampled_peak_rss_bytes=b.peak,workers=1,new_H_calls=0,external_review=False)


def run(b):
    b.event('Prior immutable package / 1161 entries',0);p=b.read(PACKAGE,PACKAGE_SHA)
    require(len(p['entries'])==1161,'Prior package cardinality')
    for i,row in enumerate(p['entries'],1):
        f=ROOT/row['path'];require(f.stat().st_size==row['bytes'] and sha(f)==row['sha256'],'Prior '+row['path'])
        b.done=i;b.guard()
    b.event('Read certified saved crop / 1 MiB; no F3 decode',0)
    text=b.read(SOURCE,SOURCE_SHA,True).decode('ascii');require(len(text)==1<<20,'Fixed crop length')
    return pilot(b,text)


def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--run-dir',type=Path,required=True)
    p.add_argument('--plan-sha256',required=True);p.add_argument('--validation-sha256',required=True)
    p.add_argument('--execute',action='store_true',required=True);a=p.parse_args();folder=a.run_dir.resolve()
    require(folder.is_relative_to(BASE.resolve()) and not folder.exists(),'New bounded run folder')
    require(sha(PLAN)==a.plan_sha256.upper() and sha(VALIDATION)==a.validation_sha256.upper(),'Frozen plan/validation')
    v=json.loads(VALIDATION.read_text());require(v['status']=='passed' and v['code']==code() and v['plan_sha256']==sha(PLAN)
        and v['authority_sha256']==sha(AUTH),'Validated frozen code and authority')
    for name,h in v['evidence'].items():require(sha(ROOT/name)==h,'Validation evidence')
    folder.mkdir(parents=True);b=Budget(folder);status='stopped-invalid'
    print(f'B6bd A | unique vs redundant | ranks 2..5 | at most 4 pairs/18 engine cases\nOutput: {folder}\n'
          '900s total | 4GiB sampled RSS | 8M nodes/store | 128MiB outputs | 1 worker\n'
          'No replacement, relaxation, retry or H. Zero admitted pairs is an explicit feasibility outcome.',flush=True)
    try:
        for f in (PLAN,AUTH,VALIDATION):b.inputs[str(f)]=dict(bytes=f.stat().st_size,sha256=sha(f))
        result=run(b);require(code()==v['code'],'Frozen code unchanged');status=result['status'];b.save('summary.json',result)
    except Exception as error:
        status='stopped-resource' if isinstance(error,(profile.Limit,MemoryError)) or any(k in str(error).lower() for k in ('ceiling','budget')) else 'stopped-invalid'
        b.save('error.json',dict(error=type(error).__name__,reason=str(error),phase=b.phase));b.save('summary.json',dict(status=status,response='unresolved'))
        print(f'{status}: {error}\nSTOP: preserve evidence, no automatic retry.',flush=True);raise
    finally:
        b.save('manifest.json',dict(schema='b6bd-rank-redundancy-v1',status=status,created_utc=datetime.now(timezone.utc).isoformat(),
            command=sys.argv,python=sys.version,code=code(),inputs=b.inputs,limits=LIMITS,
            artifacts={p.name:sha(p) for p in folder.iterdir() if p.is_file()}))
    print(f'{status} | admitted pairs {result["admitted_pairs"]} | manifest: {folder / "manifest.json"}\nSTOP: saved readout only.',flush=True)


if __name__=='__main__':main()
