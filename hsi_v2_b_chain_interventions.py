"""B6bf: two frozen swaps, three complete Graph/Rope profiles, no selection."""
import argparse
from datetime import datetime,timezone
import gc,json
from pathlib import Path
import sys,time

import hsi_v2_b_maximum_chains as previous
import hsi_v2_b_profile_intensity as engines
from v2.predictive_growth import chain_interventions as study

ROOT,REPO=previous.ROOT,previous.REPO
BASE=REPO/'results/hsi_v2/chain_interventions'
PACKAGE=previous.BASE/'readout_20261101/package_index.json'
PACKAGE_SHA='F177D885CD6D633391B3E041C64DC49B186E79029BB89E11EBE12997CFAF9A8D'
SOURCE,SOURCE_SHA=previous.SOURCE,previous.SOURCE_SHA
PREPARED=previous.BASE/'fixed_crop_20261101/control_preparation.json'
PREPARED_SHA='60A4FC691BC7ACE0D39143BFE482213094C2513A9CC91EB23783A0A7877DE7A3'
PLAN=ROOT/'docs/prereg/HSI_v2_B6bf_Chain_Interventions_v0.1.md'
AUTH=ROOT/'msgs/20261102T0758_iban_to-ariadna_b6bf-two-frozen-swaps.md'
VALIDATION=BASE/'validation_20261102.json'
LIMITS=dict(engines.profile.LIMITS,engine_cases=6,source_chars=1<<20,parsed_opens=400000,historical_interventions=2,new_H_calls=0)
CODE=list(dict.fromkeys([Path(__file__),Path(study.__file__),REPO/'hsi_v2_b_chain_interventions_readout.py',
                         REPO/'tests/test_chain_interventions.py',*previous.CODE]))
sha,require=previous.sha,previous.require


def code():return {p.relative_to(ROOT).as_posix():sha(p) for p in CODE}


class Budget(engines.Budget):
    def guard(self):
        rss=self.process.memory_info().rss;self.peak=max(self.peak,rss);self.case_peak=max(getattr(self,'case_peak',0),rss)
        if time.monotonic()-self.start>900 or rss>4<<30:raise engines.profile.Limit('B6bf total time/RSS ceiling; unresolved remainder')
        if time.monotonic()-self.last>15:self.event(self.phase,self.done,True)


def pilot(b,text,prepared,reference=None):
    b.event('Bind frozen targets, donor and source paths / no selection',0);groups,pair=study.bind(text,prepared,b.guard)
    b.save('reference.txt',text.encode('ascii'));b.save('prepared.json',prepared)
    admission=study.prior.admission(text);admissions={'reference':admission};identities={'reference':study.prior.digest(text)}
    for role in ('short','long'):
        word,segments=study.prior.permute(text,groups,study.assignments(pair,role))
        admissions[role]=study.prior.admission(word);require(admissions[role]==admission,'Complete initial/leaf/P1 admission '+role)
        b.save(role+'.txt',word.encode('ascii'));b.save(role+'_segments.json',segments);identities[role]=study.prior.digest(word)
    require(len(set(identities.values()))==3,'Three distinct fixed words')
    b.save('admission.json',dict(status='admitted',words=admissions,word_sha256=identities,prepared_before_profiles=True,each_arm_starts_from_reference=True))
    profiles={};costs=[];arms={}
    for index,label in enumerate(('reference','short','long'),1):
        b.event(f'Word {index}/3: '+label+' / Graph and Rope',0);word=(b.folder/(label+'.txt')).read_text(encoding='ascii')
        require(study.prior.digest(word)==identities[label],'Admitted identity '+label)
        def load():return engines.literal_graph(word,b.guard)
        expected=dict(initial=admission['initial'])
        gp,gcost=engines.compact.cell(b,label,load,expected);rp,rcost=engines.profile.cell(b,label,'Rope',load,expected)
        require(gp==rp and gp['fixed_point_certified'],'Complete Graph/Rope profile '+label)
        if label=='reference' and reference is not None:require(gp==reference,'Frozen factual profile regression')
        profiles[label]=gp;costs.extend([gcost,rcost])
        if label!='reference':
            after=study.prior.forest(word,b.guard);segments=json.loads((b.folder/(label+'_segments.json')).read_text())
            cert=study.prior.certificate(groups,after,segments,len(text),pair['predictions'][label]['ancestors'],b.guard)
            delta=engines.previous.study.contrast(gp,profiles['reference'])
            require(cert['A']==pair['A'] and cert['TV']==delta['normalized_L_TV'],'Identity/profile arithmetic agreement')
            b.save(label+'_certificate.json',cert)
            arms[label]=dict(summary=engines.previous.study.summarize(gp),**study.outcome(pair,label,cert,delta,groups,after,segments,len(text)))
            print(f'{label}: changed {cert["M"]} identities; D={cert["D"]}; TV={cert["TV"]}; {arms[label]["verdict"]}',flush=True)
            del after
        b.save(label+'_agreement.json',dict(status='verified',Graph_Rope_equal=True));gc.collect();b.guard()
    verdict='prediction-matched' if all(x['verdict']=='prediction-matched' for x in arms.values()) else 'prediction-refuted'
    b.save('comparison.json',dict(verdict=verdict,reference=engines.previous.study.summarize(profiles['reference']),arms=arms,
        paired_long_minus_short=engines.previous.study.contrast(profiles['long'],profiles['short'])))
    b.save('measurements.json',costs)
    return dict(status='completed',verdict=verdict,words=3,engine_cases=6,historical_interventions=2,new_H_calls=0,
        observed_M={k:v['M'] for k,v in arms.items()},observed_TV={k:v['TV'] for k,v in arms.items()},
        elapsed_seconds=time.monotonic()-b.start,sampled_peak_rss_bytes=b.peak,workers=1,external_review=False)


def run(b):
    b.event('Prior immutable package / 1217 entries',0);p=b.read(PACKAGE,PACKAGE_SHA);require(len(p['entries'])==1217,'Prior package cardinality')
    for row in p['entries']:
        f=ROOT/row['path'];require(f.stat().st_size==row['bytes'] and sha(f)==row['sha256'],'Prior '+row['path']);b.done+=1;b.guard()
    ids={r['path']:r['sha256'] for r in p['entries']}
    prepared=b.read(PREPARED,PREPARED_SHA);reference=b.read(previous.PROFILE,ids[previous.PROFILE.relative_to(ROOT).as_posix()])
    b.event('Read same certified source / 1 MiB',0);text=b.read(SOURCE,SOURCE_SHA,True).decode('ascii');require(len(text)==1<<20,'Fixed source width')
    return pilot(b,text,prepared,reference)


def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--run-dir',type=Path,required=True);p.add_argument('--execute',action='store_true',required=True)
    p.add_argument('--plan-sha256',required=True);p.add_argument('--validation-sha256',required=True);a=p.parse_args();folder=a.run_dir.resolve()
    require(folder.is_relative_to(BASE.resolve()) and not folder.exists(),'New bounded output folder')
    require(sha(PLAN)==a.plan_sha256.upper() and sha(VALIDATION)==a.validation_sha256.upper(),'Frozen plan/validation')
    v=json.loads(VALIDATION.read_text());require(v['status']=='passed' and v['code']==code() and v['plan_sha256']==sha(PLAN) and v['authority_sha256']==sha(AUTH),'Validated code and authority')
    for name,h in v['evidence'].items():require(sha(ROOT/name)==h,'Validation evidence')
    folder.mkdir(parents=True);b=Budget(folder);status='stopped-invalid'
    print(f'B6bf | exactly two prepared swaps | 3 words / 6 Graph-Rope cases\nOutput: {folder}\n'
          '900s total | 4GiB sampled RSS | 8M nodes/store | 64 P calls | 128MiB outputs | one worker\n'
          'No resume/retry or selection. Partial files retained on interruption; no H.',flush=True)
    try:
        for f in (PLAN,AUTH,VALIDATION):b.inputs[str(f)]=dict(bytes=f.stat().st_size,sha256=sha(f))
        result=run(b);require(code()==v['code'],'Frozen code unchanged');status=result['status'];b.save('summary.json',result)
    except Exception as error:
        status='stopped-resource' if isinstance(error,(engines.profile.Limit,MemoryError)) or any(x in str(error).lower() for x in ('ceiling','budget')) else 'stopped-invalid'
        b.save('error.json',dict(error=type(error).__name__,reason=str(error),phase=b.phase));b.save('summary.json',dict(status=status,remaining='unresolved'))
        print(f'{status}: {error}\nSTOP: no automatic retry.',flush=True);raise
    finally:
        b.save('manifest.json',dict(schema='b6bf-chain-interventions-v1',status=status,created_utc=datetime.now(timezone.utc).isoformat(),
            command=sys.argv,python=sys.version,code=code(),inputs=b.inputs,limits=LIMITS,artifacts={p.name:sha(p) for p in folder.iterdir() if p.is_file()}))
    print(f'Completed: {result["verdict"]}. Manifest: {folder / "manifest.json"}\nSTOP: independent saved readout only.',flush=True)


if __name__=='__main__':main()
