"""B6bc A: one fixed historical crop, nine nested subtree-permutation controls."""
import argparse
from datetime import datetime, timezone
import gc
import json
from pathlib import Path
import sys
import time

import hsi_v2_b_profile_policy_robustness as previous
from v2.predictive_growth import profile_intensity as study

ROOT, REPO = previous.ROOT, previous.REPO
BASE = REPO/'results/hsi_v2/profile_intensity'
PACKAGE = previous.BASE/'readout_20261101/package_index.json'
PACKAGE_SHA = 'B345362360241ED1F2F5AED4B72531837F3997D9865A56A8CF041A605563379C'
SOURCE = REPO/'results/hsi_v2/rank_mixed_trim/F2_keep_remove_mixed_20261101/factual_F3.bin'
SOURCE_SHA = '57A8A066013D4CCD1D69449402A8348F8F92A9075EB9A02D33DEA6153799546F'
PLAN = ROOT/'docs/prereg/HSI_v2_B6bc_Profile_Intensity_v0.1.md'
AUTH = ROOT/'msgs/20261101T2218_iban_to-ariadna_b6bc-fixed-window-a.md'
VALIDATION = BASE/'validation_20261101.json'
LIMITS = dict(previous.LIMITS, source_words=1, engine_cases=20, window_chars=study.WIDTH, parsed_opens=400000)
CODE = list(dict.fromkeys([Path(__file__),Path(study.__file__),REPO/'hsi_v2_b_profile_intensity_readout.py',
                          REPO/'tests/test_profile_intensity.py',*previous.CODE]))
sha, require, profile, compact = previous.sha, previous.require, previous.profile, previous.compact


def code(): return {f.relative_to(ROOT).as_posix():sha(f) for f in CODE}


class Budget(previous.Budget):
    def guard(self):
        rss = self.process.memory_info().rss; self.peak = max(self.peak,rss)
        self.case_peak = max(getattr(self,'case_peak',0),rss)
        if time.monotonic()-self.start > 900 or rss > 4<<30:
            raise profile.Limit('B6bc time/RSS ceiling; incomplete evidence remains unresolved')
        if time.monotonic()-self.last > 15: self.event(self.phase,self.done,True)


def literal_graph(text, guard=lambda: None):
    """Four shared literal leaves, balanced exact concatenation; unchanged P."""
    require(len(text) <= study.WIDTH and not set(text)-set('01()'), 'Bounded literal graph')
    g = profile.trace.SourceGraph(guard)
    leaves = {'(':g.add(1), ')':g.add(2), '0':g.add(3,(1,0)), '1':g.add(3,(1,1))}
    g.root = g.join([leaves[c] for c in text]); guard()
    return g


def pilot(b, text, doses=study.DOSES):
    b.event('Plan crop groups and all 9 controls before treated profiles',0)
    groups = study.forest(text,b.guard); planning = study.plan(text,groups,doses)
    b.save('reference.txt',text.encode('ascii')); b.save('planning.json',planning)
    base_admission = study.admission(text); admissions = {'reference':base_admission}
    identities = {'reference':study.digest(text)}
    # All words, permutations, ancestor supports and P1 admission precede outcomes.
    for index,case in enumerate(planning['cases'],1):
        label = case['label']; word, segments = study.permute(text,groups,case['assignments'])
        admissions[label] = study.admission(word)
        require(admissions[label] == base_admission,'Initial inventory and P1 admission '+label)
        identities[label] = study.digest(word)
        b.save(label+'.txt',word.encode('ascii')); b.save(label+'_segments.json',segments)
        b.done=index; b.guard()
    b.save('admission.json',dict(status='admitted',words=admissions,word_sha256=identities,
                               all_plans_saved_before_treated_profiles=True))
    profiles = {}; costs = []; results = {}
    cases = [dict(label='reference')]+planning['cases']
    for index,case in enumerate(cases,1):
        label = case['label']; b.event(f'Word {index}/10: '+label,0)
        word = (b.folder/(label+'.txt')).read_text(encoding='ascii')
        require(study.digest(word) == identities[label],'Admitted word identity')
        def load(): return literal_graph(word,b.guard)
        expected = dict(initial=base_admission['initial'])
        graph,gcost = compact.cell(b,label,load,expected)
        rope,rcost = profile.cell(b,label,'Rope',load,expected)
        require(graph == rope and graph['fixed_point_certified'],'Complete Graph/Rope agreement '+label)
        profiles[label] = graph; costs.extend([gcost,rcost])
        if label != 'reference':
            after = study.forest(word,b.guard)
            cohort = planning['cohorts'][case['cohort']]
            segments = json.loads((b.folder/(label+'_segments.json')).read_text())
            certificate = study.certificate(groups,after,segments,len(text),cohort['ancestors'],b.guard)
            delta = previous.study.contrast(graph,profiles['reference'])
            require(delta['normalized_L_TV'] == certificate['TV'] and delta['total_delta']['L'] == 0,
                    'Profile bound bound to actual engine outcomes')
            b.save(label+'_certificate.json',certificate)
            results[label] = dict(cohort=case['cohort'],seed=case['seed'],moved_chars=cohort['moved_chars'],
                moved_fraction=cohort['moved_fraction'],alias_reference=word == text,
                identical_word_labels=[k for k,v in identities.items() if v == identities[label]],
                **{k:v for k,v in certificate.items() if k != 'affected'},contrast=delta,
                summary=previous.study.summarize(graph))
            del after
        b.save(label+'_agreement.json',dict(status='verified',full_profile_equal=True))
        gc.collect(); b.guard()
    b.save('comparison.json',dict(reference=previous.study.summarize(profiles['reference']),controls=results))
    b.save('measurements.json',costs)
    return dict(status='completed',words=len(cases),engine_cases=len(costs),workers=1,new_H_calls=0,
                maximum_ranks={k:p['last_reducing_rank'] for k,p in profiles.items()},
                elapsed_seconds=time.monotonic()-b.start,sampled_peak_rss_bytes=b.peak,external_review=False)


def run(b):
    b.event('Prior package integrity / 992 files',0)
    package = b.read(PACKAGE,PACKAGE_SHA)
    require(len(package['entries']) == 992,'Fixed prior package')
    for index,row in enumerate(package['entries'],1):
        f = ROOT/row['path']; require(f.stat().st_size == row['bytes'] and sha(f) == row['sha256'],'Prior '+row['path'])
        b.done=index; b.guard()
    b.event('Decode certified F3 and expand only central 1 MiB',0)
    raw = b.read(SOURCE,SOURCE_SHA,True)
    g = compact.previous.study.decode(raw,128<<20,b.guard)
    s = g.summaries[g.root]; require((s.chars,s.bits,s.ones) == (21252737555,20921558897,9007360783),'F3 counts')
    start = (s.chars-study.WIDTH)//2; stop=start+study.WIDTH
    e = profile.trace.Engine(g); root=e.sub(g.root,start,stop); text=e.text(root,study.WIDTH)
    require(study.counts(text) == e.counts(root),'Exact source slice counts')
    # Independent Rope conversion of precisely the selected slice, no full expansion.
    g.root=root; rope=profile.trace.core.Rope(max_nodes=8000000,max_seconds=900,rss_limit=4<<30)
    native=rope.guard
    def guard(): b.guard(); native()
    rope.guard=guard
    rr=profile.trace.core.graph_to_rope(g,rope)
    require(rope.expand(rr,limit=study.WIDTH) == text,'Graph/Rope literal source slice equality')
    b.save('source_window.json',dict(source_path=SOURCE.relative_to(ROOT).as_posix(),source_sha256=SOURCE_SHA,
        source_chars=s.chars,start=start,stop=stop,window_sha256=study.digest(text),initial=study.counts(text),
        graph_rope_literal_equal=True,scope='cropped word; no external ancestry'))
    del e,g,rope,raw; gc.collect(); b.guard()
    return pilot(b,text)


def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--run-dir',type=Path,required=True)
    p.add_argument('--plan-sha256',required=True);p.add_argument('--validation-sha256',required=True)
    p.add_argument('--execute',action='store_true',required=True);a=p.parse_args();folder=a.run_dir.resolve()
    require(folder.is_relative_to(BASE.resolve()) and not folder.exists(),'New bounded run directory')
    require(sha(PLAN)==a.plan_sha256.upper() and sha(VALIDATION)==a.validation_sha256.upper(),'Plan/validation identity')
    v=json.loads(VALIDATION.read_text());require(v['status']=='passed' and v['code']==code() and
        v['plan_sha256']==sha(PLAN) and v['authority_sha256']==sha(AUTH),'Validated frozen code')
    for name,h in v['evidence'].items():require(sha(ROOT/name)==h,'Validation evidence')
    folder.mkdir(parents=True);b=Budget(folder);status='stopped-invalid'
    print(f'B6bc A | central 1 MiB crop | 9 fixed controls | 20 Graph/Rope cases\nOutput: {folder}\n'
          '900s total | 4GiB sampled RSS | 8M nodes/store | 128MiB outputs | one worker\n'
          'No H, resume, retry or replacement window. ETA unavailable: variable rank costs.',flush=True)
    try:
        for f in (PLAN,AUTH,VALIDATION):b.inputs[str(f)]=dict(bytes=f.stat().st_size,sha256=sha(f))
        result=run(b);require(code()==v['code'],'Frozen code unchanged');status=result['status'];b.save('summary.json',result)
    except Exception as error:
        status='infeasible' if 'Infeasible' in str(error) else 'stopped-resource' if isinstance(error,(profile.Limit,MemoryError)) or any(x in str(error).lower() for x in ('ceiling','budget')) else 'stopped-invalid'
        b.save('error.json',dict(error=type(error).__name__,reason=str(error),phase=b.phase))
        b.save('summary.json',dict(status=status,remaining='unresolved'))
        print(f'{status}: {error}\nSTOP: preserved evidence; no automatic retry.',flush=True);raise
    finally:
        b.save('manifest.json',dict(schema='b6bc-profile-intensity-v1',status=status,created_utc=datetime.now(timezone.utc).isoformat(),
            command=sys.argv,python=sys.version,code=code(),inputs=b.inputs,limits=LIMITS,
            artifacts={f.name:sha(f) for f in folder.iterdir() if f.is_file()}))
    print(f'Completed {result["engine_cases"]} cases. Manifest: {folder / "manifest.json"}\nSTOP: saved checker/readout only.',flush=True)


if __name__=='__main__':main()
