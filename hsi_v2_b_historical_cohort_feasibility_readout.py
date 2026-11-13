"""B6bu directed certificates: literal P parents and separate compressed source algebra."""
import argparse,json,sys,time
from pathlib import Path
import hsi_v2_b_historical_cohort_feasibility as runner

study=runner.study
def read(p):return json.loads(p.read_text(encoding='utf-8'))


def check(run,b):
    manifest=read(run/'manifest.json');runner.require(manifest['status']=='completed','Completed producer')
    runner.require(manifest['code']==runner.code(),'Frozen core')
    for name,h in manifest['artifacts'].items():runner.require(runner.sha(run/name)==h,'Producer artifact '+name)
    raw=(run/'reference.bin').read_bytes();selection=read(run/'selection.json');reference=read(run/'reference_census.json');copy=read(run/'copy_certificate.json')
    g=study.cohort.codec.decode(raw,128<<20,b.guard);arena=study.exact.Arena(b.guard);_,ids,root=study.exact.binary(raw,arena);word=ids[root]
    runner.require(study.copy_certificate(raw,copy['predecessor_chars'],b.guard)==copy,'Exact direct-copy certificate replay')
    queries=list(selection['source_interval_queries']);certificates=[]
    for k,rows in enumerate(selection['supports']):
        b.begin(f'Cohort {k+1}/2 / complete stopping-parent literal P',len(rows))
        cert=study.cohort.certify(g,rows,reference['T'],b.guard) if rows else dict(status='empty-support',slots=[],source_interval_queries=[],literal_P_calls=0,literal_context_bytes=0)
        certificates.append(cert);queries.extend(cert['source_interval_queries']);b.save(f'cohort{k}_certificate.json',cert);b.progress(len(rows),len(rows))
        for r in rows:
            # Independent exact content binding of the local literal used by the replay.
            expected=arena.join([arena.add(1 if x=='(' else 2) if x in '()' else arena.add(3,(1,int(x))) for x in r['word']])
            arena.equal(arena.sub(word,r['source']['start'],r['source']['stop']),expected)
            runner.require(study.provenance(r['source'],r['context'],copy['predecessor_chars'])==r['provenance'],'Copy provenance')
        byid={r['id']:r for r in rows}
        runner.require(all(byid[r['id']]==r for r in selection['cohorts'][k]),'Every selected target is certified')
        for link in selection['mate_links'][k]:
            a,z=byid[link['original']],byid[link['mate']]
            runner.require(a['provenance']['canonical_target']==z['provenance']['canonical_target']==link['canonical_target'] and
                a['provenance']['canonical_parent']==z['provenance']['canonical_parent'] and a['word']==z['word'] and
                a['context']['reach']==z['context']['reach'] and a['context']['termination']==z['context']['termination'],'Certified mate context')
    b.begin('Independent compressed summaries for all directed intervals',len(queries))
    for i,q in enumerate(queries,1):
        s=arena.sums[arena.sub(word,q['start'],q['stop'])]
        runner.require(all(q['summary'][key]==s[j] for j,key in enumerate(study.exact.FIELDS)),'Independent source query')
        b.progress(i,len(queries));b.guard()
    runner.require(study.describe(selection)==read(run/'coverage.json'),'All feasibility coverage')
    return dict(status='verified',cohort_sizes=[len(c) for c in selection['cohorts']],support_sizes=[len(c) for c in selection['supports']],
        literal_P_calls=sum(c['literal_P_calls'] for c in certificates),literal_context_bytes=sum(c['literal_context_bytes'] for c in certificates),
        checked_directed_queries=len(queries),arena_nodes=len(arena.nodes),new_H_calls=0,global_P_calls=0,historical_interventions=0,
        selector_independently_reimplemented=False,scope='positive admissions: literal P plus exact independent source algebra; rank/select validated on fixtures',
        elapsed_seconds=time.monotonic()-b.start,sampled_peak_rss_bytes=b.peak)


def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--run-dir',type=Path,required=True);p.add_argument('--out-dir',type=Path,required=True);a=p.parse_args()
    folder=a.out_dir.resolve();runner.require(folder.is_relative_to(runner.BASE.resolve()) and not folder.exists(),'New checker folder');folder.mkdir(parents=True)
    b=runner.Budget(folder);failure=None
    try:
        result=check(a.run_dir,b);b.save('verification.json',result)
        print(f'Verified cohorts {result["cohort_sizes"]}; {result["checked_directed_queries"]} source queries; '
            f'{result["literal_P_calls"]} local P calls; {result["elapsed_seconds"]:.2f}s.\nReport: {folder / "verification.json"}\nSTOP: readout only; no next experiment.',flush=True)
    except Exception as e:failure=e;b.save('error.json',dict(error=type(e).__name__,reason=str(e)));print(f'STOP: {e}',flush=True)
    finally:b.save('manifest.json',dict(status='stopped' if failure else 'completed',code=runner.code(),producer_manifest_sha256=runner.sha(a.run_dir/'manifest.json'),
        artifacts={f.name:runner.sha(f) for f in folder.iterdir() if f.is_file()}))
    if failure:sys.exit(1)


if __name__=='__main__':main()
