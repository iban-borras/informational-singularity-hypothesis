"""B6cn A: certify exact structural equivalences; no new solver search."""
import argparse,json,sys,time
from datetime import datetime,timezone
from pathlib import Path
import hsi_v2_b_assignment_counterexample as previous
import hsi_v2_b_assignment_control_feasibility as source
from v2.predictive_growth import structural_equivalence as study

ROOT,REPO=previous.ROOT,previous.REPO
BASE=REPO/'results/hsi_v2/structural_equivalence'
PACKAGE=previous.BASE/'readout_20261103/package_index.json'
PACKAGE_SHA='040D8170E4D33B53DD8BB1026E6EC0D67207172EA8FDAF81A1168E3858964A7F'
REFERENCE=previous.BASE/'B22_B23_B24_copy1_integer_search_20261103'
PLAN=ROOT/'docs/prereg/HSI_v2_B6cn_Structural_Equivalence_v0.1.md'
LEMMA=ROOT/'docs/HSI_v2_B6cn_Structural_Equivalence_Lemma_20261103.md'
AUTH=ROOT/'msgs/20261103T1446_iban_to-ariadna_b6cn-equivalence-certificate-a.md'
VALIDATION=BASE/'validation_20261103.json'
CODE=list(dict.fromkeys([Path(__file__),Path(study.__file__),REPO/'tests/test_structural_equivalence.py',*previous.CODE]))
LIMITS=dict(seconds=900,rss_bytes=4<<30,output_bytes=128<<20,workers=1,cells=6,rows_per_cell=256,adjacency_entries=1000000,solver_calls=0,new_candidates=0,new_certificates=0,new_source_queries=0,global_P_calls=0,new_H_calls=0)
Budget,sha,require=source.Budget,previous.sha,previous.require


def code():return {p.relative_to(ROOT).as_posix():sha(p) for p in CODE}


def inputs(b):
    p=b.read(PACKAGE,PACKAGE_SHA);require(len(p['entries'])==3019,'Complete B6cm package');b.begin('B6cm package integrity',3019)
    for i,e in enumerate(p['entries'],1):
        f=ROOT/e['path'];require(f.stat().st_size==e['bytes'] and sha(f)==e['sha256'],'Prior '+e['path']);b.progress(i,3019);b.guard()
    ids={e['path']:e['sha256'] for e in p['entries']};read=lambda p:b.read(p,ids[p.relative_to(ROOT).as_posix()])
    m=read(REFERENCE/'manifest.json');require(m['status']=='completed' and m['code']==previous.code(),'Frozen completed B6cm code')
    prior=read(REFERENCE/'results.json');require(len(prior['cells'])==6 and all(c['status']=='search-inconclusive' for c in prior['cells']),'Six prior inconclusive searches')
    identities,cells=source.inputs(b);require(identities==prior['inventories'],'Same twenty inventories')
    for c in cells:
        model=read(REFERENCE/f"{c['bank']}_B{c['depth']}_model.json");d=c['data']
        require(model['donors']==d['donors'] and model['original_bins']==d['expected'] and model['contents']==sorted({d['words'][i] for i in d['donors']}),'Same physical domains and content inventories')
    return identities,cells


def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--execute',action='store_true',required=True);p.add_argument('--root-dir',type=Path,required=True)
    p.add_argument('--plan-sha256',required=True);p.add_argument('--validation-sha256',required=True);a=p.parse_args();folder=a.root_dir.resolve()
    require(folder.is_relative_to(BASE.resolve()) and not folder.exists(),'New output directory');require(sha(PLAN)==a.plan_sha256 and sha(VALIDATION)==a.validation_sha256,'Frozen plan/validation')
    v=json.loads(VALIDATION.read_text());require(v['status']=='passed' and v['code']==code() and v['plan_sha256']==sha(PLAN) and v['authority_sha256']==sha(AUTH) and v['lemma_sha256']==sha(LEMMA),'Validated code/authority/lemma')
    for p,h in v['evidence'].items():require(sha(ROOT/p)==h,'Validation evidence')
    folder.mkdir(parents=True);b=Budget(folder);failure=None;status='stopped-invalid'
    print(f'B6cn A | six Q2/copy1 blocks / exact equivalence classes / 40 bin polynomials each\nOutput: {folder}\n900 s / 4 GiB / 128 MiB aggregate; one worker.\nNo solver, global treated word, new source query or certificate. No retry/resume.',flush=True)
    try:
        for p in (PLAN,LEMMA,AUTH,VALIDATION):b.inputs[str(p)]=dict(sha256=sha(p),bytes=p.stat().st_size)
        identities,cells=inputs(b);results=[];checks=[];entries=0
        for c in cells:
            b.begin(f"{c['bank']} B{c['depth']}: equivalence and quotient construction",1);result=study.build(c['data'],b.guard);b.progress(1,1)
            b.begin(f"{c['bank']} B{c['depth']}: raw-coordinate and coefficient certificate",1)
            check=study.verify(c['data'],result,b.guard,entry_limit=LIMITS['adjacency_entries']-entries);entries+=check['adjacency_entries_checked'];b.progress(1,1)
            results.append(dict(bank=c['bank'],depth=c['depth'],**result));checks.append(dict(bank=c['bank'],depth=c['depth'],**check))
        require(len(results)==6 and code()==v['code'],'All cells and frozen code intact')
        b.save('equivalences.json',dict(status='completed',inventories=identities,cells=results,lemma_sha256=sha(LEMMA)))
        b.save('verification.json',dict(status='completed',verdict='verified-structural-equivalence-quotients',cells=checks,polynomials_checked=sum(c['polynomials_checked'] for c in checks),adjacency_entries_checked=entries,
            donor_pairs_checked=sum(c['donor_pairs_checked'] for c in checks),external_review=False,shared_inputs='frozen source metadata, content weights and inventories'))
        b.guard();b.save('summary.json',dict(status='completed',verdict='verified-structural-equivalence-quotients',cells=[dict(bank=c['bank'],depth=c['depth'],**c['metrics']) for c in results],elapsed_seconds=time.monotonic()-b.start,sampled_peak_rss_bytes=b.peak,workers=1,solver_calls=0,new_source_queries=0,new_certificates=0,global_P_calls=0,new_H_calls=0));status='completed'
    except Exception as e:
        status='stopped-resource' if isinstance(e,(study.Limit,MemoryError)) or 'ceiling' in str(e).lower() else 'stopped-invalid';failure=dict(error=type(e).__name__,reason=str(e),phase=b.phase)
        b.save('error.json',failure);b.save('summary.json',dict(status=status,verdict='unresolved',failure=failure));print(f'{status}: {e}. No retry or negative inference.',flush=True)
    finally:b.save('manifest.json',dict(schema='b6cn-structural-equivalence-v1',status=status,created_utc=datetime.now(timezone.utc).isoformat(),command=sys.argv,python=sys.version,code=code(),inputs=b.inputs,limits=LIMITS,artifacts={p.name:sha(p) for p in folder.iterdir() if p.is_file()}))
    print(f'Manifest: {folder / "manifest.json"}\nSTOP at certificate/reduction readout; no solver search follows.',flush=True)
    if failure:sys.exit(1)


if __name__=='__main__':main()
