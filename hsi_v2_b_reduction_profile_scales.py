"""B6av: B23 then B24, unchanged global profile and certified inherited copies."""
import argparse
from datetime import datetime,timezone
import gc
import json
from pathlib import Path
import sys
import time

import hsi_v2_b_reduction_profile as prior
from v2.predictive_growth import reduction_profile_scales as study

ROOT,REPO=prior.ROOT,prior.REPO
BASE=REPO/'results/hsi_v2/reduction_profile_scales'
SOURCE=prior.SOURCE
PACKAGE=prior.BASE/'readout_20261101/package_index.json'
PACKAGE_SHA='EC0E4EE8C8FFADCFA5BFF4620356E7294F7C5F4E1CF1942622AA3BBFA6705F47'
PLAN=ROOT/'docs/prereg/HSI_v2_B6av_Reduction_Profile_Scales_v0.1.md'
AUTH=ROOT/'msgs/20261101T0955_iban_to-ariadna_b6av-profile-scales-go.md'
VALIDATION=BASE/'validation_20261101.json'
LIMITS=dict(prior.LIMITS,historical_sources=2)
CODE=list(dict.fromkeys([Path(__file__),Path(study.__file__),REPO/'tests/test_reduction_profile_scales.py',
    REPO/'v2/predictive_growth/interiteration_lineages_binary.py',REPO/'v2/predictive_growth/source_provenance_verify.py',
    REPO/'hsi_v2_b_interiteration_lineages_128mib.py',REPO/'tests/test_interiteration_lineages_128mib.py',*prior.CODE]))
sha,require=prior.sha,prior.require


def code():return {p.relative_to(ROOT).as_posix():sha(p) for p in CODE}


def figure(folder,profiles,comparison):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    from matplotlib.ticker import MaxNLocator
    fig,axes=plt.subplots(2,2,figsize=(12,8.5))
    for depth,p in sorted(profiles.items()):
        rows=p['ranks'];x=[r['rank'] for r in rows];total=sum(r['L'] for r in rows)
        axes[0,0].plot(x,[r['L'] for r in rows],'.-',label=f'B{depth}')
        axes[0,1].plot(x,[r['L']/total for r in rows],'.-',label=f'B{depth}')
    for name,t in comparison['transitions'].items():
        x=[r['rank'] for r in t['rows']]
        axes[1,0].plot(x,[r['remainder']['L'] or float('nan') for r in t['rows']],'.-',label=name.replace('_',' → '))
        axes[1,1].plot(x,[r['inherited']['L']/r['total']['L'] if r['total']['L'] else float('nan') for r in t['rows']],'.-',label=name.replace('_',' → '))
    for ax in (axes[0,0],axes[0,1],axes[1,0]):ax.set_yscale('log')
    axes[0,0].set_title('Grups reduïts per rang');axes[0,0].set_ylabel('L (log)')
    axes[0,1].set_title('Forma normalitzada del perfil');axes[0,1].set_ylabel('L / suma de L (log)')
    axes[1,0].set_title('Resta després dels dos inventaris heretats');axes[1,0].set_ylabel('Grups addicionals (log; zeros omesos)')
    axes[1,1].set_title('Fracció dels grups protegits per les còpies');axes[1,1].set_ylabel('2 L predecessor / L successor');axes[1,1].set_ylim(-.03,1.03)
    for ax in axes.flat:
        ax.set_xlabel('Rang de reducció global P');ax.legend();ax.grid(alpha=.18);ax.xaxis.set_major_locator(MaxNLocator(integer=True))
    fig.suptitle('B6av · Perfils globals i còpies heretades',fontsize=15)
    fig.text(.5,.018,'Un mateix llinatge. Distàncies descriptives, no p-valors. La resta de grups no equival a informació independent nova.',ha='center',fontsize=9)
    fig.tight_layout(rect=(0,.045,1,.95))
    for ext in ('png','svg'):fig.savefig(folder/('profiles_and_copies.'+ext),dpi=160)
    plt.close(fig)


def run(b,verified):
    package=b.read(PACKAGE,PACKAGE_SHA)
    ids={e['path']:e['sha256'] for e in package['entries']}
    for row in package['entries']:
        path=ROOT/row['path'];require(path.stat().st_size==row['bytes'] and sha(path)==row['sha256'],'Prior package '+row['path']);b.guard()
    def indexed(p):return b.read(p,ids[p.relative_to(ROOT).as_posix()])
    b22run=prior.BASE/'B22_global_cost_20261101'
    a=indexed(b22run/'B22_Graph_profile.json');other=indexed(b22run/'B22_Rope_profile.json')
    require(a==other and a['fixed_point_certified'],'Complete verified B22 reference')
    prior.study.verify(a);verified[22]=a
    m=b.read(SOURCE/'manifest.json',prior.SOURCE_SHA);require(m['status']=='completed','Historical source manifest')
    def source(name,binary=False):return b.read(SOURCE/name,m['artifacts'][name],binary)
    final=source('baseline_result.json');require(final['status']=='verified-observables','Final source validation (pending alone insufficient)')
    observations={r['depth']:r for r in final['observations']}
    initial=source('baseline_initial.json')['initial_summary']
    require({k:initial[k] for k in prior.study.FIELDS}==a['initial'],'B22 profile/source binding')
    previous_raw=source('baseline_B22.bin',True)
    bindings,measurements={},[]
    for depth in (23,24):
        b.event(f'B{depth} source and final historical validation',0)
        pending=source(f'baseline_B{depth}_pending.json');binding=source(f'baseline_B{depth}_binding.json')
        obs=observations[depth]
        require(pending['observation']==obs and binding in final['verification'] and binding['depth']==depth,'Pending-to-final source binding')
        require(obs['direct_inherited_bits']==2*verified[depth-1]['initial']['bits'] and
                obs['predecessor_bits']==verified[depth-1]['initial']['bits'],'Historical two-copy bit accounting')
        raw=source(f'baseline_B{depth}.bin',True)
        expected=dict(initial={k:obs[k] for k in prior.study.FIELDS})
        summary={k:obs[k] for k in ('chars','bits','ones','delta','low')}
        pair={};local_costs=[]
        for name in ('Graph','Rope'):
            def make_graph():
                g=study.decode(raw,LIMITS['payload_bytes'],b.guard)
                require(all(getattr(g.summaries[g.root],k)==v for k,v in summary.items()),'Full saved source summary')
                if name=='Graph':
                    started=time.monotonic();before=len(g.nodes)
                    cert=study.certify_copies(g,previous_raw,verified[depth-1]['initial']['chars'],LIMITS['payload_bytes'],b.guard)
                    cert.update(depth=depth,nodes_before=before,nodes_after=len(g.nodes),seconds=time.monotonic()-started,
                        source_sha256=study.digest(raw),source_summary=summary)
                    bindings[depth]=cert;b.save(f'B{depth}_copy_certificate.json',cert)
                return g
            pair[name],cost=prior.cell(b,f'B{depth}',name,make_graph,expected)
            local_costs.append(cost);measurements.append(cost)
        require(pair['Graph']==pair['Rope'],'All global rank observables replay')
        if not pair['Graph']['fixed_point_certified']:
            return dict(status='censored-pass-limit',verified_depths=sorted(verified),censored_depth=depth,
                        tail='unresolved',later_depth_not_started=True)
        verified[depth]=pair['Graph']
        comparison=study.compare(verified)
        b.save(f'comparison_through_B{depth}.json',comparison)
        b.save(f'completed_B{depth}.json',dict(status='verified',source_sha256=study.digest(raw),
            profile_sha256=sha(b.folder/f'B{depth}_Graph_profile.json'),copy_certificate_sha256=sha(b.folder/f'B{depth}_copy_certificate.json'),
            reducing_ranks=pair['Graph']['last_reducing_rank'],fixed_point_probe=pair['Graph']['fixed_point_probe_rank']))
        previous_raw=raw
        b.event(f'B{depth} complete and copy accounting verified',pair['Graph']['last_reducing_rank'])
    b.save('measurements.json',measurements)
    figure(b.folder,verified,comparison);b.guard()
    return dict(status='completed',verified_depths=sorted(verified),all_Graph_Rope_profiles_equal=True,
        inherited_copies_certified=True,reference_B22_reused=True,
        rank_counts={str(d):p['last_reducing_rank'] for d,p in verified.items()},
        terminal_counts={str(d):p['terminal'] for d,p in verified.items()},
        elapsed_seconds=time.monotonic()-b.start,sampled_peak_rss_bytes=b.peak,workers=1)


def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--run-dir',type=Path,required=True)
    p.add_argument('--plan-sha256',required=True);p.add_argument('--validation-sha256',required=True)
    p.add_argument('--execute',action='store_true',required=True);a=p.parse_args()
    folder=a.run_dir.resolve();require(folder.is_relative_to(BASE.resolve()) and not folder.exists(),'New bounded output')
    require(sha(PLAN)==a.plan_sha256.upper() and sha(VALIDATION)==a.validation_sha256.upper(),'Plan/validation identity')
    v=json.loads(VALIDATION.read_text());require(v['status']=='passed' and v['code']==code()
        and v['plan_sha256']==sha(PLAN) and v['authority_sha256']==sha(AUTH),'Validated frozen code')
    for path,h in v['evidence'].items():require(sha(ROOT/path)==h,'Validation evidence')
    folder.mkdir(parents=True);b=prior.Budget(folder);status='stopped-invalid';verified={};failure=None
    print(f'B6av | B23 then B24 | B22 reused | Graph/Rope and two exact copy certificates per depth\nOutput: {folder}\n'
        'Same limits: 900 seconds TOTAL, 4 GiB RSS, 8M nodes/store, 64 global calls/case, 128 MiB output, 1 worker.\n'
        'Existing 128 MiB reader preserves source graph records. No expanded sources, retry or resume.\n'
        'Each completed rank persists; an interrupted depth remains unresolved. ETA unavailable: compressed costs vary.',flush=True)
    try:
        for path in (PLAN,AUTH,VALIDATION):b.inputs[str(path)]=dict(sha256=sha(path),bytes=path.stat().st_size)
        result=run(b,verified);status=result['status'];b.save('summary.json',result)
    except Exception as error:
        failure=dict(error=type(error).__name__,reason=str(error),phase=b.phase,tail='unresolved')
        resource=isinstance(error,(prior.Limit,MemoryError)) or any(k in str(error).lower() for k in ('ceiling','budget'))
        status='stopped-resource' if resource else 'stopped-invalid'
        b.save('error.json',failure)
        b.save('summary.json',dict(status=status,verified_depths=sorted(verified),failure=failure,
            elapsed_seconds=time.monotonic()-b.start,sampled_peak_rss_bytes=b.peak))
    finally:
        b.save('manifest.json',dict(schema='b6av-reduction-profile-scales-v1',status=status,created_utc=datetime.now(timezone.utc).isoformat(),
            command=sys.argv,python=sys.version,code=code(),inputs=b.inputs,limits=LIMITS,
            artifacts={p.name:sha(p) for p in folder.iterdir() if p.is_file()}))
    if failure:print(f'{status}: {failure["reason"]}\nVerified depths: {sorted(verified)}. Inspect error.json; no retry automatic.',flush=True)
    else:print(f'{status} | verified depths: {sorted(verified)}',flush=True)
    print(f'Manifest: {folder / "manifest.json"}\nSTOP: readout only; no further experiment.',flush=True)
    if failure:sys.exit(1)


if __name__=='__main__':main()
