"""B6ag A revision 2: 128 MiB binaries; same fixed ancestral experiment."""
import argparse
from datetime import datetime,timezone
import gc
import hashlib
import json
from pathlib import Path
import sys
import time

import psutil
from v2.predictive_growth import interiteration_lineages as core
from v2.predictive_growth import source_provenance_verify as independent
from v2.predictive_growth.interiteration_lineages_binary import binary
from v2.predictive_growth.historical_bridge_certificate import Limit,require,model_text


REPO=Path(__file__).resolve().parent;ROOT=REPO.parent
BASE=REPO/'results/hsi_v2/interiteration_lineages'
SOURCES=Path('D:/Iban/Projectes/HSI/results/hsi_v2/ordered_composition/B23_B24_20261007')
HISTORY=REPO/'results/hsi_v2/growth_blocks/historical_reconstruction_20260921_v2/predictions_before_log.json'
PLAN=ROOT/'docs/prereg/HSI_v2_B6ag_Interiteration_Lineages_v0.2.md'
AUTH=ROOT/'msgs/20261028T1502_iban_to-ariadna_b6ag-128mib-go.md'
VALIDATION=BASE/'b6ag_128mib_validation_20261028.json'
LIMITS=dict(seconds=900,rss_bytes=4<<30,nodes_per_engine=8000000,payload_bytes=128<<20,
            output_bytes=512<<20,workers=1,sample_windows=16,sample_width=1<<20)
N22=90362617148
CODE=[Path(__file__),REPO/'tests/test_interiteration_lineages.py',REPO/'tests/test_interiteration_lineages_128mib.py',REPO/'hsi_v2_b_interiteration_lineages.py',*(REPO/'v2/predictive_growth'/f'{name}.py' for name in
    ('__init__','interiteration_lineages_binary','interiteration_lineages','operation_state_graph','operation_state','historical_rope','historical_first_pass',
     'block_probe','ordered_composition_source','ordered_composition','ordered_provenance_oracle',
     'grammar_module_bank','historical_bridge_certificate','source_provenance_verify','runtime'))]


def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest().upper()
def code():return {p.relative_to(ROOT).as_posix():sha(p) for p in CODE}


class Budget:
    def __init__(self,folder):
        self.folder=folder;self.start=time.monotonic();self.process=psutil.Process();self.peak=0
        self.inputs={};self.bytes=0;self.phase='integrity';self.last=0;self.done=0;self.phase_start=self.start

    def guard(self):
        now=time.monotonic();self.peak=max(self.peak,self.process.memory_info().rss)
        if now-self.start>LIMITS['seconds']:raise Limit(f'time-ceiling: elapsed={now-self.start:.3f}s allowed={LIMITS["seconds"]}s')
        if self.peak>LIMITS['rss_bytes']:raise Limit(f'memory-ceiling: sampled_peak={self.peak} bytes allowed={LIMITS["rss_bytes"]} bytes')
        if now-self.last>15:self.event(self.phase,self.done,heartbeat=True)

    def event(self,phase,done,heartbeat=False):
        now=time.monotonic()
        if phase!=self.phase:self.phase_start=now
        self.phase,self.done,self.last=phase,done,now
        self.peak=max(self.peak,self.process.memory_info().rss)
        row=dict(phase=phase,completed_passes=done,elapsed_seconds=now-self.start,
            phase_seconds=now-self.phase_start,peak_rss_bytes=self.peak,workers=1,heartbeat=heartbeat,
            eta_reason='number and cost of passes depend on the resulting word')
        self.save('events.jsonl',row,append=True)
        print(f'{phase} | {done} passes | {now-self.start:.1f} s | RAM peak {self.peak/(1<<20):.1f} MiB | '
              'workers 1 | ETA unavailable: variable pass count/cost',flush=True)

    def save(self,name,value,append=False):
        raw=value if isinstance(value,bytes) else (json.dumps(value,sort_keys=True,separators=(',',':'))+'\n').encode()
        if self.bytes+len(raw)>LIMITS['output_bytes']-(1<<20):raise Limit('output-byte-ceiling')
        with (self.folder/name).open('ab' if append else 'xb') as f:f.write(raw)
        self.bytes+=len(raw)

    def read(self,path,expected,binary=False):
        require(path.stat().st_size<=(LIMITS['payload_bytes'] if binary else 2<<20),'Input size ceiling')
        raw=path.read_bytes();require(hashlib.sha256(raw).hexdigest().upper()==expected,'Input identity: '+str(path))
        self.inputs[str(path)]=dict(sha256=expected,bytes=len(raw));self.guard()
        return raw if binary else json.loads(raw)


def equal_payloads(left,right,b):
    if left==right:return dict(method='byte-identical',split_pairs=0)
    arena=independent.Arena(b.guard,limit=LIMITS['nodes_per_engine'])
    rows,ids,root=binary(left,arena,LIMITS['payload_bytes']);a=ids[root];del rows,ids;gc.collect()
    rows,ids,root=binary(right,arena,LIMITS['payload_bytes']);z=ids[root];del rows,ids;gc.collect()
    arena.equal(a,z)
    return dict(method='separate-exact-word-equality',split_pairs=len(arena.equal_pairs),arena_nodes=len(arena.nodes))


def small_summary(n):return dict(chars=n.chars,bits=n.bits,ones=n.ones,delta=n.delta,low=n.low)


def make_rope(b):
    rope=core.Rope(max_nodes=LIMITS['nodes_per_engine'],max_seconds=LIMITS['seconds'],rss_limit=LIMITS['rss_bytes'])
    original_guard=rope.guard
    def guard():
        b.guard();original_guard()
    rope.guard=guard
    return rope


def encode_sized(g,b,label,root=None):
    order=g.order(root)
    needed=core.graph.HEADER.size+sum(core.graph.SIZES[g.nodes[i][0]] for i in order)
    b.save('codec_sizes.jsonl',dict(label=label,required_bytes=needed,allowed_bytes=LIMITS['payload_bytes'],
                                  reachable_nodes=len(order)),append=True)
    b.guard()
    if needed>LIMITS['payload_bytes']:
        raise core.graph.Unresolved(f'output-byte-budget-exceeded: {label}; required={needed} bytes; allowed={LIMITS["payload_bytes"]} bytes')
    raw=g.encode(LIMITS['payload_bytes'],root);b.guard()
    return raw


def checkpoint_payload(b,name,g,obs,intervals,terminal):
    b.save(f'{name}_B{obs["depth"]}_pending.json',dict(status='provisional-unverified',observation=obs,
        direct_lineages=intervals,terminal_state=terminal))
    raw=encode_sized(g,b,f'{name}_B{obs["depth"]}')
    b.save(f'{name}_B{obs["depth"]}.bin',raw)
    return raw


def record_pass(b,name,depth,engine,row):
    b.save(f'{name}_{engine}_passes.jsonl',dict(depth=depth,**row),append=True)
    if row['pass_number']%8==0 or not row['had_changes']:b.event(f'{name}: {engine} B{depth}',row['pass_number'])
    else:b.guard()


def run(b,state):
    windows=core.selection(N22);b.save('selection_before_payload.json',windows)
    history=b.read(HISTORY,'9011AEA58F13815D5E013729BBC842D987DFA5FDA21EBAF4304E4BBB8205C291')
    history={r['depth']:r for r in history};require(history[22]['structural']==N22,'B22 selection domain')
    parent=b.read(SOURCES/'manifest.json','4758225C474FD64C258DD415C4183C4B5DCD7A4D5628DBE66BB531767CB43254')
    receipts={};payloads={}
    for n in (23,24):
        receipts[n]=b.read(SOURCES/f'sources/B{n}.json',parent['artifacts'][f'sources/B{n}.json'])
        payloads[n]=b.read(SOURCES/f'sources/B{n}.bin',parent['artifacts'][f'sources/B{n}.bin'],True)
    b.event('Recover B22 from the saved historical recipe',0)
    rope=make_rope(b)
    node,rows,terminal=core.recover_b22(rope,lambda r:b.event('Recover B22',r['pass_number']) if r['pass_number']%8==0 else b.guard())
    fields=('pass_number','input_chars','output_chars','output_bits','output_ones','had_changes')
    require(rows==[{k:r[k] for k in fields} for r in history[22]['passes']],'B22 historical pass record differs')
    require((rope.nodes[node].chars,rope.nodes[node].bits,rope.nodes[node].ones)==
            tuple(history[22][k] for k in ('structural','observable','ones')),'B22 historical totals differ')
    g22=core.rope_to_graph(rope,node,b.guard);del rope;gc.collect()
    g23=core.graph.decode(payloads[23],LIMITS['payload_bytes'])
    prefix=encode_sized(g23,b,'retained_B23_prefix',g23.sub(g23.root,0,N22));original=encode_sized(g22,b,'B22_recovered')
    b.event('Exact B22 prefix binding',0);binding=equal_payloads(original,prefix,b)
    b.save('B22_recovered.bin',original);b.save('B22_binding.json',dict(binding,terminal_state=terminal,
        summary=core.summary(g22),history_matches=True,scope='retained-construction; no whole raw snapshot identity'))
    del g23;gc.collect()
    # Full selected words are bounded to 16 MiB in total, not whole snapshots.
    words=[model_text(g22,g22.sub(g22.root,w['start'],w['stop']),ceiling=LIMITS['sample_width']) for w in windows]
    sampled=[dict(w,sha256=hashlib.sha256(text.encode()).hexdigest().upper(),
                  mask_sha256=hashlib.sha256(text.replace('0','*').replace('1','*').encode()).hexdigest().upper(),
                  **small_summary(g22.summaries[g22.sub(g22.root,w['start'],w['stop'])])) for w,text in zip(windows,words)]
    b.save('sample_identity.json',sampled)
    cases=[dict(name='baseline',assignment=list(range(len(windows))))]+core.controls(g22,windows)
    b.save('fixed_controls.json',cases)
    for case in cases:
        name=case['name'];assignment=case['assignment'];root,ledger=core.permute(g22,windows,assignment)
        s=g22.summaries[root]
        entry=dict(case=case,changed_slots=sum(words[i]!=words[j] for i,j in enumerate(assignment)),
            changed_masks=sum(words[i].replace('0','*').replace('1','*')!=words[j].replace('0','*').replace('1','*')
                              for i,j in enumerate(assignment)),admissible=s.low>=0,
            initial_summary=small_summary(s),assignment_ledger=ledger,observations=[],verification=[])
        b.save(name+'_initial.json',dict(entry,status='admissibility-checked'))
        if not entry['admissible']:
            entry['status']='inadmissible-negative-prefix';b.save(name+'_result.json',entry);state.append(entry);continue
        payload=encode_sized(g22,b,name+'_B22',root);b.save(name+'_B22.bin',payload)
        g=core.graph.decode(payload,LIMITS['payload_bytes']);state_bit=terminal
        intervals=[dict(origin=r['origin'],chars=r['assigned_chars']) for r in ledger]
        entry['direct_lineages']={'22':intervals}
        for depth in (23,24):
            b.event(f'{name}: producer B{depth}',0)
            previous_chars=g.summaries[g.root].chars;previous_bits=g.summaries[g.root].bits;previous_root=g.root
            following,rows=core.next_snapshot(g,state_bit,guard=b.guard,
                notify=lambda r:record_pass(b,name,depth,'producer',r))
            require(following.sub(following.root,0,previous_chars)==previous_root and
                    following.sub(following.root,previous_chars+2,2*previous_chars+2)==previous_root,'Lost direct predecessor aliases')
            intervals=[dict(origin=r['origin'],chars=[x+shift for x in r['chars']])
                       for shift in (0,previous_chars+2) for r in intervals]
            entry['direct_lineages'][str(depth)]=intervals
            g=following;state_bit=int(rows[-1]['output_ones']==rows[-1]['output_bits'])
            obs=dict(depth=depth,**core.observed(core.summary(g),rows,previous_bits));entry['observations'].append(obs)
            raw=checkpoint_payload(b,name,g,obs,intervals,state_bit)
            if depth==24:del g,following;gc.collect()
            if name=='baseline':
                require((obs['chars'],obs['bits'],obs['ones'])==tuple(receipts[depth]['summary'][k] for k in ('chars','bits','ones')),
                        'Baseline retained summary differs')
                b.event(f'Baseline B{depth}: exact retained binding',len(rows))
                check=dict(depth=depth,**equal_payloads(raw,payloads[depth],b));entry['verification'].append(check)
                b.save(f'baseline_B{depth}_binding.json',check)
            b.save(name+'_producer.jsonl',obs,append=True)
        del raw;gc.collect()
        # Independent history engine, same initial intervention, no future input.
        b.event(f'{name}: separate Rope replay',0)
        rope=make_rope(b)
        initial=core.graph.decode(payload,LIMITS['payload_bytes']);node=core.graph_to_rope(initial,rope);del initial
        state_bit=terminal
        for depth in (23,24):
            previous_bits=rope.nodes[node].bits
            node,rows,state_bit=core.rope_next(rope,node,state_bit,notify=lambda r:record_pass(b,name,depth,'replay',r))
            obs=dict(depth=depth,**core.observed(small_summary(rope.nodes[node]),rows,previous_bits))
            require(obs==entry['observations'][depth-23],'Separate full pass-curve replay differs')
            b.save(name+'_oracle.jsonl',obs,append=True)
        del rope;gc.collect()
        entry['status']='verified-observables';b.save(name+'_result.json',entry);state.append(entry)
    require(len(state)==5,'Incomplete case coverage')


def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--run-dir',type=Path,required=True)
    p.add_argument('--plan-sha256',required=True);p.add_argument('--validation-sha256',required=True)
    p.add_argument('--execute',action='store_true');a=p.parse_args();folder=a.run_dir.resolve()
    require(a.execute and folder.is_relative_to(BASE) and not folder.exists(),'Use explicit execution and a fresh result directory')
    folder.mkdir(parents=True);b=Budget(folder);state=[];error=None
    print(f'B6ag A revision 2 | B22 -> B23 -> B24 | 16 fixed ancestral windows; baseline + 4 controls\n'
        f'900 s / 4 GiB RSS / 8M nodes per engine / 128 MiB per binary / 512 MiB outputs | workers 1\n'
        f'No resume or automatic retry; partial artifacts preserved. Output: {folder}',flush=True)
    try:
        b.read(PLAN,a.plan_sha256.upper(),True);v=b.read(VALIDATION,a.validation_sha256.upper())
        require(v['status']=='validated' and v['code']==code() and v['plan_sha256']==a.plan_sha256.upper(),'Validation binding')
        b.read(AUTH,v['authority_sha256'],True);run(b,state);status='completed'
    except (Limit,core.graph.Unresolved,ValueError,RuntimeError,KeyError,OSError,RecursionError) as exc:
        status='resource-unresolved' if isinstance(exc,(Limit,core.graph.Unresolved)) or 'ceiling' in str(exc).lower() else 'stopped-invalid'
        error=f'{type(exc).__name__}: {exc}'
    summary=dict(status=status,error=error,cases=len(state),verified_cases=sum(e['status']=='verified-observables' for e in state),
        invalid_controls=sum(not e['admissible'] for e in state),active_seconds=time.monotonic()-b.start,
        sampled_peak_rss_bytes=b.peak,workers=1,raw_snapshot_reads=0,sql_queries=0,created_utc=datetime.now(timezone.utc).isoformat())
    b.save('summary.json',summary)
    b.save('manifest.json',dict(schema='b6ag-lineages-v2',limits=LIMITS,status=status,code=code(),inputs=b.inputs,
        command=sys.argv,artifacts={f.name:sha(f) for f in sorted(folder.iterdir()) if f.is_file()}))
    print(f'{status} | {len(state)}/5 cases | {summary["active_seconds"]:.2f} s | peak {b.peak/(1<<20):.1f} MiB\n'
          f'Report: {folder/"summary.json"}\n{error or "STOP: readout only, no further iteration or control search."}',flush=True)
    return 0 if status=='completed' else 2


if __name__=='__main__':raise SystemExit(main())
