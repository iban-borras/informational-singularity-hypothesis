"""B6dy bounded postvalidation of saved evidence and its exact source slices."""
import hashlib
import json
from pathlib import Path
import time

from . import historical_joint_witness_validation as local
from . import reduction_profile_scales as scales
from . import inventory_cut_context as cuts
from .historical_bridge_certificate import model_text


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest().upper()


def prefix_output_length(text):
    """Count only original closed leaves; enclosing unmatched opens are allowed."""
    stack = []; shrink = 0
    for ch in text:
        if ch == '(':
            if stack:
                stack[-1][1] = True
            stack.append([0,False])
        elif ch == ')':
            local.require(bool(stack),'Prefix closing parenthesis')
            bits,had_child = stack.pop()
            if not had_child:
                local.require(bits > 0,'No empty prefix leaf')
                shrink += bits+1
        else:
            local.require(ch in '01','Prefix alphabet')
            if stack:
                stack[-1][0] += 1
    return len(text)-shrink


def validate(root):
    started = time.perf_counter()
    base = root/'hsi_agents_project/results/hsi_v2/historical_joint_witness'
    run = base/'B22_F0_F1_first_c0_h5_20261106'
    read = lambda p:json.loads(p.read_text(encoding='utf-8'))
    manifest = read(run/'manifest.json'); config = read(base/'validation_20261106.json')
    local.require(manifest['status']=='realized' and sha(base/'validation_20261106.json')==manifest['validation_sha256'],'Completed frozen run')
    identities = 1
    for row in manifest['inputs']:
        local.require(sha(root/row['path'])==row['sha256'],'Frozen input '+row['path'])
        identities += 1
    for name,row in manifest['artifacts'].items():
        p=run/name
        local.require(p.stat().st_size==row['bytes'] and sha(p)==row['sha256'],'Saved artifact '+name)
        identities += 1
    vocabulary=read(root/config['vocabulary']);selection=read(run/'selection.json')
    prediction=read(run/'local_prediction_before_F1.json');report=read(run/'historical_H.json');result=read(run/'certificate.json')
    verification=local.validate(vocabulary,selection,prediction,report,result)
    local.require(verification==read(run/'verification.json'),'Independent local reconstruction')
    history=next(r for r in read(root/config['history']) if r['depth']==22)
    frames=read(run/'stage_partition.json')['frames']
    base_size=history['passes'][0]['input_chars']-3
    n0,n1=(history['passes'][i]['input_chars'] for i in (0,1))
    local.require(frames==dict(base=[0,base_size],F0=[base_size,base_size+n0],F1=[base_size+n0,base_size+n0+n1]),'Complete frame positions')
    local.require(base_size+sum(r['input_chars'] for r in history['passes'])==history['structural'],'Append partition')
    source=vocabulary['source_bindings']['bindings']['22']
    raw=(root/source['path']).read_bytes()
    local.require(scales.digest(raw)==source['sha256'],'Source payload identity')
    graph=scales.decode(raw,128<<20,lambda:None);whole=graph.root
    before=graph.sub(whole,*frames['F0']);after=graph.sub(whole,*frames['F1'])
    local.require(cuts.schedule(graph,before,(30_000_000_000,500_000_000,10_000))==report['schedule'],'Actual source cut schedule')
    a,b=result['source_span'];x,y=result['target_span']
    original=model_text(graph,graph.sub(before,a,b),ceiling=1<<20)
    image=model_text(graph,graph.sub(after,x,y),ceiling=1<<20)
    local.require(original==prediction['input_stop_word'] and image==result['output_stop_word'],'Two saved source slices')
    # This selected occurrence is in chunk0. Its bounded preceding prefix permits
    # an independent literal calculation of its absolute F1 output coordinate.
    local.require(result['chunk']['id']==0 and result['chunk']['input'][0]==result['chunk']['drop']==0 and a<=1<<20,'Bounded first-chunk coordinate verification')
    prefix=model_text(graph,graph.sub(before,0,a),ceiling=1<<20)
    local.require(prefix_output_length(prefix)==x,'Independent physical output origin')
    local.require(selection['F0_inside_base_copy']==(1<=a<b<=1+base_size),'Ancestral-copy location')
    blocks=[]
    for start,end,stop,last in report['schedule']['outer']:
        rows=[r for r in report['chunks'] if start<=r['input'][0]<stop]
        blocks.append(dict(input_start=start,read_stop=end,process_stop=stop,regex_chunks=len(rows),output_chars=sum(r['output'][1]-r['output'][0] for r in rows)))
    local.require(blocks==history['passes'][0]['blocks'],'Historical dispatch and block output lengths')
    for field,key in [('chars','output_chars'),('bits','output_bits'),('ones','output_ones')]:
        local.require(report['output_counts'][field]==history['passes'][0][key],'Historical totals '+field)
    proof=read(run/'F1_word_binding.json')
    local.require(proof['method']=='separate-exact-word-equality' and proof['saved_interval']==frames['F1'] and proof['source_sha256']==source['sha256'] and proof['history_blocks_match'],'Full word proof identity and scope')
    local.require(scales.digest(graph.encode(128<<20,after))==proof['saved_sha256'],'Saved F1 encoding identity')
    local.require(manifest['cumulative_seconds']<750 and manifest['rss_peak_bytes']<4<<30,'Reserved postvalidation resources')
    table=[]
    for name,first,last in [('context','stop_open','stop_close'),('parent','parent_open','parent_close'),('child','child_open','child_close')]:
        left,right=(result['endpoint_images'][key] for key in (first,last))
        table.append(dict(object=name,input=[left['source'],right['source']+1],output=[left['output'],right['output']+1],
                          input_chars=right['source']+1-left['source'],output_chars=right['output']+1-left['output']))
    return dict(status='verified',identities_verified=identities,local_verification=verification,
                source_and_target_literal_slices_rechecked=True,source_prefix_characters=len(prefix),
                physical_output_origin_recomputed=x,source_decoder_shared=True,
                historical_H_rerun=False,full_word_binding_receipt_reconciled=True,
                full_word_equality_splits=proof['split_pairs'],full_word_equality_arena_nodes=proof['arena_nodes'],
                historical_chunks=len(report['chunks']),historical_outer_blocks=len(blocks),
                coordinate_table=table,readout_sha256=sha(root/'docs/HSI_v2_B6dy_Historical_Joint_Witness_Readout_20261106.md'),
                live_findings_sha256=sha(root/'hsi_agents_project/Documentation/HSI_v2_B6dy_Live_Findings.md'),
                manifest_sha256=sha(run/'manifest.json'),validation_seconds=time.perf_counter()-started,
                post_review_charge_seconds=120)


if __name__=='__main__':
    root=Path(__file__).resolve().parents[3]
    result=validate(root)
    path=root/'hsi_agents_project/results/hsi_v2/historical_joint_witness/independent_result_validation_20261106.json'
    with path.open('x',encoding='utf-8') as f:
        json.dump(result,f,ensure_ascii=False,indent=2);f.write('\n')
    print('B6dy postvalidation:',result['status'],'identities',result['identities_verified'],'seconds',round(result['validation_seconds'],3))
