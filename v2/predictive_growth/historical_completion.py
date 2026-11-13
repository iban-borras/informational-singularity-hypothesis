"""Fixed three-member selection and receipt labels for the B6u extension."""
from .historical_bridge_certificate import require


MEMBERS = ('b24:m1419','b24:m3111','b24:m3581')
CONTEXTS = ('direct','frame_0','frame_1')


def selection(rows, reference, leaf):
    require(reference['class_key']=='b24-c0003','Fixed class differs')
    same = sorted((r for r in rows if r['class_key']==reference['class_key']),
                  key=lambda r:(int(r['start_char']),r['member']))
    require(tuple(r['member'] for r in same)==MEMBERS,'Fixed three-member set differs')
    require(same[0]==reference and len({int(r['start_char']) for r in same})==3,'Baseline/order differs')
    for row in same:
        for key in ('score_id','grammar_root','content_roots','first_offset_char','mismatched_cores'):
            require(row[key]==reference[key],'Certificate binding differs: '+key)
    chosen = same[-1]
    start = int(chosen['start_char'])+leaf['start_char']
    bit = int(chosen['start_bit'])+leaf['start_bit']
    require(0 <= leaf['start_char'] and start+leaf['chars']<=int(chosen['stop_char']), 'Core outside macro')
    require(0 <= leaf['start_bit'] and bit+leaf['bits']<=int(chosen['stop_bit']), 'Core bits outside macro')
    require(start+leaf['witness']['offset_char']==int(chosen['first_difference_global_char']), 'Witness locator differs')
    return dict(rule='complete fixed class inventory; evaluate only its remaining third member',
        members=list(MEMBERS),inventory_rows=same,previously_audited=list(MEMBERS[:2]),selected=chosen,
        core_start_char=start,core_stop_char=start+leaf['chars'],core_start_bit=bit,
        scope='these three class-labelled inventory rows only; not a global word-occurrence census')


def prior_rows(member, run, verify):
    require(member in MEMBERS[:2] and run['status']==verify['status']=='completed','Prior stages not completed')
    require(run['stage']=='run' and verify['stage']=='verify','Prior stage role differs')
    maps = []
    for data in (run,verify):
        rows = data['results']; mapped = {r['context']:r for r in rows}
        require(len(rows)==len(mapped)==3 and set(mapped)==set(CONTEXTS),'Prior context coverage differs')
        maps.append(mapped)
    result = []
    for context in CONTEXTS:
        a,b = (m[context] for m in maps)
        require(a['outcome']==b['outcome']=='erased-certified' and b['status']=='verified', 'Prior verdict differs')
        require(a.get('output_difference_count',0)==b.get('output_difference_count',0)==0,'Prior count differs')
        require(a['blocks']==b['blocks'] and a['affected_chunks']==b['affected_chunks'],'Prior coverage differs')
        result.append(dict(member=member,context=context,outcome='erased-certified',output_difference_count=0,
                           evidence='previously-audited; receipt only'))
    return result
