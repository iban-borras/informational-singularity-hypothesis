from copy import deepcopy

import pytest

from v2.predictive_growth import historical_completion as core


def fixtures():
    common=dict(class_key='b24-c0003',score_id='711',grammar_root='709',content_roots='[1,2]',
                first_offset_char='72',mismatched_cores='1')
    rows=[dict(common,member=m,start_char=str(i),stop_char=str(i+1000),start_bit=str(i-100),
               stop_bit=str(i+800),first_difference_global_char=str(i+72))
          for m,i in zip(core.MEMBERS,(1000,3000,7000))]
    leaf=dict(start_char=11,start_bit=7,chars=129,bits=127,witness=dict(offset_char=61))
    return rows,deepcopy(rows[0]),leaf


def test_fixed_selection_is_order_independent_and_ignores_other_classes():
    rows,reference,leaf=fixtures()
    chosen=core.selection([rows[2],dict(rows[1],class_key='other'),rows[0],rows[1]],reference,leaf)
    assert chosen['selected']['member']==core.MEMBERS[2]
    assert chosen['members']==list(core.MEMBERS)
    assert (chosen['core_start_char'],chosen['core_stop_char'],chosen['core_start_bit'])==(7011,7140,6907)


@pytest.mark.parametrize('fault',['missing','extra','duplicate_start','binding','reference','locator','outside'])
def test_selection_refuses_changed_set_or_binding(fault):
    rows,reference,leaf=fixtures()
    if fault=='missing': rows.pop()
    elif fault=='extra': rows.append(dict(rows[2],member='extra',start_char='9000'))
    elif fault=='duplicate_start': rows[2]['start_char']=rows[1]['start_char']
    elif fault=='binding': rows[2]['score_id']='999'
    elif fault=='reference': reference['grammar_root']='99'
    elif fault=='locator': rows[2]['first_difference_global_char']='1'
    else: rows[2]['stop_char']='7001'
    with pytest.raises(ValueError): core.selection(rows,reference,leaf)


def stages():
    rows=[dict(context=c,outcome='erased-certified',blocks=5,affected_chunks=1) for c in core.CONTEXTS]
    return (dict(stage='run',status='completed',results=rows),
            dict(stage='verify',status='completed',results=[dict(x,status='verified') for x in rows]))


def test_prior_receipts_keep_their_evidence_label():
    rows=core.prior_rows(core.MEMBERS[0],*stages())
    assert len(rows)==3 and all(x['evidence']=='previously-audited; receipt only' for x in rows)


@pytest.mark.parametrize('fault',['failed','duplicate','outcome','count'])
def test_prior_receipt_rejects_failed_or_mismatched_verification(fault):
    run,verify=stages()
    if fault=='failed': verify['status']='stopped-invalid'
    elif fault=='duplicate': verify['results'][1]=verify['results'][0]
    elif fault=='outcome': verify['results'][0]['outcome']='reactivation-certified'
    else: verify['results'][0]['output_difference_count']=1
    with pytest.raises(ValueError): core.prior_rows(core.MEMBERS[0],run,verify)
