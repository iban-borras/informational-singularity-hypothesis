"""Sufficient copy-only rigidity certificate from saved donor support."""
def explain(result,census):
    cert=result['certificate'];root=cert['root'];witnesses={c['origin']:[] for c in cert['copy_classes']}
    for group in census['classes']:
        if group['kind']!='run':continue
        words=[w['word'] for w in group['words']]
        for i in group['members']:
            unit=census['units'][i]
            for offset in range(unit['length']):
                values=set(w[offset] for w in words)
                if len(values)==1:
                    position=unit['start']+offset;origin=root[position];value=int(next(iter(values)))
                    witnesses[origin].append(dict(unit=i,offset=offset,position=position,value=value,donors=words))
    rows=[]
    for origin,ws in sorted(witnesses.items()):
        values=set(w['value'] for w in ws)
        if len(values)>1:raise ValueError('Conflicting forced values')
        value=next(iter(values)) if values else None
        if value is not None and value!=cert['nodes'][origin]['value']:raise ValueError('Observed contradiction')
        rows.append(dict(origin=origin,forced_value=value,witnesses=ws))
    free=[r['origin'] for r in rows if r['forced_value'] is None]
    return dict(rows=rows,origins=len(rows),forced_origins=len(rows)-len(free),unforced_origins=free,
        status='copy_only_singleton_certified' if not free else 'sufficient_test_incomplete',AND_equations_used=False)


def verify(result,census,proof):
    cert=result['certificate'];units=census['units'];rows={r['origin']:r for r in proof['rows']}
    assert len(rows)==len(proof['rows'])
    assert set(rows)=={c['origin'] for c in cert['copy_classes']}
    forced=0;free=[]
    for copy in cert['copy_classes']:
        origin=copy['origin'];allowed={0,1};expected=[]
        for position in copy['positions']:
            unitid=next(i for i,u in enumerate(units) if u['kind']=='run' and u['start']<=position<u['stop'])
            unit=units[unitid];offset=position-unit['start']
            donors=sorted({u['word'] for u in units if u['kind']=='run' and u['length']==unit['length']})
            values={int(w[offset]) for w in donors};allowed &= values
            if len(values)==1:expected.append(dict(unit=unitid,offset=offset,position=position,value=next(iter(values)),donors=donors))
        assert allowed and cert['nodes'][origin]['value'] in allowed
        assert sorted(rows[origin]['witnesses'],key=lambda w:w['position'])==sorted(expected,key=lambda w:w['position'])
        value=next(iter(allowed)) if len(allowed)==1 else None
        assert rows[origin]['forced_value']==value
        if value is None:free.append(origin)
        else:forced+=1
    assert proof['origins']==len(rows) and proof['forced_origins']==forced and proof['unforced_origins']==sorted(free)
    assert proof['status']==('copy_only_singleton_certified' if not free else 'sufficient_test_incomplete')
    assert proof['AND_equations_used'] is False
    return dict(status='passed',origins=len(rows),forced_origins=forced)
