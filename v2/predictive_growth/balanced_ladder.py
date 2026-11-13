"""B6fl fixed structural eligibility and outcome-blind stratified selection."""


def balanced(word):
    assert set(word)<=set('01()')
    depth=0
    for char in word:
        depth+=(char=='(')-(char==')')
        if depth<0:return False
    return depth==0


def select(summary,sources,records,guard=lambda:None):
    sweeps=[r for r in summary['cases'] if r['kind']=='sweep'];lookup={r['case']:r for r in sweeps}
    assert len(sweeps)==len(lookup)==72
    expected={f'n{n:02d}_o{mode}_i{inner:02d}_v{overlap:02d}' for n in (4,5,6) for mode in (0,1) for inner in (8,16,32,64) for overlap in (1,2,4)}
    assert set(lookup)==set(records)==expected
    eligibility=[];strata=[];selected=[];missing=[]
    for n in (4,5,6):
        for mode in (0,1):
            eligible=[]
            for inner in (8,16,32,64):
                for overlap in (1,2,4):
                    guard();name=f'n{n:02d}_o{mode}_i{inner:02d}_v{overlap:02d}'
                    geometry=dict(outer=len(sources[n])+1 if mode==0 else 64,inner=inner,overlap=overlap)
                    row=lookup[name];record=records[name]
                    assert row['n']==n and row['geometry']==record['geometry']==geometry
                    ok=balanced(record['actual']);assert type(row['output_balanced']) is bool and row['output_balanced']==ok
                    item=dict(case=name,n=n,mode=mode,geometry=geometry,balanced=ok);eligibility.append(item)
                    if ok:eligible.append(item)
            choice=eligible[0] if eligible else None
            strata.append(dict(n=n,mode=mode,eligible=[r['case'] for r in eligible],selected=None if choice is None else choice['case']))
            if choice is None:missing.append(dict(n=n,mode=mode))
            else:selected.append(choice)
    return dict(rule='min_inner_then_overlap_per_depth_outer',eligibility=eligibility,strata=strata,selected=selected,missing=missing,
        coverage=dict(sweeps=72,balanced=sum(r['balanced'] for r in eligibility),selected=len(selected)))
