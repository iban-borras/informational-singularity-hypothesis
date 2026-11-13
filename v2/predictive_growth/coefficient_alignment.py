"""B6df: labelled polynomial identities, independent of table margins."""
from collections import Counter
from itertools import combinations
from math import factorial,prod
import json
from .inventory_peak_decomposition import require


def path_key(path):
    return json.dumps(path,separators=(',',':'),ensure_ascii=True)


def metadata(cells):
    return [dict(label=f"{c['bank']}:B{c['depth']}",paths=[path_key(g['path']) for g in c['classes']],contents=c['contents']) for c in cells]


def build(saved,guard=lambda:None):
    cells=saved['cells'];meta=metadata(cells);require(cells and len({c['label'] for c in meta})==len(cells),'Distinct nonempty sources')
    paths=sorted(meta[0]['paths']);contents=sorted(meta[0]['contents'])
    aligned=all(len(set(c['paths']))==len(paths) and sorted(c['paths'])==paths and len(set(c['contents']))==len(contents) and sorted(c['contents'])==contents for c in meta)
    result=dict(status='completed',alignable=aligned,inventory_ids=[x['id'] for x in saved['inventories']],metadata=meta,
                models=[],comparisons=[],new_physical_assignments=0,formal_basis_is_physical=False,generator_law_claim=False)
    if not aligned:return result
    n=len(contents);models=[]
    for cell,info in zip(cells,meta):
        guard();rowmap=[paths.index(p) for p in info['paths']];colmap=[contents.index(w) for w in cell['contents']]
        table=[[0]*n for _ in paths]
        for g,row in enumerate(cell['original_table']):
            for c,value in enumerate(row):table[rowmap[g]][colmap[c]]=value
        polys=[]
        for pair in cell['polynomials']:
            out=[]
            for p in pair:
                linear=Counter();quadratic=Counter()
                for g,c,k in p['linear']:linear[rowmap[g]*n+colmap[c]]+=k
                for g,c,h,d,k in p['quadratic']:
                    a,b=sorted((rowmap[g]*n+colmap[c],rowmap[h]*n+colmap[d]));quadratic[a,b]+=k
                out.append(dict(constant=p['constant'],linear=[[i,k] for i,k in sorted(linear.items()) if k],
                                quadratic=[[i,j,k] for (i,j),k in sorted(quadratic.items()) if k]))
            polys.append(out)
        models.append(dict(label=info['label'],paths=paths,contents=contents,original_table=table,
                           row_margins=list(map(sum,table)),column_margins=[sum(row[j] for row in table) for j in range(n)],
                           original_bins=cell['original_bins'],polynomials=polys))
    result['models']=models
    for a,b in combinations(models,2):
        differences=[]
        for identity,pa,pb in zip(result['inventory_ids'],a['polynomials'],b['polynomials']):
            for bin_index,(x,y) in enumerate(zip(pa,pb)):
                changed=[key for key in ('constant','linear','quadratic') if x[key]!=y[key]]
                if changed:differences.append(dict(inventory_id=identity,bin=bin_index,components=changed))
        result['comparisons'].append(dict(left=a['label'],right=b['label'],formally_equal=not differences,differences=differences,
            row_margins_equal=a['row_margins']==b['row_margins'],column_margins_equal=a['column_margins']==b['column_margins']))
    return result


def verify(saved,result,guard=lambda:None,notify=lambda a,b:None):
    """Recover raw coefficients by all zero/single/pair evaluations, not monomial reindexing."""
    cells=saved['cells'];ids=[x['id'] for x in saved['inventories']]
    require(result['status']=='completed' and result['inventory_ids']==ids and len(set(ids))==len(ids),'Complete inventory identities')
    require(result['new_physical_assignments']==0 and result['formal_basis_is_physical'] is False and result['generator_law_claim'] is False,'Formal identity scope')
    labels=[f"{c['bank']}:B{c['depth']}" for c in cells];require(cells and len(set(labels))==len(labels),'Distinct sources')
    keys=[[json.dumps(g['path'],separators=(',',':'),ensure_ascii=True) for g in c['classes']] for c in cells]
    words=[c['contents'] for c in cells];paths=sorted(keys[0]);contents=sorted(words[0]);n=len(contents);v=len(paths)*n
    viable=all(len(set(k))==len(paths) and set(k)==set(paths) and len(k)==len(paths) and len(set(w))==n and set(w)==set(contents) and len(w)==n for k,w in zip(keys,words))
    require(result['alignable'] is viable,'Unforced common labels')
    require(result['metadata']==[dict(label=l,paths=k,contents=w) for l,k,w in zip(labels,keys,words)],'Full metadata, including failed alignment')
    if not viable:
        require(result['models']==result['comparisons']==[],'No forced comparison')
        return dict(verdict='verified-alignment-not-viable',cells_checked=len(cells),formal_bin_evaluations=0,producer_reused=False)
    require(v>0 and len(result['models'])==len(cells),'All finite models')
    rebuilt=[];evaluations=0
    for index,(cell,local_paths,model) in enumerate(zip(cells,keys,result['models'])):
        guard();polys=[p for pair in cell['polynomials'] for p in pair];require(len(polys)==2*len(ids),'All raw bins')
        for p in polys:
            require(type(p['constant']) is int and p['constant']>=0,'Nonnegative integer constant')
            for g,c,k in p['linear']:
                require(all(type(x) is int for x in (g,c,k)) and 0<=g<len(paths) and 0<=c<n and k>=0,'Linear schema')
            for g,c,h,d,k in p['quadratic']:
                require(all(type(x) is int for x in (g,c,h,d,k)) and 0<=g<len(paths) and 0<=h<len(paths) and g!=h and 0<=c<n and 0<=d<n and k>=0,'Square-free cross-class products')
        # Coordinates translated for evaluations only. No canonical monomial dictionary is used.
        coords=[(local_paths.index(p),cell['contents'].index(w)) for p in paths for w in contents]
        def evaluate(point):
            nonlocal evaluations
            values=[[0]*n for _ in paths]
            for q in point:
                g,c=coords[q];values[g][c]=1
            out=[]
            for p in polys:
                total=p['constant']
                for g,c,k in p['linear']:total+=k*values[g][c]
                for g,c,h,d,k in p['quadratic']:total+=k*values[g][c]*values[h][d]
                out.append(total)
            evaluations+=len(polys);return out
        zero=evaluate([]);one=[evaluate([i]) for i in range(v)]
        reconstructed=[dict(constant=k,linear=[],quadratic=[]) for k in zero]
        for i,values in enumerate(one):
            for j,value in enumerate(values):
                k=value-zero[j]
                if k:reconstructed[j]['linear'].append([i,k])
        for a,b in combinations(range(v),2):
            guard();values=evaluate([a,b])
            for j,value in enumerate(values):
                k=value-one[a][j]-one[b][j]+zero[j]
                if k:reconstructed[j]['quadratic'].append([a,b,k])
        pairs=[reconstructed[i:i+2] for i in range(0,len(polys),2)]
        table=[[cell['original_table'][local_paths.index(p)][cell['contents'].index(w)] for w in contents] for p in paths]
        require(all(type(x) is int and x>=0 for row in table for x in row),'Exact integer table')
        rows=list(map(sum,table));columns=[sum(row[i] for row in table) for i in range(n)]
        require(rows==[len(cell['classes'][local_paths.index(p)]['members']) for p in paths],'Actual class capacities')
        actual=[];raw=cell['original_table']
        for p in polys:actual.append(p['constant']+sum(k*raw[g][c] for g,c,k in p['linear'])+sum(k*raw[g][c]*raw[h][d] for g,c,h,d,k in p['quadratic']))
        require(actual==[x for pair in cell['original_bins'] for x in pair],'Bound original bins')
        expected=dict(label=labels[index],paths=paths,contents=contents,original_table=table,row_margins=rows,column_margins=columns,original_bins=cell['original_bins'],polynomials=pairs)
        require(model==expected,'All aligned coefficients, tables and margins');rebuilt.append(expected);notify(index+1,len(cells))
    expected=[]
    for i in range(len(rebuilt)):
        for j in range(i+1,len(rebuilt)):
            a,b=rebuilt[i],rebuilt[j];diff=[]
            for k,identity in enumerate(ids):
                for side in range(2):
                    x,y=a['polynomials'][k][side],b['polynomials'][k][side]
                    changed=[name for name in ('constant','linear','quadratic') if x[name]!=y[name]]
                    if changed:diff.append(dict(inventory_id=identity,bin=side,components=changed))
            expected.append(dict(left=a['label'],right=b['label'],formally_equal=not diff,differences=diff,row_margins_equal=a['row_margins']==b['row_margins'],column_margins_equal=a['column_margins']==b['column_margins']))
    require(result['comparisons']==expected,'Every source-pair comparison')
    return dict(verdict='verified-coefficient-alignment',cells_checked=len(cells),polynomials_checked=len(cells)*2*len(ids),formal_bin_evaluations=evaluations,producer_reused=False,physical_recount_repeated=False)


def table_probability(table,row_margins,column_margins):
    """Finite physical-permutation law, not a law of the HSI generator."""
    from fractions import Fraction
    require(len(table)==len(row_margins) and all(len(row)==len(column_margins) for row in table),'Table dimensions')
    require(all(type(x) is int and x>=0 for row in table for x in row),'Integer counts')
    require(list(map(sum,table))==row_margins and [sum(row[j] for row in table) for j in range(len(column_margins))]==column_margins,'Compatible margins')
    return Fraction(prod(factorial(x) for x in row_margins+column_margins),factorial(sum(row_margins))*prod(factorial(x) for row in table for x in row))
