"""B6dk: bind copy2 feasibility to the unchanged physical permutation engines."""
from fractions import Fraction as F
from . import copy2_reference_feasibility as feasibility
from . import undirected_redistributions as engine
from . import undirected_depth_comparison as comparison

require=engine.require


def bind(cell,saved,guard=lambda:None):
    require(all(r['provenance']['region']=='copy2' for r in cell['rows']),'Unchanged copy2 provenance')
    proof=feasibility.verify(cell,saved,guard)
    require(saved['status']=='viable' and proof['quotient'] is not None,'Certified viable full domain')
    certificate=saved['quotient'];engine.previous.prepare(cell,certificate)
    original=sum((F(b[1],sum(b)) for b in cell['expected']),F())/len(cell['expected'])
    return certificate,original


def run(cell,certificate,count,seed,original,target,guard=lambda:None,notify=lambda a,b:None,phase=lambda name:None):
    phase('Generate fixed physical permutations')
    result=engine.build(cell,certificate,count,seed,original,target,guard,notify)
    phase('Verify every assignment by full literal pair recount')
    proof=engine.verify(cell,certificate,result,count,seed,original,target,guard,notify)
    require(proof['verdict']=='verified-undirected-redistributions' and not proof['additional_uncertified_ids'],'Every physical participant certified')
    return result,proof
