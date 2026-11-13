"""B6bn: unchanged joint arithmetic, explicitly bound to B23 -> B24."""
from . import joint_weight_growth as previous

joint, require = previous.joint, previous.require
KEY, FIELDS, key, indexed = previous.KEY, previous.FIELDS, previous.key, previous.indexed


def certificate(c, before, after):
    n = before['summary']['chars']
    require(c['status']=='certified' and c['depth']==24 and c['copies_count']==2 and
        c['predecessor_chars']==n and c['predecessor_sha256']==before['sha256'] and
        c['source_sha256']==after['sha256'] and c['source_summary']==after['summary'] and
        [(r['start'],r['stop']) for r in c['copies']]==[(0,n),(n+2,2*n+2)] and
        all(r['method']=='byte-identical' and r['slice_sha256']==before['sha256'] and r['split_pairs']==0 for r in c['copies']),
        'B24 exact two-copy certificate and source identities')


def analyze(before, after, old_copy, guard=lambda:None):
    result = previous.analyze(before, after, old_copy, guard)
    result.update(old_depth=23, new_depth=24)
    return result
