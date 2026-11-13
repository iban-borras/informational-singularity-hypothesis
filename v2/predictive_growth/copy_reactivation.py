"""One-leaf response under global H, including partial-image output trims."""
from . import global_h_core as prior, global_h_core_oracle as replay
from .grammar_modules_oracle import Navigation
from .historical_bridge_certificate import require, model_text


def select(rows, reference):
    same = sorted((r for r in rows if r['class_key'] == reference['class_key']),
                  key=lambda r: (int(r['start_char']), r['member']))
    require(same and same[0] == reference, 'Baseline inventory occurrence differs')
    following = [r for r in same if int(r['start_char']) > int(reference['start_char'])]
    require(bool(following), 'No later occurrence; do not replace selection')
    chosen = following[0]
    for key in ('class_key','score_id','grammar_root','content_roots','first_offset_char','mismatched_cores'):
        require(chosen[key] == reference[key], 'Selected certificate binding differs: '+key)
    return chosen


def certify(g, root, start, actual, ideal, geometry, guard=lambda: None):
    coverage = prior.certify(g, root, start, actual, ideal, geometry, guard)
    images, partials = [], []
    for c in coverage['affected_chunks']:
        guard()
        if not c['contains_leaf']:
            out = g.prune(g.sub(root,c['start'],c['stop']))
            guard()
            length = g.summaries[out].chars
            drop = geometry[2] if c['ordinal'] and length > geometry[2] else 0
            partials.append(dict(block=c['block'],chunk=c['ordinal'],post_prune_chars=length,drop=drop))
        for d in c['differences']:
            row = dict(block=c['block'],chunk=c['ordinal'],input_char=d,
                       source=actual[d-start],model=ideal[d-start])
            if c['contains_leaf']:
                row.update(mode='same-leaf-and',post_prune_offset=None,retained_offset=None)
            else:
                before = g.prune(g.sub(root,c['start'],d))
                guard()
                offset = g.summaries[before].chars
                require(offset < length and model_text(g,g.sub(out,offset,offset+1)) == row['source'],
                        'Partial copied-bit alignment differs')
                row.update(mode='retained-copy' if offset >= drop else 'trimmed-copy',
                           post_prune_offset=offset,retained_offset=offset-drop if offset >= drop else None)
            images.append(row)
    count = sum(r['mode'] == 'retained-copy' for r in images)
    return dict(schema='b6s-copy-response-v1',coverage=coverage,partial_chunks=partials,images=images,
                output_difference_count=count,whole_output_equal=count == 0,
                future_pure_H_equal=True if count == 0 else None,
                outcome='reactivation-certified' if count else 'erased-certified')


def joined(a,b):
    """Input regex summary: chars, head, tail, first, last, length saving."""
    n,h,t,f,l,s = a
    m,j,k,u,v,q = b
    cross = t+j+1 if l == '(' and u == ')' and t+j else 0
    return n+m, h if f else n+j, k if v else t+m, f or u, v or l, s+q+cross


class PrunedLengths:
    """Independent mask-only regex length evaluator; no Graph/prune calls."""
    def __init__(self, source, guard=lambda: None):
        self.source = source
        self.nav = Navigation(source,guard)
        self.records = []
        for i,(tag,data) in enumerate(source.nodes):
            if i % 4096 == 0: guard()
            n = source.sums[i][0]
            if tag in (0,3):
                row = (n,n,n,'','',0)
            elif tag in (1,2):
                p = '(' if tag == 1 else ')'
                row = (1,0,0,p,p,0)
            else:
                require(tag == 5, 'Opaque regex length input')
                row = joined(*(self.records[c] for c in data))
            self.records.append(row)

    def length(self,start,stop):
        total = (0,0,0,'','',0)
        for node,a,b in self.nav.cover(start,stop):
            row = self.records[node]
            if (a,b) != (0,self.source.sums[node][0]):
                require(self.source.nodes[node][0] == 3, 'Partial non-run cover')
                row = (b-a,b-a,b-a,'','',0)
            total = joined(total,row)
        return total[0]-total[5]


def verify(source,cert,actual,ideal,start,geometry,guard=lambda: None):
    checked = replay.verify(source,cert['coverage'],actual,ideal,start,geometry,guard)
    lengths, images, partials = None, [], []
    for c in cert['coverage']['affected_chunks']:
        guard()
        full = c['start'] <= start and start+len(actual) <= c['stop']
        if not full:
            if lengths is None: lengths = PrunedLengths(source,guard)
            n = lengths.length(c['start'],c['stop'])
            trim = geometry[2] if c['ordinal'] > 0 and n > geometry[2] else 0
            partials.append(dict(block=c['block'],chunk=c['ordinal'],post_prune_chars=n,drop=trim))
        for d in c['differences']:
            row = dict(block=c['block'],chunk=c['ordinal'],input_char=d,
                       source=source.char(d),model=ideal[d-start])
            if full:
                row.update(mode='same-leaf-and',post_prune_offset=None,retained_offset=None)
            else:
                offset = lengths.length(c['start'],d)
                require(0 <= offset < n, 'Replay copied-bit offset')
                row.update(mode='trimmed-copy' if offset < trim else 'retained-copy',
                           post_prune_offset=offset,retained_offset=None if offset < trim else offset-trim)
            images.append(row)
    count = len([r for r in images if r['retained_offset'] is not None])
    expected = dict(schema='b6s-copy-response-v1',coverage=cert['coverage'],partial_chunks=partials,images=images,
        output_difference_count=count,whole_output_equal=count == 0,
        future_pure_H_equal=True if count == 0 else None,
        outcome='reactivation-certified' if count else 'erased-certified')
    require(cert == expected,'Response certificate replay differs')
    return dict(status='verified',blocks=checked['blocks'],affected_chunks=checked['affected_chunks'],
                output_difference_count=count,outcome=expected['outcome'])
