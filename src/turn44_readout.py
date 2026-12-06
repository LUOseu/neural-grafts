"""Deterministic fixed scoring of answer ballots using committed certainty."""

from collections import defaultdict
import math


def readout_correctness(rows,answer='answer',correct='correct'):
    groups=defaultdict(list)
    for r in rows:
        groups[r['q']].append(r)
    if sorted(groups)!=list(range(64)):
        raise ValueError('Expected all 64 paired Dev questions')
    result={'uniform':[],'certainty_tie':[],'certainty_weighted':[]}
    for q in sorted(groups):
        scored=defaultdict(list)
        for r in sorted(groups[q],key=lambda r:r['slot']):
            if not r[answer]:
                continue
            s=r.get('pre_boxed_self_certainty')
            s=r['full_self_certainty'] if s is None else s
            if not math.isfinite(s):
                raise ValueError('Expected finite committed certainty scores')
            scored[r[answer]].append((s,r[correct]))
        if not scored:
            for values in result.values():values.append(False)
            continue
        maximum=max(s for group in scored.values() for s,_ in group)
        counts=lambda group:len(group)
        tie=lambda group:(len(group),sum(s for s,_ in group)/len(group))
        weight=lambda group:sum(math.exp(s-maximum) for s,_ in group)
        for key,fn in (('uniform',counts),('certainty_tie',tie),('certainty_weighted',weight)):
            chosen=max(scored.values(),key=fn)
            result[key].append(bool(any(c for _,c in chosen)))
    return result
