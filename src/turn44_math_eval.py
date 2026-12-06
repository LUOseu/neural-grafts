#!/usr/bin/env python3
"""Turn44 Qwen merged-weight MATH with committed online Triton certainty."""

import argparse
from pathlib import Path
from time import perf_counter
from types import SimpleNamespace

from native_online_certainty import NativeCertainty
from turn38_zero_preempt_eval import ZeroEvaluator
from turn39_merged_eval import PRIMARY,run,seed_book
from turn43_math_eval import NEW_PROFILE,cells


def plan(_profile,_arm):
    return cells(NEW_PROFILE,'last8')


class Turn44MathEvaluator(ZeroEvaluator):
    def __init__(self,args,questions):
        from native_online_certainty_kernel import read_full_vocabulary
        super().__init__(args,questions)
        self.observer=NativeCertainty(SimpleNamespace(engine=self.native),self.torch,read_full_vocabulary)
        wanted=seed_book(len(questions),1,PRIMARY)[:8]
        def replay(capture,reference=0):
            self.torch.cuda.synchronize()
            start=perf_counter()
            value=self.collect(args.arm,'certainty_sentinel',1,False,wanted=wanted,max_new=384,
                               trace=capture,reference=reference)
            self.torch.cuda.synchronize()
            return value,perf_counter()-start
        replay(True,3)
        a,plain=replay(False)
        b,observed=replay(True)
        same=sum(x['token_ids']==y['token_ids'] for x,y in zip(a['rows'],b['rows']))
        if same!=len(wanted) or a['preemptions'] or b['preemptions']:
            raise ValueError('Same-pass instrumentation changed the paired sentinel')
        self.certainty_sentinel={'matched':same,'tickets':len(wanted),'plain_generation_s':a['generation_wall_s'],
                                 'observed_generation_s':b['generation_wall_s'],'plain_elapsed_s':plain,
                                 'observed_elapsed_s':observed,'observed_over_plain':b['generation_wall_s']/a['generation_wall_s']-1,
                                 'trace_alignment':b['certainty_proof']}

    def collect(self,*args,trace=True,reference=0,**kwargs):
        if not trace:
            return super().collect(*args,**kwargs)
        with self.observer.record(reference):
            value=super().collect(*args,**kwargs)
        proof=self.observer.reconstruct(value['rows'])
        if proof['captured_decode_tokens']!=value['generated_tokens'] or value['preemptions']!=0 or proof['vocab_size']!=152064:
            raise ValueError('Expected a committed full-vocabulary trace with zero preemptions')
        for row in value['rows']:
            row.pop('certainty_trace_fp32')
        return value | {'certainty_proof':proof}


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    for key in ('model','dev','out','certificate'):
        p.add_argument('--'+key,type=Path,required=key!='certificate')
    p.add_argument('--arm',choices=('base','top8'),required=True)
    a=p.parse_args()
    a.gpu,a.profile,a.exit=0,'turn44_math',None
    run(a,plan_fn=plan,evaluator=Turn44MathEvaluator)
