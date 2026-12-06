"""CPU verification of live serving, arm construction and cost accounting."""
from pathlib import Path
import sys
import tempfile
from types import SimpleNamespace
import unittest
from unittest import mock

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from formal_serving import Arm, build_arms, evaluate, compare, run, weighted_winner


class MockRuntime:
    def __init__(self):
        self.split = {'test': [{'target': 'A'}, {'target': 'B'}]}
        self.seen = []

    def generate(self, split_name, assignments, temperature=0.0, perturbation=None, stream=0):
        self.seen.append(list(assignments))
        answers = (['A','A','B','C'], ['', 'B','B',''])
        return [dict(q=q, member=m, answer=answers[q][m], correct=answers[q][m] == self.split[split_name][q]['target'], tokens=3, prompt_tokens=5) for m,q in assignments]


class TestFormalServing(unittest.TestCase):
    def test_exact_prunes_and_audits_without_charging_audit_to_service(self):
        weights = (6,4,3,2)
        arm = Arm('expert', (None,)*4, weights, (0,1,2,3), 0., 1)
        runtime = MockRuntime()
        result = evaluate(runtime, 'test', arm, 2, 2, audit=True)
        self.assertEqual(result['accuracy_pct'], 100)
        self.assertEqual([q['calls'] for q in result['questions']], [2,3])
        self.assertEqual(result['generated_tokens'],15)
        self.assertEqual(result['vote_identity']['skipped_calls_filled'],3)
        self.assertEqual(result['vote_identity']['flips'],0)

    def test_batched_baseline_sends_all_votes_in_one_ingress_request(self):
        runtime = MockRuntime()
        arm = Arm('base', (None,)*4, (1,)*4, (0,1,2,3), .6, 0)
        result = evaluate(runtime, 'test', arm, 2, 2)
        self.assertEqual(len(runtime.seen), 1)
        self.assertEqual(len(runtime.seen[0]), 8)
        self.assertEqual(result['generated_tokens'],24)

    def test_vote_ties_use_roster_order_and_ignore_missing_votes(self):
        self.assertEqual(weighted_winner({0:'B',1:'A',2:'',3:'A'}, (2,1,1,1), (2,1,0,3)), 'A')
        self.assertEqual(weighted_winner({0:'',1:''}, (1,1), (0,1)), '')
        self.assertEqual(weighted_winner({0:'0'}, (1,), (0,)), '0')

    def test_arm_factory_keeps_fixed_order_and_positive_mass(self):
        members=[dict(id=i, seed=20+i, sigma=.001, correct=[i%2==0, i%3==0], reward_mean=.5) for i in range(25)]
        arms=build_arms({'primary':{'candidates':members},'random_pool':{'candidates':members}}, {10:{'selected_temperature':.3},50:{'selected_temperature':.6}}, 4)
        self.assertEqual(len(arms),8)
        self.assertEqual(len(arms['base_k50_batched'].weights),50)
        self.assertEqual(arms['base_k10_exact'].block,4)
        self.assertEqual(set(arms['tandem10_softmax_exact'].voters),set(arms['tandem10_uniform_exact'].voters))
        self.assertEqual(sum(arms['tandem10_softmax_exact'].weights),1_000_000)
        self.assertGreater(min(arms['tandem10_softmax_exact'].weights),0)

    def test_break_even_requires_noninferiority_and_lower_serving_cost(self):
        def record(gpu, accuracy):
            return dict(allocated_one_gpu_s=gpu, questions=[dict(q=i,correct=x) for i,x in enumerate(accuracy)])
        base=record(40, [True]*20)
        quality_match=record(20, [True]*20)
        result=compare('base',base,10,'method',quality_match,110,1)
        self.assertEqual(result['break_even_requests'],100)
        self.assertIsNone(compare('base',base,10,'method',record(20,[False]*20),110,1)['break_even_requests'])
        self.assertIsNone(compare('base',base,10,'method',record(50,[True]*20),110,1)['break_even_requests'])

    def test_pipeline_writes_eight_arms_and_reuses_existing_measurements(self):
        import formal_discovery as engine

        class Runtime:
            def __init__(self, contract, split):
                self.split = split

            def generate(self, split, assignments, **kwargs):
                return [dict(q=q, member=m, answer='A', correct=True, tokens=3, prompt_tokens=5) for m,q in assignments]

        candidates = [dict(id=i, seed=10+i, sigma=.001, correct=[True, i%3 == 0]) for i in range(10)]
        discovery = dict(candidates=candidates, allocated_gpu_s=10., generated_tokens=50, candidate_question_pairs=20)
        with tempfile.TemporaryDirectory() as directory:
            dest = Path(directory)
            engine.atomic_json(dest / 'contract.json', {})
            engine.atomic_json(dest / 'split.json', dict(dev=[{}], test=[{}, {}]))
            engine.atomic_json(dest / 'discovery.json', dict(primary=discovery, random_pool=discovery))
            args = SimpleNamespace(run_dir=dest, gpu_util=.58, max_num_seqs=64, max_num_batched_tokens=8192,
                                   ingress_batch=2, base_exact_chunk=4, temperatures=[.3, .6], calibration_only=False,
                                   arms=None, margin_pp=1.)
            with mock.patch.object(engine, 'Runtime', Runtime):
                run(args)
                initial = engine.read_json(dest / 'serving' / 'summary.json')
                run(args)
            replayed = engine.read_json(dest / 'serving' / 'summary.json')
            self.assertEqual(initial, replayed)
            self.assertEqual(len(replayed['completed_arms']), 8)
            self.assertEqual(len(replayed['paired_quality_and_break_even']), 16)
            self.assertEqual(len(replayed['expert_ablations']), 4)
            self.assertEqual(replayed['same_seed_base_batched_vs_exact_answer_differences'], {'10':0,'50':0})
