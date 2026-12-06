"""Dev-only dense CAA diagnostics and support-fitted Rank-0 / Rank-8 controllers."""

import argparse
from collections import defaultdict, deque
from contextlib import contextmanager
import math
from pathlib import Path
import shutil
import tempfile
from time import perf_counter

import numpy as np

from blackbox_factorial import paired
from formal_discovery import atomic_json, digest, read_json
from level5_dense_banks import partition_dense_prefix_banks
from level5_dev_v4 import bank_sha256
from math_output_controls import capture_prefix_matrices
from math_pilot_data import grade
from official_baseline_inputs import _paired_panels, support_receipts
from official_caa_qwen import CAA_COMMIT, qwen_bridge
from official_cisc_archive import archived_tickets
from output_control_fit import (OutputController, PredictedLogitShift, _kl_rows, _logdist,
                                fit_output_control, matched_scale, prefix_metrics)

LAYER = 14
SCALE = 1.
RANK = 8
RIDGE = .1
CAP = 2048


def planned_prefix(prompt, continuation, offsets, marker, author_find):
    boundary = author_find(prompt, marker)
    if not 0 <= boundary < len(prompt):
        raise ValueError('Official CAA assistant boundary is absent from the frozen prompt')
    if not offsets or not all(0 <= p <= len(continuation) for p in offsets):
        raise ValueError('Unusable next-token offsets')
    return (list(prompt) + list(continuation[:max(offsets)]), [len(prompt)-1+p for p in offsets], boundary)


def kl_block(base, teacher, *, temperature):
    p, q = (_logdist(np.asarray(x, dtype=np.float64) / temperature) for x in (base, teacher))
    return {'forward': _kl_rows(p, q), 'reverse': _kl_rows(q, p),
            'base_entropy': -np.sum(np.exp(p)*p, axis=1), 'caa_entropy': -np.sum(np.exp(q)*q, axis=1),
            'flips': np.argmax(base, axis=1) != np.argmax(teacher, axis=1)}


def support_banks(rows, *, fit_count=2048, calibration_count=1024):
    seen = set()
    banks = []
    for parity, count in enumerate((fit_count, calibration_count)):
        candidates = defaultdict(list)
        tokens = {}
        for row in rows:
            q, slot = row['q'], row['member']
            if slot % 2 != parity:
                continue
            key = (q, slot)
            ids = row['token_ids']
            marker = row['outcomes']['2048']['pre_boxed_step']
            limit = len(ids) if marker is None else min(len(ids), marker)
            tokens[key] = ids
            candidates[q].extend((key, p) for p in range(1, limit+1))
        rng = np.random.default_rng(12303 + parity)
        queues = {q: deque(items[i] for i in rng.permutation(len(items))) for q, items in candidates.items()}
        pending = deque(q for q in sorted(queues) if queues[q])
        selected = defaultdict(list)
        for _ in range(count):
            while pending:
                q = pending.popleft()
                key, pos = queues[q].popleft()
                if queues[q]:
                    pending.append(q)
                signature = (q, tuple(tokens[key][:pos]))
                if signature not in seen:
                    seen.add(signature)
                    selected[key].append(pos)
                    break
            else:
                raise ValueError('Too few distinct pre-answer support prefixes')
        banks.append([(key[0], tokens[key], sorted(pos)) for key, pos in sorted(selected.items())])
    return banks


def export_plan(args):
    _paired_panels(read_json(args.support), read_json(args.dev), dataset='math500')
    rows = support_receipts(args.support_run, args.support)
    _, dev = archived_tickets(args.dev, args.dev_run)
    fit, audit, design = partition_dense_prefix_banks({'questions': [[dev[q,m] for m in range(4)]
        for q in range(64)]}, positions_per_question=64)
    support_fit, support_calibration = support_banks(rows)
    banks = {'support_fit': support_fit, 'support_calibration': support_calibration,
             'dev_even': fit, 'dev_odd': audit}
    trimmed = {name: [(q, tokens[:max(offsets)], offsets) for q, tokens, offsets in bank]
               for name, bank in banks.items()}
    atomic_json(args.plan, {'scope': 'support_and_dev_only', 'schema': 'caa_prefix_plan_v1', 'dev_design': design,
        'support_manifest_sha256': digest(args.support), 'dev_manifest_sha256': digest(args.dev),
        'support_capture_sha256': digest(args.support_run/'summary.json'),
        'dev_capture_sha256': digest(args.dev_run/'summary.json'),
        'banks': trimmed, 'bank_sha256': {name: bank_sha256(bank) for name, bank in trimmed.items()}})


def check_control_gate(gate, source):
    if gate['status'] != 'COMPLETE' or any(gate['source'].get(k) != v for k, v in source.items()):
        raise ValueError('CAA control gate does not match the pinned source')
    passes = []
    for name in ('negative', 'random'):
        contrast = gate['contrasts'][name]
        wins, losses = contrast['wins'], contrast['losses']
        count = wins + losses
        if (contrast['pair_count'] != 64 or type(wins) is not int or type(losses) is not int
                or not 0 <= wins <= count <= 64):
            raise ValueError('Malformed paired control counts')
        p = sum(math.comb(count, j) for j in range(wins, count+1))/2**count
        if not math.isclose(p, contrast['one_sided_exact_p'], rel_tol=1e-10, abs_tol=1e-12):
            raise ValueError('Control receipt failed its exact paired probability audit')
        passes.append(wins > losses and p < .05)
    if not isinstance(gate['eligible_for_compiler'], bool) or gate['eligible_for_compiler'] != all(passes):
        raise ValueError('Control gate decision breached its conjunctive rule')
    return all(passes)


def checked_inputs(args):
    support, dev = read_json(args.support), read_json(args.dev)
    _paired_panels(support, dev, dataset='math500')
    plan = read_json(args.plan)
    source = {'positive_summary_sha256': digest(args.positive/'summary.json'),
              'positive_vector_sha256': digest(args.positive/'vector_14.pt'), 'dev_manifest_sha256': digest(args.dev)}
    summary = read_json(args.positive/'summary.json')
    launch = read_json(args.positive/'dispatch_preflight.json')
    if (plan['schema'] != 'caa_prefix_plan_v1' or plan['scope'] != 'support_and_dev_only' or
            plan['support_manifest_sha256'] != digest(args.support) or
            plan['dev_manifest_sha256'] != source['dev_manifest_sha256'] or
            set(plan['banks']) != {'support_fit','support_calibration','dev_even','dev_odd'} or
            plan['bank_sha256'] != {name: bank_sha256(bank) for name, bank in plan['banks'].items()} or
            summary['status'] != 'COMPLETE' or summary['scale'] != SCALE or summary['upstream_commit'] != CAA_COMMIT or
            summary['vectors'] != {str(LAYER): source['positive_vector_sha256']} or
            summary['dev_manifest_sha256'] != source['dev_manifest_sha256'] or
            summary['bridge_sha256'] != digest(Path(__file__).with_name('official_caa_qwen.py')) or
            launch['model_config_sha256'] != digest(args.model/'config.json') or
            launch['model_generation_config_sha256'] != digest(args.model/'generation_config.json')):
        raise ValueError('Native CAA archive, real blind plan, or checkpoint identity changed')
    if any([r['source_row_id'] for r in arm['outcomes']] != [r['source_row_id'] for r in dev['dev']]
           for arm in summary['results']):
        raise ValueError('Native CAA archive changed development order')
    provenance = source | {'model_config_sha256': launch['model_config_sha256'],
        'model_generation_config_sha256': launch['model_generation_config_sha256'], 'plan_sha256': digest(args.plan),
        'support_manifest_sha256': digest(args.support), 'native_commit': CAA_COMMIT,
        'compiler_sha256': digest(Path(__file__)), 'locked_test_opened': False}
    return {'support': support['support'], 'dev': dev['dev']}, plan, summary, source, provenance


class NativeCAA:
    def __init__(self, args, panels):
        self.bridge, _, self.encode, self.torch = qwen_bridge(args.checkout, args.model, tiny_cpu=False, layers=(LAYER,))
        from llama_wrapper import find_instruction_end_postion
        self.find_boundary = find_instruction_end_postion
        self.panels = panels
        self.vector = self.torch.load(args.positive/'vector_14.pt', map_location=self.bridge.device, weights_only=True)
        self.vector = SCALE*self.vector.to(dtype=self.bridge.model.dtype)

    def same_prefix(self, panel, q, tokens, offsets, *, direction=None):
        torch, bridge = self.torch, self.bridge
        prompt = self.encode(self.panels[panel][q]['messages'])[0]
        plan, positions, boundary = planned_prefix(prompt.tolist(), tokens, offsets, bridge.END_STR,
            lambda _prompt_ids, marker: self.find_boundary(prompt.to(bridge.device), marker))
        ids = torch.tensor([plan], device=bridge.device)
        positions = torch.tensor(positions, device=bridge.device)
        model = bridge.model
        def next_states():
            return model.model(input_ids=ids, attention_mask=torch.ones_like(ids), use_cache=False).last_hidden_state[0,positions]

        with torch.inference_mode():
            bridge.reset_all()
            bridge.set_from_positions(boundary)
            hidden = next_states()
            head = model.get_output_embeddings()
            base = head(hidden).float()
            bridge.set_add_activations(LAYER, self.vector if direction is None else direction)
            caa = head(next_states()).float()
            bridge.reset_all()
            shift = caa - base
            shift -= shift.mean(dim=-1, keepdim=True)
            return tuple(x.float().cpu().numpy() for x in (hidden, base, caa, shift))

    def matched_prefixes(self, panel, schedule):
        rows = [self.same_prefix(panel, q, tokens, offsets) for q, tokens, offsets in schedule]
        arrays = dict(zip(('hidden', 'base_logits', 'treatment_logits', 'centered_delta'),
                          [np.concatenate(items) for items in zip(*rows)]))
        return arrays | {'qids': np.asarray([q for q,_,offsets in schedule for _ in offsets]),
                         'positions': np.asarray([p for _,_,offsets in schedule for p in offsets])}

    @contextmanager
    def output_hook(self, controller, scale):
        model, torch, device = self.bridge.model, self.torch, self.bridge.device
        make = lambda x: torch.as_tensor(x, device=device, dtype=torch.float32)
        mean, bias, left, right = [make(x) for x in (controller.mean_hidden, controller.mean_shift,
                                                    controller.left, controller.right)]
        def tilt(_module, inputs, logits):
            shift = bias + ((inputs[0].float()-mean)@left)@right if controller.rank else bias
            return logits.float() + scale*shift
        hook = model.get_output_embeddings().register_forward_hook(tilt)
        try:
            yield
        finally:
            hook.remove()

    def generate_k1(self, controller, scale, out, artifact, provenance):
        bridge, records = self.bridge, []
        directory = out/f'rank{controller.rank}_receipts'
        contract = {'provenance':provenance, 'artifact_sha256':artifact, 'scale':scale, 'max_new_tokens':CAP}
        with self.output_hook(controller, scale), observed_token_count(bridge.model) as counter:
            for index, q in enumerate(self.panels['dev']):
                path = directory/f'{index:03}.json'
                if path.is_file():
                    receipt = read_json(path)
                    if receipt['contract'] != contract or receipt['row']['source_row_id'] != q['source_row_id']:
                        raise ValueError('Unexpected native top-1 question receipt')
                else:
                    begin = perf_counter()
                    bridge.reset_all()
                    text = bridge.generate(self.encode(q['messages']).to(bridge.device), max_new_tokens=CAP)
                    continuation = text.rsplit('<|im_start|>assistant\n',1)[-1]
                    continuation = continuation.replace('<|im_end|>','').replace('<|endoftext|>','').strip()
                    score = grade(continuation,q)
                    receipt = {'contract':contract, 'row':{'source_row_id':q['source_row_id'],'text':continuation,
                        'tokens':counter[-1], 'per_question_wall_s':perf_counter()-begin} | score}
                    atomic_json(path,receipt)
                records.append(receipt['row'])
                atomic_json(out/'generation_progress.json', {'rank':controller.rank,'complete':len(records),'total':64})
        return {'positions':'native author top-1 free generation', 'wall_s':sum(r['per_question_wall_s'] for r in records),
                'generated_tokens':sum(r['tokens'] for r in records),'outcomes':records}


@contextmanager
def observed_token_count(model):
    native, counts = model.generate, []
    def generate(*args, **kwargs):
        result = native(*args, **kwargs)
        counts.append(int(result.shape[-1]-kwargs['inputs'].shape[-1]))
        return result
    model.generate = generate
    try:
        yield counts
    finally:
        model.generate = native


def diagnostic(engine, plan, provenance, out):
    values = {str(t): defaultdict(list) for t in (1.,.6)}
    qids, start = [], perf_counter()
    for q, tokens, offsets in plan['banks']['dev_even']:
        _, base, teacher, _ = engine.same_prefix('dev',q,tokens,offsets)
        qids.extend([q]*len(offsets))
        for t in (1.,.6):
            for metric, block in kl_block(base,teacher,temperature=t).items():
                values[str(t)][metric].append(block)
        if q % 8 == 0:
            atomic_json(out/'diagnostic_progress.json', {'last_question':q,'positions':len(qids)})
    questions = np.asarray(qids)
    counts = np.bincount(questions,minlength=64)
    weights = 1/(64*counts[questions])
    report = {}
    for t, stats in values.items():
        stats = {name:np.concatenate(blocks) for name,blocks in stats.items()}
        forward = stats['forward']
        question_means = np.bincount(questions,weights=forward,minlength=64)/counts
        boot = np.random.default_rng(14491).integers(0,64,size=(4000,64))
        corr = np.corrcoef(stats['base_entropy'],forward)[0,1] if np.std(forward)>0 else None
        report[t] = {name:float(weights@stat) for name,stat in stats.items() if name!='flips'} | {
            'base_to_caa_kl_paired_95':np.quantile(question_means[boot].mean(axis=1),[.025,.975]).tolist(),
            'base_to_caa_kl_quantiles':dict(zip(('p50','p90','p95','p99','max'),np.quantile(forward,[.5,.9,.95,.99,1]).tolist())),
            'base_entropy_kl_pearson': None if corr is None or not np.isfinite(corr) else float(corr),
            'argmax_flips':int(np.count_nonzero(stats['flips'])),'base_to_caa_kl_per_question':question_means.tolist()}
    atomic_json(out/'diagnostic.json', {'status':'COMPLETE','scope':'pre-answer, same-prefix dev, no sampling truncation',
        'temperatures':report,'questions':64,'positions':len(qids),'positions_per_question':counts.tolist(),
        'dev_design':plan['dev_design'],'provenance':provenance,'wall_s':perf_counter()-start})


def control_strength(engine, plan, provenance, out, controls):
    metadata = read_json(controls/'control_vector_audit.json')
    directions = {'positive':engine.vector}
    hashes = {'positive':provenance['positive_vector_sha256']}
    for name in ('negative','random'):
        path = controls/f'{name}_vector_14.pt'
        sha = digest(path)
        if metadata['archived_vectors'][name]['sha256'] != sha:
            raise ValueError(f'{name} control archive changed')
        hashes[name] = sha
        directions[name] = engine.torch.load(path,map_location=engine.bridge.device,weights_only=True).to(engine.vector.dtype)
    stats = {arm:{str(t):defaultdict(list) for t in (1.,.6)} for arm in directions}
    qids = []
    for q,tokens,offsets in plan['banks']['dev_even']:
        requested = min(8,len(offsets))
        offsets = [offsets[i] for i in np.linspace(0,len(offsets)-1,requested,dtype=int)]
        qids.extend([q]*len(offsets))
        reference = None
        for arm,vector in directions.items():
            _, base, treated, _ = engine.same_prefix('dev',q,tokens,offsets,direction=vector)
            if reference is not None and not np.array_equal(reference,base):
                raise ValueError('Repeated Base logits drifted across same-prefix CAA control arms')
            reference = base
            for t in (1.,.6):
                for metric, block in kl_block(base,treated,temperature=t).items():
                    stats[arm][str(t)][metric].append(block)
    group = np.asarray(qids)
    counts = np.bincount(group,minlength=64)
    weight = 1/(64*counts[group])
    arms = {arm:{t:{name:float(weight@np.concatenate(blocks)) if name!='flips' else
                    int(np.count_nonzero(np.concatenate(blocks))) for name,blocks in metric.items()}
                 for t,metric in temperatures.items()} for arm,temperatures in stats.items()}
    atomic_json(out/'control_strength.json', {'status':'COMPLETE','positions':len(qids),'questions':64,
        'scope':'Identical sparse subset of dev-even prefixes across all three native directions',
        'vector_sha256':hashes,'vector_audit_sha256':digest(controls/'control_vector_audit.json'),
        'provenance':provenance,'arms':arms})


def compile_and_generate(engine, plan, provenance, native, out, scratch_root):
    start = perf_counter()
    scratch_root.mkdir(parents=True,exist_ok=True)
    cfg = engine.bridge.model.config
    rows = sum(len(offsets) for bank in ('support_fit','support_calibration','dev_odd')
               for _,_,offsets in plan['banks'][bank])
    bytes_needed = 4*rows*(2*cfg.vocab_size+cfg.hidden_size)
    if shutil.disk_usage(scratch_root).free < bytes_needed+(1<<30):
        raise RuntimeError(f'CAA compiler needs {bytes_needed:,} scratch bytes plus one GiB headroom')
    with tempfile.TemporaryDirectory(prefix='prefix_pairs_caa_',dir=scratch_root) as scratch:
        def matrix(bank, panel):
            return capture_prefix_matrices(engine,panel,plan['banks'][bank],{},Path(scratch),chunk=2,storage_name=bank)

        fit = matrix('support_fit','support')
        calibrate = matrix('support_calibration','support')
        audit = matrix('dev_odd','dev')
        model = fit_output_control(fit['hidden'],fit['centered_delta'],fit['qids'],rank=RANK,ridge=RIDGE)
        reports = {}
        for key, controller in (('rank0',model.rank_zero()),('rank8',model)):
            path = out/f'{key}.npz'
            controller.save(path,provenance=provenance,dtype=np.float32)
            controller = OutputController.load(path)
            laws = {str(temperature): matched_scale(calibrate['base_logits'],calibrate['centered_delta'],
                PredictedLogitShift(controller,calibrate['hidden']),calibrate['qids'],temperature=temperature,
                max_scale=8.,tolerance=1e-6,steps=25) for temperature in (1.,.6)}
            deploy_scale = laws['1.0']['scale']
            reports[key] = {'support_calibration':laws,'artifact_sha256':digest(path), 'deployment_scale_raw':deploy_scale,
                'held_out_dev': {str(temperature):prefix_metrics(audit['base_logits'],audit['centered_delta'],
                    PredictedLogitShift(controller,audit['hidden']),audit['qids'],temperature=temperature,scale=deploy_scale)
                    for temperature in (1.,.6)}}
    calibrated = {name:r['support_calibration']['1.0']['matched'] for name,r in reports.items()}
    atomic_json(out/'compiler.json', {'status':'COMPLETE','free_generation_admitted':calibrated,
        'provenance':provenance,'factors':'fit only support even draws; amplitudes on exact prefix disjoint support odd draws',
        'deployment':'Frame raw T1 amplitude as greedy deployment. T=.6 audit uses the same amplitude; separate T=.6 support match recorded.',
        'reports':reports,'wall_s':perf_counter()-start})
    if not any(calibrated.values()):
        atomic_json(out/'summary.json', {'status':'SUPPORT_RAW_KL_MATCH_FAILED','compiler_sha256':digest(out/'compiler.json')})
        return
    references = {row['variant']:row['outcomes'] for row in native['results']}
    finished = {}
    for key, report in reports.items():
        if not calibrated[key]:
            continue
        controls = engine.generate_k1(OutputController.load(out/f'{key}.npz'),report['deployment_scale_raw'],out,
                                      report['artifact_sha256'],provenance)
        records = controls['outcomes']
        for mode in ('strict','normalized'):
            flag = mode+'_correct'
            controls[mode] = {'correct':sum(row[flag] for row in records),'contrasts':{k:paired(
                [row[flag] for row in records],[row[flag] for row in source]) for k,source in references.items()}}
        atomic_json(out/f'{key}_dev.json', controls)
        finished[key] = digest(out/f'{key}_dev.json')
    atomic_json(out/'summary.json', {'status':'COMPLETE','provenance':provenance,'compiler_sha256':digest(out/'compiler.json'),
        'arms':finished,'unmatched_support_raw_kl':[name for name,value in calibrated.items() if not value]})


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('phase',choices=('export','preflight','diagnostic','control-strength','gate','compile','sampled'))
    for name in ('model','checkout','support','dev','positive','plan','out','support-run','dev-run','gate','control-dir','scratch'):
        parser.add_argument('--'+name,type=Path)
    args = parser.parse_args()
    if args.phase=='export':
        export_plan(args)
        return
    panels, plan, native, source, provenance = checked_inputs(args)
    args.out.mkdir(parents=True,exist_ok=True)
    if args.phase=='preflight':
        for arm in native['results']:
            first = arm['outcomes'][0]
            replay = grade(first['text'],panels['dev'][0])
            if any(first[k] != replay[k] for k in ('normalized_correct','strict_correct')):
                raise ValueError('Frozen judge no longer reproduces the archived native CAA controls')
        atomic_json(args.out/'preflight.json', {'status':'PASS','provenance':provenance,'dev_design':plan['dev_design']})
        return
    if args.phase in ('gate','compile','sampled'):
        decision = check_control_gate(read_json(args.gate), source)
        provenance['control_gate_sha256'] = digest(args.gate)
        atomic_json(args.out/'gate_verified.json',{'eligible':decision,'provenance':provenance})
        if args.phase=='gate' or not decision:
            if not decision:
                atomic_json(args.out/'summary.json',{'status':'COMPILER_NOT_ELIGIBLE','provenance':provenance})
            return
    engine = NativeCAA(args,panels)
    if args.phase=='diagnostic':
        diagnostic(engine,plan,provenance,args.out)
    elif args.phase=='control-strength':
        control_strength(engine,plan,provenance,args.out,args.control_dir)
    elif args.phase=='sampled':
        from caa_native_sampled import run_sampled
        run_sampled(engine,args.out,provenance)
    else:
        compile_and_generate(engine,plan,provenance,native,args.out,args.scratch)


if __name__=='__main__':
    main()
