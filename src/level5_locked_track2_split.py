"""Conditionally move the existing Track 2 residual arms to an unoccupied BKS card."""

import argparse
import fcntl
import os
from pathlib import Path
import signal
import subprocess
import sys
import time

from formal_discovery import atomic_json, digest, read_json
from level5_locked_track2 import (BASE_CONFIG, CAP, GENERATION_CONFIG, INGRESS, ROOTS, SEED, TEMPERATURE,
                                  check_release, frozen_artifacts, verify_peft, with_official_adapter)
from intervention_runtime import InterventionRuntime
from level5_rollout import compare_second, run_stage, score_callback
from math_pilot import freeze


FIRST_SHA = 'b79e266b616d7e3f7ece450d334d0f80c416bfd7c07438508797e004063238a5'
LORA_ARMS = ('base','peft12','lora_rank0','lora_rank8')
RESIDUAL = ('residual_plus','residual_minus','residual_rank0','residual_rank8')
EARLY = {'base','peft12','lora_rank0'}
CARDS = {0:'GPU-a535ac68-03b5-16cc-fa14-2f83d50c8a0a',1:'GPU-dc3a1e64-31d9-7119-f292-487343d1fa33',
         3:'GPU-c2315efa-1eda-22b3-3fea-3afe285fa62a'}
FORMAL = Path('/data1/bks/thrift_scale7b_bks_formal/results/status.json')
ORIGINAL_SESSION = 'thrift_bks_math_l5_locked_track2'


def formal_reserves_gpu0(open_session, formal):
    return bool(open_session and formal.get('stage') not in ('COMPLETE','COMPLETE_WITH_FAILURES','FAILED'))


def formal_reserves_gpu1(open_session, formal):
    if not formal_reserves_gpu0(open_session,formal):
        return False
    active = formal.get('current') or ''
    gpu1_ablation = formal.get('jobs',{}).get('paired_rank8_seed7351',{}).get('status') == 'RUNNING'
    return active != 'llama_countdown_seed2861/serving' or gpu1_ablation


def admit_while_overlap(progress, residual_written):
    return progress.get('stage') == 'suffix' and progress.get('arm') in EARLY and not residual_written


def terminal_progress(progress, residual_written):
    return bool(residual_written or progress.get('status')=='COMPLETE' or
                progress.get('arm') in {'lora_rank8',*RESIDUAL})


def process_output(*command):
    return subprocess.check_output(command,text=True,timeout=15)


def tmux_has(name):
    return subprocess.run(['tmux','has-session','-t','='+name],capture_output=True).returncode==0


def idle(index):
    status = process_output('nvidia-smi','-i',str(index),'--query-gpu=uuid,memory.used,utilization.gpu',
                            '--format=csv,noheader,nounits')
    uuid,used,load = [value.strip() for value in status.strip().split(',')]
    compute = process_output('nvidia-smi','--query-compute-apps=gpu_uuid','--format=csv,noheader')
    return uuid==CARDS[index] and int(used)<64 and int(load)==0 and uuid not in compute.splitlines()


def source_progress(root):
    residual_measured = any(next((root/'suffix'/arm/'receipts').glob('*.json'),None) is not None
                            for arm in RESIDUAL)
    return read_json(root/'progress.json'),residual_measured


def shared_bank(source, questions, manifest_sha, freeze_sha):
    summary_path = source/'summary.json'
    if digest(summary_path) != FIRST_SHA:
        raise ValueError('Shared GPU2 first-wave hash changed')
    summary = read_json(summary_path)
    contract = read_json(source/'contract.json')
    origin = contract['runtime_provenance']
    if (summary['status']!='COMPLETE' or summary['manifest_sha256']!=manifest_sha or
            summary['source_row_ids']!=[q['source_row_id'] for q in questions] or
            origin['freeze_sha256']!=freeze_sha or origin['gpu_uuid']!='GPU-12f867e4-0321-d796-ac8d-d5e97883d1f0' or
            digest(source/'contract.json')!=summary['contract_sha256']):
        raise ValueError('Shared bank does not describe the frozen Track2 GPU2 Base4')
    groups = [[] for _ in questions]
    for receipt,sha in sorted(summary['receipt_sha256'].items()):
        path = source/'receipts'/receipt
        if digest(path)!=sha:
            raise ValueError(f'GPU2 first-wave receipt changed: {receipt}')
        record = read_json(path)
        for (m,q,cap),row in zip(record['requests'],record['rows'],strict=True):
            if ((row['q'],row['member'])!=(q,m) or not 1<=row['tokens']<=cap or
                    len(row['token_ids'])!=row['tokens']):
                raise ValueError(f'Wrong GPU2 shared ticket identity at {receipt}')
            groups[q].append(row)
    if any([row['member'] for row in rows] != [0,1,2,3] for rows in groups):
        raise ValueError('Shared first wave is incomplete')
    if sum(r['tokens'] for rows in groups for r in rows)!=summary['generated_tokens']:
        raise ValueError('GPU2 shared generated token ledger is inconsistent')
    return summary|{'questions':groups,'summary_sha256':FIRST_SHA}, {
        'summary_sha256':FIRST_SHA,'source_gpu_uuid':origin['gpu_uuid'],'source_dir':str(source),
        'cross_card_reuse':True,'first_wave_remeasured_on_suffix_card':False}


def worker(args):
    official = args.root/'official_peft_dev64_turn27'
    inputs = args.root/'math_l5_locked_turn29/inputs'
    manifest = inputs/'math_l5_locked256_turn29.json'
    signed,panel = check_release(inputs/'math_l5_locked_protocol_turn29.json',args.freeze_sha,manifest)
    model = Path('/data/share/model_weight/qwen/Qwen2.5-7B-Instruct')
    gold_sha = signed['locked_manifest_sha256']
    arms = frozen_artifacts({role:args.release/'artifacts'/role for role in ROOTS},signed['artifact_sha256'])
    data = panel['test']
    shared,origin = shared_bank(args.original/'shared',data,gold_sha,args.freeze_sha)
    torch,versions = verify_peft(official/'src',official/'peft_source.json')
    uuid = CARDS[args.gpu]
    if (os.environ.get('CUDA_VISIBLE_DEVICES')!=uuid or torch.cuda.device_count()!=1 or
            digest(model/'config.json')!=BASE_CONFIG or digest(model/'generation_config.json')!=GENERATION_CONFIG):
        raise ValueError('Residual worker GPU or model differs from the admitted split')
    started = time.perf_counter()
    runtime = InterventionRuntime({'model':str(model),'official_checkout':str(official/'judge'),'task':'math_pilot',
                                  'seed':SEED,'max_tokens':CAP},{'support':[],'dev':[],'test':data},layers=(14,),
                                  messages=lambda q:q['messages'],score=score_callback)
    wrapped,layers = with_official_adapter(runtime.model,arms['peft12']['action']['lowrank'])
    if wrapped.get_base_model() is not runtime.model or any(layer['merged'] for layer in layers.values()):
        raise ValueError('Expected the original PEFT-disabled base model runtime')
    torch.cuda.synchronize()
    setup = time.perf_counter()-started
    arm_names = ('base',*RESIDUAL)
    provenance = {'original_freeze_sha256':args.freeze_sha,'source':origin,'suffix_gpu_index':args.gpu,
                  'suffix_gpu_uuid':uuid,'only_same_card_suffix_costs_comparable':True,
                  'code_sha256':digest(Path(__file__)),'model_config_sha256':BASE_CONFIG,
                  'arm_sha256':{name:arms[name]['sha256'] for name in arm_names}}|versions
    freeze(args.out/'worker_contract.json',provenance)
    atomic_json(args.out/'progress.json',{'status':'RUNNING','arm':'base'})
    results = {}
    common = {'frozen_test_manifest_sha256':gold_sha,'manifest_sha256':gold_sha,'ingress':INGRESS,'cap':CAP,
              'slots':4,'budget':4096,'temperature':TEMPERATURE,'stage':'second','runtime_provenance':provenance}
    with wrapped.disable_adapter():
        for name in arm_names:
            atomic_json(args.out/'progress.json',{'status':'RUNNING','arm':name})
            record = run_stage(runtime,'test',data,args.out/'suffix'/name,action=arms[name]['action'],
                               action_sha256=arms[name]['sha256'],**common)
            results[name] = record
            atomic_json(args.out/'contrasts'/f'{name}.json',compare_second(shared,results['base'],record))
    atomic_json(args.out/'summary.json',{'status':'COMPLETE','provenance':provenance,'model_setup_s':setup,
        'charge_scope':'Same-card suffix wall; borrowed GPU2 first-wave contributes quality only',
        'arms':{name:{'suffix_gpu_h':row['generation_wall_s']/3600,'suffix_generated_tokens':row['generated_tokens'],
            'post_grade_wall_s':row['grading_wall_s'],'summary_sha256':row['summary_sha256'],
            'paired_sha256':digest(args.out/'contrasts'/f'{name}.json')} for name,row in results.items()}})
    atomic_json(args.out/'progress.json',{'status':'COMPLETE'})


def owned_gpu2_worker(args):
    expected = str(args.release/'level5_locked_track2.py')
    original = str(args.original)
    matches = []
    for proc in Path('/proc').iterdir():
        if not proc.name.isdecimal():
            continue
        try:
            argv = (proc/'cmdline').read_bytes().decode().split('\0')
        except (OSError,UnicodeError):
            continue
        if expected in argv and '--out' in argv and argv[argv.index('--out')+1]==original and args.freeze_sha in argv:
            matches.append(int(proc.name))
    if len(matches)!=1:
        raise ValueError('Ambiguous active GPU2 Track2 worker identity')
    return matches[0]


def stop_at_boundary(args):
    completed = {}
    for name in LORA_ARMS:
        summary = args.original/'suffix'/name/'summary.json'
        if read_json(summary)['status']!='COMPLETE' or not (args.original/'contrasts'/f'{name}.json').is_file():
            raise ValueError('Cannot move residuals before GPU2 completed LoRA family')
        completed[name] = digest(summary)
    progress,written = source_progress(args.original)
    if progress.get('arm')!='residual_plus' or written:
        raise ValueError('Expected the blocked residual boundary without any residual receipt')
    pid = owned_gpu2_worker(args)
    os.kill(pid,signal.SIGTERM)
    for _ in range(60):
        if not Path(f'/proc/{pid}').exists() and not tmux_has(ORIGINAL_SESSION):
            break
        time.sleep(1)
    else:
        raise RuntimeError('GPU2 owned worker did not exit from its blocked boundary')
    stage = {'status':'SPLIT_GPU2_LORA_COMPLETE','original_worker_pid':pid,'summary_sha256_by_arm':completed,
             'shared_summary_sha256':FIRST_SHA,'suffix_split':str(args.out)}
    atomic_json(args.original/'split_handoff.json',stage)
    atomic_json(args.original/'queue_status.json',stage)


def available_candidates(args):
    formal = read_json(FORMAL) if FORMAL.is_file() else {}
    open_session = tmux_has('thrift_bks_formal_lora')
    cisc_ready = args.cisc_summary.is_file() and read_json(args.cisc_summary).get('status')=='COMPLETE'
    caa_reserved = tmux_has('thrift_bks_caa_locked_turn29')
    options = []
    if not formal_reserves_gpu0(open_session,formal):
        options.append(0)
    if cisc_ready and not formal_reserves_gpu1(open_session,formal):
        options.append(1)
    if not caa_reserved:
        options.append(3)
    return options,{'formal_stage':formal.get('stage'),'formal_current':formal.get('current'),
                    'cisc_complete':cisc_ready,'caa_gpu3_reserved':caa_reserved}


def supervise(args):
    args.out.mkdir(parents=True,exist_ok=True)
    status = args.out/'queue_status.json'
    def record(name,**details):
        atomic_json(status,{'status':name,'time_utc':time.strftime('%Y-%m-%dT%H:%M:%SZ',time.gmtime()),**details})

    with (args.out/'dispatcher.lock').open('a') as exclusive:
        fcntl.flock(exclusive,fcntl.LOCK_EX|fcntl.LOCK_NB)
        while True:
            progress,written = source_progress(args.original)
            if terminal_progress(progress,written):
                record('UNSPLIT_NO_MATERIAL_OVERLAP',original_progress=progress)
                return
            options,why = available_candidates(args)
            record('WAITING_FOR_UNRESERVED_CARD',eligible_devices=options,original_progress=progress,**why)
            for index in options:
                lock = args.root/'gpu_dispatch_locks'/f'{CARDS[index]}.lock'
                with lock.open('a') as lease:
                    try:
                        fcntl.flock(lease,fcntl.LOCK_EX|fcntl.LOCK_NB)
                    except BlockingIOError:
                        continue
                    if idle(index):
                        time.sleep(5)
                        if index in available_candidates(args)[0] and idle(index) and fork_then_handoff(args,index,lease,record):
                            return
            time.sleep(30)


def fork_then_handoff(args,index,lease,record):
    boundary = args.original/'suffix/residual_plus'
    boundary.mkdir(parents=True,exist_ok=True)
    with (boundary/'stage.lock').open('a') as latch:
        try:
            fcntl.flock(latch,fcntl.LOCK_EX|fcntl.LOCK_NB)
        except BlockingIOError:
            return False
        progress,written = source_progress(args.original)
        if not admit_while_overlap(progress,written):
            return False
        parent = owned_gpu2_worker(args)
        launch = [sys.executable,'-u',str(Path(__file__)),*sys.argv[1:],'--worker','--gpu',str(index)]
        env = os.environ|{'CUDA_VISIBLE_DEVICES':CARDS[index],'CUDA_DEVICE_ORDER':'PCI_BUS_ID'}
        record('FORK_STARTING',gpu_index=index,gpu_uuid=CARDS[index],original_pid=parent)
        retired = False
        with (args.out/'worker.log').open('a') as log:
            task = subprocess.Popen(launch,env=env,stdout=log,stderr=log,pass_fds=(lease.fileno(),latch.fileno()))
            try:
                while True:
                    code = task.poll()
                    if code is not None and code!=0:
                        record('FORK_FAILED_ORIGINAL_RESUMES',returncode=code,original_retired=retired)
                        if retired:
                            resume_original(args)
                        return True
                    if not retired and not tmux_has(ORIGINAL_SESSION):
                        raise RuntimeError('Original Track2 worker exited before the controlled handoff')
                    if not retired and (args.out/'worker_contract.json').is_file():
                        progress,_ = source_progress(args.original)
                        if progress.get('arm')=='residual_plus':
                            stop_at_boundary(args)
                            retired = True
                            record('FORK_RUNNING_GPU2_LORA_COMPLETE',gpu_index=index,gpu_uuid=CARDS[index])
                    if code==0 and retired:
                        record('COMPLETE',gpu_index=index,gpu_uuid=CARDS[index])
                        return True
                    time.sleep(15)
            except (OSError,ValueError,RuntimeError,subprocess.SubprocessError) as exc:
                if task.poll() is None:
                    task.terminate()
                    task.wait(timeout=30)
                record('FORK_HANDOFF_FAILED',reason=str(exc),original_retired=retired)
                return True


def resume_original(args):
    for _ in range(15):
        if not tmux_has(ORIGINAL_SESSION):
            break
        time.sleep(2)
    command = f"bash '{args.release}/queue_level5_locked_track2_bks.sh' '{args.release}' '{args.freeze_sha}' >> '{args.original}/dispatcher.log' 2>&1"
    subprocess.run(['tmux','new-session','-d','-s',ORIGINAL_SESSION,command],check=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ('root','release','original','out','cisc-summary'):
        parser.add_argument('--'+name,type=Path,required=True)
    parser.add_argument('--freeze-sha',required=True)
    parser.add_argument('--worker',action='store_true')
    parser.add_argument('--gpu',type=int,choices=CARDS)
    args = parser.parse_args()
    (worker if args.worker else supervise)(args)


if __name__=='__main__':
    main()
