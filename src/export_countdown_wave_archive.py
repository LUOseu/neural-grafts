"""Export compact BKS Countdown contrastive Base ballots to stdout, read-only."""

import argparse
import hashlib
import json
from pathlib import Path


def export(folder):
    contract=(folder/'contract.json').read_bytes()
    settings=json.loads(contract)
    if (settings['generation']['task']!='countdown' or settings['dev_draws']<20
            or settings['test_draws']<20 or settings['batch']!=16):
        raise ValueError('Expected the original BKS contrastive Countdown archive')
    result={}
    hashes={}
    for panel,n in (('dev',64),('test',256)):
        out=[]
        for start in range(0,n*20,16):
            src=folder/f'ballots/probe_{panel}/{start:06d}.json'
            raw=src.read_bytes()
            hashes[f'{panel}/{src.name}']=hashlib.sha256(raw).hexdigest()
            rows=json.loads(raw)['rows']
            if [(row['member'],row['q']) for row in rows]!=[(i//n,i%n) for i in range(start,start+16)]:
                raise ValueError(f'Archive tickets out of order: {src}')
            out.extend({'q':row['q'],'member':row['member'],'tokens':row['tokens'],'answer':row['answer'],
                  'correct':row['correct'],'certainty':row['self_certainty']} for row in rows)
        result[panel]=out
    result['receipt_sha256']=hashes
    result['contract_sha256']=hashlib.sha256(contract).hexdigest()
    return result


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--source',type=Path,default=Path.home()/'thrift_method_sprint/results/contrastive_countdown')
    args=parser.parse_args()
    print(json.dumps(export(args.source),separators=(',',':')))


if __name__=='__main__':
    main()
