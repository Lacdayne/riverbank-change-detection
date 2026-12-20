#!/usr/bin/env python3
from pathlib import Path
import argparse, json
parser=argparse.ArgumentParser(); parser.add_argument('data_root',nargs='?',default='/kaggle/working/VMD-RiverBank-OpenCD-V3'); args=parser.parse_args()
root=Path(args.data_root); protocol=Path(__file__).resolve().parent; expected=json.loads((protocol/'EXPECTED_DATASET_PROTOCOL.json').read_text())
def ids(p): return [x.strip() for x in p.read_text().splitlines() if x.strip()]
for name,key in [('train.txt','train'),('val.txt','val'),('test.txt','test')]:
    p=root/'splits'/name; assert p.exists(),p; n=len(ids(p)); e=expected['canonical_counts'][key]; print(name,n); assert n==e,(name,n,e)
p=root/'splits'/'train_v3_balanced.txt'; assert p.exists(),p; assert len(ids(p))==1600
for split in ['train','val','test']:
    for folder in ['A','B','label']:
        n=len(list((root/split/folder).glob('*.tif'))); assert n==expected['canonical_counts'][split],(split,folder,n)
print('[PASS] Canonical dataset structure and counts are valid.')
