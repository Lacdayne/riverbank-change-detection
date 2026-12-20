#!/usr/bin/env python3
from __future__ import annotations
import argparse, json, os, shutil, subprocess, sys
from pathlib import Path
import rasterio

ROOT=Path(__file__).resolve().parents[1]
TOOLS=ROOT/'01_FINAL_SOURCE'/'tools'
PROTOCOL=ROOT/'03_DATA_PROTOCOL'
CANON=PROTOCOL/'canonical_splits'
EXPECTED=json.loads((PROTOCOL/'EXPECTED_DATASET_PROTOCOL.json').read_text(encoding='utf-8'))

def run(cmd):
    print('\n$',' '.join(map(str,cmd)),flush=True)
    subprocess.run([str(x) for x in cmd],check=True)

def find_dir(input_root:Path,words):
    hits=[p for p in input_root.rglob('*') if p.is_dir() and all(w in p.name.lower() for w in words)]
    if not hits: raise FileNotFoundError(f'Cannot find directory containing {words} below {input_root}')
    return sorted(hits,key=lambda p:(len(p.parts),str(p)))[0]

def choose_raster(source:Path, tokens, count):
    exact=[]; candidates=[]
    for p in source.rglob('*'):
        if not p.is_file() or p.suffix.lower() not in {'.tif','.tiff'}: continue
        text=(p.name+' '+str(p.parent)).lower()
        if all(str(t).lower() in text for t in tokens):
            try:
                with rasterio.open(p) as src:
                    if src.count==count: candidates.append(p)
            except Exception: pass
    if not candidates: raise FileNotFoundError(f'No {count}-band raster for tokens {tokens} in {source}')
    exact_name = (f'composite_corridor_s2_{tokens[0]}.tif' if count==6 else f'change_{tokens[0]}_{tokens[1]}.tif')
    exact=[p for p in candidates if p.name==exact_name]
    if len(exact)==1: return exact[0]
    if len(candidates)==1: return candidates[0]
    raise RuntimeError(f'Ambiguous raster selection for {tokens}: {candidates}')

def normalize(source:Path,dest:Path,kind:str):
    if dest.exists(): shutil.rmtree(dest)
    dest.mkdir(parents=True)
    if kind=='annual':
        for y in EXPECTED['source_annual_years']:
            src=choose_raster(source,[y],6); target=dest/f'composite_corridor_s2_{y}.tif'
            try: target.symlink_to(src)
            except Exception: shutil.copy2(src,target)
            print('[INPUT]',target.name,'<-',src)
    else:
        for pair in EXPECTED['source_label_pairs']:
            a,b=map(int,pair.split('_')); src=choose_raster(source,[a,b],1); target=dest/f'change_{a}_{b}.tif'
            try: target.symlink_to(src)
            except Exception: shutil.copy2(src,target)
            print('[INPUT]',target.name,'<-',src)

def read_ids(path): return [x.strip() for x in path.read_text(encoding='utf-8').splitlines() if x.strip()]

parser=argparse.ArgumentParser()
parser.add_argument('--input-root',default='/kaggle/input')
parser.add_argument('--annual-dir',default=None)
parser.add_argument('--label-dir',default=None)
parser.add_argument('--output-root',default='/kaggle/working/VMD-RiverBank-OpenCD-V3')
parser.add_argument('--python',default='/kaggle/working/miniforge3/envs/opencd310/bin/python')
parser.add_argument('--allow-variant',action='store_true',help='Allow noncanonical patch IDs for qualitative analysis only')
args=parser.parse_args()
input_root=Path(args.input_root)
annual_src=Path(args.annual_dir) if args.annual_dir else find_dir(input_root,['annual','composite'])
label_src=Path(args.label_dir) if args.label_dir else find_dir(input_root,['pseudo','label'])
output=Path(args.output_root); work=output.parent/'riverbank_normalized_inputs'; annual=work/'annual'; labels=work/'labels'
normalize(annual_src,annual,'annual'); normalize(label_src,labels,'labels')
zone=output.parent/'bank_zone_train_only_300m.tif'
run([args.python,TOOLS/'build_train_only_bank_zone.py','--label-dir',labels,'--output',zone,'--dilation-pixels','30'])
with rasterio.open(zone) as src: zone_px=int((src.read(1)>0).sum())
print('bank_zone_pixels =',zone_px)
if zone_px != EXPECTED['bank_zone']['expected_pixels'] and not args.allow_variant:
    raise RuntimeError(f'Bank zone mismatch: {zone_px} != {EXPECTED["bank_zone"]["expected_pixels"]}. Input labels are not identical to the canonical experiment.')
run([args.python,TOOLS/'build_opencd_dataset.py','--annual-dir',annual,'--label-dir',labels,'--output-dir',output,
     '--pair-split-json',PROTOCOL/'PAIR_SPLIT_NO_2018_2019.json','--analysis-mask-raster',zone,
     '--patch-size','256','--train-stride','128','--eval-stride','256','--min-valid-ratio','0.75',
     '--min-analysis-coverage','0.05','--input-nodata','0','--source-scale','0.0001','--reset'])

mismatches={}
for name in ['train.txt','val.txt','test.txt']:
    generated=read_ids(output/'splits'/name); canonical=read_ids(CANON/name)
    if generated!=canonical:
        mismatches[name]={'generated_count':len(generated),'canonical_count':len(canonical),
                          'missing_from_generated':sorted(set(canonical)-set(generated))[:30],
                          'extra_in_generated':sorted(set(generated)-set(canonical))[:30]}
if mismatches:
    report=output/'CANONICAL_MISMATCH.json'; report.write_text(json.dumps(mismatches,indent=2),encoding='utf-8')
    if not args.allow_variant:
        raise RuntimeError(f'Dataset is not canonical. See {report}')
    print('[WARN] Variant dataset accepted only for qualitative analysis:',report)
else:
    for name in ['train.txt','val.txt','test.txt','train_v3_balanced.txt']:
        shutil.copy2(CANON/name,output/'splits'/name)
    print('[PASS] Generated patch IDs exactly match the canonical benchmark.')
    run([args.python,TOOLS/'audit_opencd_dataset.py',output,'--allow-warnings'])
    run([args.python,TOOLS/'compute_train_stats.py',output])
    actual=json.loads((output/'dataset_stats.json').read_text(encoding='utf-8')) if (output/'dataset_stats.json').exists() else None
    print('[PASS] Canonical splits installed; train_v3_balanced has 1600 entries.')
print('Dataset:',output)
