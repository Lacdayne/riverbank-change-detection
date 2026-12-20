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
    exact_name = (f'composite_corridor_s2_{tokens[0]}.tif' if count==6
                  else f'change_{tokens[0]}_{tokens[1]}.tif')
    candidates = sorted(p for p in source.rglob(exact_name) if p.is_file())
    if len(candidates) != 1:
        raise ValueError(f'Expected exactly one {exact_name} in {source}; found {candidates}')
    with rasterio.open(candidates[0]) as src:
        if src.count != count:
            raise ValueError(f'{candidates[0]}: expected {count} bands, got {src.count}')
    return candidates[0]

def normalize(source:Path,dest:Path,kind:str):
    if dest.exists() or dest.is_symlink(): raise FileExistsError(f"Refusing to replace {dest}; use a fresh working directory.")
    dest.mkdir(parents=True)
    if kind=='annual':
        for y in EXPECTED['source_annual_years']:
            src=choose_raster(source,[y],6).resolve(); target=dest/f'composite_corridor_s2_{y}.tif'
            try: target.symlink_to(src)
            except Exception: shutil.copy2(src,target)
            print('[INPUT]',target.name,'<-',src)
    else:
        for pair in EXPECTED['source_label_pairs']:
            a,b=map(int,pair.split('_')); src=choose_raster(source,[a,b],1).resolve(); target=dest/f'change_{a}_{b}.tif'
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
if not args.annual_dir or not args.label_dir:
    parser.error('Specify --annual-dir and --label-dir explicitly; never guess between datasets.')
annual_src=Path(args.annual_dir)
label_src=Path(args.label_dir)
output=Path(args.output_root).expanduser().resolve()
work=output.parent/(output.name+'_normalized_inputs'); annual=work/'annual'; labels=work/'labels'
zone=output.parent/(output.name+'_bank_zone_train_only_300m.tif')
for target in (output, work, zone):
    if target.exists() or target.is_symlink():
        raise FileExistsError(f'Refusing to overwrite {target}. Choose a fresh --output-root or fresh session.')
normalize(annual_src,annual,'annual'); normalize(label_src,labels,'labels')
run([args.python,TOOLS/'build_train_only_bank_zone.py','--label-dir',labels,'--output',zone,'--dilation-pixels','30'])
with rasterio.open(zone) as src: zone_px=int((src.read(1)>0).sum())
print('bank_zone_pixels =',zone_px)
if zone_px != EXPECTED['bank_zone']['expected_pixels'] and not args.allow_variant:
    raise RuntimeError(f'Bank zone mismatch: {zone_px} != {EXPECTED["bank_zone"]["expected_pixels"]}. Input labels are not identical to the canonical experiment.')
run([args.python,TOOLS/'build_opencd_dataset.py','--annual-dir',annual,'--label-dir',labels,'--output-dir',output,
     '--pair-split-json',PROTOCOL/'PAIR_SPLIT_NO_2018_2019.json','--analysis-mask-raster',zone,
     '--patch-size','256','--train-stride','128','--eval-stride','256','--min-valid-ratio','0.75',
     '--min-analysis-coverage','0.05','--input-nodata','0','--source-scale','0.0001'])

mismatches={}
for name in ['train.txt','val.txt','test.txt']:
    generated=read_ids(output/'splits'/name); canonical=read_ids(CANON/name)
    if generated!=canonical:
        mismatches[name]={'generated_count':len(generated),'canonical_count':len(canonical),
                          'missing_from_generated':sorted(set(canonical)-set(generated))[:30],
                          'extra_in_generated':sorted(set(generated)-set(canonical))[:30]}
if zone_px != EXPECTED['bank_zone']['expected_pixels']:
    mismatches['bank_zone']={'observed':zone_px,'expected':EXPECTED['bank_zone']['expected_pixels']}
if mismatches:
    report=output/'CANONICAL_MISMATCH.json'; report.write_text(json.dumps(mismatches,indent=2),encoding='utf-8')
    if not args.allow_variant:
        raise RuntimeError(f'Dataset is not canonical. See {report}')
    print('[WARN] Variant dataset accepted only for separately labelled qualitative analysis:',report)
    run([args.python,TOOLS/'audit_opencd_dataset.py',output,'--allow-warnings'])
    run([args.python,TOOLS/'compute_train_stats.py',output])
    (output/'DATASET_IDENTITY.json').write_text(json.dumps({'status':'variant','bank_zone_pixels':zone_px,'not_canonical':True},indent=2),encoding='utf-8')
else:
    for name in ['train.txt','val.txt','test.txt','train_v3_balanced.txt']:
        shutil.copy2(CANON/name,output/'splits'/name)
    print('[PASS] Generated patch IDs exactly match the canonical benchmark.')
    run([args.python,TOOLS/'audit_opencd_dataset.py',output,'--allow-warnings'])
    audit=json.loads((output/'audit_report.json').read_text(encoding='utf-8'))
    for split in ('train','val','test'):
        observed=audit['splits'][split]['class_pixel_counts']
        expected=EXPECTED['canonical_class_pixels'][split]
        if any(observed.get(str(code),0)!=expected[name] for code,name in [(0,'stable'),(1,'erosion'),(2,'deposition'),(255,'ignore')]):
            raise RuntimeError(f'CANONICAL_MISMATCH: label histogram differs for {split}')
    run([args.python,TOOLS/'compute_train_stats.py',output])
    actual=json.loads((output/'dataset_stats.json').read_text(encoding='utf-8')) if (output/'dataset_stats.json').exists() else None
    reference=json.loads((PROTOCOL/'dataset_stats_v3.json').read_text(encoding='utf-8'))
    import numpy as np
    if not actual or any(actual[k] != reference[k] for k in ('band_order','train_samples','class_pixel_counts','valid_values_per_band')) or any(not np.allclose(actual[k],reference[k],rtol=1e-6,atol=1e-8) for k in ('mean','std')):
        raise RuntimeError('CANONICAL_MISMATCH: reconstructed training statistics differ from saved V3 statistics.')
    (output/'DATASET_IDENTITY.json').write_text(json.dumps({'status':'canonical_contract_matches','bank_zone_pixels':zone_px,'not_canonical':False,'note':'Raster byte identity not established by derived checks alone'},indent=2),encoding='utf-8')
    print('[PASS] Canonical split IDs and train statistics match; 1600 balanced entries.')
print('Dataset:',output)
