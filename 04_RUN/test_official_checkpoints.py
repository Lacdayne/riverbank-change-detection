#!/usr/bin/env python3
"""Evaluate trusted saved V3 weights and compare emitted metrics with the registry."""
from __future__ import annotations
import argparse, json, os, subprocess, sys
from pathlib import Path
from fetch_checkpoints import ASSETS, verify_asset
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/'01_FINAL_SOURCE/tools'))
from restore_release_archives import safe_extract
REG=json.loads((ROOT/'01_FINAL_SOURCE/MODEL_REGISTRY_FINAL.json').read_text(encoding='utf-8'))
PERIODS=['overall','2024_2025','2025_2026']


def metric_rows(work, expected):
    rows=[]
    for path in sorted(work.rglob('*.json')):
        for line in path.read_text(encoding='utf-8',errors='replace').splitlines():
            try: row=json.loads(line)
            except ValueError: continue
            if isinstance(row,dict) and all('rb/'+key in row for key in expected):
                rows.append(row)
    if not rows: raise RuntimeError(f'No complete RiverBank metric row found in {work}')
    return {k:float(rows[-1]['rb/'+k]) for k in expected}


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--models',nargs='+',choices=list(REG),default=list(REG))
    p.add_argument('--periods',nargs='+',choices=PERIODS,default=['overall'])
    p.add_argument('--archive-dir',type=Path,default=ROOT/'05_RELEASES')
    p.add_argument('--data-root',type=Path,default=Path(os.environ.get('DATA_ROOT','/kaggle/working/VMD-RiverBank-OpenCD-V3')))
    p.add_argument('--open-cd-dir',type=Path,default=Path(os.environ.get('OPENCD_DIR','/kaggle/working/open-cd-v3')))
    p.add_argument('--output-root',type=Path,default=Path(os.environ.get('TEST_ROOT','/kaggle/working/riverbank_official_checkpoint_tests')))
    p.add_argument('--tolerance',type=float,default=0.001,help='Absolute tolerance for rounded registry metrics; not statistical significance.')
    a=p.parse_args(); data=a.data_root.resolve(); opencd=a.open_cd_dir.resolve(); run=a.output_root.resolve()
    if a.tolerance<0: p.error('Tolerance must be nonnegative')
    if run.exists(): raise FileExistsError(f'Choose a fresh output-root: {run}')
    if not (opencd/'tools/test.py').is_file(): raise FileNotFoundError('Install Open-CD first.')
    subprocess.run([sys.executable,str(ROOT/'03_DATA_PROTOCOL/verify_canonical_dataset.py'),str(data)],check=True)
    for key in a.models: verify_asset(a.archive_dir/ASSETS[key]['filename'],ASSETS[key])
    ids=(data/'splits/test.txt').read_text(encoding='utf-8').splitlines()
    for period in PERIODS[1:]:
        text='\n'.join(x for x in ids if x.startswith('VMD_'+period+'_'))+'\n'
        target=data/'splits'/f'test_{period}.txt'
        if target.exists() and target.read_text(encoding='utf-8')!=text: raise ValueError(f'Conflicting period split: {target}')
        if not target.exists(): target.write_text(text,encoding='utf-8')
    env=os.environ.copy(); env.setdefault('CUDA_VISIBLE_DEVICES','0'); env.update(MPLBACKEND='Agg',QT_QPA_PLATFORM='offscreen',PYTHONPATH=str(opencd)+os.pathsep+env.get('PYTHONPATH',''))
    run.mkdir(parents=True); results=[]
    for key in dict.fromkeys(a.models):
        info=REG[key]; asset=ASSETS[key]; dest=run/'release_extract'/key; dest.mkdir(parents=True)
        safe_extract(a.archive_dir/asset['filename'],dest)
        cfg=dest/asset['config']; ckpt=dest/asset['checkpoint']
        if not cfg.is_file() or not ckpt.is_file(): raise FileNotFoundError(f'Incomplete release: {key}')
        for period in dict.fromkeys(a.periods):
            ann='splits/test.txt' if period=='overall' else f'splits/test_{period}.txt'
            work=run/key/period; work.mkdir(parents=True)
            cmd=[sys.executable,str(opencd/'tools/test.py'),str(cfg),str(ckpt),'--work-dir',str(work),'--cfg-options',f'test_dataloader.dataset.data_root={data}',f'test_dataloader.dataset.ann_file={ann}','test_dataloader.batch_size=1','test_dataloader.num_workers=2']
            print('$',' '.join(cmd),flush=True); subprocess.run(cmd,cwd=opencd,env=env,check=True)
            expected=info['overall_metrics'] if period=='overall' else info['period_metrics'][period]
            measured=metric_rows(work,expected); delta={k:measured[k]-expected[k] for k in expected}
            results.append({'model':key,'period':period,'recorded':expected,'measured':measured,'difference':delta,'within_tolerance':all(abs(v)<=a.tolerance for v in delta.values())})
            (run/'verification.json').write_text(json.dumps({'absolute_tolerance':a.tolerance,'results':results},indent=2),encoding='utf-8')
    if not all(r['within_tolerance'] for r in results): raise SystemExit(f'Metric mismatch: see {run}/verification.json')
    print('[PASS] All requested checkpoint metrics within tolerance:',run/'verification.json')

if __name__=='__main__': main()
