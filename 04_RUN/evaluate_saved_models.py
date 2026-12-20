"""Evaluate original saved weights on an explicitly identified prepared dataset.

This is a NEW evaluation. It never overwrites historical benchmark metrics.
V3 and V5 comparisons use exactly the same test data; per-checkpoint normalization
remains in the frozen configs. Refined evaluation compares two checkpoints.
Only trusted original release archives with matching SHA-256 are loaded.
"""
from pathlib import Path
import argparse, hashlib, json, os, shutil, subprocess, sys
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/'01_FINAL_SOURCE/tools'))
from restore_release_archives import safe_extract
from fetch_checkpoints import ASSETS,verify_asset
from test_official_checkpoints import metric_rows
EXTRA=json.loads((ROOT/'05_RELEASES/all_assets_sha256.json').read_text())
REG=json.loads((ROOT/'01_FINAL_SOURCE/MODEL_REGISTRY_FINAL.json').read_text())
METRICS=('F1_change','F1_erosion','F1_deposition','F1_directional_hmean','Score_selection')
V5='RIVERBANK_SNUNET_BEST_V5_FINAL_PACKAGE.zip'
REFINED='SNUNET_REFINED_EXPERIMENT_RESULTS.zip'

def extract_extra(name, archive_dir, out):
    archive=verify_asset(archive_dir/name,EXTRA[name])
    dest=out/name.removesuffix('.zip');dest.mkdir()
    safe_extract(archive,dest)
    return dest,dest/EXTRA[name]['checkpoint_path']

def install_v5_model(open_cd):
    """The six base overlay files are unchanged; add one original V5 module."""
    source=ROOT/'experiments/snunet_v5/01_MODEL_AND_CONFIG/riverbank_opencd'
    dest=open_cd/'riverbank_opencd'
    if not dest.is_dir():raise FileNotFoundError(dest)
    for p in source.glob('*.py'):
        q=dest/p.name
        if p.name=='riverbank_snunet_best.py':
            if q.exists() and q.read_bytes()!=p.read_bytes():raise ValueError(f'Existing conflicting V5 module: {q}')
            if not q.exists():shutil.copy2(p,q)
        elif not q.is_file() or q.read_bytes()!=p.read_bytes():
            raise ValueError(f'Base overlay differs from saved V5 dependency: {q}')

def test_identity(data):
    ids=(data/'splits/test.txt').read_text().splitlines()
    if not ids or len(ids)!=len(set(ids)):raise ValueError("Missing/duplicate test patch IDs")
    h=hashlib.sha256()
    for sid in ids:
        if Path(sid).name!=sid or not sid.startswith('VMD_') or '/' in sid or '\\' in sid:raise ValueError(f'Bad patch ID: {sid}')
        for sub in ('A','B','label'):
            path=data/'test'/sub/(sid+'.tif')
            if not path.is_file():raise FileNotFoundError(path)
            h.update((sub+'/'+path.name+'\n').encode())
            with path.open('rb') as f:
                for chunk in iter(lambda:f.read(1024*1024),b''):h.update(chunk)
    return ids,h.hexdigest()

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--experiment',choices=['v3','v3-v5','refined'],required=True)
    p.add_argument('--models',nargs='+',choices=list(ASSETS),default=['snunet'])
    p.add_argument('--data-root',type=Path,required=True)
    p.add_argument('--open-cd-dir',type=Path,default=Path('/kaggle/working/open-cd-v3'))
    p.add_argument('--archive-dir',type=Path,default=ROOT/'05_RELEASES')
    p.add_argument('--output',type=Path,required=True)
    a=p.parse_args();data=a.data_root.resolve();opencd=a.open_cd_dir.resolve();out=a.output.resolve()
    if out.exists():raise FileExistsError(out)
    if not (data/'DATASET_IDENTITY.json').is_file():raise ValueError('Prepare data with the repository wrapper and retain DATASET_IDENTITY.json.')
    if not (opencd/'tools/test.py').is_file():raise FileNotFoundError('Install Open-CD first.')
    ids,digest=test_identity(data)
    meta=json.loads((data/'DATASET_IDENTITY.json').read_text())
    if meta.get('status')=='three_sample_demo_variant':raise ValueError('Three examples are for qualitative inference only.')
    out.mkdir(parents=True); extracts=out/'trusted_assets';extracts.mkdir()
    jobs=[]
    for key in (dict.fromkeys(a.models) if a.experiment=='v3' else ['snunet']):
        info=ASSETS[key];arc=verify_asset(a.archive_dir/info['filename'],info);dest=extracts/arc.stem;dest.mkdir()
        safe_extract(arc,dest)
        config=dest/info['config']
        if a.experiment=='refined':
            config=ROOT/'experiments/refined_dataset/snunet_official_on_refined.py'
        jobs.append((key+'_epoch_'+str(REG[key]['best_epoch']),config,dest/info['checkpoint']))
    if a.experiment=='v3-v5':
        dest,weight=extract_extra(V5,a.archive_dir,extracts);install_v5_model(opencd)
        jobs.append(('snunet_v5_epoch_91',dest/'01_MODEL_AND_CONFIG/riverbank_snunet_best_v5.py',weight))
    elif a.experiment=='refined':
        dest,weight=extract_extra(REFINED,a.archive_dir,extracts)
        jobs.append(('snunet_refined_epoch_84',dest/'snunet_refined_train.py',weight))
    report={'status':'started','experiment':a.experiment,'test_count':len(ids),'test_bytes_sha256':digest,
            'dataset_identity':meta,'results':[],'note':'New inference on supplied data. No claim of reproducing historical V3 unless the canonical contract separately matches.'}
    rp=out/'evaluation.json'
    rp.write_text(json.dumps(report,indent=2))
    env=os.environ.copy();env.update(PYTHONPATH=str(opencd)+os.pathsep+env.get('PYTHONPATH',''),MPLBACKEND='Agg',QT_QPA_PLATFORM='offscreen')
    for name,cfg,ckpt in jobs:
        work=out/name
        command=[sys.executable,str(opencd/'tools/test.py'),str(cfg),str(ckpt),'--work-dir',str(work),'--cfg-options',
                  f'test_dataloader.dataset.data_root={data}','test_dataloader.dataset.ann_file=splits/test.txt',
                  'test_dataloader.batch_size=1','test_dataloader.num_workers=2']
        print('$',' '.join(command),flush=True)
        subprocess.run(command,cwd=opencd,env=env,check=True)
        measured=metric_rows(work,METRICS)
        report['results'].append({'model':name,'metrics':measured,'test_bytes_sha256':digest})
        rp.write_text(json.dumps(report,indent=2))
    if test_identity(data)[1]!=digest:raise RuntimeError('Test input changed during evaluation.')
    report['status']='completed';rp.write_text(json.dumps(report,indent=2))
    print('[PASS] New evaluation:',rp)

if __name__=='__main__':main()
