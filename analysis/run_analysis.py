"""Run recovered analysis with a fresh output and explicitly identified dataset."""
import argparse, json, os, subprocess, sys
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1]
sys.path[:0]=[str(ROOT/'04_RUN'),str(ROOT/'01_FINAL_SOURCE/tools'),str(ROOT/'03_DATA_PROTOCOL')]
from fetch_checkpoints import ASSETS,verify_asset
from restore_release_archives import safe_extract
from verify_canonical_dataset import verify
def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--kind',choices=['comparison','snunet','efficiency'],required=True)
    p.add_argument('--data-root',type=Path,required=True)
    p.add_argument('--open-cd-dir',type=Path,default=Path('/kaggle/working/open-cd-v3'))
    p.add_argument('--archive-dir',type=Path,default=ROOT/'05_RELEASES')
    p.add_argument('--output',type=Path,required=True)
    p.add_argument('--allow-variant',action='store_true',help='Label as a new evaluation, not historical V3')
    a=p.parse_args(); data=a.data_root.resolve(); open_cd=a.open_cd_dir.resolve(); out=a.output.resolve()
    if out.exists():raise FileExistsError(out)
    if not a.allow_variant:verify(data,ROOT/'03_DATA_PROTOCOL/canonical_splits')
    elif not (data/'DATASET_IDENTITY.json').is_file():raise ValueError('Variant requires dataset identity record')
    if a.kind=='comparison':
        ids=(data/'splits/test.txt').read_text().splitlines()
        for period in ('2024_2025','2025_2026'):
            target=data/'splits'/f'test_{period}.txt'
            value='\n'.join(x for x in ids if x.startswith(f'VMD_{period}_'))+'\n'
            if not value.strip():raise ValueError(f'No test patches: {period}')
            if target.exists() and target.read_text()!=value:raise ValueError(f'Conflicting {target}')
            if not target.exists():target.write_text(value)
    out.mkdir(parents=True)
    assets=out/'trusted_release_extract';assets.mkdir()
    for key in (['snunet'] if a.kind=='snunet' else ASSETS):
        item=ASSETS[key]; archive=verify_asset(a.archive_dir/item['filename'],item)
        dest=assets/archive.stem;dest.mkdir()
        safe_extract(archive,dest)
    script={'comparison':'export_all_models_sequential.py','snunet':'analyze_snunet_publication.py','efficiency':'analyze_all_models_efficiency.py'}[a.kind]
    env=os.environ.copy()
    env.update(RB_RELEASE_ROOT=str(assets),RB_DATA_ROOT=str(data),RB_OUTPUT_ROOT=str(out/'results'),RB_OPENCD_DIR=str(open_cd),
               PYTHONPATH=os.pathsep.join([str(open_cd),str(ROOT/'demo'),env.get('PYTHONPATH','')]),MPLBACKEND='Agg',QT_QPA_PLATFORM='offscreen')
    (out/'PROVENANCE.json').write_text(json.dumps({'kind':a.kind,'data_root':str(data),'variant':a.allow_variant,'status':'started','note':'Do not mix variant metrics with recorded canonical V3 metrics.'},indent=2))
    subprocess.run([sys.executable,str(ROOT/'analysis'/script)],cwd=open_cd,env=env,check=True)
    meta=json.loads((out/'PROVENANCE.json').read_text());meta['status']='completed';(out/'PROVENANCE.json').write_text(json.dumps(meta,indent=2))
if __name__=='__main__':main()
