#!/usr/bin/env python3
"""Export actual recorded validation curves and audit registry/log agreement."""
from pathlib import Path
import argparse, csv, json, sys, zipfile
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
ROOT=Path(__file__).resolve().parents[2]
sys.path.insert(0,str(ROOT/'04_RUN'))
from fetch_checkpoints import ASSETS,verify_asset
REG=json.loads((ROOT/'01_FINAL_SOURCE/MODEL_REGISTRY_FINAL.json').read_text())

def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--archive-dir',type=Path,default=ROOT/'05_RELEASES');p.add_argument('--output',type=Path,default=ROOT/'results');p.add_argument('--overwrite',action='store_true');a=p.parse_args()
    table=a.output/'tables/validation_curves.csv'; figpath=a.output/'figures/06_validation_curves.png'; auditpath=a.output/'log_crosscheck.json'
    for f in [table,figpath,auditpath]:
        if f.exists() and not a.overwrite: raise FileExistsError(f)
        f.parent.mkdir(parents=True,exist_ok=True)
    allrows=[]; report={}; fig,ax=plt.subplots(figsize=(11,6))
    for k,info in REG.items():
        asset=ASSETS[k];path=verify_asset(a.archive_dir/asset['filename'],asset)
        with zipfile.ZipFile(path) as z:
            names=[n for n in z.namelist() if n.endswith('/scalars.json')];assert len(names)==1,names
            records=[json.loads(l) for l in z.read(names[0]).decode().splitlines() if l.strip()]
            vals=[r for r in records if 'rb/Score_selection' in r]; vals.sort(key=lambda r:r['step']); assert [r['step'] for r in vals]==list(range(1,101))
            best=max(vals,key=lambda r:r['rb/Score_selection']); assert best['step']==info['best_epoch']
            for r in vals: allrows.append({'Model':info['display_name'],'epoch':r['step'],**{key:r['rb/'+key] for key in ['F1_change','F1_erosion','F1_deposition','F1_directional_hmean','Score_selection']}})
            ax.plot([r['step'] for r in vals],[r['rb/Score_selection'] for r in vals],label=info['display_name']);ax.scatter(best['step'],best['rb/Score_selection'],s=22)
            out={'validation_epochs':len(vals),'best_validation_epoch':best['step'],'best_validation_selection_score':best['rb/Score_selection'],'test_log_checks':{}}
            for period,suffix in [('overall','_test/'),('2024_2025','_test_2024_2025/'),('2025_2026','_test_2025_2026/')]:
                hits=[n for n in z.namelist() if suffix in n and '/vis_data/' not in n and n.endswith('.json')]
                if not hits:out['test_log_checks'][period]={'status':'not_in_supplied_archive'};continue
                expected=info['overall_metrics'] if period=='overall' else info['period_metrics'][period]
                row=json.loads(z.read(hits[0])); diff=max(abs(row['rb/'+key]-v) for key,v in expected.items());assert diff<=0.000051,(k,period,diff)
                out['test_log_checks'][period]={'status':'matches_registry_rounding','max_absolute_difference':diff}
            report[k]=out
    ax.set(xlabel='Epoch',ylabel='Validation selection score',title='V3 validation curves from saved training logs',xlim=(1,100),ylim=(0,1));ax.grid(alpha=.2);ax.legend(ncol=2,loc='lower right');fig.tight_layout();fig.savefig(figpath,dpi=240);plt.close(fig)
    with table.open('w',newline='',encoding='utf-8') as f:w=csv.DictWriter(f,fieldnames=list(allrows[0]));w.writeheader();w.writerows(allrows)
    auditpath.write_text(json.dumps(report,indent=2),encoding='utf-8');print('[PASS] Exported',len(allrows),'recorded validation epochs. No new training or inference.')

if __name__=='__main__':main()
