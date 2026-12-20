"""Synthetic integration test for V3 bank-zone, builder, audit and stats."""
import json,subprocess,sys,tempfile,unittest
from pathlib import Path
import numpy as np
import rasterio
from rasterio.transform import from_origin
ROOT=Path(__file__).resolve().parents[1];TOOLS=ROOT/'01_FINAL_SOURCE/tools'

class DatasetPipelineTest(unittest.TestCase):
    def test_synthetic_pipeline(self):
        with tempfile.TemporaryDirectory() as tmp:
            t=Path(tmp);annual=t/'annual';labels=t/'labels';out=t/'dataset';annual.mkdir();labels.mkdir()
            profile=dict(driver='GTiff',height=96,width=96,crs='EPSG:32648',transform=from_origin(500000,1200000,10,10))
            for year in range(2019,2027):
                rng=np.random.default_rng(year);img=rng.integers(200,3500,(6,96,96)).astype('float32');img[:,0,0]=0
                with rasterio.open(annual/f'composite_corridor_s2_{year}.tif','w',**profile,count=6,dtype='float32',nodata=0) as f:f.write(img)
            for y in range(2019,2026):
                mask=np.zeros((96,96),dtype=np.uint8);mask[:,:20]=1;mask[20:45,20:30]=2;mask[55:75,15:25]=3;mask[0,0]=255
                with rasterio.open(labels/f'change_{y}_{y+1}.tif','w',**profile,count=1,dtype='uint8',nodata=255) as f:f.write(mask,1)
            def run(name,*args):
                p=subprocess.run([sys.executable,str(TOOLS/name),*map(str,args)],capture_output=True,text=True)
                self.assertEqual(p.returncode,0,p.stdout+'\n'+p.stderr)
            zone=t/'bank.tif'
            run('build_train_only_bank_zone.py','--label-dir',labels,'--output',zone,'--dilation-pixels','30')
            run('build_opencd_dataset.py','--annual-dir',annual,'--label-dir',labels,'--output-dir',out,'--pair-split-json',ROOT/'03_DATA_PROTOCOL/PAIR_SPLIT_NO_2018_2019.json','--analysis-mask-raster',zone,'--patch-size','32','--train-stride','32','--eval-stride','32','--min-valid-ratio','.75','--min-analysis-coverage','.05','--input-nodata','0','--source-scale','.0001')
            run('audit_opencd_dataset.py',out,'--allow-warnings');run('compute_train_stats.py',out)
            audit=json.loads((out/'audit_report.json').read_text());stats=json.loads((out/'dataset_stats.json').read_text());manifest=json.loads((out/'manifest.json').read_text())
            self.assertIn(audit['status'],{'PASS','PASS_WITH_WARNINGS'});self.assertEqual(len(stats['mean']),5);self.assertTrue(all(v>0 for v in stats['std']))
            self.assertEqual(manifest['calendar_years_by_split'],{'train':[2019,2020,2021],'val':[2022,2023],'test':[2024,2025,2026]})
            self.assertTrue(all(audit['splits'][x]['samples']>0 for x in ['train','val','test']))
            # Check actual derived arrays; no synthetic results are published as benchmark evidence.
            for p in (out/'train/A').glob('*.tif'):
                with rasterio.open(p) as f:self.assertEqual(f.count,5);self.assertEqual(f.descriptions,('Green','Red','NIR','SWIR1','SWIR2'))
                break

if __name__=='__main__':unittest.main()
