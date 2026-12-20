"""Lightweight tests; no Open-CD, GPU, model weights or original rasters needed."""
from pathlib import Path
import ast, json, csv, hashlib, sys, tempfile, unittest, zipfile
from collections import Counter
import numpy as np
import rasterio
from rasterio.transform import from_origin
ROOT=Path(__file__).resolve().parents[1]
for path in [ROOT/'04_RUN',ROOT/'03_DATA_PROTOCOL',ROOT/'01_FINAL_SOURCE/tools',ROOT/'demo']:
    sys.path.insert(0,str(path))
from fetch_checkpoints import verify_asset,ASSETS
from restore_release_archives import safe_extract
from verify_canonical_dataset import verify,ids
from inference import read_pair,false_color_pair,color_mask,overlay,save_preview,sample_ids
from test_official_checkpoints import metric_rows
REG=json.loads((ROOT/'01_FINAL_SOURCE/MODEL_REGISTRY_FINAL.json').read_text())
CANON=ROOT/'03_DATA_PROTOCOL/canonical_splits'


class PackageTests(unittest.TestCase):
    def test_python_310_syntax(self):
        for p in ROOT.rglob('*.py'):
            ast.parse(p.read_text(encoding='utf-8'),filename=str(p),feature_version=(3,10))

    def test_frozen_model_registry(self):
        self.assertEqual(len(REG),6)
        self.assertEqual(set(ASSETS),set(REG))
        for k,v in REG.items():
            cfg=ROOT/'01_FINAL_SOURCE'/v['config']
            self.assertTrue(cfg.is_file())
            self.assertEqual(ASSETS[k]['checkpoint'],f"best_rb_Score_selection_epoch_{v['best_epoch']}.pth")
            self.assertEqual(v['seed'],42)
            for m in [v['overall_metrics'],*v['period_metrics'].values()]:
                self.assertAlmostEqual(m['Score_selection'],.5*m['F1_change']+.5*m['F1_directional_hmean'],places=3)

    def test_temporal_split(self):
        splits={n:ids(CANON/(n+'.txt')) for n in ('train','val','test')}
        self.assertEqual([len(splits[x]) for x in splits],[1050,134,268])
        years={n:{y for patch in v for y in patch.split('_')[1:3]} for n,v in splits.items()}
        self.assertEqual(years,{'train':{'2019','2020','2021'},'val':{'2022','2023'},'test':{'2024','2025','2026'}})
        for i,j in [('train','val'),('train','test'),('val','test')]:self.assertFalse(years[i]&years[j])
        bal=ids(CANON/'train_v3_balanced.txt');self.assertEqual(len(bal),1600);self.assertEqual(len(set(bal)),756);self.assertTrue(set(bal)<=set(splits['train']))

    def test_recorded_tables_and_log_checks(self):
        with (ROOT/'results/tables/benchmark_overall.csv').open(encoding='utf-8-sig') as f: rows=list(csv.DictReader(f))
        self.assertEqual(len(rows),6)
        for r in rows:
            for k,v in REG[r['Model_key']]['overall_metrics'].items():self.assertEqual(float(r[k]),v)
        with (ROOT/'results/tables/benchmark_by_period.csv').open(encoding='utf-8-sig') as f: rows=list(csv.DictReader(f))
        self.assertEqual(len(rows),12)
        for r in rows:
            for k,v in REG[r['Model_key']]['period_metrics'][r['Period'].replace('-','_')].items():self.assertEqual(float(r[k]),v)
        with (ROOT/'results/tables/validation_curves.csv').open() as f: rows=list(csv.DictReader(f))
        self.assertEqual(len(rows),600)
        checks=json.loads((ROOT/'results/log_crosscheck.json').read_text())
        self.assertEqual(sum(x['status']=='matches_registry_rounding' for m in checks.values() for x in m['test_log_checks'].values()),15)
        self.assertTrue(all(x['status']=='not_in_supplied_archive' for x in checks['bit']['test_log_checks'].values()))

    def test_checksum_rejects_changed_bytes(self):
        with tempfile.TemporaryDirectory() as d:
            p=Path(d)/'model.zip';p.write_bytes(b'abc');info={'size':3,'sha256':hashlib.sha256(b'abc').hexdigest()}
            self.assertEqual(verify_asset(p,info),p);p.write_bytes(b'bad')
            with self.assertRaises(ValueError):verify_asset(p,info)

    def test_zip_extraction_rejects_traversal(self):
        with tempfile.TemporaryDirectory() as d:
            p=Path(d)/'archive.zip';dest=Path(d)/'out';dest.mkdir()
            with zipfile.ZipFile(p,'w') as z:z.writestr('../escape.txt','bad')
            with self.assertRaises(ValueError):safe_extract(p,dest)
            self.assertFalse((Path(d)/'escape.txt').exists())
            with zipfile.ZipFile(p,'w') as z:z.writestr('valid.txt','ok')
            self.assertEqual(safe_extract(p,dest),1);self.assertEqual((dest/'valid.txt').read_text(),'ok')

    def test_verify_rejects_wrong_ids_even_same_count(self):
        with tempfile.TemporaryDirectory() as d:
            root=Path(d)/'dataset';canon=Path(d)/'canon';canon.mkdir();(root/'splits').mkdir(parents=True)
            for n,content in [('train','a\n'),('val','b\n'),('test','c\n'),('train_v3_balanced','a\na\n')]:
                (canon/(n+'.txt')).write_text(content);(root/'splits'/(n+'.txt')).write_text(content)
                if n!='train_v3_balanced':
                    for sub in ['A','B','label']:
                        folder=root/n/sub;folder.mkdir(parents=True);(folder/(content.strip()+'.tif')).touch()
            verify(root,canon);(root/'splits/test.txt').write_text('d\n')
            with self.assertRaises(ValueError):verify(root,canon)

    def test_raster_preview_synthetic(self):
        # Synthetic raster data are test fixtures only, never model predictions.
        with tempfile.TemporaryDirectory() as d:
            root=Path(d);rng=np.random.default_rng(42);a=rng.uniform(.01,.4,(5,256,256)).astype('float32');b=a.copy();a[:,0,0]=-9999
            profile=dict(driver='GTiff',width=256,height=256,count=5,dtype='float32',crs='EPSG:32648',transform=from_origin(500000,1000000,10,10),nodata=-9999)
            for name,x in [('a',a),('b',b)]:
                with rasterio.open(root/(name+'.tif'),'w',**profile) as f:
                    f.write(x)
                    for i,n in enumerate(('Green','Red','NIR','SWIR1','SWIR2'),1):f.set_band_description(i,n)
            aa,bb,valid=read_pair(root/'a.tif',root/'b.tif');self.assertFalse(valid[0,0]);self.assertTrue(valid[1,1])
            va,vb=false_color_pair(aa,bb,valid);self.assertEqual(va.shape,(256,256,3));self.assertTrue(np.isfinite(va).all());np.testing.assert_allclose(va[valid],vb[valid]);
            mask=np.zeros((256,256),np.uint8);mask[0,0]=255;mask[2:4,2:4]=1;mask[4:6,4:6]=2
            self.assertEqual(tuple(color_mask(mask)[0,0]),(255,255,255));self.assertEqual(overlay(vb,mask).shape,vb.shape)
            result={'patch_id':'synthetic_fixture','a':va,'b':vb,'label':mask,'pred':mask,'overlay':overlay(vb,mask)}
            self.assertTrue(save_preview(result,root/'out').is_file())
            with self.assertRaises(FileExistsError):save_preview(result,root/'out')

    def test_metric_parser(self):
        with tempfile.TemporaryDirectory() as d:
            p=Path(d)/'test.json';p.write_text(json.dumps({'rb/F1_change':.7931})+'\n')
            self.assertEqual(metric_rows(Path(d),{'F1_change':.7931}),{'F1_change':.7931})
            with self.assertRaises(RuntimeError):metric_rows(Path(d),{'F1_erosion':.8183})

if __name__=='__main__':unittest.main()
