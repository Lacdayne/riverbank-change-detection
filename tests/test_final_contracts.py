import ast, hashlib, importlib.util, json, sys, tempfile, unittest
from pathlib import Path
from typing import Dict,List
import numpy as np
import rasterio
ROOT=Path(__file__).resolve().parents[1]
sys.path[:0]=[str(ROOT/'03_DATA_PROTOCOL'),str(ROOT/'01_FINAL_SOURCE/tools'),str(ROOT/'04_RUN')]
from audit_raw_dataset import exact
from verify_canonical_dataset import verify
from build_opencd_dataset import remap_label,validate_calendar_year_disjoint
from evaluate_saved_models import test_identity

class FinalContractTests(unittest.TestCase):
    def test_frozen_source_hashes(self):
        frozen=json.loads((ROOT/'docs/frozen_source_sha256.json').read_text())
        self.assertGreaterEqual(len(frozen),12)
        for rel,digest in frozen.items():
            self.assertEqual(hashlib.sha256((ROOT/rel).read_bytes()).hexdigest(),digest,rel)
    def test_exact_year_no_parent_substring(self):
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp)/'annual_composites_2019_2026';root.mkdir()
            (root/'composite_corridor_s2_2021.tif').touch()
            with self.assertRaises(ValueError):exact(root,'composite_corridor_s2_2019.tif')
            p=root/'composite_corridor_s2_2019.tif';p.touch()
            self.assertEqual(exact(root,p.name),p)
            nested=root/'duplicate';nested.mkdir();(nested/p.name).touch()
            with self.assertRaises(ValueError):exact(root,p.name)
    def test_raw_label_mapping(self):
        raw=np.array([[0,1,2,3,255,9]],dtype=np.uint8)
        np.testing.assert_array_equal(remap_label(raw,255),[[0,0,1,2,255,255]])
    def test_calendar_leakage_rejected(self):
        with self.assertRaises(ValueError):validate_calendar_year_disjoint({(2019,2020):'train',(2020,2021):'test'})
    def test_variant_cannot_be_certified(self):
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp);(root/'DATASET_IDENTITY.json').write_text('{"not_canonical":true}')
            with self.assertRaisesRegex(ValueError,'variant'):verify(root,root)
    def test_real_data_report_consistency(self):
        report=json.loads((ROOT/'03_DATA_PROTOCOL/dataset_verification/original_raw_verification.json').read_text())
        self.assertEqual(report['observed_bank_zone'],3845672)
        self.assertTrue(report['v5_saved_mask_equal_pixelwise'])
        self.assertEqual([len(report['splits'][s]['missing']) for s in ['train','val','test']],[48,10,20])
        self.assertTrue(report['comparison_to_saved_refined']['label_histograms_equal'])
        self.assertTrue(report['comparison_to_saved_refined']['mean_matches'])
    def test_test_digest_detects_mutation(self):
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp);(root/'splits').mkdir()
            sid='VMD_2024_2025_r00000_c00000'
            (root/'splits/test.txt').write_text(sid+'\n')
            for sub in ['A','B','label']:
                dest=root/'test'/sub;dest.mkdir(parents=True);(dest/(sid+'.tif')).write_bytes(sub.encode())
            _,before=test_identity(root)
            (root/'test/A'/(sid+'.tif')).write_bytes(b'changed')
            self.assertNotEqual(before,test_identity(root)[1])

# The actual source classes are compiled unchanged except registry decorators.
# BaseTransform and BaseMetric here are minimal stand-ins, NOT MMEngine.
def load_math_classes():
    try:
        import torch
        import torch.nn as nn
        import torch.nn.functional as F
    except ImportError:
        raise unittest.SkipTest('Optional CPU torch unavailable')
    class BaseTransform: pass
    class BaseMetric:
        def __init__(self,**kwargs):self.results=[]
    env=dict(torch=torch,nn=nn,F=F,np=np,Dict=Dict,List=List,BaseTransform=BaseTransform,BaseMetric=BaseMetric)
    tree=ast.parse((ROOT/'01_FINAL_SOURCE/overlay/riverbank_opencd/v3_extensions.py').read_text())
    classes=[n for n in tree.body if isinstance(n,ast.ClassDef)]
    for n in classes:n.decorator_list=[]
    exec(compile(ast.Module(body=classes,type_ignores=[]),'<original class bodies>','exec'),env)
    return env
class OriginalMathTests(unittest.TestCase):
    def test_temporal_swap_involution(self):
        env=load_math_classes();cls=env['RandomTemporalSwapPair']
        a=np.zeros((2,2,5));b=np.ones((2,2,5));label=np.array([[0,1],[2,255]])
        out=cls(1).transform({'img':[a,b],'seg_fields':['gt_seg_map'],'gt_seg_map':label.copy()})
        np.testing.assert_array_equal(out['gt_seg_map'],[[0,2],[1,255]])
        self.assertIs(out['img'][0],b)
        out=cls(1).transform(out)
        np.testing.assert_array_equal(out['gt_seg_map'],label)
    def test_loss_finite_and_all_ignore_zero(self):
        env=load_math_classes();torch=env['torch'];loss=env['RiverBankHierarchicalLoss']()
        logits=torch.randn(1,3,2,2,requires_grad=True)
        val=loss(logits,torch.tensor([[[0,1],[2,255]]]))
        self.assertTrue(torch.isfinite(val));val.backward();self.assertTrue(torch.isfinite(logits.grad).all())
        ignored=loss(logits,torch.full((1,2,2),255));self.assertEqual(float(ignored.detach()),0.0)
    def test_direction_metric_penalizes_swapped_direction(self):
        env=load_math_classes();torch=env['torch'];metric=env['RiverBankSelectionMetric']()
        perfect=metric.compute_metrics([torch.eye(3,dtype=torch.int64)*10])
        swap=metric.compute_metrics([torch.tensor([[10,0,0],[0,0,10],[0,10,0]])])
        self.assertAlmostEqual(perfect['Score_selection'],1.0)
        self.assertAlmostEqual(swap['F1_change'],1.0);self.assertAlmostEqual(swap['Score_selection'],.5)
