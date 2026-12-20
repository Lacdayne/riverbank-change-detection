#!/usr/bin/env python3
"""Preview actual model predictions on prepared V3 test patches, never JPG inputs.

Run inside the installed Open-CD environment. The checked-in source does not
include the dataset or checkpoint archives.
"""
from __future__ import annotations
import argparse, json, sys, tempfile
from pathlib import Path
import numpy as np
import rasterio

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/'04_RUN'))
sys.path.insert(0,str(ROOT/'01_FINAL_SOURCE/tools'))
from fetch_checkpoints import ASSETS, verify_asset
from restore_release_archives import safe_extract

DEFAULT_DATA=Path('/kaggle/working/VMD-RiverBank-OpenCD-V3')
DEFAULT_OPENCD=Path('/kaggle/working/open-cd-v3')
PALETTE=np.array([[70,70,70],[220,20,60],[30,144,255]],dtype=np.uint8)
IGNORE=255


def sample_ids(data_root):
    ids=[s.strip() for s in (Path(data_root)/'splits/test.txt').read_text(encoding='utf-8').splitlines() if s.strip()]
    if not ids or len(ids)!=len(set(ids)) or any(Path(x).name!=x or '/' in x or '\\' in x or x in {'.','..'} for x in ids):
        raise ValueError('Invalid test split')
    return ids


def read_pair(a_path,b_path):
    images=[]; valid=[]; grids=[]
    for p in (a_path,b_path):
        with rasterio.open(p) as s:
            if s.count!=5 or (s.height,s.width)!=(256,256): raise ValueError(f'Expected five-band 256x256 canonical patch: {p}')
            x=s.read().astype(np.float32); ok=np.isfinite(x).all(axis=0)
            if s.nodata is not None and np.isfinite(s.nodata): ok &= ~np.isclose(x,s.nodata).any(axis=0)
            desc=tuple(s.descriptions)
            if all(desc) and desc!=('Green','Red','NIR','SWIR1','SWIR2'): raise ValueError(f'Unexpected band order: {desc}')
            images.append(x); valid.append(ok); grids.append((s.crs,s.transform,s.width,s.height))
    if grids[0]!=grids[1]: raise ValueError('A/B raster grid mismatch')
    return images[0], images[1], valid[0]&valid[1]


def false_color_pair(a,b,valid):
    """Shared stretch for NIR/Red/Green; not true RGB (blue is absent)."""
    aa=a[[2,1,0]].transpose(1,2,0); bb=b[[2,1,0]].transpose(1,2,0)
    if not valid.any(): raise ValueError('No jointly valid pixels')
    values=np.concatenate((aa[valid],bb[valid]),axis=0)
    low,high=np.percentile(values,[2,98],axis=0)
    def stretch(x):
        out=np.zeros(x.shape,dtype=np.float32)
        out[valid]=np.clip((x[valid]-low)/np.maximum(high-low,1e-6),0,1)
        return out
    return stretch(aa),stretch(bb)


def color_mask(mask):
    if not set(np.unique(mask)).issubset({0,1,2,255}): raise ValueError('Unexpected mask label')
    image=np.full((*mask.shape,3),255,dtype=np.uint8)
    for k,color in enumerate(PALETTE): image[mask==k]=color
    return image


def overlay(image,pred):
    out=image.copy(); active=np.isin(pred,[1,2]); out[active]=0.45*image[active]+0.55*color_mask(pred)[active]/255.0
    return out


def load_context(data_root=DEFAULT_DATA,open_cd_dir=DEFAULT_OPENCD,archive_dir=ROOT/'05_RELEASES',model_key='snunet',device='auto'):
    """Load the provided checkpoint using the frozen config and existing dataset pipeline."""
    data_root=Path(data_root).resolve(); open_cd_dir=Path(open_cd_dir).resolve()
    if not (open_cd_dir/'riverbank_opencd').is_dir(): raise FileNotFoundError('Run 02_ENVIRONMENT/setup_kaggle_exact.sh first.')
    sys.path.insert(0,str(open_cd_dir))
    import torch
    import opencd
    import riverbank_opencd
    from mmengine import Config
    from mmengine.registry import init_default_scope
    from mmengine.runner.checkpoint import load_checkpoint
    from opencd.registry import DATASETS, MODELS
    asset=ASSETS[model_key]; archive=verify_asset(Path(archive_dir)/asset['filename'],asset)
    with tempfile.TemporaryDirectory(prefix='riverbank-preview-') as tmp:
        dest=Path(tmp); safe_extract(archive,dest)
        cfg=Config.fromfile(str(dest/asset['config']))
        cfg.test_dataloader.dataset.data_root=str(data_root)
        cfg.test_dataloader.dataset.ann_file='splits/test.txt'
        init_default_scope('opencd')
        model=MODELS.build(cfg.model)
        load_checkpoint(model,str(dest/asset['checkpoint']),map_location='cpu',strict=True)
    if device=='auto': device='cuda:0' if torch.cuda.is_available() else 'cpu'
    model.to(torch.device(device)); model.eval()
    dataset=DATASETS.build(cfg.test_dataloader.dataset)
    ids=sample_ids(data_root)
    if len(dataset)!=len(ids): raise ValueError('Dataset length differs from split')
    return model,dataset,ids,data_root


def predict(context,index):
    import torch
    from mmengine.dataset import pseudo_collate
    model,dataset,ids,data_root=context
    if not 0<=index<len(ids): raise IndexError(index)
    patch=ids[index]
    info=dataset.get_data_info(index)
    if any(Path(p).stem!=patch for p in info['img_path']): raise ValueError('Dataset ordering differs from split')
    a,b,valid=read_pair(*info['img_path'])
    image_a,image_b=false_color_pair(a,b,valid)
    with torch.inference_mode():
        prediction=model.test_step(pseudo_collate([dataset[index]]))[0]
    pred=prediction.pred_sem_seg.data.squeeze().detach().cpu().numpy().astype(np.uint8)
    with rasterio.open(info['seg_map_path']) as s, rasterio.open(info['img_path'][0]) as a_src:
        if (s.crs,s.transform,s.width,s.height)!=(a_src.crs,a_src.transform,a_src.width,a_src.height):
            raise ValueError('Reference label grid mismatch')
        label=s.read(1)
    if pred.shape!=label.shape or pred.shape!=valid.shape: raise ValueError('Shape mismatch')
    # restrict visual/metric comparison to canonical evaluation mask, not arbitrary area
    pred=pred.copy(); pred[(label==IGNORE)|~valid]=IGNORE
    if not set(np.unique(pred)).issubset({0,1,2,255}): raise ValueError('Unexpected model classes')
    return {'patch_id':patch,'a':image_a,'b':image_b,'label':label,'pred':pred,'overlay':overlay(image_b,pred)}


def save_preview(result,output):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    from matplotlib.patches import Patch
    output=Path(output); output.mkdir(parents=True,exist_ok=True)
    target=output/(result['patch_id']+'.png'); mask_path=output/(result['patch_id']+'_mask.npy')
    if target.exists() or mask_path.exists(): raise FileExistsError(target)
    fig,axes=plt.subplots(1,5,figsize=(16,4.2))
    for ax,img,title in zip(axes,[result['a'],result['b'],color_mask(result['label']),color_mask(result['pred']),result['overlay']],['Time A (false color)','Time B (false color)','Pseudo-label','Prediction','Prediction overlay']):
        ax.imshow(img);ax.set_title(title,fontsize=10);ax.axis('off')
    fig.suptitle(result['patch_id']+' | retrospective change detection (not a benchmark)',fontsize=13)
    fig.legend(handles=[Patch(color=PALETTE[k]/255,label=n) for k,n in enumerate(['Stable','Erosion','Deposition'])]+[Patch(facecolor='white',edgecolor='gray',label='Ignored')],loc='lower center',ncol=4)
    fig.tight_layout(rect=(0,.12,1,.94));fig.savefig(target,dpi=180,bbox_inches='tight');plt.close(fig)
    np.save(mask_path,result['pred']);return target


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--data-root',type=Path,default=DEFAULT_DATA);p.add_argument('--open-cd-dir',type=Path,default=DEFAULT_OPENCD)
    p.add_argument('--archive-dir',type=Path,default=ROOT/'05_RELEASES');p.add_argument('--model',choices=ASSETS,default='snunet')
    p.add_argument('--indices',nargs='+',type=int,default=[0]);p.add_argument('--device',default='auto')
    p.add_argument('--output',type=Path,default=ROOT/'demo_output')
    a=p.parse_args();ctx=load_context(a.data_root,a.open_cd_dir,a.archive_dir,a.model,a.device)
    for index in dict.fromkeys(a.indices):print('[PASS] Preview:',save_preview(predict(ctx,index),a.output))

if __name__=='__main__':main()
