"""Read-only identity, grid, label, and bank-zone audit for exact annual input names.

Run with explicit directories. No raster, split, or model is changed.
"""
from pathlib import Path
import argparse, hashlib, json, sys
import numpy as np
import rasterio
from scipy.ndimage import binary_dilation
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/'01_FINAL_SOURCE/tools'))
from build_train_only_bank_zone import water_masks,boundary

def exact(directory, filename):
    hits=sorted(p for p in Path(directory).rglob(filename) if p.is_file())
    if len(hits)!=1:
        raise ValueError(f"Expected exactly one {filename} below {directory}; found {hits}")
    return hits[0]

def sha256(path):
    h=hashlib.sha256()
    with open(path,'rb') as f:
        for chunk in iter(lambda:f.read(1024*1024),b''):h.update(chunk)
    return h.hexdigest()

def audit(annual_dir, label_dir, manifest_path=None):
    years=range(2019,2027)
    inputs=[('annual',f'composite_corridor_s2_{y}.tif',6) for y in years]
    inputs += [('label',f'change_{y}_{y+1}.tif',1) for y in range(2019,2026)]
    expected={}
    if manifest_path:
        m=json.loads(Path(manifest_path).read_text(encoding='utf-8'))
        expected={Path(x['archive_path']).name:x for x in m['files']}
        if set(expected)!={name for _,name,_ in inputs}:raise ValueError("Manifest file list differs")
    records=[]; grids=set(); union=None
    for kind,name,count in inputs:
        p=exact(annual_dir if kind=='annual' else label_dir,name)
        digest=sha256(p)
        if expected and (digest!=expected[name]['sha256'] or p.stat().st_size!=expected[name]['size_bytes']):
            raise ValueError(f"Manifest hash or size mismatch: {name}; select correct dataset version")
        with rasterio.open(p) as ds:
            if ds.count!=count:raise ValueError(f"{name}: band count {ds.count} != {count}")
            grids.add((str(ds.crs),tuple(ds.transform),ds.width,ds.height))
            if ds.crs is None:raise ValueError(f"{name}: missing CRS")
            row=dict(kind=kind,filename=name,sha256=digest,size_bytes=p.stat().st_size,
                     bands=ds.count,descriptions=list(ds.descriptions),nodata=ds.nodata)
            if kind=='annual':
                descriptions=tuple(ds.descriptions)
                if all(descriptions) and descriptions not in [('B2','B3','B4','B8','B11','B12'),('Blue','Green','Red','NIR','SWIR1','SWIR2')]:
                    raise ValueError(f"{name}: unexpected band order {descriptions}")
            else:
                raw=ds.read(1)
                values,counts=np.unique(raw,return_counts=True)
                if not set(values).issubset({0,1,2,3,255}):raise ValueError(f"{name}: invalid raw labels")
                row['raw_label_counts']={str(int(k)):int(v) for k,v in zip(values,counts)}
                if name in ('change_2019_2020.tif','change_2020_2021.tif'):
                    a,b=water_masks(raw); pair=boundary(a)|boundary(b)
                    union=pair if union is None else union|pair
            records.append(row)
    if len(grids)!=1:raise ValueError("Raster grids differ")
    crs,transform,width,height=next(iter(grids))
    zone=int(binary_dilation(union,iterations=30).sum())
    return dict(files=records,manifest_verified=bool(expected),crs=crs,transform=transform,
                width=width,height=height,bank_zone_pixels=zone,
                historical_v3_bank_zone_matches=zone==3931686,
                note="Matching a raw manifest is not proof of canonical derived dataset identity.")

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--annual-dir',required=True,type=Path)
    p.add_argument('--label-dir',required=True,type=Path)
    p.add_argument('--manifest',type=Path)
    p.add_argument('--output',required=True,type=Path)
    a=p.parse_args()
    result=audit(a.annual_dir,a.label_dir,a.manifest)
    a.output.parent.mkdir(parents=True,exist_ok=True)
    with a.output.open('x',encoding='utf-8') as f:json.dump(result,f,indent=2)
    print('[PASS] Read-only raw data audit:',a.output)
    print('Bank-zone:',result['bank_zone_pixels'],'historical V3 match:',result['historical_v3_bank_zone_matches'])
if __name__=='__main__':main()
