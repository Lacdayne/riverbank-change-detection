#!/usr/bin/env python3
"""Verify existing V3 assets or download missing files from a published release."""
import argparse
import hashlib
import json
from pathlib import Path
import tempfile
from urllib.parse import urlparse, quote
from urllib.request import urlopen

ROOT = Path(__file__).resolve().parents[1]
ASSETS = json.loads((ROOT/'05_RELEASES/checksums.json').read_text(encoding='utf-8'))


def sha256(path):
    digest=hashlib.sha256()
    with path.open('rb') as f:
        for chunk in iter(lambda:f.read(1024*1024),b''):
            digest.update(chunk)
    return digest.hexdigest()


def verify_asset(path, info):
    if not path.is_file(): raise FileNotFoundError(path)
    if path.stat().st_size != info['size'] or sha256(path) != info['sha256']:
        raise ValueError(f'Checksum/size mismatch: {path.name}. Obtain the original archive; do not overwrite silently.')
    return path


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--models',nargs='+',choices=list(ASSETS),default=list(ASSETS))
    p.add_argument('--archive-dir',type=Path,default=ROOT/'05_RELEASES')
    p.add_argument('--base-url',help='HTTPS release download directory, e.g. https://github.com/OWNER/REPO/releases/download/v3.0.0')
    a=p.parse_args()
    if a.base_url and (urlparse(a.base_url).scheme!='https' or not urlparse(a.base_url).netloc): p.error('Use an HTTPS release URL.')
    a.archive_dir.mkdir(parents=True,exist_ok=True)
    for key in dict.fromkeys(a.models):
        info=ASSETS[key]; dst=a.archive_dir/info['filename']
        if dst.exists(): verify_asset(dst,info)
        elif not a.base_url: raise FileNotFoundError(f'{dst}. Copy the archive here or supply --base-url.')
        else:
            with tempfile.TemporaryDirectory(dir=a.archive_dir) as folder:
                tmp=Path(folder)/dst.name
                with urlopen(a.base_url.rstrip('/')+'/'+quote(dst.name),timeout=120) as response, tmp.open('wb') as out:
                    total=0
                    for chunk in iter(lambda:response.read(1024*1024),b''):
                        total+=len(chunk)
                        if total>info['size']: raise ValueError('Download exceeded expected size')
                        out.write(chunk)
                verify_asset(tmp,info)
                if dst.exists(): raise FileExistsError(dst)
                tmp.rename(dst)
        print('[PASS] SHA-256',dst.name)

if __name__=='__main__': main()
