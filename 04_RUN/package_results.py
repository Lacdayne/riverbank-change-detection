#!/usr/bin/env python3
"""Archive evaluation logs, not extracted model checkpoints."""
from pathlib import Path
import argparse, hashlib, json, shutil


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--source',type=Path,default=Path('/kaggle/working/riverbank_official_checkpoint_tests'))
    p.add_argument('--output',type=Path,default=Path('/kaggle/working/RIVERBANK_REPRODUCED_RESULTS'))
    a=p.parse_args(); src=a.source.resolve(); out=a.output.resolve()
    if out.exists() or out.with_suffix('.zip').exists() or out == src or src in out.parents:
        raise FileExistsError('Choose a new output outside the source directory.')
    if not src.is_dir(): raise FileNotFoundError(src)
    shutil.copytree(src,out,ignore=shutil.ignore_patterns('release_extract','*.pth','*.pt','*.ckpt'))
    manifest=[{'path':p.relative_to(out).as_posix(),'size':p.stat().st_size,'sha256':hashlib.sha256(p.read_bytes()).hexdigest()} for p in sorted(out.rglob('*')) if p.is_file()]
    (out/'MANIFEST_SHA256.json').write_text(json.dumps(manifest,indent=2),encoding='utf-8')
    print('[PASS]',shutil.make_archive(str(out),'zip',root_dir=out.parent,base_dir=out.name))

if __name__=='__main__':main()
