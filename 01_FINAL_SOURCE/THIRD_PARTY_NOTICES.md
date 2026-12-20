# Third-party source and licensing notice — RiverBank V3

## Upstream framework

This project depends on [Open-CD](https://github.com/likyoo/open-cd), released
under the [Apache License, Version 2.0](https://www.apache.org/licenses/LICENSE-2.0).
The recorded benchmark uses Open-CD `v1.1.0`.

The public source package is intended to contain the RiverBank-specific overlay,
configuration files, tools and documentation, rather than a full vendored copy
of the Open-CD source tree. The V3 setup script
(`../02_ENVIRONMENT/setup_kaggle_exact.sh`) clones the upstream repository at
`v1.1.0` by default, installs it, applies `tools/patch_opencd_runtime.py` and
installs the overlay using `tools/install_overlay.py`. It saves the installed
package list as `PIP_FREEZE_ACTUAL.txt` under the installed Open-CD project.
The updated setup script also records the resolved Git commit in `OPENCD_COMMIT.txt`. The original experiment commit was not supplied.

## Model provenance and adaptations

The V3 benchmark uses the following existing architectures and framework
components, adapted to five Sentinel-2 bands per date and three output classes:

| Model | Upstream reference |
|---|---|
| FC-EF / FC-Siam-Diff | [Open-CD](https://github.com/likyoo/open-cd) (fully convolutional Siamese networks for change detection) |
| SNUNet-CD | [Open-CD](https://github.com/likyoo/open-cd), [SNUNet author repository](https://github.com/likyoo/Siam-NestedUNet) |
| BIT | [Open-CD](https://github.com/likyoo/open-cd), [BIT author repository](https://github.com/justchenhao/BIT_CD) |
| ChangeFormer MIT-B0 | Open-CD MixVisionTransformer/SegFormer variant; [ChangeFormer author repository](https://github.com/wgcban/ChangeFormer) |
| TinyCD-MS3 | Open-CD TinyCD component; [TinyCD author repository](https://github.com/AndreaCodegoni/Tiny_model_4_CD) |

The linked author repositories identify research provenance; they are not a
claim that each repository is directly cloned or licensed identically. See
`MODEL_PROVENANCE.csv` and `CITATION.bib` for the detailed references. The
ChangeFormer MIT-B0 implementation is not a paper-exact ChangeFormerV6
reproduction. The optional ChangeFormerV6 experiment is outside the completed
V3 benchmark; any future use of the author code must follow its own license.

RiverBank-specific adaptations include multispectral data handling, configuration
changes, TinyCD input/output adaptation, the hierarchical loss, direction-aware
augmentation and custom evaluation. The runtime patch changes an optional
PEFT import in the upstream Open-CD checkout. Existing upstream authors retain
attribution for their work.

## Checkpoints, data and dependencies

The six V3 release ZIP files contain project-trained checkpoints, not official
pretrained RGB checkpoints downloaded from upstream. The frozen configurations
disable pretrained RGB weights. Distribution rights for project-trained
checkpoints, source satellite imagery, derived pseudo-labels and other research
artifacts must be checked separately. This notice does not grant rights to
redistribute any of those assets.

Python, PyTorch, torchvision, OpenMMLab packages, Rasterio, NumPy, SciPy,
OpenCV and other installed dependencies retain their respective licenses. The
recorded dependencies are listed in `../02_ENVIRONMENT/requirements-lock.txt`.

## Redistribution and project license

If upstream source or derivative portions are distributed, retain the applicable
license text, copyright and attribution notices, mark modified upstream files,
and include applicable NOTICE attributions as required by Apache-2.0 Section 4
or the relevant component license. The upstream license is not automatically a
license for every file, dataset or checkpoint in this project.

Before public release, confirm the ownership and publication permissions for
project-specific contributions (including institutional or collaborator rights),
review the overlay for copied third-party code, and include all applicable
license texts and notices in the repository and any distributed archives.
This notice records provenance; it does not certify that the licensing audit
has been completed or choose a license for the project owner's original work.
