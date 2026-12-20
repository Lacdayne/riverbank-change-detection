# Optional trusted model assets

Weights are separate from the GitHub source. Publishing checkpoints is optional and requires redistribution permission.

The eight original archives are delivered separately. Six V3 archives, the Refined epoch-84 archive and the V5 epoch-91 archive are listed in `all_assets_sha256.json`; V3-specific metadata is in `checksums.json`. Copy authorized release ZIPs into `05_RELEASES/` or pass `--archive-dir` pointing to the separate `GitHub_Releases` directory. Do not rename or repack the archives.

The repository does not contain weights. Release archives may contain logs and metadata; review permissions and personal information before distribution. `.pth` files are not trusted arbitrary input: load only these known original files after verifying their hashes. The new verification scripts do not download or execute third-party checkpoint files.

Publish approved assets as GitHub release attachments; do not commit them into source history. For a published V3 release, `04_RUN/fetch_checkpoints.py` can verify or fetch from the exact HTTPS asset base URL. The remote release has not been created or tested.
