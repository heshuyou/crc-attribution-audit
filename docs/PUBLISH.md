# Publishing to GitHub

The repository is prepared but not pushed. The first commit needs your GitHub identity, so set it before committing.

```bash
cd crc-attribution-audit
git config user.name "Your Name"
git config user.email "you@example.com"
git add -A
git commit -m "Initial release: code, frozen summaries, and figures"
```

Create an empty repository on GitHub (no generated README, license, or gitignore), then:

```bash
git remote add origin https://github.com/your-account/crc-attribution-audit.git
git push -u origin main
```

Before pushing, confirm that the repository does not contain:

- `NCT-CRC-HE-100K/`, `CRC-VAL-HE-7K/`, or `TCGA-CRC/`
- `models/`, `splits/`, `results/`, `logs/`, or `manuscript/`
- `*.pt`, `*.pth`, `*.npz`, `*.svs`, or `*.tif` files
- `.hf_token`, `.env`, or any credential

`git status --short` and `git ls-files` should show only the scripts, frozen summaries, figures, documentation, and repository metadata.
