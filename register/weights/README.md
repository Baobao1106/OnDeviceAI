# SuperPoint and LightGlue weights

The two weight files are not in git (`*.pth` is ignored). Before running `run.py`, they must be in
`register/weights/checkpoints/`, or in the `checkpoints/` subfolder of the folder named by the `REGISTER_WEIGHTS`
environment variable.

| File | Size | SHA-256 |
|---|---|---|
| `superpoint_v1.pth` | 5.2 MB | `52b6708629640ca883673b5d5c097c4ddad37d8048b33f09c8ca0d69db12c40e` |
| `superpoint_lightglue_v0-1_arxiv.pth` | 47.5 MB | `6ff7040d0a497fc6639337946d7538dae07428c18f77a067a0b5a960e7cc551a` |

From the repository root:

```bash
python -m register.fetch_weights
```

This copies the files from the PyTorch cache if they are there, otherwise downloads them from the official
`cvg/LightGlue` release (needs a network connection), and checks their SHA-256. Add `--no-download` to stay offline.
For a machine without a network, copy the whole `register/weights/` folder from another machine.

If the files are not found there or in the PyTorch cache, the register stage downloads nothing: it reports the problem
once and falls back to RootSIFT only, which is less accurate.
