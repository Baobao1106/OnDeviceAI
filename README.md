# Jetson ERP: 24 perspective photos to one 360° panorama

- **Input:** 24 photos of 864×648 pixels, unordered, with unknown angles and unknown field of view (all 24 share one
  horizontal FOV between 72° and 77°).
- **Output:** one 2048×1024 equirectangular (ERP) PNG, 8-bit RGB, level. A tilt of 5° or more scores 0, and so does a
  wrong image size.
- **Target:** Jetson Orin Nano Super 8 GB, at most 300 seconds per set (a slower run scores 0).
- **Score:** 0.8 × quality (PSNR 50 + LPIPS 50) + speed (up to 20).

## Pipeline

```
images -> register/ -> matches.json + slots.json -> solve/ -> poses.json -> render/ -> result.png
```

| Stage | What it does |
|---|---|
| `register/` | Extracts SuperPoint and RootSIFT features, matches image pairs (LightGlue, rotation-only RANSAC), ignores matches next to large dark regions on the image border, retries low-texture images, and assigns the 24 images to the 24 slots of the capture plan. |
| `solve/` | Estimates the shared FOV, runs bundle adjustment on the rotations (pairs that contradict the capture plan are rejected), places images without any matched pair by comparing brightness with their neighbours, and levels the panorama. |
| `render/` | Removes vignetting, balances exposure and colour, warps each image to ERP, blends the layers and fills holes. |

`run.py` calls the three stages with a total budget of 240 seconds. Register may use about half of it. If a stage
fails, `run.py` still writes a valid (grey) PNG.

## Repository layout

```
run.py              entry point
schema.py           validates the three JSON files passed between stages
register/           feature matching and slot assignment
  engine/             matchers, rotation RANSAC, pairing, rescue of isolated images
  weights/            model weights (not in git, see register/weights/README.md)
solve/              relative rotation, FOV, bundle adjustment, placement, levelling
render/             vignette, gain, warp, blend, inpaint
tools/              development and evaluation scripts
common.py, make_set.py, score.py, run_eval.py
                    provided by the organizers, do not modify
sets/               competition sample sets
panos/              source panoramas (t*: competition, s*: Structured3D)
sets_s3d/           additional sets generated from Structured3D panoramas
```

## Setup

Python 3.10 or newer.

```bash
pip install -r requirements.txt
```

`lightglue` is installed from GitHub, so this step needs a network connection. Then fetch the two model weight files
(see [register/weights/README.md](register/weights/README.md)):

```bash
python -m register.fetch_weights
```

### Jetson

Use a mamba (Miniforge) environment, here called `erp`, and install the GPU build of PyTorch first:

```bash
mamba create -n erp python=3.12 -y
```

```bash
mamba run -n erp pip install torch torchvision --index-url https://download.pytorch.org/whl/cu130
```

Install the remaining packages without letting pip replace `torch` or a conda-installed OpenCV:

```bash
grep -v -i -E '^(torch|opencv)' requirements.txt > /tmp/req_clean.txt && mamba run -n erp pip install -r /tmp/req_clean.txt
```

If OpenCV is not in the environment yet, install `opencv-python` at the version listed in `requirements.txt`.

PyTorch may warn that the Orin GPU (compute capability 8.7) is unsupported. This is only a warning. A real failure
shows `no kernel image is available`.

## Run

One set (one folder of 24 images in, one PNG out):

```bash
python run.py --images sets/t01/public/images --out runs/dev/t01.png
```

Options: `--work` sets the folder for intermediate files (default `work/<parent folder of images>`, so pass it when you
want to keep results of several sets apart) and `--budget` sets the time budget in seconds.

Several sets in a row, with timing and scoring:

```bash
python run_eval.py --sets sets --out runs/dev --cmd "python run.py --images {images} --out {out}" --score
```

Add `--only t01 t02` to run selected sets. `run_eval.py` stops a set after 300 seconds. While it runs it also kills new
processes of the same user between sets, so use `tail` without `-f` to watch its log.

Total score, including the speed part, from a finished evaluation. `--best` is the assumed time of the fastest team:

```bash
python tools/total_score.py runs/dev/summary.json --best 60 100
```

## Submission

Send the environment name (`erp`) and this command. It is run from the folder that contains the repository:

```bash
mamba run -n erp python OnDeviceAI/run.py --images {images} --out {out}
```

There is no internet during grading: both weight files must already be in
`OnDeviceAI/register/weights/checkpoints/`.

## Tests

```bash
python -m unittest discover -s register/tests
```

```bash
python -m unittest discover -s solve/tests
```

## Tools

| Script | Purpose |
|---|---|
| `tools/total_score.py` | quality plus speed score from `summary.json` |
| `tools/oracle_render.py` | render a set with its true poses, to measure the render stage alone |
| `tools/pose_diff.py` | compare `poses.json` with the true poses |
| `tools/gen_sets.py` | create extra test sets from public ERP panoramas |
| `tools/run_register_all.py` | measure the register stage over many sets |
| `tools/run_solve_all.py` | measure the solve stage from saved register output |
| `tools/bench.py` | stage timer used by `run.py` |

Measured results are in [tools/results.md](tools/results.md).

## Interfaces between stages

The stages only communicate through three JSON files in the work folder. `schema.py` validates them.

Coordinates follow `common.py`: x right, y up, z forward; positive yaw turns right, positive pitch looks up, positive
roll rotates the image counter-clockwise. `R` is camera to world, `R = Ry(yaw) @ Rx(pitch) @ Rz(roll)`. A slot is an
index from 0 to 23 in `common.capture_plan()`.

### `matches.json` (register to solve)

```json
{
  "image_size": [864, 648],
  "images": ["0a5e.jpg", "1380.jpg"],
  "pairs": [
    {"i": "0a5e.jpg", "j": "1380.jpg", "pts_i": [[10, 20]], "pts_j": [[30, 40]], "n_inliers": 57}
  ]
}
```

Points are inlier pixel coordinates in the original 864×648 images, and `pts_i[k]` matches `pts_j[k]`. A pair may
also carry `rotation` and `rescued`.

### `slots.json` (register to solve)

```json
{
  "images": {
    "0a5e.jpg": {"slot": 3, "yaw_deg": 135.0, "pitch_deg": 0.0, "confidence": 0.92, "n_matches": 120}
  }
}
```

All 24 images get a different slot. Slot 0 is the carefully taken forward shot. `yaw_deg` and `pitch_deg` are the
nominal angles of the slot; the real shot may differ by up to 5°. An image that could not be matched still gets a
predicted slot with low `confidence`.

### `poses.json` (solve to render)

```json
{
  "hfov_deg": 74.2,
  "image_size": [864, 648],
  "up": [0.0, 1.0, 0.0],
  "tilt_deg_est": 0.7,
  "images": {
    "0a5e.jpg": {"R": [[1, 0, 0], [0, 1, 0], [0, 0, 1]], "registered": true, "source": "bundle"}
  }
}
```

Every image has a levelled `R`. `source` says where it came from, for example `bundle`, `slot_prior`, `photometric`
or `oracle`. `registered: false` marks a predicted pose, which render uses with a low weight.

## Contributing

- Keep `main` runnable. Work on a branch and merge only after the evaluation shows no lower average score, no failure,
  no timeout and no tilted result.
- Every stage must respect its deadline and have a fallback.
- Do not commit results, `runs/`, `work/` or model weights.
- The competition data belongs to the organizers. Use it for the competition only and do not redistribute it.
