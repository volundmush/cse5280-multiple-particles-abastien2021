# CSE5280 — Multi-Particle Animation with Social Forces

This project scaffolds the assignment described in `multiple_particles-1.pdf` / `read.txt` using:

- **Jupyter Notebook** for experimentation and reporting
- **NumPy** for simulation math
- **vedo** for 2D/3D visualization and video rendering
- **Pillow (PIL)** for image/frame handling
- **ffmpeg** for final video encoding

---

## Project Goals

You will implement and compare:

1. **Isotropic social forces** (distance-only interactions)
2. **Anisotropic social forces** (distance + directional preference)

The simulator should update all particles via gradient descent on a cost function:

- goal attraction
- wall penalties
- pairwise social penalties

---

## Repository Layout

```/dev/null/tree.txt#L1-20
cse5280-multiple-particles-abastien2021/
├── README.md
├── pyproject.toml                  # dependencies + project metadata
├── read.txt                        # assignment text
├── multiple_particles-1.pdf        # assignment PDF
├── notebooks/
│   └── multiple_particles.ipynb    # main working notebook
├── src/
│   └── multiple_particles/
│       ├── __init__.py
│       ├── models.py               # social force / cost definitions
│       ├── simulation.py           # particle update loop
│       ├── scenarios.py            # initial conditions and environments
│       └── render.py               # vedo rendering + frame/video helpers
└── outputs/
    ├── frames/                     # exported image frames
    └── videos/                     # exported mp4 files
```

---

## Prerequisites

- Python **3.10+** (recommended: 3.11)
- A local virtual environment (`.venv`)
- `ffmpeg` installed on your system path

### Install ffmpeg (Linux)

```/dev/null/ffmpeg-install.sh#L1-2
sudo apt-get update
sudo apt-get install -y ffmpeg
```

Verify:

```/dev/null/ffmpeg-version.sh#L1-1
ffmpeg -version
```

---

## Quickstart

### 1) Activate your virtual environment

```/dev/null/venv-activate.sh#L1-1
source .venv/bin/activate
```

### 2) Install project dependencies

If your `pyproject.toml` is present:

```/dev/null/install-project.sh#L1-2
python -m pip install --upgrade pip
python -m pip install -e .
```

If you only want notebook/runtime tooling first:

```/dev/null/install-direct.sh#L1-2
python -m pip install --upgrade pip
python -m pip install numpy matplotlib vedo pillow jupyterlab ipykernel
```

### 3) Register a Jupyter kernel (recommended)

```/dev/null/register-kernel.sh#L1-1
python -m ipykernel install --user --name cse5280-multiple-particles --display-name "Python (.venv) cse5280"
```

### 4) Launch notebook

```/dev/null/launch-jupyter.sh#L1-1
jupyter lab
```

Open:

- `notebooks/multiple_particles.ipynb`

---

## Typical Workflow

1. Define environment, walls, goals, and initial particle states.
2. Run simulation for:
   - isotropic model
   - anisotropic model
3. Visualize trajectories and congestion behavior.
4. Export frames/video with `vedo`.
5. Compare outcomes and answer Task 4 analysis questions.

---

## Video Export Notes (vedo + ffmpeg + PIL)

A practical pipeline is:

1. Render timestep frames from `vedo` scene.
2. Save PNG frames into `outputs/frames/`.
3. Assemble MP4 in `outputs/videos/` using ffmpeg.

Example ffmpeg command for frame sequence:

```/dev/null/encode-video.sh#L1-1
ffmpeg -y -framerate 30 -i outputs/frames/frame_%05d.png -c:v libx264 -pix_fmt yuv420p outputs/videos/simulation.mp4
```

If you generate frames with PIL before encoding, ensure dimensions are consistent across all frames.

---

## Assignment-Alignment Checklist

- [ ] Multi-particle simulation with simultaneous updates
- [ ] At least two social force formulations
- [ ] Isotropic and anisotropic implementations
- [ ] Animation output (video)
- [ ] Comparative analysis:
  - symmetry differences
  - oscillations/deadlocks
  - bottlenecks/corridors
  - trade-offs of directional bias

---

## Recommended Parameters (Starter)

Use these values as initial stable defaults:

- step size `alpha`: `0.02` to `0.08`
- particles `N`: `15` to `40`
- social epsilon `eps`: `1e-2`
- inverse-distance power `p`: `2`
- exponential params `A=1.0`, `B=0.5`
- anisotropy `beta`: `1.0`
- timesteps: `300` to `1000`

If simulation jitters/diverges, reduce `alpha` first.

---

## Troubleshooting

### `ModuleNotFoundError` in notebook
- Confirm kernel is the `.venv` kernel you installed.
- Re-run dependency install in the active `.venv`.

### `ffmpeg: command not found`
- Install ffmpeg via your OS package manager.
- Re-check with `ffmpeg -version`.

### Empty/black video output
- Confirm frames are actually written.
- Ensure frame filenames are contiguous and match the ffmpeg pattern.
- Use `-pix_fmt yuv420p` for broad compatibility.

---

## Notes

- Keep large generated media under `outputs/` and out of version control.
- Do **not** commit `.venv` contents.
- Use the notebook for experiments, and `src/` modules for reusable logic.

---

## Next Suggested Step

After dependency setup, start with:

1. Single-particle social force field plots (isotropic vs anisotropic),
2. then scale to full multi-particle runs and export comparison videos.