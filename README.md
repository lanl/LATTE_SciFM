<img width="923" height="270" alt="Screenshot 2026-06-11 at 3 55 27 PM" src="https://github.com/user-attachments/assets/94ec2cfb-354f-4b6b-b739-dc584ce2f246" />

<img width="850" height="563" alt="Screenshot 2026-06-11 at 3 57 41 PM" src="https://github.com/user-attachments/assets/41e3e775-86d8-4e24-a2d6-74bb127137dc" />


<img width="875" height="460" alt="Screenshot 2026-06-11 at 3 56 36 PM" src="https://github.com/user-attachments/assets/247e2c9c-9547-42b5-9a94-090e9dfdc2d8" />


# LATTE: LAtent Token Transformer for Evolutionary dynamics
O#: O5130 

LATTE is a research codebase for learning latent-token dynamics models for
time-evolving scientific fields. It converts simulation frames into discrete
latent tokens, trains transformer models to predict their evolution, and decodes
predicted tokens back into physical fields for direct forecasts or temporal
rollouts. **Phaedra df8 is the default tokenizer for the config-driven pipeline.**
Phaedra uses finite scalar quantization (FSQ); legacy VQ-VAE workflows remain
available. FSQ is a quantization method used by Phaedra, rather than a separate
interchangeable model option in this pipeline.

The typical workflow is:

1. Train a tokenizer on simulation frames or load a compatible pretrained tokenizer.
2. Freeze the tokenizer and export discrete latent tokens for each trajectory.
3. Train a transformer over latent tokens.
4. Predict tokens at requested times or by temporal rollout, depending on the workflow,
   and decode them back into physical fields with the corresponding tokenizer.


## Quick Start: YAML Pipeline

**Edit a dataset YAML, set your paths, and use one `submit` command to run
preparation, token export, training, and validation.** This is a Slurm workflow
that chains multiple jobs, not a single local process. The supplied production
profile requires one node with eight H100 GPUs; other hardware needs an adapted
resource profile, not just a different GPU count in YAML.

### Supported data and conditioning

The pipeline supports scratch training and adaptation of compatible
pretrained LATTE models with frozen Phaedra df8 tokenizers. Four example YAMLs
cover acoustics, CloverLeaf, Gray–Scott, and Kolmogorov. Numerical input-deck
values stored in HDF5 `scalars/` can use binned embeddings, continuous embeddings,
or a no-parameter-token control. The pipeline reads numerical parameters already
extracted into HDF5 (for example, `scalars/F` and `scalars/k`); it does not read
raw simulation input-deck text. If your parameters exist only in a text deck,
extract them into the supported HDF5 fields before using this pipeline.

**New dataset? If its files already match the supported 2D, fixed-grid
Well-style HDF5 layout, you only need to add or edit a dataset YAML config
and set your local paths—no new model, dataset loader, or training loop.**
The config identifies the fields, numerical controls, grid/frame sizes,
split counts, and training options; the same scripts handle the workflow.
“Well-style” does not mean every dataset in The Well works unchanged:
different layouts, 3D data, irregular grids, or time-varying controls need
an adapter first. The exact supported contract is documented below.

See the [pipeline guide](docs/latte_pipeline.md) for installation, synthetic CPU
tests, checkpoint requirements, and the eight-GPU Slurm profile. The
[new-dataset guide](docs/latte_pipeline_new_dataset.md) specifies the HDF5 contract
and config-only onboarding for compatible datasets. Data and pretrained weights
are not bundled; fine-tuning requires separately supplied compatible checkpoints.
Direct predictions condition on the initial fields and requested physical time,
rather than rolling out successive physical timesteps.

### 1. Install the pipeline dependencies

From the repository root, use Python 3.11 and install a hardware-compatible
PyTorch 2.5+ build following the [PyTorch installation instructions](https://pytorch.org/get-started/locally/).
Then, in that environment:

```bash
python -m pip install -r requirements-pipeline.txt
export PYTHONPATH="$PWD:${PYTHONPATH:-}"
export LATTE_PYTHON="$(command -v python)"
```

### 2. Set paths and edit a YAML

```bash
export LATTE_DATA_ROOT=/path/to/dataset-parent
export LATTE_WORK_ROOT=/path/to/new-experiment
export LATTE_TOKENIZER_CHECKPOINT=/path/to/compatible-pretrained-tokenizer.pt
export LATTE_TRANSFORMER_CHECKPOINT=/path/to/compatible-pretrained-transformer.pt
```

Start with one of these dataset configs:

| Dataset | YAML |
| --- | --- |
| Acoustics | [`configs/pde_sidd/acoustics.yaml`](configs/pde_sidd/acoustics.yaml) |
| CloverLeaf | [`configs/pde_sidd/cloverleaf.yaml`](configs/pde_sidd/cloverleaf.yaml) |
| Gray–Scott | [`configs/pde_sidd/gray_scott.yaml`](configs/pde_sidd/gray_scott.yaml) |
| Kolmogorov | [`configs/pde_sidd/kolmogorov.yaml`](configs/pde_sidd/kolmogorov.yaml) |

For a new compatible dataset, copy a YAML alongside
`configs/pde_sidd/common.yaml` so its `defaults: common.yaml` still resolves.
Edit the dataset name and directory, HDF5 field/scalar paths, spatial shape,
frame count, and train/validation counts. Override shared training or conditioning
settings in your dataset YAML as needed; `conditioning.encoding` accepts
`binned`, `continuous`, or `none`.

Shards must live under
`${LATTE_DATA_ROOT}/<directory>/data/{train,valid}/*.h5` and meet the
[full data contract](docs/latte_pipeline_new_dataset.md).
Fine-tuning requires the compatible LATTE checkpoints described in the
[pipeline guide](docs/latte_pipeline.md), not arbitrary upstream model weights.
Scratch does not load pretrained weights, but both checkpoint environment
variables must still be set so the common YAML resolves; nonexistent placeholder
paths are sufficient for scratch-only runs.

### 3. Launch the entire workflow

For example, fine-tune using the CloverLeaf YAML:

```bash
python scripts/latte_pipeline.py submit \
  --config configs/pde_sidd/cloverleaf.yaml \
  --arm finetune \
  --account YOUR_SLURM_ACCOUNT \
  --partition YOUR_GPU_PARTITION
```

Replace `--arm finetune` with `--arm scratch` to train from scratch:

| Arm | Tokenizer | Transformer |
| --- | --- | --- |
| `finetune` | Load the pretrained Phaedra df8 tokenizer and keep it frozen | Adapt the compatible pretrained transformer |
| `scratch` | Train a new Phaedra df8 tokenizer, then freeze it | Train a new transformer from random initialization |

Both arms automatically run **preparation → tokenizer checks/training as
appropriate → token export → transformer preflight → training → full validation**.
You do not need to run the legacy VQ-VAE scripts below or manually submit each
stage. Final validation covers all validation trajectories and future times;
the workflow does not evaluate a protected test set.

Before submission, optionally inspect the data without launching jobs:

```bash
python scripts/latte_pipeline.py inspect --config configs/pde_sidd/cloverleaf.yaml
```

Outputs go under `${LATTE_WORK_ROOT}/<dataset>/`; `workflow_finetune.json` or
`workflow_scratch.json` records stage history and job IDs, and `logs/` contains
Slurm logs. CPU-only watchers advance successful stages and resume timed-out
stages. Other failures stop the workflow; rerunning `submit` on the same
workflow is rejected rather than creating duplicate jobs. Keep the checkout
revision and configuration unchanged while the workflow is active.

## Legacy Workflows

The scripts below remain available for older VQ-VAE and JSON-registry recipes.
They are **not additional steps required by the YAML pipeline** above.

- `scripts/train_vqvae.py`: train a VQ-VAE tokenizer on simulation frames.
- `scripts/export_vq_tokens.py`: export discrete latent tokens from a trained VQ-VAE.
- `scripts/transformer.py`: train a transformer dynamics model over tokenized trajectories.
- `scripts/rollout_from_raw_firstframe.py`: roll out token predictions starting from raw simulation frames.
- `configs/examples/`: public example dataset registries.
- `sbatch/`: generic SLURM job templates.

### Legacy installation

Install PyTorch for your hardware first, following the official PyTorch
instructions for your platform. Then install the remaining dependencies:

```bash
python -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
python -m pip install torch
python -m pip install -r requirements.txt
export PYTHONPATH="$PWD:${PYTHONPATH:-}"
```

For Conda:

```bash
conda create -n latte python=3.11 pip
conda activate latte
python -m pip install torch
python -m pip install -r requirements.txt
export PYTHONPATH="$PWD:${PYTHONPATH:-}"
```

### Legacy data configuration

The legacy workflows use JSON dataset registries. Public examples live in
`configs/examples/` and are meant to be copied and edited for your filesystem.
The registry loader expands environment variables in selected dataset entries,
so paths can use `${LATTE_DATA_ROOT}` and `${LATTE_WORK_ROOT}`.

```bash
export LATTE_REPO_ROOT="$PWD"
export LATTE_DATA_ROOT="/path/to/your/data"
export LATTE_WORK_ROOT="/path/to/your/latte-runs"
```

The VQ-VAE example assumes an HDF5 file with field arrays shaped like
`(N_traj, T, H, W)` and a min/max normalization JSON. The transformer example
assumes token `.npz` files exported from LATTE.

### Legacy training and rollout commands

Train a VQ-VAE:

```bash
python scripts/train_vqvae.py \
  --datasets_json configs/examples/datasets_vqvae.example.json \
  --train_datasets ExampleHDF5Fields \
  --val_datasets ExampleHDF5Fields \
  --out_dir "${LATTE_WORK_ROOT}/vqvae_example" \
  --batch_size 8 \
  --num_workers 4 \
  --devices 1 \
  --precision 32 \
  --max_epochs 50
```

Export tokens from a trained VQ-VAE:

```bash
python scripts/export_vq_tokens.py \
  --datasets_json configs/examples/datasets_vqvae.example.json \
  --dataset ExampleHDF5Fields \
  --split train \
  --ckpt "${LATTE_WORK_ROOT}/vqvae_example/checkpoints/last.ckpt" \
  --out_dir "${LATTE_WORK_ROOT}/tokens/example"
```

Train a transformer over exported tokens:

```bash
python scripts/transformer.py \
  --datasets_json configs/examples/datasets_transformer.example.json \
  --dataset_name ExampleTokenDataset \
  --out_dir "${LATTE_WORK_ROOT}/transformer_example" \
  --batch_size 4 \
  --num_workers 4 \
  --max_steps 10000 \
  --use_sdpa
```

Rollout scripts are dataset-format specific. For HDF5 trajectories where the
first frame is read directly from the raw file, see:

```bash
python scripts/rollout_from_raw_firstframe.py --help
```

Legacy SLURM templates are in `sbatch/` and can be adapted to your cluster.
The YAML pipeline instead uses `sbatch/sbatch_latte_pipeline_stage.sh` with the
eight-H100 resource profile described above.


## Citation

If you use LATTE in your research, please cite this repository:

```bibtex
@software{most2026latte,
  title  = {LATTE: LAtent Token Transformer for Evolutionary dynamics},
  author = {Most, Alex},
  year   = {2026},
  url    = {https://github.com/lanl/LATTE_SciFM}
}
```

A `CITATION.cff` file is also provided for GitHub citation metadata.


## License

O#: O5130

© 2026. Triad National Security, LLC. All rights reserved.

This program was produced under U.S. Government contract 89233218CNA000001 for Los Alamos

National Laboratory (LANL), which is operated by Triad National Security, LLC for the U.S.

Department of Energy/National Nuclear Security Administration. All rights in the program are

reserved by Triad National Security, LLC, and the U.S. Department of Energy/National Nuclear

Security Administration. The Government is granted for itself and others acting on its behalf a

nonexclusive, paid-up, irrevocable worldwide license in this material to reproduce, prepare

derivative works, distribute copies to the public, perform publicly and display publicly, and to permit

others to do so.
