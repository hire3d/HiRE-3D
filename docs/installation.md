# Installation

Use a Linux x86-64 environment with an NVIDIA GPU for full ScanQA training and evaluation. A recorded evaluation used Python 3.10.18, PyTorch 2.2.0 with CUDA 11.8, MMCV 2.1.0, and MMEngine 0.10.7. The commands below target that version family. Some dependencies allow version ranges, so this is not a complete lockfile.

Run the commands from the repository root.

```bash
conda env create -f environment.yml
conda activate hire3d
python -m pip install torch==2.2.0 torchvision==0.17.0 \
  --index-url https://download.pytorch.org/whl/cu118
python -c "import torch; print(torch.__version__, torch.version.cuda, torch.cuda.is_available())"
python install.py bridgeqa
python -m pip install -r requirements/data.txt
```

The PyTorch check should report CUDA 11.8 and `True` on the target GPU host. The [PyTorch version archive](https://pytorch.org/get-started/previous-versions/#v220) documents the CUDA wheel. The installer uses the detected PyTorch and CUDA versions to select package indexes for MMCV and PyTorch3D. If a compatible binary is unavailable, follow the [PyTorch3D v0.7.7 installation notes](https://github.com/facebookresearch/pytorch3d/blob/v0.7.7/INSTALL.md) or use a CUDA/PyTorch-compatible build of the pinned dependency. Check the CUDA driver and compiler before attempting a source build.

| Installer mode | Dependency group |
| --- | --- |
| `base` | Base Python/PyTorch requirements |
| `run` | Base plus training and evaluation dependencies |
| `bridgeqa` | Base plus training, evaluation, BLIP and graph layers |
| `data` | Base plus image and data conversion helpers. Use with `bridgeqa` when both groups are needed. |
| `all` | Base, training, evaluation, Bridge and data conversion |

After installation, verify the package imports and the merged configuration contracts:

```bash
python -c "import torch, mmcv, mmengine, torch_geometric, embodiedqa; import mmcv.ops"
python tools/bridgeqa/check_experiment_matrix.py
```

The matrix script should report that the ScanQA configuration checks passed. This check validates configuration structure. It does not verify datasets, checkpoints or GPU memory. See [dataset preparation](dataset.md), [model assets](pretrained_models.md) and [reproduction](reproduction.md) for those steps.
