# Reproduce HiER-3D on ScanQA

Run the commands from the repository root after preparing the [environment](installation.md), [dataset](dataset.md), and [model assets](pretrained_models.md).

## Evaluate

Use a local checkpoint for the full HiER-3D model and the matching ScanQA validation assets.

```bash
export HIRE_ROOT="$PWD"
config="configs/scanqa/mv-scanqa-pointnetpp-swin-sbert-bridgeqa-corrected-batch2.py"
checkpoint="/path/to/hier3d_checkpoint.pth"
python tools/test.py "$config" "$checkpoint" --split val --work-dir work_dirs/scanqa_val
```

## Check and train

For training, set `HIRE_A3_CHECKPOINT` to the local [initialization checkpoint](pretrained_models.md) required by the full-model configuration. Use the same `HIRE_ROOT` and `config` as above.

```bash
export HIRE_A3_CHECKPOINT="/path/to/initialization_checkpoint.pth"
python tools/bridgeqa/check_integration.py --root "$HIRE_ROOT" --config "$config"
python tools/train.py "$config" --work-dir work_dirs/scanqa_train
```
