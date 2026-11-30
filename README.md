# HiER-3D: Hierarchical Multi-View Perception and Expert-Routed Reasoning for 3D Question Answering

[Project page](https://hire3d.github.io/) · [Quick start](#quick-start) · [Evaluation](#evaluate-on-scanqa)

![Overview of HiER-3D, from multi-view scene encoding to dual-path answer prediction](docs/method-overview.png)

This repository provides the HiER-3D model, data preparation tools, and training and evaluation configurations for ScanQA.

## Abstract

Three-dimensional question answering (3DQA) requires grounding natural-language questions in 3D geometry and complementary multi-view visual evidence. Key challenges include organizing complementary visual evidence across views and effectively integrating 2D appearance with 3D geometric information.

We present HiER-3D, a framework that combines hierarchical multi-view perception with sparse expert reasoning. Its Hierarchical View Encoder (HVE) captures visual information at three levels: intra-view features, relationships among neighboring camera views, and global view context. Question-guided fusion with visibility constraints then aggregates image features at 3D points with valid depth observations, while semantic–geometric sampling selects question-relevant points and preserves spatial coverage to construct compact scene tokens.

For scene–question reasoning, Sparse Mixture-of-Experts Reasoning (SMER) replaces the dense feed-forward sublayer with padding-aware Top-2 expert routing while retaining cross-attention to dense point features and joint self-attention over scene and question tokens. The router learns token-dependent assignments without predefined category-to-expert mappings; routing analysis of one trained model reveals differentiated preferences across scene-object categories and question types. A parallel image–scene path uses the top-ranked RGB image and shared pre-SMER scene tokens to generate complementary predictions, which are combined with the primary path through confidence-based fusion only during inference.

On the ScanQA validation split, HiER-3D achieves 25.52% EM@1 and 54.18% EM@10. On the SQA3D test split, it achieves 54.25% EM@1 and 55.26% refined exact match (EM-R), establishing state-of-the-art performance among non-LLM task-specific 3DQA methods.

## Quick start

### 1. Install the environment

The commands below target Linux x86-64 with an NVIDIA GPU, Python 3.10, and PyTorch 2.2.0 with CUDA 11.8. Run them from the repository root.

```bash
conda env create -f environment.yml
conda activate hire3d
python -m pip install torch==2.2.0 torchvision==0.17.0 --index-url https://download.pytorch.org/whl/cu118
python install.py bridgeqa
python -m pip install -r requirements/data.txt
python tools/bridgeqa/check_experiment_matrix.py
```

See the [installation guide](docs/installation.md) for CUDA and compiled-operator checks.

### 2. Prepare data and model assets

1. Follow the [data preparation guide](docs/dataset.md) to obtain ScanNet and ScanQA, prepare point clouds and RGB-D views, and build the ordered answer vocabulary and ranked-view mappings.
2. Obtain the pretrained backbone and BLIP assets listed in the [model assets guide](docs/pretrained_models.md). Keep the datasets, generated mappings, pretrained assets, and trained checkpoints in local storage.

## Evaluate on ScanQA

To evaluate the full HiER-3D model on the ScanQA validation split, set `checkpoint` to the path of your local trained checkpoint.

```bash
export HIRE_ROOT="$PWD"
config="configs/scanqa/mv-scanqa-pointnetpp-swin-sbert-bridgeqa-corrected-batch2.py"
checkpoint="/path/to/your/hier3d_checkpoint.pth"

python tools/bridgeqa/check_integration.py --root "$HIRE_ROOT" --config "$config"
python tools/test.py "$config" "$checkpoint" --split val --work-dir work_dirs/scanqa_val
```

Use the answer vocabulary in the checkpoint’s original order and the validation mapping prepared for the matching ranked-view protocol. Select the checkpoint by validation EM@1 and read EM@10 from the same checkpoint. Evaluation reports fused answers and separate scores from each branch of the same model. If decoder ranking runs out of GPU memory, use the [evaluation batch-size-one configuration](configs/scanqa/mv-scanqa-pointnetpp-swin-sbert-bridgeqa-corrected-batch2-eval-batch1.py).

For training commands and checkpoint initialization, see the [reproduction guide](docs/reproduction.md#check-and-train).

## Repository layout

| Path | Contents |
| --- | --- |
| [`embodiedqa/`](embodiedqa/) | Models, datasets, transforms, and evaluation metrics. |
| [`configs/scanqa/`](configs/scanqa/) | ScanQA experiment configurations. |
| [`tools/`](tools/) | Training, evaluation, and asset checks. |
| [`docs/`](docs/) | Installation, data preparation, model assets, and reproduction guides. |
