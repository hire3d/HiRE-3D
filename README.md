# HiRE-3D: Hierarchical Relation-Enhanced 3D Question Answering via Mixture-of-Experts

<p align="center">
  <img width="100%" src="docs\HiRE-3D.png">
</p>

> **Note:** This is the official repository for the paper "HiRE-3D". 
> This repository has been fully anonymized and prepared for the **ACM MM Double-Blind Review** process. All author identities, affiliations, and identifying links have been removed.

## 🔍 Abstract
While recent parameter-heavy 3D Large Vision-Language Models (3D-LLMs) have advanced 3D Question Answering (3DQA), their reliance on massive pre-training data and billions of parameters significantly limits deployment efficiency. In contrast, efficient train-from-scratch architectures offer a lightweight alternative, yet they face a systematic bottleneck in the perception-to-reasoning pipeline: (i) conventional global aggregation discards fine-grained details and suffers from cross-view geometric redundancies; and (ii) static dense networks fail to adapt to heterogeneous reasoning conflicts (e.g., spatial logic vs. counting).
To address these challenges, we introduce HiRE-3D, a novel end-to-end framework featuring Hierarchical Multi-View Perception and Reasoning via Expert Routing. Our method tightly couples a Hierarchical View Encoder (HVE) with a Sparse Mixture-of-Experts Reasoning (SMER) module. The HVE progressively refines multi-view features via smart pooling and geometric graph attention to explicitly suppress duplicate object detections. Subsequently, SMER leverages dynamic Top-k routing to decouple diverse reasoning paths, effectively utilizing the disentangled visual tokens provided by HVE.
Extensive experiments demonstrate that HiRE-3D achieves state-of-the-art performance among train-from-scratch methods on both the ScanQA and SQA3D benchmarks, highlighting its robust cross-dataset generalization and superior reasoning adaptability without relying on massive external pre-training.

## 🛠️ Installation

Please refer to the [installation guide](docs/installation.md) to set up the environment. 
*(Note: Ensure you are using Python 3.8+ and PyTorch 1.10+)*

## 📋 Dataset Preparation

We evaluate our model on two standard benchmarks: **ScanQA** and **SQA3D**. 
Please refer to [data preparation](docs/dataset.md) for instructions on downloading and preprocessing the ScanNet v2 point clouds and the corresponding QA annotation files.

## 🚀 Training

- **Training HiRE-3D on the ScanQA dataset:**
  ```shell
  CUDA_VISIBLE_DEVICES=0,1,2,3 torchrun --nproc_per_node=4 tools/train.py \
  configs/scanqa/hire3d_gat_moe_scanqa.py --work-dir=work_dirs/scanqa/hire3d_gat_moe --launcher pytorch
  ```

- **Training HiRE-3D on the SQA3D dataset:**
  ```shell
  CUDA_VISIBLE_DEVICES=0,1,2,3 torchrun --nproc_per_node=4 tools/train.py \
  configs/sqa3d/hire3d_gat_moe_sqa3d.py --work-dir=work_dirs/sqa3d/hire3d_gat_moe --launcher pytorch
  ```
*(Note: Evaluation on the validation set is automatically incorporated at the end of each `interval` epoch during training.)*

## 🤖 Inference

- **Evaluation of trained models on the ScanQA test dataset:**
  ```shell
  CUDA_VISIBLE_DEVICES=0,1,2,3 torchrun --nproc_per_node=4 tools/test.py \
  configs/scanqa/hire3d_gat_moe_scanqa.py work_dirs/scanqa/hire3d_gat_moe/best_EM@1_epoch_<epoch_id>.pth \
  --work-dir=work_dirs/scanqa_test --launcher pytorch
  ```
  *To submit to the official ScanQA benchmark, please upload the generated `test_result.json` located in the `work_dirs/scanqa_test` directory to EvalAI.*

- **Evaluation of trained models on the SQA3D test dataset:**
  ```shell
  CUDA_VISIBLE_DEVICES=0,1,2,3 torchrun --nproc_per_node=4 tools/test.py \
  configs/sqa3d/hire3d_gat_moe_sqa3d.py work_dirs/sqa3d/hire3d_gat_moe/best_EM@1_epoch_<epoch_id>.pth \
  --work-dir=work_dirs/sqa3d_test --launcher pytorch
  ```

## 🔗 Citation

*(The citation details are temporarily removed for the double-blind review process. They will be updated upon acceptance.)*

```bibtex
@inproceedings{anonymous2024hire3d,
  title={HiRE-3D: Hierarchical Relation-Enhanced 3D Question Answering via Mixture-of-Experts},
  author={Anonymous Authors},
  booktitle={Under Review at ACM Multimedia (ACM MM)},
  year={2026}
}

## 📄 License
This repository is released under the [MIT License](LICENSE).

## 👏 Acknowledgements
We sincerely thank the anonymous reviewers for their time and valuable feedback. We also acknowledge the creators of the ScanQA and SQA3D datasets for providing the benchmarks that made this research possible.
