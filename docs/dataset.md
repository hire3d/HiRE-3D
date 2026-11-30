# Dataset preparation

Download datasets and annotations from the [ScanNet](https://github.com/ScanNet/ScanNet) and [ScanQA](https://github.com/ATR-DBI/ScanQA) projects under their respective access and use terms. Keep all prepared assets under the ignored `data/` directory. Unless otherwise stated, paths throughout this guide are relative to this repository.

## ScanQA directory layout

```text
data/
├── qa/
│   ├── ScanQA_v1.0_train.json
│   ├── ScanQA_v1.0_val.json
│   └── ScanQA_v1.0_test_wo_obj.json
├── scannet/
│   ├── scans/<scene_id>/              # train/val .sens and scene metadata
│   ├── scans_test/<scene_id>/         # test .sens and scene metadata
│   ├── meta_data/
│   │   ├── scannetv2_train.txt
│   │   ├── scannetv2_val.txt
│   │   ├── scannetv2_test.txt
│   │   └── nyu40_labels.csv
│   ├── scannet_data/                  # processed scene-level point/box arrays
│   ├── posed_images/<scene_id>/       # RGB, depth, poses, camera intrinsics
│   └── posed_images_test/<scene_id>/  # corresponding test assets
├── mv_scannetv2_infos_train.pkl
├── mv_scannetv2_infos_val.pkl
├── mv_scannetv2_infos_test.pkl
└── bridgeqa/precomputed/
    ├── scanqa_answer_vocab_train_val.json
    ├── scanqa_i2t_hire_train.pkl
    ├── scanqa_i2t_hire_val.pkl
    └── scanqa_i2t_hire_test.pkl
```

1. Follow the upstream [ScanQA ScanNet preprocessing instructions](https://github.com/ATR-DBI/ScanQA#data-preparation) for scene-level data. The converters here consume prepared `*_aligned_vert.npy` and `*_aligned_bbox.npy` files for train/validation and `*_vert.npy` for test. In particular, extracting RGB-D frames does not generate the scene-level point arrays. The info generator also reads ScanNet split files and expects `nyu40_labels.csv` with `nyu40class` and `nyu40id` columns in `meta_data/`.
2. Extract frames and poses from ScanNet `.sens` files, then build the split-specific info indexes. If you already have compatible frames, poses and both camera intrinsics, start with the index generator.

```bash
python embodiedqa/converter/generate_image_scannetv2.py --dataset_folder data/scannet
python embodiedqa/converter/create_scannetv2_info_pkl.py \
  --dataset_folder data/scannet --output_dir data
```

3. Build the corrected ScanQA candidate vocabulary from the configured train and validation annotations using the same frequency and tie-breaking order. When evaluating an existing checkpoint, verify the full answer ordering against the artifact used to train it. The size check alone cannot establish index compatibility.

```bash
python tools/bridgeqa/build_answer_vocab.py \
  --qa-file data/qa/ScanQA_v1.0_train.json \
  --qa-file data/qa/ScanQA_v1.0_val.json \
  --output data/bridgeqa/precomputed/scanqa_answer_vocab_train_val.json \
  --order bridge --expected-size 11510
```

4. A2 and later configurations need aligned ranked-view mappings. The following example generates a **question-text-based validation map**. Repeat for train and test, changing the question file and output name. For test, use `ScanQA_v1.0_test_wo_obj.json`, `posed_images_test` and `scanqa_i2t_hire_test.pkl`.

```bash
qa_file=data/qa/ScanQA_v1.0_val.json
views_root=data/scannet/posed_images
mapping=data/bridgeqa/precomputed/scanqa_i2t_hire_val.pkl

python tools/bridgeqa/generate_view_mapping.py \
  --qa-files "$qa_file" --views-root "$views_root" \
  --retrieval-checkpoint pretrained/bridgeqa/ckpts/model_large_retrieval_coco.pth \
  --tokenizer-name-or-path pretrained/bridgeqa/tokenizer/bert-base-uncased \
  --output "$mapping" --topk 20

python tools/bridgeqa/validate_view_mapping.py \
  --mapping "$mapping" --qa-files "$qa_file" --views-root "$views_root" \
  --expected-topk 20 --require-manifest
```

If the target run used declaration text, provide the matching file with `--declarations` during generation and reproduce the same inputs. A question-only rebuild can yield different scores and view order. Keep each mapping with its manifest, verify complete question coverage and view/score alignment, and use the same view roots during generation and validation. For exact evaluation, use the validated mapping and ordered vocabulary recorded for that checkpoint.
