# Pretrained model assets

The configurations use the following local paths. Download the assets from their original providers and keep them in the listed directories on the machine where you run the code.

| Asset | Local path | Source and use |
| --- | --- | --- |
| Swin-B | `embodiedqa/models/microsoft/swin-base-patch4-window7-224-in22k/` | [Microsoft Swin model card](https://huggingface.co/microsoft/swin-base-patch4-window7-224-in22k). Retain model files and configuration together. |
| MPNet | `embodiedqa/models/sentence-transformers/all-mpnet-base-v2/` | [Sentence Transformers model card](https://huggingface.co/sentence-transformers/all-mpnet-base-v2). Retain the model and tokenizer files together. |
| BLIP VQA initialization | `pretrained/bridgeqa/ckpts/model_base_vqa_capfilt_large.pth` | The [official BLIP VQA configuration](https://github.com/salesforce/BLIP/blob/main/configs/vqa.yaml) identifies the checkpoint. |
| BLIP COCO retrieval (ViT-L) | `pretrained/bridgeqa/ckpts/model_large_retrieval_coco.pth` | In the [official BLIP checkpoint table](https://github.com/salesforce/BLIP#finetuned-checkpoints), select the ViT-L entry in “Image-Text Retrieval (COCO).” Used to build ranked-view mappings. |
| Uncased BERT tokenizer | `pretrained/bridgeqa/tokenizer/bert-base-uncased/` | [BERT tokenizer files](https://huggingface.co/google-bert/bert-base-uncased/tree/main). The integration check expects `vocab.txt` and `tokenizer_config.json`. |
| HiRE A3 initialization | Set `HIRE_A3_CHECKPOINT` to a compatible local A3 checkpoint. | A3c and A4 initialize the HiRE path from A3. The default is a relative-to-project run path. The training and evaluation examples use separate destinations for their output. |

Set `HIRE_ROOT` if the configured project assets use a different root. In normal usage run from the checkout root, where dataset pipeline paths are resolved. Keep model snapshots and checkpoints outside Git, including the two backbone directories nested inside the Python package.

Only load checkpoints, preprocessed pickles and view mappings from sources you trust. These paths are consumed by loaders that can deserialize Python objects. If evaluating a published checkpoint, verify its digest and the answer-vocabulary ordering before running inference.
