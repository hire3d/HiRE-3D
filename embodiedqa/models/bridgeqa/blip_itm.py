import os

import torch
import torch.nn.functional as F
from torch import nn

from .blip import create_vit, init_tokenizer, load_checkpoint
from .med import BertConfig, BertModel


DEFAULT_BLIP_CONFIG = os.path.join(
    os.path.dirname(os.path.realpath(__file__)), 'med_config.json')


class BLIPITM(nn.Module):
    """BLIP image-text retrieval model used for question-view selection."""

    def __init__(self,
                 med_config=DEFAULT_BLIP_CONFIG,
                 image_size=384,
                 vit='base',
                 vit_grad_ckpt=False,
                 vit_ckpt_layer=0,
                 embed_dim=256,
                 tokenizer_name_or_path='bert-base-uncased'):
        super().__init__()
        self.visual_encoder, vision_width = create_vit(
            vit, image_size, vit_grad_ckpt, vit_ckpt_layer)
        self.tokenizer = init_tokenizer(tokenizer_name_or_path)
        config = BertConfig.from_json_file(med_config)
        config.encoder_width = vision_width
        self.text_encoder = BertModel(config=config, add_pooling_layer=False)
        self.vision_proj = nn.Linear(vision_width, embed_dim)
        self.text_proj = nn.Linear(config.hidden_size, embed_dim)
        self.itm_head = nn.Linear(config.hidden_size, 2)

    def encode_images(self, images):
        embeds = self.visual_encoder(images)
        return F.normalize(self.vision_proj(embeds[:, 0]), dim=-1)

    def encode_texts(self, texts, device):
        tokens = self.tokenizer(
            texts,
            padding='max_length',
            truncation=True,
            max_length=70,
            return_tensors='pt').to(device)
        output = self.text_encoder(
            tokens.input_ids,
            attention_mask=tokens.attention_mask,
            return_dict=True,
            mode='text')
        return F.normalize(
            self.text_proj(output.last_hidden_state[:, 0]), dim=-1)


def build_blip_itm(pretrained, **kwargs):
    model = BLIPITM(**kwargs)
    if pretrained:
        model, message = load_checkpoint(model, pretrained)
        model.load_message = message
    return model
