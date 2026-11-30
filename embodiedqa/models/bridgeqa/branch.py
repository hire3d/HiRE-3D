import json
import os
import random
from typing import Dict, List, Optional

import torch
import torch.nn as nn
import torch.nn.functional as F
from mmengine.model import BaseModule
from torch import Tensor

from embodiedqa.registry import MODELS

from .blip import load_checkpoint
from .blip_vqa_3d import BLIP_VQA3D


@MODELS.register_module()
class BridgeQABranch(BaseModule):
    """BridgeQA's BLIP + Twin-Transformer branch for HiRE-3D.

    The first image in each sample is the question-selected view. Dense
    ADVP/MFSB features are sampled by HiRE-3D before being passed here as the
    3D scene tokens consumed by the twin branch.
    """

    def __init__(self,
                 num_answers: int,
                 scene_size: int = 768,
                 pretrained: Optional[str] = None,
                 tokenizer_name_or_path: str = 'bert-base-uncased',
                 answer_vocab_file: Optional[str] = None,
                 image_size: int = 480,
                 vit: str = 'base',
                 use_text_decoder: bool = True,
                 share_decoder: bool = True,
                 use_scene_classifier: bool = False,
                 use_scene_classifier_2d3d: bool = False,
                 k_test: int = 256,
                 decoder_loss_weight: float = 3.0,
                 classifier_loss_weight: float = 1.0,
                 score_fusion_weight: float = 0.5,
                 score_fusion_mode: str = 'confidence',
                 confidence_floor: float = 0.05,
                 freeze_visual_encoder: bool = False,
                 init_cfg=None):
        super().__init__(init_cfg=init_cfg)
        if not isinstance(num_answers, int) or num_answers < 1:
            raise ValueError('num_answers must be a positive integer.')
        if not isinstance(k_test, int) or not 1 <= k_test <= num_answers:
            raise ValueError(
                'k_test must be in [1, num_answers], got '
                f'{k_test} for {num_answers} answers.')
        if decoder_loss_weight < 0 or classifier_loss_weight < 0:
            raise ValueError('BridgeQA loss weights must be non-negative.')
        self.num_answers = num_answers
        self.answer_vocab_file = answer_vocab_file
        self.image_size = image_size
        self.k_test = k_test
        self.decoder_loss_weight = decoder_loss_weight
        self.classifier_loss_weight = classifier_loss_weight
        self.score_fusion_weight = score_fusion_weight
        if not 0.0 <= score_fusion_weight <= 1.0:
            raise ValueError('score_fusion_weight must be in [0, 1].')
        if score_fusion_mode not in ('fixed', 'confidence'):
            raise ValueError(
                'score_fusion_mode must be "fixed" or "confidence".')
        if not 0.0 < confidence_floor <= 1.0:
            raise ValueError('confidence_floor must be in (0, 1].')
        self.score_fusion_mode = score_fusion_mode
        self.confidence_floor = confidence_floor
        self._answer_candidates = None
        self._answer_candidate_tokens = None

        self.model = BLIP_VQA3D(
            image_size=image_size,
            vit=vit,
            scene_size=scene_size,
            num_answers=num_answers,
            use_text_decoder=use_text_decoder,
            share_decoder=share_decoder,
            use_scene_classifier=use_scene_classifier,
            use_scene_classifier_2d3d=use_scene_classifier_2d3d,
            scene_feature_position='paralleltwin',
            tokenizer_name_or_path=tokenizer_name_or_path,
            collect_attention=False)

        if pretrained:
            if not os.path.isfile(pretrained):
                raise FileNotFoundError(
                    f'BridgeQA BLIP checkpoint does not exist: {pretrained}')
            self.model, self.load_message = load_checkpoint(
                self.model, pretrained)
            # The pretrained BLIP checkpoint has only the main BERT branch.
            # Re-copy it after loading so the Twin branch starts identically.
            self.model.copy_weights()

        if freeze_visual_encoder:
            for parameter in self.model.visual_encoder.parameters():
                parameter.requires_grad = False

        self.register_buffer(
            'blip_mean',
            torch.tensor((0.48145466, 0.4578275, 0.40821073)).view(
                1, 3, 1, 1),
            persistent=False)
        self.register_buffer(
            'blip_std',
            torch.tensor((0.26862954, 0.26130258, 0.27577711)).view(
                1, 3, 1, 1),
            persistent=False)
        if self.use_text_decoder:
            self._load_answer_candidates()

    @property
    def use_text_decoder(self) -> bool:
        return self.model.use_text_decoder

    def preprocess_selected_view(self, images: Tensor) -> Tensor:
        """Convert an original BGR selected view to BLIP RGB normalization."""
        if images.ndim != 4:
            raise ValueError(
                f'Expected raw selected views with shape (B,C,H,W), got '
                f'{tuple(images.shape)}')
        if images.shape[1] != 3:
            raise ValueError(
                'BridgeQA BLIP input must have exactly three BGR channels, '
                f'got {images.shape[1]}.')
        image = images[:, [2, 1, 0]].float() / 255.0
        image = image.clamp(0, 1)
        image = F.interpolate(
            image,
            size=(self.image_size, self.image_size),
            mode='bicubic',
            align_corners=False,
            antialias=True)
        return (image - self.blip_mean) / self.blip_std

    @staticmethod
    def _questions(batch_data_samples) -> List[str]:
        return [sample.question for sample in batch_data_samples]

    @staticmethod
    def _training_answers(batch_data_samples) -> List[str]:
        answers = []
        for sample in batch_data_samples:
            candidates = list(getattr(sample, 'answer_list', []) or [])
            answers.append(random.choice(candidates) if candidates else '')
        return answers

    @staticmethod
    def _answer_targets(batch_data_samples) -> Tensor:
        return torch.stack([
            sample.gt_answer.answer_labels for sample in batch_data_samples
        ]).float()

    @staticmethod
    def _group_cross_entropy(logits: Tensor, targets: Tensor) -> Tensor:
        correct_mass = (F.softmax(logits, dim=1) * targets).sum(dim=1)
        return -(correct_mass + 1e-6).log().mean()

    @staticmethod
    def _scene_mask(scene_tokens: Tensor,
                    scene_mask: Optional[Tensor]) -> Tensor:
        if scene_mask is None:
            return torch.ones(
                scene_tokens.shape[:2],
                dtype=torch.long,
                device=scene_tokens.device)
        if scene_mask.shape != scene_tokens.shape[:2]:
            raise ValueError(
                'scene_mask must have shape (B,L), got '
                f'{tuple(scene_mask.shape)} for scene tokens '
                f'{tuple(scene_tokens.shape)}.')
        return scene_mask.long()

    def _validate_inputs(self, images: Tensor, scene_tokens: Tensor,
                         batch_data_samples) -> None:
        if scene_tokens.ndim != 3:
            raise ValueError(
                'BridgeQA scene tokens must have shape (B,L,C), got '
                f'{tuple(scene_tokens.shape)}.')
        expected_scene_size = self.model.linear_scene_object[0].in_features
        if scene_tokens.shape[-1] != expected_scene_size:
            raise ValueError(
                'BridgeQA scene token dimension does not match scene_size: '
                f'{scene_tokens.shape[-1]} != {expected_scene_size}.')
        batch_size = scene_tokens.shape[0]
        if images.shape[0] != batch_size or len(
                batch_data_samples) != batch_size:
            raise ValueError(
                'BridgeQA image, scene-token, and data-sample batch sizes '
                'must match.')

    def loss(self,
             images: Tensor,
             scene_tokens: Tensor,
             batch_data_samples,
             scene_mask: Optional[Tensor] = None) -> Dict[str, Tensor]:
        self._validate_inputs(images, scene_tokens, batch_data_samples)
        image = self.preprocess_selected_view(images)
        output = self.model(
            image=image,
            question=self._questions(batch_data_samples),
            answer=self._training_answers(batch_data_samples),
            train=True,
            scene_object_embeds=scene_tokens,
            scene_object_mask=self._scene_mask(scene_tokens, scene_mask),
            data_dict={})

        losses = {}
        if self.use_text_decoder:
            decoder_output = output[0]
            if isinstance(decoder_output, tuple):
                decoder_loss, scene_logits, fused_logits = decoder_output
                targets = self._answer_targets(batch_data_samples)
                losses['loss_bridge_scene_cls'] = (
                    self.classifier_loss_weight *
                    self._group_cross_entropy(scene_logits, targets))
                if fused_logits is not None:
                    losses['loss_bridge_2d3d_cls'] = (
                        self.classifier_loss_weight *
                        self._group_cross_entropy(fused_logits, targets))
            else:
                decoder_loss = decoder_output
            losses['loss_bridge_decoder'] = (
                self.decoder_loss_weight * decoder_loss)
            return losses

        score_bundle = output[0]
        logits = score_bundle[0] if isinstance(score_bundle, tuple) \
            else score_bundle
        losses['loss_bridge_cls'] = (
            self.classifier_loss_weight * self._group_cross_entropy(
                logits, self._answer_targets(batch_data_samples)))
        return losses

    def _load_answer_candidates(self) -> List[str]:
        if self._answer_candidates is not None:
            return self._answer_candidates
        if not self.answer_vocab_file:
            raise RuntimeError(
                'answer_vocab_file is required for BridgeQA decoder ranking')
        with open(self.answer_vocab_file, 'r', encoding='utf-8') as file:
            raw = json.load(file)

        if isinstance(raw, list) and raw and isinstance(raw[0], dict):
            if 'answers' in raw[0]:
                answers = sorted({
                    answer for item in raw for answer in item['answers']
                })
            else:
                answers = sorted(raw[0].keys())
        elif isinstance(raw, list):
            answers = list(raw)
        elif isinstance(raw, dict):
            answers = sorted(raw.keys())
        else:
            raise TypeError(
                f'Unsupported answer vocabulary format in '
                f'{self.answer_vocab_file}')

        if not all(isinstance(answer, str) for answer in answers):
            raise TypeError('Every BridgeQA answer candidate must be a string.')
        if len(answers) != len(set(answers)):
            raise ValueError(
                'BridgeQA answer vocabulary contains duplicate entries.')
        if len(answers) != self.num_answers:
            raise ValueError(
                f'BridgeQA answer vocabulary has {len(answers)} entries, '
                f'but the model expects {self.num_answers}')
        self._answer_candidates = answers
        return answers

    def _answer_tokens(self, device) -> Dict[str, Tensor]:
        """Tokenize the fixed ranking vocabulary once per process."""
        if self._answer_candidate_tokens is None:
            encoded = self.model.tokenizer(
                self._load_answer_candidates(),
                padding='longest',
                return_tensors='pt')
            input_ids = encoded.input_ids
            input_ids[:, 0] = self.model.tokenizer.bos_token_id
            self._answer_candidate_tokens = {
                'input_ids': input_ids.cpu(),
                'attention_mask': encoded.attention_mask.cpu(),
            }
        return {
            name: value.to(device=device, non_blocking=True)
            for name, value in self._answer_candidate_tokens.items()
        }

    @staticmethod
    def _normalize_scores(scores: Tensor) -> Tensor:
        if scores.ndim != 2:
            raise ValueError(
                'Answer scores must have shape (B,num_answers), got '
                f'{tuple(scores.shape)}.')
        if not bool(torch.isfinite(scores).all().item()):
            raise FloatingPointError('Answer scores contain NaN or Inf.')
        if bool((scores >= 0).all().item()):
            denominator = scores.sum(dim=1, keepdim=True)
            normalized = scores / denominator.clamp_min(1e-12)
            fallback = F.softmax(scores, dim=1)
            normalized = torch.where(denominator > 0, normalized, fallback)
        else:
            normalized = F.softmax(scores, dim=1)
        if not bool(torch.isfinite(normalized).all().item()):
            raise FloatingPointError(
                'Normalized answer scores contain NaN or Inf.')
        return normalized

    def fuse_scores(self,
                    hire_scores: Tensor,
                    bridge_scores: Tensor):
        """Fuse answer distributions with optional per-sample confidence."""
        if hire_scores.shape != bridge_scores.shape:
            raise ValueError(
                'HiRE and Bridge answer scores must have identical shapes, '
                f'got {tuple(hire_scores.shape)} and '
                f'{tuple(bridge_scores.shape)}.')
        hire_scores = self._normalize_scores(hire_scores)
        bridge_scores = self._normalize_scores(bridge_scores)
        base_weight = hire_scores.new_tensor(self.score_fusion_weight)
        if self.score_fusion_mode == 'fixed':
            bridge_weight = base_weight.expand(
                hire_scores.shape[0], 1)
        else:
            def confidence(scores):
                entropy = -(
                    scores.clamp_min(1e-12) *
                    scores.clamp_min(1e-12).log()
                ).sum(dim=1, keepdim=True)
                support = (scores > 1e-12).sum(
                    dim=1, keepdim=True).clamp_min(2)
                normalizer = support.to(entropy.dtype).log()
                return (1.0 - entropy / normalizer).clamp(
                    min=self.confidence_floor, max=1.0)

            hire_mass = (1.0 - base_weight) * confidence(hire_scores)
            bridge_mass = base_weight * confidence(bridge_scores)
            bridge_weight = bridge_mass / (
                hire_mass + bridge_mass).clamp_min(1e-12)

        fused = (
            (1.0 - bridge_weight) * hire_scores +
            bridge_weight * bridge_scores)
        fused = fused / fused.sum(dim=1, keepdim=True).clamp_min(1e-12)
        return fused, bridge_weight

    def predict(self,
                images: Tensor,
                scene_tokens: Tensor,
                batch_data_samples,
                scene_mask: Optional[Tensor] = None) -> Dict[str, Tensor]:
        self._validate_inputs(images, scene_tokens, batch_data_samples)
        image = self.preprocess_selected_view(images)
        answer = (self._answer_tokens(scene_tokens.device)
                  if self.use_text_decoder else None)
        output = self.model(
            image=image,
            question=self._questions(batch_data_samples),
            answer=answer,
            train=False,
            inference='rank',
            k_test=self.k_test,
            scene_object_embeds=scene_tokens,
            scene_object_mask=self._scene_mask(scene_tokens, scene_mask),
            data_dict={})

        score_bundle = output[1] if self.use_text_decoder else output[0]
        if isinstance(score_bundle, tuple):
            combined, scene_scores, image_scores, fused_scores = score_bundle
        else:
            combined = score_bundle
            scene_scores = image_scores = fused_scores = None

        result = {'scores': self._normalize_scores(combined)}
        for name, scores in (
                ('scene_scores', scene_scores),
                ('image_scores', image_scores),
                ('fused_scores', fused_scores)):
            if scores is not None:
                result[name] = self._normalize_scores(scores)
        return result
