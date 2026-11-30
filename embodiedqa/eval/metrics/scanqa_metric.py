import os
from typing import Dict, Optional, Sequence

from mmengine.evaluator import BaseMetric
from mmengine.logging import MMLogger, print_log
from terminaltables import AsciiTable

from embodiedqa.registry import METRICS
from .qa_metric_utils import (build_prediction_records,
                              fusion_weight_diagnostics, write_json)


@METRICS.register_module()
class ScanQAMetric(BaseMetric):
    def __init__(self,
                 topk: Sequence[int] = (1, 10),
                 collect_device: str = 'cpu',
                 prefix: Optional[str] = None,
                 format_only: bool = False,
                 extra_pred_scores_suffix=None,
                 question_type_analysis: bool = True,
                 result_dir: str = '',
                 fusion_weight_key: str = 'bridge_fusion_weight') -> None:
        super(ScanQAMetric, self).__init__(prefix=prefix,
                                            collect_device=collect_device)
        self.topk = tuple(topk)
        self.prefix = prefix
        self.format_only = format_only
        self.extra_pred_scores_suffix = tuple(
            extra_pred_scores_suffix or ())
        self.result_dir = result_dir
        self.question_type_analysis = question_type_analysis
        self.fusion_weight_key = fusion_weight_key

    def process(self, data_batch: dict, data_samples: Sequence[dict]) -> None:
        """Process one batch of data samples and predictions.

        The processed results should be stored in ``self.results``, which will
        be used to compute the metrics when all batches have been processed.

        Args:
            data_batch (dict): A batch of data from the dataloader.
            data_samples (Sequence[dict]): A batch of outputs from the model.
        """
        for data_sample in data_samples:
            eval_ann_info = data_sample['eval_ann_info']
            cpu_pred = dict(
                pred_scores=data_sample['pred_scores'].detach().to('cpu'))
            for suffix in self.extra_pred_scores_suffix:
                key = f'pred_scores{suffix}'
                if key not in data_sample:
                    raise KeyError(
                        f'ScanQAMetric expected model output {key}.')
                cpu_pred[key] = data_sample[key].detach().to('cpu')
            if '_bridge' in self.extra_pred_scores_suffix:
                if self.fusion_weight_key not in data_sample:
                    raise KeyError(
                        'ScanQAMetric expected model output '
                        f'{self.fusion_weight_key}.')
                cpu_pred[self.fusion_weight_key] = float(
                    data_sample[self.fusion_weight_key].detach().cpu())
            self.results.append((eval_ann_info, cpu_pred))

    def ground_eval(self, gt_annos, pred_annos, logger=None,type_suffix=''):

        assert len(pred_annos) == len(gt_annos)
        pred = {}
        gt = {}

        metric_types = ['EM@'+str(k) for k in self.topk]
        if self.question_type_analysis:
            metric_types +=  ['what','where','how','is','which','others']
        metric_types = [t + type_suffix for t in metric_types]
        for metric_type in metric_types:
            pred.update({metric_type: 0})
            gt.update({metric_type: 0})

        for sample_id in range(len(pred_annos)):
            pred_anno = pred_annos[sample_id]
            gt_anno = gt_annos[sample_id]
            pred_scores = pred_anno[
                'pred_scores' + type_suffix]  # (num_cls, )
            gt_answer_labels = gt_anno['gt_answer_labels']
            top_index = pred_scores.argsort(dim=-1, descending=True)[:max(self.topk)]
            if self.question_type_analysis:
                question_type = gt_anno['question_type']
                gt[question_type+type_suffix] += 1
                pred[question_type+type_suffix] += int((gt_answer_labels[top_index[:1]]).any())
            for k in self.topk:
                found = int((gt_answer_labels[top_index[:k]]).any())
                gt['EM@' + str(k) + type_suffix] += 1
                pred['EM@' + str(k) + type_suffix] += found

        header = ['Type']
        header.extend(metric_types)
        ret_dict = {}

        table_columns = [['results']]
        for metric_type in metric_types:
            value = pred[metric_type] / max(gt[metric_type], 1)
            ret_dict[metric_type] = value
            table_columns.append([f'{value:.4f}'])

        table_data = [header]
        table_rows = list(zip(*table_columns))
        table_data += table_rows
        table = AsciiTable(table_data)
        table.inner_footing_row_border = True
        print_log('\n' + table.table, logger=logger)

        return ret_dict

    def compute_metrics(self, results: list) -> Dict[str, float]:
        """Compute the metrics from processed results after all batches have
        been processed.

        Args:
            results (list): The processed results of each batch.

        Returns:
            Dict[str, float]: The computed metrics. The keys are the names of
            the metrics, and the values are corresponding results.
        """
        logger: MMLogger = MMLogger.get_current_instance()  # noqa

        if not results:
            raise ValueError('ScanQAMetric received no prediction results.')
        annotations, preds = zip(*results)
        ret_dict = {}

        answer_candidates = self.dataset_meta.get('answer_candidates')
        score_suffixes = ('',) + self.extra_pred_scores_suffix
        if self.result_dir or self.format_only:
            result_dir = self.result_dir or '.'
            os.makedirs(result_dir, exist_ok=True)
            for suffix in score_suffixes:
                score_key = f'pred_scores{suffix}'
                records = build_prediction_records(
                    annotations,
                    preds,
                    answer_candidates,
                    score_key=score_key,
                    include_gt=not self.format_only,
                    scene_key='scan_id')
                write_json(
                    os.path.join(result_dir, f'test_results{suffix}.json'),
                    records)

            if '_bridge' in self.extra_pred_scores_suffix:
                diagnostics = fusion_weight_diagnostics(
                    annotations, preds, self.fusion_weight_key)
                write_json(
                    os.path.join(
                        result_dir, 'bridge_fusion_diagnostics.json'),
                    diagnostics)
        if self.format_only:
            return ret_dict

        ret_dict = self.ground_eval(annotations, preds, logger=logger)

        for suffix in self.extra_pred_scores_suffix:
            ret_dict.update(self.ground_eval(
                annotations, preds, logger=logger, type_suffix=suffix))
        if '_bridge' in self.extra_pred_scores_suffix:
            summary = fusion_weight_diagnostics(
                annotations, preds, self.fusion_weight_key)['summary']
            for name in ('mean', 'std', 'min', 'p10', 'median', 'p90', 'max'):
                ret_dict[f'bridge_fusion_weight_{name}'] = summary[name]
        return ret_dict
