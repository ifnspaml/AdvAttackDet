"""Run the authors' JointEvaluator (eval_joint.py) and also save per-image values.

Usage: run_eval.py TYPE STRENGTH [save-thresholds | part=K/N]
part=K/N evaluates only every N-th image, starting at K = 0 ... N-1, so that a long cell can be computed
in several runs; the last part joins them. Only for the attacks without random numbers (fgsm, bim, o-pgd).
Options are those of evaluate_attacks_kitti.sh. Attack, model, metrics and detector are the
authors' code; this file only records, per image, the three edge consistencies, the authors'
detection flags, a confusion matrix and depth errors computed here with numpy. The depth errors are
also computed for the ground truth rescaled from the focal length of K_02 to that of P_rect_02.
"""
import itertools
import os
import random
import sys
import time

import numpy as np
import torch

from arguments import JointEvaluationArguments
from eval_joint import JointEvaluator


def focal_factor(depth_file):
    """Focal length of P_rect_02 divided by the one that kitti_2015_generate_depth.py uses (line 20, K_02)."""
    name = os.path.basename(depth_file)[:6] + '.txt'
    folder = os.path.join(os.environ['IFN_DIR_DATASET'], 'kitti_2015', 'training', 'calib_cam_to_cam')
    with open(os.path.join(folder, name)) as f:
        lines = f.read().splitlines()
    k = lines[19].split()
    rect = next(line for line in lines if line.startswith('P_rect_02:')).split()
    if k[0] != 'K_02:':
        raise ValueError(f'line 20 of {name} is not K_02')
    return float(rect[1]) / ((float(k[1]) + float(k[5])) / 2)


def depth_metrics(gt, pred):
    pred = np.clip(pred * np.median(gt) / np.median(pred), 1e-3, 80)
    ratio = np.maximum(gt / pred, pred / gt)
    return [np.mean(np.abs(gt - pred) / gt), np.mean((gt - pred) ** 2 / gt), np.sqrt(np.mean((gt - pred) ** 2)),
            np.sqrt(np.mean(np.log(gt / pred) ** 2)), *(np.mean(ratio < 1.25 ** k) for k in (1, 2, 3))]


class Part:
    """Every n-th batch of a loader, starting at k."""
    def __init__(self, loader, k, n):
        self.loader, self.k, self.n = loader, k, n

    def __iter__(self):
        return itertools.islice(iter(self.loader), self.k, None, self.n)


class RecordingEvaluator(JointEvaluator):
    part = (0, 1)

    def _init_validation_loaders(self, opt):
        super()._init_validation_loaders(opt)
        self.joint_validation_loader = Part(self.joint_validation_loader, *self.part)

    def _init_validation(self, opt):
        super()._init_validation(opt)
        self.confusions, self.depth_errors, self.depth_errors_rect, self.factors = [], [], [], []

    def _validate_batch_joint(self, model, batch, depth_score, depth_ratios, depth_images,
                              seg_score, seg_images, *args):
        super()._validate_batch_joint(model, batch, depth_score, depth_ratios, depth_images,
                                      seg_score, seg_images, *args)
        gt, pred = (t.numpy().ravel().astype(np.int64) for t in seg_images[-1][1:])
        ok = gt < 19
        self.confusions.append(np.bincount(gt[ok] * 20 + pred[ok], minlength=400).reshape(20, 20))
        gt, pred = (t.numpy().ravel().astype(np.float64) for t in depth_images[-1][1:])
        pred, gt = pred[gt > 0], gt[gt > 0]
        factor = focal_factor(batch[0]['filename']['depth', 0, -1][0])
        self.factors.append(factor)
        self.depth_errors.append(depth_metrics(gt, pred))
        self.depth_errors_rect.append(depth_metrics(gt * factor, pred))


def main():
    kind, strength = sys.argv[1], sys.argv[2]
    first = 'save-thresholds' in sys.argv[3:]
    k, n = next((map(int, a[5:].split('/')) for a in sys.argv[3:] if a.startswith('part=')), (0, 1))
    if n > 1 and kind not in ('fgsm', 'bim', 'o-pgd'):
        raise SystemExit(f'{kind} uses random numbers and cannot be computed in parts')
    RecordingEvaluator.part = (k, n)
    sys.argv = ['eval_joint.py', '--sys-best-effort-determinism', '--model-name', 'eval_attack_kitti',
                '--model-load', 'train_ssim_all_0003/checkpoints/epoch_20/',
                '--joint-validation-loaders', 'kitti_2015_train',
                '--joint-validation-resize-width', '640', '--joint-validation-resize-height', '192',
                '--joint-validation-perturbation-type', kind,
                '--joint-validation-perturbation-strength', strength, '--eval-run-detection']
    if not first:
        sys.argv.append('--eval-dont-save-threshs')
    opt = JointEvaluationArguments().parse()
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False
    np.random.seed(1)
    torch.manual_seed(1)
    torch.cuda.manual_seed(1)
    random.seed(1)

    start = time.time()
    evaluator = RecordingEvaluator(opt)
    evaluator.evaluate()
    det = evaluator.detection_model
    out = os.path.join(os.environ['OUT_DIR'], 'per_image')
    os.makedirs(out, exist_ok=True)
    name = os.path.join(out, f'{kind}_{float(strength):g}')
    values = dict(rgb_seg=det.cons_rgb_seg, rgb_depth=det.cons_rgb_depth, seg_depth=det.cons_seg_depth,
                  authors_flag=det.scores['det_overall'], confusion=evaluator.confusions,
                  depth=evaluator.depth_errors, depth_rect=evaluator.depth_errors_rect,
                  focal_factor=evaluator.factors)
    np.savez(name + (f'.part{k}of{n}.npz' if n > 1 else '.npz'), **values)
    parts = [f'{name}.part{i}of{n}.npz' for i in range(n)]
    if n > 1 and all(map(os.path.exists, parts)):
        files = [np.load(p) for p in parts]
        joined = {}
        for key in values:
            joined[key] = np.zeros((sum(len(f[key]) for f in files),) + files[0][key].shape[1:], files[0][key].dtype)
            for i, f in enumerate(files):
                joined[key][i::n] = f[key]
        np.savez(name + '.npz', **joined)
    print(f'[eval] {kind} {strength}: {len(evaluator.confusions)} images, {time.time() - start:.0f} s '
          f'on {evaluator._pretty_device_name()}')


if __name__ == '__main__':
    main()
