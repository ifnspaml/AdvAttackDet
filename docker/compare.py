"""Recompute clean metrics and detection rates from the per-image files and compare with the paper."""
import os
import sys

import numpy as np

DIR = os.path.join(os.environ.get('OUT_DIR', '.'), 'per_image')
STRENGTHS = (1, 2, 4, 8, 16, 32)
TABLE3 = {'gaussian': (6, 12, 49, 96, 100, 100), 'saltandpepper': (5, 6, 6, 12, 99, 100),
          'fgsm': (6, 11, 42, 97, 100, 100), 'bim': (6, 7, 28, 74, 98, 99),
          'pgd': (6, 5, 31, 71, 96, 91), 'o-pgd': (6, 9, 26, 62, 99, 100)}
NAMES = ('Abs Rel', 'Sq Rel', 'RMSE', 'RMSE log', 'd<1.25', 'd<1.25^2', 'd<1.25^3')
TABLE1 = (0.101, 1.030, 6.137, 0.162, 0.894, 0.972, 0.990)
CELL_TOL, MEAN_TOL = 10.0, 5.0
REQUIRED = os.environ.get('ROWS', 'gaussian saltandpepper fgsm').split()


def consistencies(name):
    with np.load(os.path.join(DIR, name + '.npz')) as f:
        return np.stack([f[k] for k in ('rgb_seg', 'rgb_depth', 'seg_depth')]), f['confusion'].sum(0), \
            f['depth'].mean(0), f['authors_flag'], f['depth_rect'].mean(0), f['focal_factor']


def miou(conf):
    inter = np.diag(conf)[:19].astype(float)
    union = conf.sum(1)[:19] + conf.sum(0)[:19] - inter
    return 100 * np.mean(inter[union > 0] / union[union > 0])


def main():
    clean, conf, depth, _, rect, factor = consistencies('gaussian_0')
    thr = np.percentile(clean, 5, axis=1)
    ok = abs(miou(conf) - 51.6) <= 0.5
    print('criterion, fixed before the first run: clean mIoU within 0.5 points and depth metrics within 2 %;')
    print('each detection rate within 10 points of Table III (KITTI) and the mean of each row within 5')
    print(f'clean, {clean.shape[1]} images | mIoU {miou(conf):.2f} (paper 51.6) {"ok" if ok else "OUT OF TOLERANCE"}')
    for name, ours, paper in zip(NAMES, depth, TABLE1):
        good = abs(ours - paper) <= 0.02 * paper
        ok &= bool(good)
        print(f'  {name:9} {ours:.4f} (paper {paper}) {"ok" if good else "OUT OF TOLERANCE"}')
    print(f'  information: with the focal length of P_rect_02 (ground truth x {factor.min():.3f} to {factor.max():.3f}): '
          + ', '.join(f'{n} {v:.3f}' for n, v in zip(NAMES, rect)))
    print('  mean consistencies (m,x) (x,d) (m,d):', np.round(clean.mean(1), 3), '(paper 0.21 0.36 0.44; not in the criterion)')
    fpr = 100 * np.mean((clean < thr[:, None]).sum(0) >= 2)
    print(f'  thresholds {np.round(thr, 4)}; false positive rate of the majority vote {fpr:.1f} %')
    for row, paper in TABLE3.items():
        if not all(os.path.exists(os.path.join(DIR, f'{row}_{s}.npz')) for s in STRENGTHS):
            print(f'{row:14} not run completely' + (' (required)' if row in REQUIRED else ''))
            for s, value in zip(STRENGTHS, paper):
                if os.path.exists(os.path.join(DIR, f'{row}_{s}.npz')):
                    cons, conf, *_ = consistencies(f'{row}_{s}')
                    rate = 100 * np.mean((cons < thr[:, None]).sum(0) >= 2)
                    print(f'{"":14} strength {s}: {rate:.1f} (paper {value}), mIoU {miou(conf):.1f}')
            ok &= row not in REQUIRED
            continue
        ours, quality = [], []
        for s in STRENGTHS:
            cons, conf, _, flag, _, _ = consistencies(f'{row}_{s}')
            hit = (cons < thr[:, None]).sum(0) >= 2
            if not np.array_equal(hit, flag > 0.5):
                print(f'  WARNING {row} {s}: {np.sum(hit != (flag > 0.5))} flags differ from the authors\' code')
            ours.append(100 * hit.mean())
            quality.append(miou(conf))
        diff = np.abs(np.array(ours) - paper)
        good = diff.max() <= CELL_TOL and abs(np.mean(ours) - np.mean(paper)) <= MEAN_TOL
        ok &= bool(good)
        print(f'{row:14} ours ' + ' '.join(f'{v:5.1f}' for v in ours) + f' | mean {np.mean(ours):.1f}')
        print(f'{"":14} paper' + ' '.join(f'{v:5d}' for v in paper) + f' | mean {np.mean(paper):.1f} | '
              f'max diff {diff.max():.1f} {"ok" if good else "OUT OF TOLERANCE"}')
        print(f'{"":14} mIoU ' + ' '.join(f'{v:5.1f}' for v in quality))
    print('[demo] RESULT:', 'PASS' if ok else 'FAIL')
    return 0 if ok else 1


if __name__ == '__main__':
    sys.exit(main())
