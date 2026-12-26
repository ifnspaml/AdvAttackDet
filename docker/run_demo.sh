#!/bin/bash
# Clean run (sets the thresholds), then complete rows of Table III, then the comparison.
set -euo pipefail
H=$(cd "$(dirname "$0")" && pwd)
export ROWS=${ROWS-gaussian saltandpepper fgsm}
[ -d "$IFN_DIR_DATASET/kitti_2015/training/image_2" ] || {
    echo "KITTI 2015 not found, first run: python docker/fetch_data.py"; exit 2; }
# more threads than available cores make the CPU part much slower
export OMP_NUM_THREADS=${OMP_NUM_THREADS:-3}
cd "$OUT_DIR"
mkdir -p pretrained
model=$(find "$IFN_DIR_CHECKPOINT" -type d -name train_ssim_all_0003 | head -1)
ln -sfn "$model" pretrained/train_ssim_all_0003
# without a usable GPU the authors' code takes the CPU
python "$H/device.py" || export CUDA_VISIBLE_DEVICES=""
[ -d "$IFN_DIR_DATASET/kitti_2015/training/depth_occ_1" ] || python "$H/make_depth.py"
[ -f per_image/gaussian_0.npz ] && [ -f pretrained/eval_attack_kitti/threshs.pickle ] ||
    python "$H/run_eval.py" gaussian 0.0 save-thresholds
for p in $ROWS; do
    for i in ${STRENGTHS-1.0 2.0 4.0 8.0 16.0 32.0}; do
        [ -f "per_image/${p}_${i%.0}.npz" ] || python "$H/run_eval.py" "$p" "$i"
    done
done
python "$H/compare.py"
