---
venue: IROS
year: 2022
repo: ifnspaml__AdvAttackDet
url: https://github.com/ifnspaml/AdvAttackDet
commit: bc8d6c8
paper: Detecting Adversarial Perturbations in Multi-Task Perception
languages: Python
ros: none
upstream_docker: none
replication_files: Dockerfile, .dockerignore, docker/fetch_data.py, docker/device.py, docker/make_depth.py, docker/run_eval.py, docker/run_demo.sh, docker/compare.py, docker/opgd_step.patch
base_image: python:3.8-slim-bullseye (+ torch 1.8.2; first replication with +cu102, this branch with +cu111)
gpu_required: optional (the CPU gives the same numbers, slower)
data: "downloaded: KITTI 2015 scene flow, semantics and calibration (2.0 GB, official host), authors' json files and model (107 MB, Google Drive)"
demo: "released model on the 200 KITTI 2015 images: clean metrics, then detection rates for Gaussian, salt-and-pepper and FGSM at 6 strengths"
run_command: "docker build -t advattackdet:demo . ; docker run --rm --user $(id -u):$(id -g) -v <data>:/data advattackdet:demo python docker/fetch_data.py ; docker run --rm --init --gpus all --shm-size=1g --user $(id -u):$(id -g) -v <data>:/data -v <out>:/out advattackdet:demo"
result: partial
result_detail: "Clean model equals the README in all 8 numbers (mIoU 51.56, Abs Rel 0.101, RMSE 6.137); Table III KITTI rows Gaussian, S&P, FGSM: 18/18 cells within 0.5 points; BIM and PGD rows (RTX 3090): 12/12 cells within 4 points; O-PGD only on 40 images at 3 strengths (27.5, 72.5, 100; paper 26, 62, 99); mean consistency (m,d) 0.418 against 0.44; Cityscapes (account) not run"
fixes: "CUDA 10.2 build of PyTorch 1.8.2 (the cu111 build fails in FGSM on a Pascal GPU); sorted file listing for the depth generation script; srun removed"
image_size: 2.33 GB
build_minutes: 3
work_minutes: 70
date: "2026-12-25"
---

## Summary

The detector flags an image as perturbed when edges of the image, the predicted segmentation and the predicted
depth stop agreeing. With the released model and the authors' code, the clean results and three complete rows of
the KITTI half of Table III are reproduced to within rounding. The result is `partial` only because of coverage:
the three iterative attacks and Cityscapes were not evaluated. No network was trained. The BIM and PGD rows were added
later, see "Test of this branch".

## Repository

`eval_joint.py` evaluates one perturbation type and strength; `evaluate_attacks_kitti.sh` loops over the grid.
The detection thresholds are the 5th percentile of the three consistencies on the clean images of the same 200
images, as the paper describes, so no other dataset is needed for the KITTI part.

## Steps

1. Criterion written before the first run (2026-12-25): clean mIoU within
   0.5 points and depth metrics within 2 %; each detection cell within 10 points and each row mean within 5.
   Rows Gaussian, S&P and FGSM required; PGD, BIM, O-PGD in that order if the time allowed.
2. `docker/run_eval.py` calls the authors' evaluator with the options of their script and also saves per-image
   consistencies, confusion matrices and depth errors. `docker/compare.py` recomputes the metrics from them.
3. `kitti_2015_generate_depth.py` pairs disparity and calibration files from two unsorted `os.listdir()` calls.
   `docker/make_depth.py` runs it with a sorted listing.
4. First image, with the authors' torch 1.8.2+cu111: clean, Gaussian and S&P ran; FGSM stopped with
   `RuntimeError: CUDA error: CUBLAS_STATUS_EXECUTION_FAILED when calling cublasSgemmStridedBatched`
   (Quadro P3000, Pascal). The comparison script then wrongly printed PASS with FGSM missing; it now fails when a
   required row is missing.
5. Second image, with torch 1.8.2+cu102: everything was rerun from the start. Clean, Gaussian and S&P rates are the
   same as with cu111, and FGSM runs.
6. One PGD cell (strength 1, cu111 image) took 1001 s, so a PGD or BIM row needs about 100 minutes and O-PGD
   (100 steps, two backward passes) several hours. These rows were not run.

## Result

Clean images (Table I "Ours" and README):

| | mIoU | Abs Rel | Sq Rel | RMSE | RMSE log | d<1.25 | d<1.25^2 | d<1.25^3 |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Paper | 51.6 | 0.101 | 1.030 | 6.137 | 0.162 | 0.894 | 0.972 | 0.990 |
| Ours | 51.56 | 0.1014 | 1.0298 | 6.1373 | 0.1623 | 0.8943 | 0.9724 | 0.9905 |

Mean consistencies (m,x), (x,d), (m,d): 0.204, 0.361, 0.418; paper 0.21, 0.36, 0.44. These were not in the criterion;
the third differs by 0.02 (cause not known).

Detection rate in % (Table III, KITTI), 200 images per cell:

| Perturbation | 1 | 2 | 4 | 8 | 16 | 32 |
| --- | --- | --- | --- | --- | --- | --- |
| Gaussian, paper | 6 | 12 | 49 | 96 | 100 | 100 |
| Gaussian, ours | 6.0 | 11.5 | 49.0 | 96.0 | 100.0 | 100.0 |
| S&P, paper | 5 | 6 | 6 | 12 | 99 | 100 |
| S&P, ours | 5.5 | 6.0 | 6.5 | 12.0 | 99.0 | 100.0 |
| FGSM, paper | 6 | 11 | 42 | 97 | 100 | 100 |
| FGSM, ours | 6.5 | 11.0 | 42.0 | 97.0 | 100.0 | 100.0 |
| PGD, paper | 6 | 5 | 31 | 71 | 96 | 91 |
| PGD, ours | 7.0 | - | - | - | - | - |

The recomputed detection flags agree with the authors' code for every image. `[demo] RESULT: PASS`.

## How to reproduce (first version; for this branch see the header of the Dockerfile)

```
git clone -b osrr-replication https://github.com/OpenSourceRoboticsRepos/ifnspaml__AdvAttackDet.git
cd ifnspaml__AdvAttackDet
pip install gdown && docker/fetch_data.sh <data>
docker build -t osrr/ifnspaml__advattackdet:demo .
mkdir -p <out>
docker run --rm --init --gpus all --shm-size=1g --user "$(id -u):$(id -g)" \
    -v <data>:/data -v <out>:/out osrr/ifnspaml__advattackdet:demo
```

About 16 minutes on a Quadro P3000. Add `-e ROWS="gaussian saltandpepper fgsm pgd bim o-pgd"` for the full KITTI grid.

## Limitations / notes of the first replication (corrections below)

- Not run: BIM, PGD (except one cell) and O-PGD rows, Tables II and IV, and Cityscapes, which needs an account.
- The depth ground truth uses the wrong focal length: the script reads line 20 of the calibration file, `K_02`
  (unrectified, 959.8 px in file 000000), not `P_rect_02` (721.5 px). Ground truth is then about 33 % too deep.
  Median scaling hides this in Abs Rel and the d thresholds, but RMSE and Sq Rel (in metres) grow with it. Because
  RMSE 6.137 is reproduced exactly with this script, the published value very likely contains the same factor.
  It does not touch the segmentation or detection results. Corrected values were not computed.
- From reading `attack.py` only: the O-PGD projection of the detector gradient divides det·det by perf·perf, where an
  orthogonal projection needs det·perf in the numerator. The O-PGD row was not run, so the effect is unknown.
- False positive rate of the majority vote on clean images is 4.0 %; the 5 % is set per consistency.

## Reviewer note (2026-12-25)

The 18 detection rates, the mIoU and the depth metrics come out the same with separate code from the per-image values; the `K_02` line and the O-PGD formula were confirmed in the files.

## Test of this branch (2026-12-26)

Repeated on a second computer with an RTX 3090 (24 GB, shared with other jobs), container limited to 3 CPU cores and
24 GB of memory. All data were downloaded again. The model archive in the README contains one file,
`pretrained/train_ssim_all_0003/checkpoints/epoch_20/model.pth`, which gives the values of the README and of Table I.

**Changes to the first version**

- PyTorch 1.8.2 from the CUDA 11.1 package, which is also the version of the authors' `environment.yml`. The CUDA 10.2
  package has no kernels for the RTX 3090 (`no kernel image is available for execution on the device`). Tested:

  | | Quadro P3000 (Pascal) | RTX 3090 (Ampere) | CPU |
  | --- | --- | --- | --- |
  | cu111 (default) | clean, noise ok; FGSM stops (CUBLAS) | everything ok | clean and FGSM 4 ok |
  | cu102 (`--build-arg CUDA=cu102`) | everything ok | stops | not tested |

- `docker/device.py` makes a short GPU test; if it fails, the demo uses the CPU.
- `docker/fetch_data.py` replaces the shell script, runs inside the image and continues interrupted downloads.
- `docker/compare.py` prints the criterion. The limits are unchanged.
- `docker/run_eval.py` also computes the depth errors for the focal length of `P_rect_02` and can compute a cell in parts.

**Rows of Table III, KITTI** (200 images per cell). Before the PGD and BIM runs we wrote down that they use the same
criterion as the other rows: each cell within 10 points, the mean of each row within 5.

| Perturbation | 1 | 2 | 4 | 8 | 16 | 32 | mean |
| --- | --- | --- | --- | --- | --- | --- | --- |
| Gaussian, S&P, FGSM | | | | | | | the 18 cells are identical to the first replication |
| BIM, paper | 6 | 7 | 28 | 74 | 98 | 99 | 52.0 |
| BIM, ours | 6.0 | 7.5 | 26.5 | 78.0 | 98.5 | 98.5 | 52.5 |
| PGD, paper | 6 | 5 | 31 | 71 | 96 | 91 | 50.0 |
| PGD, ours | 6.0 | 6.5 | 34.0 | 71.5 | 97.5 | 92.0 | 51.2 |

All 30 cells are within 4 points. `RESULT: PASS`. The clean metrics are also identical to the first replication.
PGD at strength 1 was 7.0 on the P3000 and 6.0 here (two images). A Gaussian, S&P or FGSM cell takes 40 to 70 s,
a PGD or BIM cell 260 to 500 s, depending on the other jobs on the GPU. With 3 CPU cores and no GPU, the clean images
take 155 s and FGSM 4 takes 392 s (42.0 %, the same flag for every image as on the GPU).

**O-PGD** needs 12 to 20 s per image, so 40 to 67 minutes per cell and 4 to 7 hours for the row. The complete row was not run.
For information, without a criterion, we ran every 5th image (40 images) at three strengths, with the released `attack.py`
and with `docker/opgd_step.patch` applied to a copy. The patch changes two things in the step that the attack takes when
the mIoU of the image is already below 5 %:

1. The projection of the detector gradient uses det·perf instead of det·det in the numerator. With the released line the
   median |cos| between the projected gradient and the network gradient is 0.2, with the change it is 0.000.
2. The step follows minus the gradient of the edge consistency loss `(1 - SSIM) / 2` instead of plus. With the released
   sign this loss increases in most of these steps (71 to 87 %), so the edges become less consistent. Equation 11
   of the paper subtracts the same loss from the function that the attack maximizes.

| Detection rate, 40 images | 4 | 8 | 16 |
| --- | --- | --- | --- |
| O-PGD, released | 27.5 | 72.5 | 100 |
| O-PGD, with the patch | 35.0 | 90.0 | 100 |
| PGD, same images | 27.5 | 70.0 | 100 |
| O-PGD, paper, all 200 images | 26 | 62 | 99 |

With 40 images one image is 2.5 points, and the standard error at a rate of 62 % is about 8 points. The changed attack was
not harder to detect in this test, so it gives no sign against the conclusion of the paper. A possible reason is that the loss
uses class probabilities and the detector uses the argmax. We did not study this further.

**Corrections and additions to the notes above**

- *Focal length.* Confirmed for all 200 calibration files: line 20 is `K_02` (955 to 959 px as the mean of fx and fy), the
  camera before rectification, and the disparity maps belong to the rectified images (`P_rect_02`, 707.05 to 721.54 px).
  The evaluation code of Monodepth uses exactly these four rectified values, with the same baseline of 0.54 m. We found
  no convention under which `K_02` is right. The same script is in the authors' SGDepth and IFN_Dataloader repositories.
  The ground truth is 33 to 35 % too deep. Metrics of the released model:

  | Ground truth with | Abs Rel | Sq Rel | RMSE | RMSE log | d<1.25 | d<1.25^2 | d<1.25^3 |
  | --- | --- | --- | --- | --- | --- | --- | --- |
  | `K_02` (released script) | 0.1014 | 1.0298 | 6.1373 | 0.1623 | 0.8943 | 0.9724 | 0.9905 |
  | `P_rect_02` | 0.1037 | 0.9239 | 4.9638 | 0.1657 | 0.8927 | 0.9711 | 0.9898 |

  So the median scaling hides the factor almost completely in the relative metrics, but not exactly (Abs Rel +2 %),
  because the predictions are cut at 80 m after the scaling. RMSE becomes 19 % and Sq Rel 10 % smaller, in favour of the model.
- *Unsorted file lists.* Confirmed on ext4: without sorting, 0 of 200 disparity files are paired with their own
  calibration file. The consequence is small, because the focal lengths are similar: 81 images get another value,
  and the difference is at most 0.39 %.
- *O-PGD projection.* Confirmed, see above for the test. The paper has no equation for O-PGD, it cites Bryniarski et al. Their equation 6 is the usual orthogonal
  projection, and their published code has `grad_detector · grad_classifier` in the numerator, where `attack.py` has
  `grad_det · grad_det`. The second projection in `attack.py` (network gradient) is the same as theirs.
- *Mean consistency (m,d).* 0.418 here again, 0.44 in Table I. Not explained.
- No newer repository of the authors for this paper was found.

**Final test.** From a fresh clone of this branch: image built, then the default demo on the RTX 3090. Our own time limit of
about 20 minutes stopped it after 17 of 19 cells; started again, it kept these cells and ended with `RESULT: PASS`. All 18 rates and the
clean metrics are the same as above. The data folder was the one downloaded before. The BIM, PGD and O-PGD runs used the same scripts,
mounted into the image. Everything ran with `--cpus=3 --memory=24g`.
