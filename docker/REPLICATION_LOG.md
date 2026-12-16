---
venue: ICRA
year: 2025
repo: gjgjh__PTZ-Calib
url: https://github.com/gjgjh/PTZ-Calib
commit: 4c3b92b
paper: "PTZ-Calib: Robust Pan-Tilt-Zoom Camera Calibration"
languages: C++, Python
ros: none
upstream_docker: none
replication_files: Dockerfile, .dockerignore, docker/run_demo.sh, docker/eval_synthetic_all.py, docker/eval_worldcup_all.py
base_image: ubuntu:20.04
gpu_required: "no"
data: downloaded Synthetic + WorldCup14 subsets with precomputed features/matches (Google Drive, 5.9 GB tar.gz, 8.5 GB unpacked)
demo: PTZ-IBA offline calibration + PTZ-Reloc online relocalization on all 10 synthetic scenes and the 4 reference / 7 test WorldCup14 sequences, scored with the repo's eval scripts
run_command: docker build -t osrr/gjgjh__ptz-calib:demo . && docker run --rm --cpus=3 -e NVIDIA_VISIBLE_DEVICES=void -v <data>:/data:ro osrr/gjgjh__ptz-calib:demo
result: success
result_detail: "WorldCup14 IoU whole 93.1/94.4, part 96.8/97.6 (mean/median) vs Table II 93.1/94.4, 96.8/97.8; Synthetic 30/30 registered in all 10 scenes, offline FLE 1.14 px, APE_rot 0.11 deg, APE_trans 0.06 m (Table IV All 1.52, 0.12, 0.08), online 1.22/0.11/0.06 (1.65/0.13/0.08); per-scene values differ from Table IV"
fixes: OpenCV 4.5.3 built from source (apt focal has 4.2, CMake needs >= 4.3), shared with BUILD_LIST and protobuf/quirc/ade off (static BUILD_LIST install exported missing 3rdparty libs); Ceres 1.14/Eigen 3.3.7/glog from apt instead of source; SciPy 1.10.1 + NumPy 1.24.4 via pip (focal SciPy 1.3.3 lacks Rotation.from_matrix used by eval_synthetic.py); dataset extracted with tar (the Drive file is PTZ-Calib-Datasets.tar.gz); build with 3 jobs instead of -j32
image_size: 1.63 GB
build_minutes: 10
work_minutes: 85
date: "2026-12-16"
---

## Summary

PTZ-Calib (C++, Ceres, OpenCV) builds in an Ubuntu 20.04 image and runs headless on CPU.
The demo runs the offline stage (PTZ-IBA plus georeferencing, `run_ptz_ba`) and the online stage
(relocalization, `run_ptz_reloc`) on the authors' released Synthetic and WorldCup14 data. It then
scores the results with the repo's `scripts/eval_synthetic.py` and `scripts/eval_worldcup.py`.
WorldCup14 IoU matches the paper's Table II to within 0.2 (only the median IoU_part differs, 97.6
vs 97.8). On Synthetic, every scene registers 30/30 images. The overall errors are the same size as
Table IV and slightly lower, but the per-scene values do not match Table IV. The full run takes
about 24 min with `--cpus=3`. The output is deterministic: two full runs gave identical numbers.

## Repository

- `src/core`: PTZ incremental BA (`ptz_incremental_optimizer`), ray-based Ceres BA (`ptzray_optimizer`),
  KRt optimizer for georeferencing and relocalization, track building, data I/O.
- `src/app`: `run_ptz_ba` (offline) and `run_ptz_reloc` (online).
- `scripts/`: evaluation for Synthetic (focal error, APE rot/trans) and WorldCup14 (IoU part/whole).
- `install_deps.sh` builds OpenCV 4.5.3, gflags, glog 0.3.4, Eigen 3.3.7 and Ceres 1.14 from source.
  `build.sh` runs CMake.
- Feature extraction and matching (SuperPoint + SuperGlue in the paper) are not in the repo. The
  released dataset includes keypoints and pairwise matches (`*_matches/`), so no neural network runs.
- There are no upstream Docker files.

## Steps

1. Read the README, the build and run scripts, and the eval scripts. All parallel builds use 3 jobs
   (`JOBS=3` build arg for `cmake --build -j`), and every container runs with `--cpus=3 -e NVIDIA_VISIBLE_DEVICES=void`.
2. Downloaded the dataset with `gdown` (public Drive link, no account). The file is 5.9 GB, larger than
   the README suggests. My first `timeout 900` killed the download at 5.7 GB, and `gdown -c` resumed it.
   I had saved it as `data.zip`, but the Drive file is `PTZ-Calib-Datasets.tar.gz` (`unzip` fails:
   "End-of-central-directory signature not found"), so I extracted it with `tar xzf`. It unpacks to `data/{synthetic,worldcup14}` (8.5 GB).
3. Dockerfile: `ubuntu:20.04` (g++ 9.4, as in the README). Ceres 1.14, Eigen 3.3.7 and glog come from apt,
   matching the versions in install_deps.sh. OpenCV is built from source because focal's 4.2 fails the
   `find_package(OpenCV 4.3.0)` check. json 3.9.1 and plog 1.1.5 are fetched into `3rdparty/` and the
   project is built as in build.sh.
   - Build 1: a static OpenCV with `BUILD_LIST` installed configs that reference missing 3rdparty archives:
     `The imported target "libprotobuf" references the file "/usr/local/lib/opencv4/3rdparty/liblibprotobuf.a" but this file does not exist`.
   - Build 2 (protobuf off) failed the same way with `libquirc.a`. Switching to a shared OpenCV and
     turning off quirc/ade fixed it. Build 3 succeeded.
4. First full run: both binaries ran on every scene, and WorldCup14 evaluated fine. Every synthetic
   evaluation failed with `AttributeError: type object 'Rotation' has no attribute 'from_matrix'`
   (focal's SciPy 1.3.3 is too old). I pip-installed `numpy==1.24.4 scipy==1.10.1` and evaluated the
   saved outputs again.
5. Added `docker/eval_synthetic_all.py`, which pools errors over the scenes using the functions in
   eval_synthetic.py, and `docker/eval_worldcup_all.py`, which calls the repo's unused `eval_worldcup_all`.
   Then ran the full demo again with the default command (non-root user `ptz`, output in a mktemp dir):
   PASS, 24 min.

## Result

```
[synthetic-offline] scenes: 10, cameras: 300
[synthetic-offline] FLE(pix) pooled mean/median: 1.14 / 0.75
[synthetic-offline] APE_rot(deg) pooled mean/median: 0.11 / 0.10
[synthetic-offline] APE_trans(m) pooled mean/median: 0.06 / 0.05
[synthetic-online] scenes: 10, cameras: 1500
[synthetic-online] FLE(pix) pooled mean/median: 1.22 / 0.76
[synthetic-online] APE_rot(deg) pooled mean/median: 0.11 / 0.10
[synthetic-online] APE_trans(m) pooled mean/median: 0.06 / 0.05
... run_ptz_ba worldcup14: Registered/Total 15/15, 22/22, 15/15, 15/15
All average
Mean IOU whole: 93.1, Median IOU whole: 94.4
Mean IOU part: 96.8, Median IOU part: 97.6
[demo] RESULT: PASS
```

Comparison with the paper:

| | ours | paper |
|---|---|---|
| WorldCup14 IoU_whole mean / median (Table II) | 93.1 / 94.4 | 93.1 / 94.4 |
| WorldCup14 IoU_part mean / median (Table II) | 96.8 / 97.6 | 96.8 / 97.8 |
| Synthetic offline FLE / APE_rot / APE_trans, mean (Table IV All) | 1.14 / 0.11 / 0.06 | 1.52 / 0.12 / 0.08 |
| Synthetic online FLE / APE_rot / APE_trans, mean (Table IV All) | 1.22 / 0.11 / 0.06 | 1.65 / 0.13 / 0.08 |

Synthetic per-scene offline values (FLE mean, APE_rot mean, APE_trans mean), with Table IV in parentheses:
scene_01 0.56/0.19/0.09 (1.07/0.09/0.02); scene_02 0.97/0.07/0.06 (2.34/0.17/0.14);
scene_05 4.56/0.12/0.09 (4.86/0.12/0.10); scene_10 0.73/0.06/0.03 (0.77/0.08/0.04).
Scene 05 is the hardest scene in both. In the other scenes the values differ by up to 2x in either
direction. The released synthetic data (noise realization or ground-truth files) is probably not the
exact set behind Table IV.

## How to reproduce

```bash
git clone -b osrr-replication https://github.com/OpenSourceRoboticsRepos/gjgjh__PTZ-Calib.git
cd gjgjh__PTZ-Calib
# dataset: https://drive.google.com/file/d/1vc7IZJl8-vduPSp41RLDx8nm8ncxzn3b (5.9 GB), e.g.
#   pip install gdown && gdown -c 1vc7IZJl8-vduPSp41RLDx8nm8ncxzn3b -O PTZ-Calib-Datasets.tar.gz
mkdir -p <data_root> && tar xzf PTZ-Calib-Datasets.tar.gz -C <data_root>     # creates <data_root>/data/...
docker build -t osrr/gjgjh__ptz-calib:demo .
docker run --rm --cpus=3 -v <data_root>/data:/data:ro osrr/gjgjh__ptz-calib:demo
# a single dataset: append  docker/run_demo.sh worldcup14   (about 2 min)  or  docker/run_demo.sh synthetic
```

## Limitations / notes

- Feature extraction and matching are not part of the release. The demo starts from the authors'
  precomputed SuperPoint/SuperGlue matches, so the Table V timings and the Table VI matcher ablation
  are not reproduced. The Table III comparison with PTZ-SLAM (a 10-image, 180-degree setup) is not
  reproduced either.
- The urban-scene dataset is not released (README).
- Runtime on CPU with 3 cores: synthetic offline about 2-2.5 min per 30-image scene (the paper reports
  29.8 s on a 2.5 GHz CPU + T4), and WorldCup14 about 2 min for both stages together.
- Deviations from upstream: OpenCV is a shared build of only the needed modules, where install_deps.sh
  builds a full static one; Ceres/Eigen/glog come from apt in the same versions; the eval scripts run
  with a newer SciPy. No upstream files were changed.
- The log prints "Initialization failed - possible solutions" once in scene_01. This is the incremental
  initializer retrying with another image pair, and all 30 images are registered afterwards.

## Reviewer note (main session, 2026-12-16)
Kept as success. The core method (offline PTZ-IBA with georeferencing, plus online relocalization) ran on the paper's released data and was scored with the repo's own evaluation scripts. WorldCup14 IoU matches Table II to within 0.2. The pooled Synthetic errors are about the same size as Table IV All and slightly lower, but per-scene values differ by up to 2x; the released data may not be the exact set behind Table IV. The pipeline starts from the authors' precomputed SuperPoint/SuperGlue matches. Tables III, V and VI and the unreleased urban dataset were not reproduced.
