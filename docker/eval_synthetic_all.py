"""Pooled focal / APE errors over several synthetic scenes using scripts/eval_synthetic.py."""
import argparse
import json
import os
import sys

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "scripts"))
from eval_synthetic import calc_ape, calc_focal_error, cal_mean_median  # noqa: E402


def load(path):
    with open(path, encoding="utf-8") as f:
        return json.load(f)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--gt_dir", required=True, help="directory with <scene>.json ground truth")
    parser.add_argument("--label", default="all", help="label printed in the summary line")
    parser.add_argument("preds", nargs="+", help="prediction json files named <scene>.json")
    args = parser.parse_args()

    fle, rot, trans, scene_means = [], [], [], []
    for pred_path in args.preds:
        scene = os.path.splitext(os.path.basename(pred_path))[0]
        pred = load(pred_path)["cameras"]
        gt = load(os.path.join(args.gt_dir, scene + ".json"))["cameras"]
        s_fle, s_rot, s_trans = [], [], []
        for key, cam in pred.items():
            g = gt[key]
            s_fle.append(calc_focal_error(cam["K"][0], g["K"][0]))
            t_err, r_err = calc_ape(np.array(cam["R"]).reshape(3, 3), np.array(cam["t"]).reshape(3, 1),
                                    np.array(g["R"]).reshape(3, 3), np.array(g["t"]).reshape(3, 1))
            s_rot.append(r_err)
            s_trans.append(t_err)
        scene_means.append((np.mean(s_fle), np.mean(s_rot), np.mean(s_trans)))
        fle += s_fle
        rot += s_rot
        trans += s_trans

    print(f"[{args.label}] scenes: {len(args.preds)}, cameras: {len(fle)}")
    for name, vals in (("FLE(pix)", fle), ("APE_rot(deg)", rot), ("APE_trans(m)", trans)):
        mean, median = cal_mean_median(vals)
        print(f"[{args.label}] {name} pooled mean/median: {mean:.2f} / {median:.2f}")
    m = np.mean(np.array(scene_means), axis=0)
    print(f"[{args.label}] mean of per-scene means: FLE {m[0]:.2f}, APE_rot {m[1]:.2f}, APE_trans {m[2]:.2f}")


if __name__ == "__main__":
    main()
