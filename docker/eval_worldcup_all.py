"""Per-sequence and pooled IoU on WorldCup14 using scripts/eval_worldcup.py."""
import argparse
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "scripts"))
from eval_worldcup import eval_worldcup_all  # noqa: E402


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--gt_dir", required=True, help="directory with .homographyMatrix files")
    parser.add_argument("preds", nargs="+", help="PTZ-Reloc output json files")
    args = parser.parse_args()
    eval_worldcup_all(args.preds, args.gt_dir)


if __name__ == "__main__":
    main()
