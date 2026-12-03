"""Verify vision support, prepare real templates, and render one review sheet."""

from __future__ import annotations

import argparse
from pathlib import Path
import sys

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from vision import config
from vision.tools.auto_army import prepare_army
from vision.tools.auto_digits import prepare_digits
from vision.tools.crop_templates import read_image
from vision.tools.llm_vision import VisionClient, VisionModelError, verify_vision, write_json
from vision.tools.review_labels import replace_records, render_review


def main(argv=None):
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--fixtures",type=Path,default=config.FIXTURE_DIR/"bases")
    parser.add_argument("--out",type=Path,default=config.TEMPLATE_DIR)
    args=parser.parse_args(argv)
    try:
        client=VisionClient()
        result=verify_vision(client,read_image(config.FIXTURE_DIR/"bases/base_001.png"))
        write_json(config.DEBUG_DIR/"llm_probe.json",result)
        print("9Router image input verified.",flush=True)
        army=prepare_army(args.fixtures,args.out,client)
        # Persist successful work so later digit failures do not lose the army set.
        replace_records(args.out,army,{"auto_army"})
        digits=prepare_digits(args.fixtures,args.out,client)
        replace_records(args.out,digits,{"auto_digits"})
        labels=render_review(args.out,config.DEBUG_DIR/"labels_review.png")
        print(f"Review ready: {len(labels['templates'])} templates, approved={labels['approved']}",flush=True)
        return 0
    except (VisionModelError,ValueError,OSError) as exc:
        print(str(exc),file=sys.stderr)
        return 1


if __name__=="__main__":
    raise SystemExit(main())
