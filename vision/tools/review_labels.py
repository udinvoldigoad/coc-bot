"""One numbered contact sheet and explicit approval of generated templates."""

from __future__ import annotations

import argparse
import hashlib
import json
import math
from pathlib import Path
import sys

import cv2
import numpy as np

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from vision import config
from vision.tools.auto_army import save_png, validate_unit
from vision.tools.crop_templates import read_image
from vision.tools.llm_vision import write_json


def load_labels(directory: Path) -> dict:
    path = directory / config.LABELS_NAME
    return json.loads(path.read_text(encoding="utf-8")) if path.exists() else dict(version=1, approved=False, templates=[])


def replace_records(directory: Path, records: list[dict], origins: set[str]) -> None:
    labels = load_labels(directory)
    labels["templates"] = [r for r in labels["templates"] if r.get("origin") not in origins] + records
    labels["approved"] = False
    labels.pop("review_sha256", None)
    write_json(directory / config.LABELS_NAME, labels)


def render_review(directory: Path, target: Path) -> dict:
    labels = load_labels(directory)
    # Import existing manually cropped templates without modifying their bytes.
    manifest = directory / config.MANIFEST_NAME
    if manifest.exists():
        manual = json.loads(manifest.read_text(encoding="utf-8"))["templates"]
        seen = {r["path"] for r in labels["templates"]}
        for record in manual:
            if record["path"] not in seen and record["category"] in {"troop","spell","hero","siege","clan_castle"}:
                labels["templates"].append(dict(record, approved=True, origin="manual"))
    armies = [r for r in labels["templates"] if r["category"] in {"troop","spell","hero","siege","clan_castle"}]
    armies.sort(key=lambda r: (r["label"], r.get("origin") != "manual", r["name"]))
    cells = [[r] for r in armies]
    for digit in "0123456789":
        cells.append([r for r in labels["templates"] if r["category"].endswith("digit") and r["label"]==digit])
    cw,ch = config.REVIEW_CELL_SIZE
    columns = config.REVIEW_COLUMNS
    header = config.REVIEW_HEADER_HEIGHT
    sheet = np.full((header+math.ceil(len(cells)/columns)*ch, columns*cw, 3), (28,30,34), np.uint8)
    cv2.putText(sheet, "LABEL REVIEW - AI guesses / pending approval", (20,30), cv2.FONT_HERSHEY_SIMPLEX, .8, (240,240,240), 2)
    cv2.putText(sheet, "Reply ok, or give wrong cell numbers + corrected names. Manual PEKKA is preserved.", (20,60), cv2.FONT_HERSHEY_SIMPLEX, .51, (180,200,220), 1)
    for idx,records in enumerate(cells,1):
        x = ((idx-1)%columns)*cw
        y = header+((idx-1)//columns)*ch
        cv2.rectangle(sheet,(x+5,y+5),(x+cw-5,y+ch-5),(65,70,80),1)
        if not records:
            cv2.putText(sheet,f"#{idx} MISSING",(x+14,y+25),cv2.FONT_HERSHEY_SIMPLEX,.6,(0,0,255),1)
            continue
        label = records[0]["label"]
        kind = records[0]["category"]
        if kind.endswith("digit"):
            kind = "digit (loot / count)"
        elif records[0].get("origin")=="manual":
            kind += " - manual"
        cv2.putText(sheet,f"#{idx} {label}",(x+14,y+26),cv2.FONT_HERSHEY_SIMPLEX,.57,(100,230,255),1)
        cv2.putText(sheet,kind,(x+14,y+48),cv2.FONT_HERSHEY_SIMPLEX,.43,(190,200,210),1)
        for j,record in enumerate(records):
            record["review_id"] = idx
            actual = read_image(directory / record["path"])
            record["sha256"] = hashlib.sha256((directory / record["path"]).read_bytes()).hexdigest()
            # Display transforms are for the contact sheet only; templates stay
            # genuine unaltered screenshot crops (apart from scale normalization).
            maxw = (cw-32)//len(records)
            ratio = min(maxw/actual.shape[1],100/actual.shape[0])
            shown = cv2.resize(actual,(max(1,round(actual.shape[1]*ratio)),max(1,round(actual.shape[0]*ratio))),interpolation=cv2.INTER_NEAREST)
            px=x+16+j*maxw+(maxw-shown.shape[1])//2
            py=y+65
            sheet[py:py+shown.shape[0],px:px+shown.shape[1]]=shown
    save_png(target,sheet)
    labels["review_sha256"] = hashlib.sha256(target.read_bytes()).hexdigest()
    labels["review_image"] = target.name
    write_json(directory/config.LABELS_NAME,labels)
    return labels


def approve(directory: Path, corrections: dict[int, str] | None = None, review_path: Path | None = None) -> dict:
    labels = load_labels(directory)
    review_path = review_path or config.DEBUG_DIR / "labels_review.png"
    if not labels.get("review_sha256") or hashlib.sha256(review_path.read_bytes()).hexdigest() != labels["review_sha256"]:
        raise ValueError("Review image is missing or changed; render and review it again.")
    corrections = corrections or {}
    ids = {r.get("review_id") for r in labels["templates"]}
    if set(corrections)-ids:
        raise ValueError("Unknown review cell number.")
    for record in labels["templates"]:
        path = directory / record["path"]
        if hashlib.sha256(path.read_bytes()).hexdigest()!=record.get("sha256"):
            raise ValueError("Template changed after review: " + record["path"])
        corrected = corrections.get(record.get("review_id"))
        if corrected is not None:
            if record["category"].endswith("digit"):
                if len(corrected)!=1 or corrected not in "0123456789":
                    raise ValueError("Digit correction must be 0-9.")
            else:
                validate_unit(dict(name=corrected,kind=record["category"]))
            record["label"] = corrected
        record["approved"] = True
    labels["approved"] = True
    write_json(directory/config.LABELS_NAME,labels)
    return labels


def main(argv=None):
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--templates",type=Path,default=config.TEMPLATE_DIR)
    parser.add_argument("--out",type=Path,default=config.DEBUG_DIR/"labels_review.png")
    parser.add_argument("--approve",action="store_true",help="Use ONLY after user explicitly approves the displayed sheet.")
    parser.add_argument("--correct",action="append",default=[],metavar="NUMBER=NAME")
    args=parser.parse_args(argv)
    if args.approve:
        corrections={int(item.split("=",1)[0]):item.split("=",1)[1] for item in args.correct}
        approve(args.templates,corrections,args.out)
    else:
        render_review(args.templates,args.out)
    return 0


if __name__=="__main__":
    raise SystemExit(main())
