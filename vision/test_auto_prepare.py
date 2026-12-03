"""Offline preparation tests: actual fixture pixels plus fake LLM answers."""

import hashlib
import io
import json
import shutil
import urllib.error

import cv2
import pytest

from core.contracts import ScreenProfile
from vision import config, Vision
from vision.matching import TemplateMatcher
from vision.tools.auto_army import extract_icons, cluster_icons, prepare_army, validate_unit
from vision.tools.auto_digits import prepare_digits, segment_digits
from vision.tools.crop_templates import read_image
from vision.tools.llm_vision import VisionClient, VisionModelError, verify_vision
from vision.tools.review_labels import replace_records, render_review, approve, load_labels


def fingerprint(image):
    return hashlib.sha256(image.tobytes()).hexdigest()


class FakeLLM:
    def __init__(self, answers):
        self.answers = answers
        self.calls = []

    def read_json(self, image, prompt):
        self.calls.append(prompt)
        return self.answers[fingerprint(image)]


@pytest.fixture
def actual_inputs(tmp_path):
    directory = tmp_path / "fixtures"
    directory.mkdir()
    army_answers, digit_answers = {}, {}
    names = [("dragon","troop"),("pekka","troop"),("wall_breaker","troop"),
             ("barbarian_king","hero"),("archer_queen","hero"),("clone","spell"),
             ("haste","spell"),("lightning","spell")]
    values = [("180829","166699","2493"),("74670","56094","1270")]
    for idx in range(2):
        source = config.FIXTURE_DIR / f"bases/base_{idx+1:03d}.png"
        target = directory / source.name
        shutil.copyfile(source,target)
        image = read_image(source)
        crops = extract_icons(image,target)
        assert len(crops)==8
        for crop,(name,kind) in zip(crops,names):
            army_answers[fingerprint(crop.image)] = dict(name=name,kind=kind)
        for bounds,value in zip(config.LOOT_REGIONS.values(),values[idx]):
            x,y,r,b=bounds
            digit_answers[fingerprint(image[y:b,x:r])] = dict(value=value)
        for left,count in zip(config.AUTO_SLOT_LEFTS[:8],[9,2,5,None,None,2,1,4]):
            strip = image[config.AUTO_HEADER_TOP:config.AUTO_HEADER_BOTTOM+3,left:left+config.AUTO_SLOT_WIDTH]
            digit_answers[fingerprint(strip)] = dict(value=None if count is None else str(count))
    return directory,FakeLLM(army_answers),FakeLLM(digit_answers)


def test_slot_extraction_clustering_and_empty_rejection(actual_inputs):
    directory,_,_=actual_inputs
    crops=[]
    for path in sorted(directory.glob("*.png")):
        crops.extend(extract_icons(read_image(path),path))
    assert len(crops)==16
    groups=cluster_icons(crops)
    assert len(groups)==8
    assert all(len(group)==2 for group in groups)
    assert all(crop.roi[1]==940 and crop.roi[3]==76 for crop in crops)


def test_slot_crops_scale_from_real_screenshot(actual_inputs):
    directory,_,_=actual_inputs
    source=directory/"base_001.png"
    image=read_image(source)
    smaller=cv2.resize(image,(1200,540),interpolation=cv2.INTER_AREA)
    crops=extract_icons(smaller,source,ScreenProfile((1200,540)))
    assert len(crops)==8
    assert all(crop.image.shape==(76,114,3) for crop in crops)
    assert all(crop.roi[1]==470 for crop in crops)


def test_auto_labels_review_and_approval_gate(actual_inputs,tmp_path):
    directory,army_llm,digit_llm=actual_inputs
    output=tmp_path/"templates"
    armies=prepare_army(directory,output,army_llm)
    assert len(army_llm.calls)==8
    assert len(armies)==8 and all(r["approved"] is False for r in armies)
    replace_records(output,armies,{"auto_army"})
    digits=prepare_digits(directory,output,digit_llm)
    assert {r["label"] for r in digits if r["category"]=="loot_digit"}==set("0123456789")
    assert {r["label"] for r in digits if r["category"]=="count_digit"}==set("12549")
    replace_records(output,digits,{"auto_digits"})
    sheet=tmp_path/"labels_review.png"
    labels=render_review(output,sheet)
    assert labels["approved"] is False
    assert read_image(sheet).shape[1]==config.REVIEW_COLUMNS*config.REVIEW_CELL_SIZE[0]
    assert TemplateMatcher(output).templates==[]
    image=read_image(directory/"base_001.png")
    assert Vision(output).detect_army(image)==[]
    # Approval here is a test-only simulation; real templates remain pending.
    approve(output,review_path=sheet)
    assert len(TemplateMatcher(output).templates)==len(armies)+len(digits)
    army=Vision(output).detect_army(image)
    assert {s.name:s.count for s in army}=={
        "dragon":9,"pekka":2,"wall_breaker":5,"barbarian_king":1,
        "archer_queen":1,"clone":2,"haste":1,"lightning":4,
    }
    assert all(slot.ready for slot in army)
    base=Vision(output).analyze_base(image)
    assert (base.loot.gold,base.loot.elixir,base.loot.dark_elixir)==(180829,166699,2493)
    assert base.town_hall is None and base.defenses==[]


def test_unapproved_record_stays_disabled_even_if_global_flag_true(actual_inputs,tmp_path):
    directory,llm,_=actual_inputs
    records=prepare_army(directory,tmp_path/"templates",llm)
    output=tmp_path/"templates"
    replace_records(output,records,{"auto_army"})
    labels=load_labels(output)
    labels["approved"]=True
    (output/config.LABELS_NAME).write_text(json.dumps(labels))
    assert TemplateMatcher(output).templates==[]


def test_manual_pekka_survives_pending_auto_catalog(actual_inputs,tmp_path):
    output=tmp_path/"templates"
    output.mkdir()
    for name in ["manifest.json","pekka.png"]:
        shutil.copyfile(config.TEMPLATE_DIR/name,output/name)
    before=(output/"pekka.png").read_bytes()
    directory,llm,_=actual_inputs
    replace_records(output,prepare_army(directory,output,llm),{"auto_army"})
    render_review(output,tmp_path/"labels_review.png")
    assert (output/"pekka.png").read_bytes()==before
    assert [t.label for t in TemplateMatcher(output).templates]==["pekka"]


def test_approval_rejects_changed_template(actual_inputs,tmp_path):
    directory,llm,_=actual_inputs
    output=tmp_path/"templates"
    records=prepare_army(directory,output,llm)
    replace_records(output,records,{"auto_army"})
    sheet=tmp_path/"labels_review.png"
    render_review(output,sheet)
    # Replace with a different real crop, not a synthetic image.
    shutil.copyfile(output/records[1]["path"],output/records[0]["path"])
    with pytest.raises(ValueError,match="changed"):
        approve(output,review_path=sheet)
    assert load_labels(output)["approved"] is False


def test_review_number_correction_applies_to_all_digit_variants(actual_inputs,tmp_path):
    directory,_,llm=actual_inputs
    output=tmp_path/"templates"
    replace_records(output,prepare_digits(directory,output,llm),{"auto_digits"})
    sheet=tmp_path/"labels_review.png"
    labels=render_review(output,sheet)
    cell=next(r["review_id"] for r in labels["templates"] if r["label"]=="2")
    result=approve(output,{cell:"3"},sheet)
    assert all(r["label"]=="3" for r in result["templates"] if r["review_id"]==cell)


def test_http_client_payload_and_cache_use_fake_transport(monkeypatch,tmp_path):
    monkeypatch.setenv("LLM_BASE_URL","http://router.invalid/v1")
    monkeypatch.setenv("LLM_API_KEY","test-key-never-a-real-secret")
    monkeypatch.setenv("LLM_MODEL","fake-vision")
    seen=[]

    def fake_open(request,timeout):
        seen.append(json.loads(request.data))
        return io.StringIO(json.dumps({"choices":[{"message":{"content":'{"value":"9"}'}}]}))

    monkeypatch.setattr("urllib.request.urlopen",fake_open)
    image=read_image(config.FIXTURE_DIR/"bases/base_001.png")[903:935,425:553]
    client=VisionClient(tmp_path/"absent.env",tmp_path/"cache")
    assert client.read_json(image,"Read quantity")=={"value":"9"}
    assert client.read_json(image,"Read quantity")=={"value":"9"}
    assert len(seen)==1
    assert seen[0]["messages"][0]["content"][1]["image_url"]["url"].startswith("data:image/png;base64,")
    assert "test-key" not in "".join(p.read_text() for p in (tmp_path/"cache").glob("*.json"))


def test_probe_rejects_nonvision_model():
    image=read_image(config.FIXTURE_DIR/"bases/base_001.png")
    client=FakeLLM({fingerprint(image[130:300,185:450]):{"vision_supported":False}})
    with pytest.raises(VisionModelError,match="tidak terverifikasi"):
        verify_vision(client,image)


def test_probe_accepts_image_answer():
    image=read_image(config.FIXTURE_DIR/"bases/base_001.png")
    client=FakeLLM({fingerprint(image[130:300,185:450]):dict(gold="180829",elixir="166699",dark_elixir="2493")})
    assert verify_vision(client,image)["vision_verified"]


@pytest.mark.parametrize("result",[{"name":"P.E.K.K.A","kind":"troop"},{"name":"pekka","kind":"building"}])
def test_invalid_llm_unit_is_rejected(result):
    with pytest.raises(ValueError):
        validate_unit(result)
