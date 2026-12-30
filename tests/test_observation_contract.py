"""合成记录回归测试。放入仓库 tests/，沿用该目录的 conftest.py。"""

import copy
import json

import pytest
from report_store import build_report_input
from src.danger import alert_evaluation_map
from src.dimensions import VisionDimension as V
from src.record import DailyRecord


def _record(**observations):
    return DailyRecord({"date": "2026-01-01", "observations": observations})


def _covered(record):
    return {dim for dim, covered in record.get_dimension_coverage().items() if covered}


def test_face_edema_alone_does_not_count_as_an_eye_observation():
    record = _record(head_face={"face": {"edema": "轻度浮肿"}})
    assert record.get_observation(V.HEAD_FACE)["face_edema"] == "轻度浮肿"
    assert _covered(record) == {V.HEAD_FACE}
    assert record.get_covered_dimension_count() == 1
    assert not any(record.get_observation(V.EYE).values())


def test_legacy_eye_alias_is_transferred_exactly_once():
    record = _record(head_face={"face": {"edema": "卧蚕"}})
    assert record.get_observation(V.EYE)["edema"] == "卧蚕"
    assert not record.get_observation(V.HEAD_FACE).get("face_edema")
    assert _covered(record) == {V.EYE}
    assert record.get_covered_dimension_count() == 1


def test_real_head_face_and_eye_observations_remain_independent():
    from src.scoring import score

    record = _record(head_face={"face": {"edema": "轻度浮肿"}},
                     eye={"eyelid_edema": "浮肿"})
    assert record.get_observation(V.HEAD_FACE)["face_edema"] == "轻度浮肿"
    assert record.get_observation(V.EYE)["edema"] == "浮肿"
    assert _covered(record) == {V.HEAD_FACE, V.EYE}
    assert record.get_covered_dimension_count() == 2
    assert score(V.HEAD_FACE, record.get_observation(V.HEAD_FACE)) == 2


@pytest.mark.parametrize("value,metadata", [
    ("", {"head_face.face.edema": {"certainty": "unknown"}}),
    ("未拍摄（用户声明正常）", {}),
])
def test_unknown_and_declared_normal_do_not_create_coverage(value, metadata):
    record = _record(head_face={"face": {"edema": value}},
                     observation_meta=metadata)
    original = copy.deepcopy(record.raw)
    assert record.get_observation(V.EYE) == {} or not any(
        record.get_observation(V.EYE).values())
    assert _covered(record) == set()
    assert record.raw == original


@pytest.mark.parametrize("shape,raw", [
    ("A", {"date": "2026-01-01", "vision_analysis": {
        "头面诊": {"面域": {"面部水肿": "轻度浮肿"}}}}),
    ("B", {"date": "2026-01-01", "observations": {
        "head_face": {"face": {"edema": "轻度浮肿"}}}}),
    ("C", {"date": "2026-01-01", "head_face": {"face_edema": "轻度浮肿"}}),
])
def test_single_head_face_observation_survives_shape_save_and_reload(tmp_path, shape, raw):
    path = tmp_path / f"{shape}.json"
    path.write_text(json.dumps(raw, ensure_ascii=False), encoding="utf-8")
    before = copy.deepcopy(raw)
    record = DailyRecord(json.loads(path.read_text(encoding="utf-8")))
    assert record.shape == shape
    assert record.get_observation(V.HEAD_FACE)["face_edema"] == "轻度浮肿"
    assert not any(record.get_observation(V.EYE).values())
    assert record.get_covered_dimension_count() == 1
    assert record.raw == before


def test_legacy_medium_claim_uses_current_single_dimension_without_rewriting(tmp_path):
    from records_store import record_detail

    record = _record(head_face={"face": {"edema": "轻度浮肿"}})
    raw = copy.deepcopy(record.raw)
    raw["confidence"] = "MEDIUM"
    original = copy.deepcopy(raw)
    record = DailyRecord(raw)
    detail = record_detail(record)
    prompt = build_report_input(record, kb_refs=[])
    assert record.get_covered_dimension_count() == 1
    assert detail["coverage"] == 1
    assert detail["confidence"] == "LOW"
    assert "置信度：LOW" in prompt
    assert "置信度：MEDIUM" not in prompt
    assert record.raw == original


@pytest.mark.parametrize(
    "eye, state, observed",
    [
        pytest.param({"sclera_color": "无黄染"}, "not_triggered", False, id="negated"),
        pytest.param({"sclera_color": "黄染"}, "triggered", True, id="positive"),
        pytest.param(
            {"scleral_jaundice": "无黄染但巩膜黄染"},
            "triggered",
            True,
            id="positive-after-contrast",
        ),
    ],
)
def test_reverse_check_respects_jaundice_polarity(eye, state, observed):
    record = _record(eye=eye)
    assert alert_evaluation_map(record)["acute_jaundice"]["state"] == state
    # 只检查该项的结论。标题中的“黄染”和原始观察值均不代表阳性。
    lines = [
        line.strip()
        for line in build_report_input(record, kb_refs=[]).splitlines()
        if line.strip().startswith("- 黄疸（")
    ]
    assert len(lines) == 1, lines
    _, separator, conclusion = lines[0].partition("：")
    assert separator and conclusion
    assert ("已观测：黄染" in conclusion) is observed, lines[0]


@pytest.mark.parametrize("eye_value,expected", [
    ("无黄染", "明确否定：黄染"),
    ("", "未观测（≠已排除）"),
    ("无法判读", "未观测（≠已排除）"),
])
def test_reverse_check_distinguishes_negated_empty_and_unknown(eye_value, expected):
    record = _record(eye={"sclera_color": eye_value})
    line = next(line.strip() for line in build_report_input(record, kb_refs=[]).splitlines()
                if line.strip().startswith("- 黄疸（"))
    assert expected in line
    assert "已观测：黄染" not in line


def test_reverse_check_keeps_positive_and_negated_evidence_from_different_parts():
    record = _record(eye={"sclera_color": "无黄染"}, skin={"color": "黄如橘皮"})
    evaluation = alert_evaluation_map(record)["acute_jaundice"]
    assert evaluation["state"] == "triggered"
    assert evaluation["kind"] == "screening"
    line = next(line.strip() for line in build_report_input(record, kb_refs=[]).splitlines()
                if line.strip().startswith("- 黄疸（"))
    assert "已观测：橘皮" in line
    assert "明确否定：黄染" in line
    assert "已观测：黄染" not in line
