"""合成记录回归测试。放入仓库 tests/，沿用该目录的 conftest.py。"""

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
