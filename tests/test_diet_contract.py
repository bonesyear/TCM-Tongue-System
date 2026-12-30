"""独立食养视图的目标行为。放入 tests/ 后运行 pytest -q tests/test_diet_contract.py。"""

import socket
import sys

import pytest
from constitution_store import build_assessment
from diet_view import build_diet_view
from src.constitution_assessment import RULE_ENTRIES
from src.record import DailyRecord
from src.retrieval import inspect_kb_categories


def _recipe(label):
    return (
        f"食疗资料｜气虚质：合成条目{label}｜出处：合成文本{label}，第1版，第1章，第1页"
        f"｜条目类型：日常食材｜主要材料：虚构材料{label}一份"
        "｜制作方法：合成制法｜用法：合成用法｜来源所述功效：资料未载明"
        "｜项目边界：仅用于软件测试，不供食用。"
    )


@pytest.fixture
def scenario(tmp_path, monkeypatch):
    def offline(*args, **kwargs):
        pytest.fail("本测试禁止网络连接")

    # 禁用可选嵌入模型，低命中时保留真实的本机 TF-IDF 检索。
    monkeypatch.setitem(sys.modules, "sentence_transformers", None)
    monkeypatch.setattr(socket.socket, "connect", offline)
    monkeypatch.setattr(socket.socket, "connect_ex", offline)
    monkeypatch.setattr(socket, "getaddrinfo", offline)
    answers = {
        e.entry_id: "5" if e.constitution == "气虚质" else "1"
        for e in RULE_ENTRIES
        if e.gender_condition != "male_only"
    }
    assessment = build_assessment(answers, "female", final=True)
    assert assessment["evaluation"]["results"]["气虚质"]["result"] == "是"

    root = tmp_path / "kb"
    diet = root / "diet-lifestyle"
    diet.mkdir(parents=True)
    for folder in ("diagnostics", "formulas"):
        (root / folder).mkdir()
        (root / folder / "stub.md").write_text("合成占位文本", encoding="utf-8")

    def selected(observations=None):
        categories = inspect_kb_categories(
            {"TCM_KB_ROOT": str(root), "TCM_KB_ALLOW_EXTERNAL_KB": "1"}
        )
        rec = DailyRecord(
            {
                "date": "2026-12-01",
                "observations": observations or {},
                "constitution_assessment": assessment,
            }
        )
        view = build_diet_view(rec, categories, tmp_path / "cache")
        assert view["status"] in {"ready", "candidates_only", "no_candidates"}, view
        # 只比较自动展示内容。出处文件名、行号、候选 ID、显示顺序可以改变。
        return {
            (item["name"], item["amount"], item["method"], item["usage"])
            for group in view["groups"]
            for slot in ("daily_foods", "med_foods")
            for item in group[slot]
        }

    return diet, selected


def test_complete_recipe_is_visible(scenario):
    diet, selected = scenario
    (diet / "a.md").write_text(_recipe("甲"), encoding="utf-8")
    assert {row[0] for row in selected()} == {"气虚质：合成条目甲"}


def test_missing_all_materials_never_auto_selected(scenario):
    diet, selected = scenario
    row = _recipe("甲").replace("｜主要材料：虚构材料甲一份", "")
    assert "主要材料" not in row
    (diet / "a.md").write_text(row, encoding="utf-8")
    assert selected() == set()


def test_renaming_ordinary_file_preserves_selected_content(scenario):
    diet, selected = scenario
    for stem, label in zip("abc", "甲乙丙"):
        (diet / f"{stem}.md").write_text(_recipe(label), encoding="utf-8")
    before = selected()
    assert before
    (diet / "a.md").rename(diet / "z.md")
    assert selected() == before


def test_unrelated_observation_cannot_displace_eligible_content(scenario):
    diet, selected = scenario
    (diet / "entries.md").write_text(
        "合成索引注释：淡白。此行不含任何食养条目。\n\n"
        + _recipe("甲")
        + "\n\n"
        + _recipe("乙"),
        encoding="utf-8",
    )
    before = selected()
    assert before
    assert selected({"tongue": {"body": {"color": "淡白"}}}) == before
