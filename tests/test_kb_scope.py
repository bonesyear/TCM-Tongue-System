"""复制到仓库 tests/ 后执行 python -m pytest -q tests/test_kb_scope.py。"""

import json
import os
from unittest.mock import Mock

import pytest
from kb_evidence import retrieve_record_evidence
from report_store import generate_and_store_report
from src.record import DailyRecord
from src.retrieval import inspect_kb_categories, invalidate_kb_caches
from src.retrieval.rag_search import EmbeddingBackend


@pytest.fixture(autouse=True)
def offline(monkeypatch):
    monkeypatch.setattr(EmbeddingBackend, "is_available", lambda self: False)
    monkeypatch.setenv("HF_HUB_OFFLINE", "1")
    monkeypatch.setenv("TRANSFORMERS_OFFLINE", "1")


def _package(root, files, category="composite"):
    manifest = f"schema_version: 1\ncategory: {category}\nname: synthetic\n"
    for path, text in {"kb.yaml": manifest, **files}.items():
        target = root / path
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_text(text, encoding="utf-8")
    return str(root)


def _categories(root, **settings):
    return inspect_kb_categories(
        {"TCM_KB_ROOT": root, "TCM_KB_ALLOW_EXTERNAL_KB": "1", **settings}
    )


def _ready(cats):
    return {k: v["root"] for k, v in cats.items() if v["status"] == "ready"}


def _simulate_report(tmp_path, roots):
    daily = tmp_path / "records" / "daily"
    daily.mkdir(parents=True)
    date = "2026-12-21"
    data = {
        "date": date,
        "observations": {},
        "inquiry": {},
        "danger_flags": {"triggered": [], "not_triggered": []},
    }
    (daily / f"{date}_analysis.json").write_text(json.dumps(data), encoding="utf-8")
    chat = Mock(return_value=json.dumps({"structured": {}, "markdown": "SYNTH"}))
    cfg = {
        "model": "synthetic",
        "kb_roots": roots,
        "kb_cache_root": str(tmp_path / "cache"),
    }
    result = generate_and_store_report(
        daily, daily.parent / "_backup", date, cfg, llm_chat=chat
    )
    chat.assert_called_once()
    assert result["ok"], result
    saved = json.loads((daily / f"{date}_analysis.json").read_text(encoding="utf-8"))
    return chat.call_args.args[0], saved["diagnosis"]["report"]["kb_categories"]


def test_disabled_category_absent_from_mixed_report_prompt(tmp_path):
    root = _package(
        tmp_path / "all",
        {
            "diagnostics/blocked.md": "方证 BLOCKED_DIAG",
            "formulas/ok.md": "煎服 ALLOWED_FORMULA",
        },
    )
    diet = _package(tmp_path / "diet", {"diet-lifestyle/d.md": "SYNTH"}, "diet")
    cats = _categories(root, TCM_KB_DIET_ROOT=diet, TCM_KB_CONSTITUTION_DISABLED="1")
    assert _ready(cats) == {"formula": root, "diet": diet}

    prompt, saved = _simulate_report(tmp_path, _ready(cats))
    assert "ALLOWED_FORMULA" in prompt
    assert "BLOCKED_DIAG" not in prompt
    assert "diagnostics/blocked.md" not in prompt
    assert saved["formula"]["file_count"] == 1


def test_composite_only_marks_present_category_ready(tmp_path):
    root = _package(tmp_path / "all", {"diagnostics/a.md": "SYNTH_DIAG"})
    cats = _categories(root)
    # Web 路由传给报告的是配置根。让报告独立确认是否真的存在该类正文。
    _, saved = _simulate_report(tmp_path, {name: root for name in cats})
    observed = (set(_ready(cats)), saved["formula"]["status"])
    assert observed in [
        ({"constitution"}, "empty"),
        ({"constitution"}, "unconfigured"),
    ], observed
    assert saved["diet"]["status"] == "external"


def test_generic_notes_alone_do_not_make_specialized_categories_ready(tmp_path):
    cats = _categories(_package(
        tmp_path / "all", {"notes/general.md": "GENERIC_ONLY"}))
    assert {name: (info["status"], info["file_count"])
            for name, info in cats.items()} == {
        "constitution": ("empty", 0), "diet": ("empty", 0), "formula": ("empty", 0),
    }


def test_missing_formula_in_composite_rejects_model_formula_without_saving(tmp_path):
    root = _package(tmp_path / "all", {"diagnostics/a.md": "SYNTH_DIAG"})
    daily = tmp_path / "records" / "daily"
    daily.mkdir(parents=True)
    date = "2026-12-21"
    path = daily / f"{date}_analysis.json"
    path.write_text(json.dumps({
        "date": date, "observations": {}, "inquiry": {},
        "danger_flags": {"triggered": [], "not_triggered": []},
    }), encoding="utf-8")
    before = path.read_bytes()
    chat = Mock(return_value=json.dumps({"structured": {
        "three_views": {"表里": "里"}, "four_patterns": {}, "six_diseases": "太阴",
        "core_pathomechanism": "合成病机", "lifestyle": {},
    }, "markdown": "# 全案\n## 五、方剂建议\n桂枝汤 9g"}))

    result = generate_and_store_report(
        daily, daily.parent / "_backup", date,
        {"model": "synthetic", "kb_roots": _ready(_categories(root)),
         "kb_cache_root": str(tmp_path / "cache")}, llm_chat=chat)

    assert result["ok"] is False
    assert "缺少方剂知识库" in result["error"]
    assert path.read_bytes() == before


@pytest.mark.parametrize("files,expected", [
    ({"diagnostics/empty.md": " \n\t\n"}, {
        "constitution": ("empty", 0), "diet": ("empty", 0),
        "formula": ("empty", 0),
    }),
    ({"formulas/f.md": "方证 FORMULA_ONLY"}, {
        "constitution": ("empty", 0), "diet": ("empty", 0),
        "formula": ("ready", 1),
    }),
    ({"diagnostics/a.md": "SYNTH_DIAG", "diagnostics/b.md": "SYNTH_DIAG_2",
      "formulas/f.md": "方证 FORMULA", "notes/general.md": "GENERIC_ONLY"}, {
        "constitution": ("ready", 2), "diet": ("empty", 0),
        "formula": ("ready", 1),
    }),
])
def test_composite_status_and_counts_follow_file_ownership(tmp_path, files, expected):
    cats = _categories(_package(tmp_path / "all", files))
    assert {name: (info["status"], info["file_count"])
            for name, info in cats.items()} == expected
    assert all(info["legacy"] for info in cats.values())


@pytest.mark.parametrize("category", ["constitution", "diet", "formula"])
def test_dedicated_custom_layout_keeps_declared_category_ready(tmp_path, category):
    root = _package(tmp_path / category, {"custom/deep/item.md": "SYNTH"}, category)
    cats = _categories(
        None, TCM_KB_STRICT_CATEGORIES="1",
        **{f"TCM_KB_{category.upper()}_ROOT": root},
    )
    assert cats[category]["status"] == "ready"
    assert cats[category]["file_count"] == 1
    assert cats[category]["legacy"] is False
    assert {info["status"] for name, info in cats.items() if name != category} == {
        "unconfigured"}


def test_unreadable_composite_root_remains_an_error(tmp_path, monkeypatch):
    root = _package(tmp_path / "all", {"diagnostics/a.md": "SYNTH_DIAG"})
    original = os.scandir

    def denied(path):
        if os.path.abspath(os.fspath(path)) == os.path.abspath(root):
            raise PermissionError("合成目录不可读")
        return original(path)

    monkeypatch.setattr("src.retrieval.kb_status.os.scandir", denied)
    cats = _categories(root)
    assert {info["status"] for info in cats.values()} == {"error"}
    assert all("合成目录不可读" in info["error"] for info in cats.values())


def test_mixed_legacy_composite_isolated_after_cache_warmup(tmp_path):
    from kb_view import unified_view
    from src.retrieval import list_kb_files

    root = tmp_path / "all"
    for relative, text in {
        "diagnostics/blocked.md": "方证 BLOCKED_DIAG",
        "formulas/ok.md": "煎服 ALLOWED_FORMULA",
    }.items():
        target = root / relative
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_text(text, encoding="utf-8")
    diet = _package(tmp_path / "diet", {"diet-lifestyle/d.md": "SYNTH"}, "diet")
    config = {"TCM_KB_ALLOW_EXTERNAL_KB": "1", "TCM_KB_DIET_ROOT": diet,
              "TCM_KB_ROOT": str(root)}
    rec = DailyRecord({"observations": {}})
    retrieve_record_evidence(
        rec, _ready(_categories(str(root), TCM_KB_DIET_ROOT=diet)),
        purpose="report", cache_root=tmp_path / "cache")
    before = {path.relative_to(root).as_posix(): path.read_bytes()
              for path in root.rglob("*") if path.is_file()}

    config["TCM_KB_CONSTITUTION_DISABLED"] = "1"
    cats = inspect_kb_categories(config)
    active = _ready(cats)
    refs = retrieve_record_evidence(
        rec, active, purpose="report", cache_root=tmp_path / "cache")
    assert any("ALLOWED_FORMULA" in ref["excerpt"] for ref in refs)
    assert all("BLOCKED_DIAG" not in ref["excerpt"] for ref in refs)
    with unified_view(active, cache_root=tmp_path / "cache") as (view, _, _):
        indexed = {os.path.relpath(path, view).replace(os.sep, "/")
                   for path in list_kb_files(view)}
    assert "formulas/ok.md" in indexed
    assert "diagnostics/blocked.md" not in indexed
    assert {path.relative_to(root).as_posix(): path.read_bytes()
            for path in root.rglob("*") if path.is_file()} == before


@pytest.mark.parametrize("manifest", [False, True], ids=["legacy-no-manifest", "composite-manifest"])
def test_composite_generic_file_is_not_assigned_to_only_active_category(tmp_path, manifest):
    files = {
        "formulas/ok.md": "方证 ALLOWED_FORMULA",
        "notes/general.md": "方证 UNKNOWN_GENERIC",
    }
    root_path = tmp_path / "all"
    if manifest:
        _package(root_path, files)
    else:
        for relative, text in files.items():
            target = root_path / relative
            target.parent.mkdir(parents=True, exist_ok=True)
            target.write_text(text, encoding="utf-8")
    before = {path.relative_to(root_path).as_posix(): path.read_bytes()
              for path in root_path.rglob("*") if path.is_file()}

    with pytest.raises(ValueError, match="无法确定类别"):
        retrieve_record_evidence(
            DailyRecord({"observations": {}}), {"formula": str(root_path)}, purpose="report")

    prompt, saved = _simulate_report(tmp_path / "report", {"formula": str(root_path)})
    assert "UNKNOWN_GENERIC" not in prompt
    assert "notes/general.md" not in prompt
    assert saved["formula"]["status"] == "error"
    assert "无法确定类别" in saved["formula"]["error"]
    assert {path.relative_to(root_path).as_posix(): path.read_bytes()
            for path in root_path.rglob("*") if path.is_file()} == before


def test_dedicated_custom_directory_still_supplies_allowed_formula(tmp_path):
    root_path = tmp_path / "dedicated"
    root = _package(
        root_path, {"custom/general.md": "方证 ALLOWED_FORMULA"}, "formula")
    before = {path.relative_to(root_path).as_posix(): path.read_bytes()
              for path in root_path.rglob("*") if path.is_file()}

    prompt, saved = _simulate_report(tmp_path / "report", {"formula": root})

    assert "ALLOWED_FORMULA" in prompt
    assert saved["formula"]["status"] == "retrieved"
    assert len(saved["formula"]["refs"]) == 1
    ref = saved["formula"]["refs"][0]
    assert "ALLOWED_FORMULA" in ref["excerpt"]
    assert ref["category"] == "formula"
    assert {path.relative_to(root_path).as_posix(): path.read_bytes()
            for path in root_path.rglob("*") if path.is_file()} == before


def test_diet_only_edit_preserves_report_candidates(tmp_path):
    root = _package(
        tmp_path / "all",
        {
            "diagnostics/a.md": "SYNTH_DIAG",
            "formulas/f.md": "煎服 CONTROL\n温覆 TARGET",
            "diet-lifestyle/d.md": "DIET_A\nDIET_B",
        },
    )
    rec = DailyRecord({"observations": {}})

    def candidates():
        return retrieve_record_evidence(
            rec,
            _ready(_categories(root)),
            purpose="report",
            cache_root=tmp_path / "cache",
        )

    before = candidates()
    assert any("TARGET" in item["excerpt"] for item in before)
    # 同一检索词在食疗正文中新增两个命中，不能占用辨证报告的名额。
    target = tmp_path / "all" / "diet-lifestyle" / "d.md"
    target.write_text("温覆 DIET_A\n温覆 DIET_B", encoding="utf-8")
    invalidate_kb_caches(root)
    assert candidates() == before
