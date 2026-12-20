"""V2 出图链路测试：布局尺寸、图题清单与实验登记的一致性。全部用合成数据。"""
import csv

import pytest

from v2.analysis import paths, style
from v2.analysis.figures import FIGURES, FIGURES_BY_CODE, demo_tables, png_size_cm
from v2.analysis.figures import write_captions


@pytest.fixture()
def demo_tables_dir(tmp_path, monkeypatch):
    """把实验表与成图目录切到临时目录，写入合成演示表。"""
    monkeypatch.setattr(paths, "DATA_ROOT", tmp_path / "tables")
    monkeypatch.setattr(paths, "RAW_ROOT", tmp_path / "raw")
    monkeypatch.setattr(paths, "CAPTION_ROOT", tmp_path / "captions")
    paths.ensure_dirs()
    written = demo_tables()
    assert written
    return tmp_path


def test_registry_codes_and_layouts_are_consistent():
    codes = [spec.code for spec in FIGURES]
    assert len(codes) == len(set(codes))
    for spec in FIGURES:
        assert spec.layout in style.LAYOUT
        assert spec.width_cm in (10.0, 14.0)
        assert spec.conclusion and spec.protagonist
        assert spec.title_zh and spec.title_en
        assert spec.tables


def test_every_figure_builds_with_the_expected_physical_size(demo_tables_dir):
    for spec in FIGURES:
        fig = spec.builder()
        outputs = style.save(fig, spec.code, spec.slug)
        width, height = png_size_cm(outputs["png"])
        assert width == pytest.approx(spec.width_cm, abs=0.05), spec.code
        assert outputs["pdf"].exists()
        assert outputs["png"].stat().st_size > 0


def test_single_figure_is_10cm_and_combination_is_14cm(demo_tables_dir):
    widths = {spec.code: spec.width_cm for spec in FIGURES}
    assert widths["4-03"] == 10.0
    assert widths["4-11"] == 14.0
    fig = FIGURES_BY_CODE["4-11"].builder()
    outputs = style.save(fig, "4-11", FIGURES_BY_CODE["4-11"].slug)
    width, _ = png_size_cm(outputs["png"])
    assert width == pytest.approx(14.0, abs=0.05)


def test_captions_cover_every_figure_in_both_languages(demo_tables_dir):
    written = write_captions()
    csv_path = next(p for p in written if p.endswith(".csv"))
    with open(csv_path, newline="", encoding="utf-8-sig") as handle:
        rows = list(csv.DictReader(handle))
    assert len(rows) == len(FIGURES)
    for row in rows:
        assert row["图号"] in FIGURES_BY_CODE
        assert row["中文图题"] and row["EnglishTitle"]
        assert row["产物文件"].endswith(".png")
        assert float(row["建议插入宽度cm"]) in (10.0, 14.0)


def test_experiments_and_figures_reference_each_other():
    from v2.experiments import EXPERIMENTS, EXPERIMENTS_BY_KEY, TEST_DAYS, VALIDATION_DAYS

    assert not set(VALIDATION_DAYS) & set(TEST_DAYS)
    for exp in EXPERIMENTS:
        assert exp.methods and exp.seeds and exp.episodes > 0
        assert exp.tables and exp.figures
        for code in exp.figures:
            assert code in FIGURES_BY_CODE
    for spec in FIGURES:
        for key in spec.experiments:
            assert key in EXPERIMENTS_BY_KEY


def test_default_axes_have_no_grid(demo_tables_dir):
    fig = FIGURES_BY_CODE["4-03"].builder()
    for ax in fig.axes:
        assert not ax.xaxis._major_tick_kw.get("gridOn", True) or not ax.gridlines[0].get_visible()
    style.apply(fig)
