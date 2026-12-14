"""Integration tests for the 4-page Streamlit application."""

from pathlib import Path

from streamlit.testing.v1 import AppTest

ROOT = Path(__file__).resolve().parents[2]


def test_app_main_navigation_render() -> None:
    at = AppTest.from_file(ROOT / "app.py", default_timeout=30)
    at.run()
    assert not at.exception


def test_dataset_eda_page_render() -> None:
    at = AppTest.from_file(ROOT / "app_pages" / "dataset_eda.py", default_timeout=30)
    at.run()
    assert not at.exception


def test_model_comparison_page_render() -> None:
    at = AppTest.from_file(ROOT / "app_pages" / "model_comparison.py", default_timeout=30)
    at.run()
    assert not at.exception


def test_prediction_demo_page_render() -> None:
    at = AppTest.from_file(ROOT / "app_pages" / "prediction_demo.py", default_timeout=30)
    at.run()
    assert not at.exception


def test_feature_importance_page_render() -> None:
    at = AppTest.from_file(ROOT / "app_pages" / "feature_importance.py", default_timeout=30)
    at.run()
    assert not at.exception
