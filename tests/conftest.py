"""Shared test set-up.

Every test runs with ``TERRAIN_DATA_DIR`` pointing at an empty temporary folder, so that nothing in the machine's own
data folder changes a test's result: stage A, for one, uses ``<data>/models/channel_presence/model.pkl`` for its
evidence when that file exists, and on the GPU workstation (where it does) six stage A tests on synthetic scenes
failed while they passed elsewhere. Tests that need a data folder set their own with ``monkeypatch.setenv``, which
overrides this one; the benchmarks find their data through their own variables (``TERRAIN_S2_SH12_DIR`` ...).
"""
import pytest


@pytest.fixture(autouse=True)
def _isolated_data_dir(tmp_path_factory, monkeypatch):
    monkeypatch.setenv("TERRAIN_DATA_DIR", str(tmp_path_factory.mktemp("terrain_data")))
