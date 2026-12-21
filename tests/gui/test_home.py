"""Tests for the Home page, recent files and the thumbnail service."""

from __future__ import annotations

import json
import os
import time

import pytest
from PySide6.QtCore import QSettings
from PySide6.QtGui import QImage

from optiland_gui.home_panel import HomePanel
from optiland_gui.services import preferences as prefs
from optiland_gui.services import recent_files as rf
from optiland_gui.services import thumbnails as th


@pytest.fixture
def settings(tmp_path):
    return QSettings(str(tmp_path / "s.ini"), QSettings.Format.IniFormat)


@pytest.fixture
def recents(settings):
    clock = {"t": 1_000_000.0}
    service = rf.RecentFiles(settings, clock=lambda: clock["t"])
    service.clock = clock
    return service


@pytest.fixture
def cache(tmp_path):
    return th.ThumbnailCache(tmp_path / "cache", limit=3)


def _save_cooke(path):
    import optiland.samples as samples

    path.write_text(json.dumps(samples.CookeTriplet().to_dict()), "utf-8")
    return str(path)


def test_recent_dedupe_and_order(recents, tmp_path):
    a, b = str(tmp_path / "a.json"), str(tmp_path / "b.json")
    recents.add(a)
    recents.clock["t"] += 5
    recents.add(b)
    recents.clock["t"] += 5
    recents.add(a.upper() if os.name == "nt" else a)
    paths = [e.path.lower() for e in recents.entries()]
    assert len(paths) == 2
    assert paths[0] == a.lower()
    assert recents.entries()[0].opened_at == 1_000_010.0
    recents.remove(b)
    assert len(recents.entries()) == 1


def test_recent_limit_and_corrupt_store(recents, settings):
    for i in range(20):
        recents.add(f"f{i}.json")
    assert len(recents.entries()) == rf.MAX_RECENT
    settings.setValue(rf.RECENT_KEY, "not json")
    assert recents.entries() == []


@pytest.mark.parametrize(
    ("delta", "text"),
    [
        (5, "just now"),
        (300, "5 min ago"),
        (3 * 3600, "3 h ago"),
        (86400 + 10, "yesterday"),
        (4 * 86400, "4 days ago"),
    ],
)
def test_relative_time(delta, text):
    assert rf.relative_time(1000.0, 1000.0 + delta) == text


def test_key_stability_and_variation():
    k = th.thumbnail_key(b"abc", "dark", "A")
    assert k == th.thumbnail_key(b"abc", "dark", "A")
    assert k != th.thumbnail_key(b"abc", "light", "A")
    assert k != th.thumbnail_key(b"abd", "dark", "A")
    assert th.sample_identity("m:C") == th.sample_identity("m:C")


def test_cache_lru_eviction(cache, qapp):
    image = QImage(4, 4, QImage.Format.Format_ARGB32)
    image.fill(0)
    for i in range(3):
        cache.put(f"k{i}", image, f"spec{i}")
        os.utime(cache._png(f"k{i}"), (100 + i, 100 + i))
    assert cache.get("k0") is not None  # touch: k0 is now the newest
    cache.put("k3", image, "spec3")
    assert cache.count() == 3
    assert cache.get("k1") is None  # the least recently used one went
    assert cache.get("k0")[1] == "spec0"


def test_worker_returns_qimage_never_pixmap(cache, tmp_path, qapp):
    path = _save_cooke(tmp_path / "c.json")
    result = th.run_job(th.ThumbnailSource.for_file(path), "dark", "A", cache)
    assert result.status == th.OK
    assert isinstance(result.image, QImage)
    assert result.image.width() == th.THUMB_WIDTH * th.DEVICE_RATIO
    assert result.spec.startswith("EFL")
    again = th.run_job(th.ThumbnailSource.for_file(path), "dark", "A", cache)
    assert again.status == th.OK  # served from the disk cache
    assert cache.count() == 1


def test_job_statuses(cache, tmp_path, qapp):
    missing = th.run_job(
        th.ThumbnailSource.for_file(str(tmp_path / "nope.json")), "dark", "A", cache
    )
    assert missing.status == th.MISSING
    bad = tmp_path / "bad.json"
    bad.write_text("{not json", "utf-8")
    assert th.run_job(
        th.ThumbnailSource.for_file(str(bad)), "dark", "A", cache
    ).status in (
        th.CORRUPT,
        th.FAILED,
    )
    broken = th.run_job(
        th.ThumbnailSource("sample", "no.such.module:X"), "dark", "A", cache
    )
    assert broken.status == th.FAILED


def test_service_emits_on_gui_thread(cache, tmp_path, qapp):
    path = _save_cooke(tmp_path / "c.json")
    service = th.ThumbnailService(cache)
    got = []
    service.thumbnailReady.connect(got.append)
    service.request(th.ThumbnailSource.for_file(path), "light", "A")
    assert service.wait()
    deadline = time.time() + 5
    while not got and time.time() < deadline:
        qapp.processEvents()
    assert got and got[0].status == th.OK
    service.shutdown()


class _NoWorkService(th.ThumbnailService):
    def request(self, source, mode, palette):
        self.requested = getattr(self, "requested", []) + [source]


@pytest.fixture
def panel(recents, cache, qapp, tmp_path):
    service = _NoWorkService(cache)
    p = HomePanel(thumbnails=service, recents=recents, clock=lambda: 1_000_000.0)
    p._force_requests = True
    p.resize(1366, 700)
    yield p
    p.deleteLater()


def test_missing_file_card(panel, recents, tmp_path, qapp):
    ghost = str(tmp_path / "ghost.json")
    recents.add(ghost)
    (card,) = panel.recent_cards()
    source = card.source
    card.loading_for = ("dark", "A")
    panel._on_thumbnail(th.ThumbnailResult(source, "dark", "A", th.MISSING))
    assert card.state == "missing"
    assert not card.remove_button.isHidden()
    card.remove_button.click()
    assert panel.recent_cards() == []


def test_gallery_filter(panel):
    names = panel.visible_gallery_names()
    assert "Cooke triplet" in names
    panel.set_gallery_filter("cooke")
    assert panel.visible_gallery_names() == ["Cooke triplet"]
    panel.set_gallery_filter("zzzz")
    assert panel.visible_gallery_names() == []
    assert not panel.gallery_empty.isHidden() or panel.gallery_empty.isVisibleTo(panel)
    panel.set_gallery_filter("")
    assert len(panel.visible_gallery_names()) == len(names)


def test_broken_sample_hidden(panel):
    card = panel._gallery_groups[0][1].cards[0]
    card.loading_for = panel._key()
    panel._on_thumbnail(
        th.ThumbnailResult(card.source, *panel._key(), th.FAILED, message="boom")
    )
    assert card.isHidden()
    assert card.name not in panel.visible_gallery_names()


def test_recovery_banner_slot(panel):
    panel.set_recovery_banner({"message": "Recovered work"})
    assert panel.banner_label.text() == "Recovered work"
    assert panel.banner.isVisibleTo(panel)
    panel.set_recovery_banner(None)
    assert not panel.banner.isVisibleTo(panel)


def test_show_home_on_launch_pref(tmp_path, qapp):
    from optiland_gui.home_controller import HomeController

    svc = prefs.Preferences(
        QSettings(str(tmp_path / "p.ini"), QSettings.Format.IniFormat)
    )
    previous = prefs._instance
    prefs.set_preferences(svc)
    try:

        class _Manager:
            workspaces = {"home": 1, "design": 2}

        class _Window:
            panel_manager = _Manager()

        controller = HomeController.__new__(HomeController)
        controller.window = _Window()
        assert controller.launch_workspace() == "home"
        svc.set("layout/show_home_on_launch", False)
        assert controller.launch_workspace() in (None, "design")
    finally:
        prefs.set_preferences(previous)


def test_thumbnail_service_and_home_shutdown(panel, tmp_path):
    cache = th.ThumbnailCache(tmp_path / "cache")
    svc = th.ThumbnailService(cache)
    svc.shutdown()
    assert svc._closed is True
    # Subsequent requests are ignored after shutdown.
    missing = th.ThumbnailSource.for_file(str(tmp_path / "missing.json"))
    svc.request(missing, "dark", "A")
    assert svc.wait(500) is True
    panel.shutdown()
