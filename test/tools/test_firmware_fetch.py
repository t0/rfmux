"""rfmux firmware: a release's cached file is used only while its sha256
matches the release's LFS pointer upstream."""

import hashlib
import io
import urllib.error

import click
import pytest

# rfmux firmware drives boards through POSIX terminals (termios, tty,
# pexpect on a socket's fd), so it does not run on Windows
pytest.importorskip("termios")
from rfmux.tools import firmware    # noqa: E402

pytestmark = pytest.mark.portable

TREE = {"r1": {"boot.bin": ("100644", "r1/boot.bin")}}
REAL_FIRMWARE_TREE = firmware.firmware_tree


@pytest.fixture
def github(monkeypatch, tmp_path):
    """A GitHub serving r1/boot.bin from github["content"], with rfmux's
    data directory in tmp_path."""
    state = {"content": b"old"}

    def urlopen(url, timeout=None):
        content = state["content"]
        if url.startswith(firmware.MEDIA_URL.split("{")[0]):
            return io.BytesIO(content)
        return io.BytesIO(
            b"version https://git-lfs.github.com/spec/v1\n"
            b"oid sha256:" + hashlib.sha256(content).hexdigest().encode()
            + b"\nsize " + str(len(content)).encode() + b"\n")

    monkeypatch.setattr(firmware, "get_rfmux_data_dir", lambda: tmp_path)
    monkeypatch.setattr(firmware, "firmware_tree", lambda ref: TREE)
    monkeypatch.setattr(firmware.urllib.request, "urlopen", urlopen)
    return state


def test_cached_release_follows_upstream(github):
    path, _ = firmware.resolve_image("r1", ("boot.bin",))
    assert path.read_bytes() == b"old"
    github["content"] = b"new"
    path, _ = firmware.resolve_image("r1", ("boot.bin",))
    assert path.read_bytes() == b"new"


def tree_request_fails(monkeypatch, error):
    """GitHub's tree API answers with *error*."""
    def urlopen(request, timeout=None):
        raise error

    monkeypatch.setattr(firmware, "firmware_tree", REAL_FIRMWARE_TREE)
    monkeypatch.setattr(firmware.urllib.request, "urlopen", urlopen)


UNAVAILABLE = {
    "no route": urllib.error.URLError("down"),
    "no answer": TimeoutError("timed out"),
    "reset": ConnectionResetError("reset by peer"),
    "rate limit": urllib.error.HTTPError("url", 403, "rate limit exceeded",
                                         {}, None),
    "server error": urllib.error.HTTPError("url", 503, "Service Unavailable",
                                           {}, None),
}


@pytest.mark.parametrize("error", UNAVAILABLE.values(), ids=UNAVAILABLE)
def test_cached_release_used_when_github_cannot_be_asked(github, monkeypatch,
                                                         error):
    firmware.resolve_image("r1", ("boot.bin",))
    tree_request_fails(monkeypatch, error)
    path, release = firmware.resolve_image("r1", ("boot.bin",))
    assert (path.read_bytes(), release) == (b"old", "r1")


def test_cached_release_used_when_its_files_cannot_be_fetched(github,
                                                              monkeypatch):
    """The tree API answers; raw.githubusercontent.com does not."""
    firmware.resolve_image("r1", ("boot.bin",))

    def urlopen(url, timeout=None):
        raise urllib.error.URLError("down")

    monkeypatch.setattr(firmware.urllib.request, "urlopen", urlopen)
    path, release = firmware.resolve_image("r1", ("boot.bin",))
    assert (path.read_bytes(), release) == (b"old", "r1")


def test_an_uncached_release_github_cannot_serve_is_an_error(github,
                                                             monkeypatch):
    tree_request_fails(monkeypatch, TimeoutError("timed out"))
    with pytest.raises(click.ClickException, match="timed out"):
        firmware.resolve_image("r1", ("boot.bin",))


def test_a_ref_github_does_not_have_is_an_error_not_the_cache(github,
                                                             monkeypatch):
    """GitHub answered: the cached copy is of a ref that is gone."""
    firmware.resolve_image("r1", ("boot.bin",))
    tree_request_fails(monkeypatch, urllib.error.HTTPError(
        "url", 404, "Not Found", {}, None))
    with pytest.raises(click.ClickException, match="no such branch"):
        firmware.resolve_image("r1", ("boot.bin",))
