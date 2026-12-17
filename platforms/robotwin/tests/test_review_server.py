"""Exercise actual HTTP range requests used by browser video players."""

from functools import partial
from http.client import HTTPConnection
from http.server import ThreadingHTTPServer
from threading import Thread

import pytest

from platforms.robotwin.tasks.serve_review import ReviewHandler


@pytest.fixture
def review_server(tmp_path):
    (tmp_path / "clip.mp4").write_bytes(b"0123456789")
    server = ThreadingHTTPServer(("127.0.0.1", 0), partial(ReviewHandler, directory=str(tmp_path)))
    thread = Thread(target=server.serve_forever, daemon=True)
    thread.start()
    try:
        yield server.server_address
    finally:
        server.shutdown()
        server.server_close()
        thread.join()


@pytest.mark.parametrize(
    "range_header,status,body,content_range",
    [
        ("bytes=0-1", 206, b"01", "bytes 0-1/10"),
        ("bytes=4-", 206, b"456789", "bytes 4-9/10"),
        ("bytes=-3", 206, b"789", "bytes 7-9/10"),
        ("bytes=0-100", 206, b"0123456789", "bytes 0-9/10"),
        ("bytes=10-", 416, b"", "bytes */10"),
        ("bytes=8-5", 416, b"", "bytes */10"),
        ("bytes=-0", 416, b"", "bytes */10"),
        ("invalid", 200, b"0123456789", None),
    ],
)
def test_video_range_response(review_server, range_header, status, body, content_range):
    connection = HTTPConnection(*review_server)
    try:
        connection.request("GET", "/clip.mp4?playback=2", headers={"Range": range_header})
        response = connection.getresponse()
        assert response.status == status
        assert response.read() == body
        assert response.getheader("Content-Length") == str(len(body))
        assert response.getheader("Content-Range") == content_range
        assert response.getheader("Accept-Ranges") == "bytes"
    finally:
        connection.close()


def test_video_head_and_full_download(review_server):
    for method, headers, status, body in [
        ("HEAD", {"Range": "bytes=2-4"}, 206, b""),
        ("GET", {}, 200, b"0123456789"),
        ("GET", {"Range": "bytes=0-1", "If-Range": '"old"'}, 200, b"0123456789"),
    ]:
        connection = HTTPConnection(*review_server)
        try:
            connection.request(method, "/clip.mp4", headers=headers)
            response = connection.getresponse()
            assert response.status == status
            assert response.read() == body
            assert response.getheader("Content-Type") == "video/mp4"
            assert response.getheader("Content-Length") == ("3" if method == "HEAD" else "10")
        finally:
            connection.close()
