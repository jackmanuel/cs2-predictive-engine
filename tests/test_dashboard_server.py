import threading
from http.server import ThreadingHTTPServer
from urllib.request import urlopen

import dashboard_server
from dashboard_server import DashboardHandler, render_team_placeholder_svg


def test_render_team_placeholder_svg_normalizes_and_escapes():
    svg_lower = render_team_placeholder_svg("e")
    assert svg_lower.startswith("<svg ")
    assert ">E</text>" in svg_lower

    svg_empty = render_team_placeholder_svg("")
    assert ">?</text>" in svg_empty

    svg_escaped = render_team_placeholder_svg("<script>")
    assert ">&lt;</text>" in svg_escaped
    assert "<script>" not in svg_escaped


def test_dashboard_serves_dynamic_team_placeholder_svg_and_favicon():
    server = ThreadingHTTPServer(("127.0.0.1", 0), DashboardHandler)
    port = server.server_address[1]
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    try:
        with urlopen(f"http://127.0.0.1:{port}/dynamic-svg/teamplaceholder?letter=s") as resp:
            assert resp.status == 200
            assert resp.headers["Content-Type"].startswith("image/svg+xml")
            body = resp.read().decode("utf-8")
            assert ">S</text>" in body

        with urlopen(f"http://127.0.0.1:{port}/dynamic-svg/teamplaceholder") as resp:
            assert resp.status == 200
            body = resp.read().decode("utf-8")
            assert ">?</text>" in body

        with urlopen(f"http://127.0.0.1:{port}/favicon.ico") as resp:
            assert resp.status == 200
            assert len(resp.read()) > 0
    finally:
        server.shutdown()
        server.server_close()
        thread.join(timeout=2)


def test_dashboard_html_injects_code_commit_and_pickem_share_controls(monkeypatch):
    import io
    from email.message import Message

    monkeypatch.setattr(dashboard_server, "get_latest_git_commit", lambda: "abc1234")
    monkeypatch.setattr(dashboard_server, "latest_prediction_report", lambda: None)

    handler = dashboard_server.DashboardHandler.__new__(dashboard_server.DashboardHandler)
    handler.wfile = io.BytesIO()
    handler._headers_buffer = []
    handler.request_version = "HTTP/1.1"
    handler.server_version = "Test"
    handler.sys_version = "Test"
    handler.send_response = lambda code: None
    handler.send_header = lambda k, v: None
    handler.end_headers = lambda: None

    handler.serve_dashboard()
    html = handler.wfile.getvalue().decode("utf-8")
    assert 'data-code-commit="abc1234"' in html
    assert "bracket-pickem-share" in html
    assert "pickem-share-modal" in html
    assert "generatePickemSharePng" in html
    assert "pickem-rank-btn" in html
    assert "getPickemCombinations" in html
    assert "renderPickemCardHtml" in html
    assert "renderPlayoffPickemCardHtml" in html
    assert "data-playoff-pickem-mode" in html
    assert "data-playoff-pickem-rank" in html
