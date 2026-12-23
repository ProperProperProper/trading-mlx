import json
import sqlite3
import sys
import threading
from http.client import HTTPConnection
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parents[1] / "scripts"))
from dashboard_backend import artifact_inventory, bars_metadata, dashboard_status, make_handler
from http.server import ThreadingHTTPServer


def test_status_and_inventory_are_metadata_only(tmp_path):
    (tmp_path / "data").mkdir()
    (tmp_path / "data" / "manifest.json").write_text(json.dumps({"schema": "v2", "counts": {"test": 2}, "secret": "not exposed"}))
    (tmp_path / "data" / "test.jsonl").write_text('{"messages": []}\n')
    status = dashboard_status(tmp_path)
    assert status["mode"] == "offline_read_only"
    assert status["execution_enabled"] is False
    assert status["manifests"][0]["fields"] == {"schema": "v2", "counts": {"test": 2}}
    assert all("secret" not in row for row in status["manifests"])
    assert artifact_inventory(tmp_path)[0]["name"] == "data/manifest.json"


def test_bars_metadata_is_read_only_and_aggregate(tmp_path):
    db = tmp_path / "bars.sqlite3"
    con = sqlite3.connect(db)
    con.executescript("create table bars(symbol text, tf text, ts integer, o real, h real, l real, c real, v real); create table market_events(symbol text, kind text, ts integer, payload text);")
    con.execute("insert into bars values ('BTCUSDT','4m',100,1,2,0.5,1.5,10)")
    con.execute("insert into market_events values ('BTCUSDT','funding',100,'{}')")
    con.commit(); con.close()
    result = bars_metadata(db, tmp_path)
    assert result["bars"][0]["count"] == 1
    assert result["market_events"][0]["kind"] == "funding"
    assert "payload" not in result["market_events"][0]


def test_bars_metadata_rejects_external_symlink(tmp_path):
    root = tmp_path / "artifacts"
    root.mkdir()
    external = tmp_path / "external"
    external.mkdir()
    database = external / "bars.sqlite3"
    with sqlite3.connect(database) as db:
        db.execute("create table bars(symbol text, tf text, ts integer, o real, h real, l real, c real, v real)")
    link = root / "bars.sqlite3"
    link.symlink_to(database)
    try:
        bars_metadata(link, root)
    except ValueError as error:
        assert "escapes" in str(error)
    else:
        raise AssertionError("external SQLite symlink must be rejected")


def test_bars_metadata_rejects_unexpected_tables_and_bad_schema(tmp_path):
    root = tmp_path / "artifacts"
    root.mkdir()
    unexpected = root / "bars.sqlite3"
    with sqlite3.connect(unexpected) as db:
        db.execute("create table bars(symbol text, tf text, ts integer, o real, h real, l real, c real, v real)")
        db.execute("create table orders(id integer)")
    try:
        bars_metadata(unexpected, root)
    except ValueError as error:
        assert "unexpected" in str(error)
    else:
        raise AssertionError("SQLite order tables must be rejected")

    unexpected.unlink()
    with sqlite3.connect(unexpected) as db:
        db.execute("create table bars(symbol text, tf text, ts integer)")
    try:
        bars_metadata(unexpected, root)
    except ValueError as error:
        assert "invalid schema" in str(error)
    else:
        raise AssertionError("incomplete bars schema must be rejected")


def test_http_endpoints_are_read_only(tmp_path):
    (tmp_path / "manifest.json").write_text('{"status":"ok"}')
    server = ThreadingHTTPServer(("127.0.0.1", 0), make_handler(tmp_path, None))
    thread = threading.Thread(target=server.serve_forever, daemon=True); thread.start()
    try:
        conn = HTTPConnection("127.0.0.1", server.server_port)
        conn.request("GET", "/api/status"); response = conn.getresponse(); assert response.status == 200
        assert json.loads(response.read())["exchange_connected"] is False
        conn.request("POST", "/api/status"); response = conn.getresponse(); assert response.status == 405
        conn.request("PUT", "/api/status"); response = conn.getresponse(); assert response.status == 405
        conn.request("GET", "/api/unknown"); response = conn.getresponse(); assert response.status == 404
    finally:
        server.shutdown(); server.server_close(); thread.join(timeout=2)
