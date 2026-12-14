import json
import sys
from pathlib import Path
from urllib.request import urlopen
from http.server import ThreadingHTTPServer

sys.path.insert(0, str(Path(__file__).parents[1] / "scripts"))
from dashboard import collect_status, make_handler


def test_collect_status_is_read_only_and_reports_pipeline(tmp_path):
    (tmp_path / "data").mkdir(); (tmp_path / "data/manifest.json").write_text(json.dumps({"counts": {"train": 2}}))
    (tmp_path / "data/train.jsonl").write_text("{}\n")
    status = collect_status(tmp_path)
    assert status["offline_only"] is True and status["read_only"] is True
    assert status["training"]["status"] == "dataset-ready"
    assert status["training"]["splits"]["train"]["exists"] is True


def test_http_dashboard_and_json_endpoint(tmp_path):
    server = ThreadingHTTPServer(("127.0.0.1", 0), make_handler(tmp_path))
    try:
        import threading
        threading.Thread(target=server.serve_forever, daemon=True).start()
        base = f"http://127.0.0.1:{server.server_address[1]}"
        assert "trading-mlx" in urlopen(base + "/", timeout=2).read().decode()
        payload = json.loads(urlopen(base + "/api/status", timeout=2).read())
        assert payload["offline_only"] is True
    finally:
        server.shutdown(); server.server_close()
