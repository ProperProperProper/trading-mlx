import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parents[1] / "scripts"))
from evaluation_keys import record_key, timestamp


def test_equivalent_numeric_and_iso_timestamps_share_keys():
    assert timestamp("1") == timestamp(1.0)
    assert timestamp("2024-01-01T00:00:00Z") == timestamp("2024-01-01T01:00:00+01:00")
    assert record_key({"decision_ts": "1"}) == record_key({"decision_ts": 1})


def test_timestamp_rejects_nonfinite_and_naive_values():
    for value in (True, "nan", "inf", "2024-01-01T00:00:00"):
        try:
            timestamp(value)
        except ValueError:
            pass
        else:
            raise AssertionError(value)
