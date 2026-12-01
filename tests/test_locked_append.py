"""Tests for append_line: processes appending to one file at the same time must not overwrite each other's lines."""
import json
import subprocess
import sys

from toolharness.locked_append import append_line

# Each writer process appends 400 numbered rows to the same file
WRITER = """
import sys
from toolharness.locked_append import append_line
for number in range(400):
    append_line(sys.argv[1], '{"writer": %s, "number": %d, "padding": "%s"}' % (sys.argv[2], number, "x" * 200))
"""


def test_lines_are_appended_in_order(tmp_path):
    path = tmp_path / "runs" / "log.jsonl"  # the folder is created if needed
    append_line(path, '{"a": 1}')
    append_line(path, '{"b": 2}')
    assert path.read_text(encoding="utf-8") == '{"a": 1}\n{"b": 2}\n'


def test_parallel_writers_never_overwrite_each_other(tmp_path):
    path = tmp_path / "shared.jsonl"
    writers = [subprocess.Popen([sys.executable, "-c", WRITER, str(path), str(number)]) for number in range(4)]
    for writer in writers:
        assert writer.wait(timeout=120) == 0

    rows = [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines()]
    assert {(row["writer"], row["number"]) for row in rows} == {(w, n) for w in range(4) for n in range(400)}
    assert len(rows) == 1600
