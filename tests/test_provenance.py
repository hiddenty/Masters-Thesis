"""
Step 5 acceptance tests.

The ones that matter are the tamper tests: they confirm the manifest actually
detects a changed dump and a changed spec, rather than passing because nothing
was checked.
"""

import json
from pathlib import Path

import pytest

import provenance as P
import topology as T


def test_stamp_has_required_fields():
    s = P.stamp()
    for field in ("spec_sha256", "code_commit", "seed", "python",
                  "networkx", "generated_utc"):
        assert field in s and s[field] not in (None, "")


def test_stamp_carries_the_real_spec_hash():
    assert P.stamp()["spec_sha256"] == T.spec_hash()
    assert len(T.spec_hash()) == 64


def test_csv_roundtrip_preserves_provenance_and_data(tmp_path):
    rows = [{"level": 2, "p": "1/1"}, {"level": 3, "p": "1/4"}]
    written = P.write_csv(tmp_path / "t.csv", rows)
    meta, back = P.read_csv(tmp_path / "t.csv")

    assert meta["spec_sha256"] == written["spec_sha256"] == T.spec_hash()
    assert [r["level"] for r in back] == ["2", "3"]


def test_csv_is_readable_by_pandas_ignoring_the_header(tmp_path):
    pd = pytest.importorskip("pandas")
    P.write_csv(tmp_path / "t.csv", [{"a": 1, "b": 2}, {"a": 3, "b": 4}])
    df = pd.read_csv(tmp_path / "t.csv", comment="#")
    assert list(df.columns) == ["a", "b"] and len(df) == 2


def test_text_carries_provenance_as_comments(tmp_path):
    P.write_text(tmp_path / "t.tex", "\\begin{table}\n\\end{table}")
    lines = (tmp_path / "t.tex").read_text().splitlines()
    assert lines[0] == f"%#!spec_sha256={T.spec_hash()}"
    assert all(ln.startswith("%#!") for ln in lines[:-2])
    assert lines[-2:] == ["\\begin{table}", "\\end{table}"]


def test_json_carries_provenance(tmp_path):
    P.write_json(tmp_path / "t.json", {"orderings": 148808})
    body = json.loads((tmp_path / "t.json").read_text())
    assert body["_provenance"]["spec_sha256"] == T.spec_hash()
    assert body["data"]["orderings"] == 148808


def test_sha256_file_is_stable(tmp_path):
    p = tmp_path / "x.bin"
    p.write_bytes(b"abilene")
    assert P.sha256_file(p) == P.sha256_file(p)
    p.write_bytes(b"abilenf")
    assert P.sha256_file(p) != (
        "5a1e1d6c8e0a0b1c2d3e4f5a6b7c8d9e0f1a2b3c4d5e6f7a8b9c0d1e2f3a4b5c"
    )


# --- tamper detection: the point of the manifest ---------------------------

def _manifest_over(tmp_path, monkeypatch, files: dict[str, bytes]):
    """Build an isolated derived/ + outputs/ and point provenance at them."""
    derived, outputs = tmp_path / "derived", tmp_path / "outputs"
    derived.mkdir()
    outputs.mkdir()
    for name, data in files.items():
        (derived / name).write_bytes(data)

    monkeypatch.setattr(P, "ROOT", tmp_path)
    monkeypatch.setattr(P, "DERIVED", derived)
    monkeypatch.setattr(P, "OUTPUTS", outputs)
    monkeypatch.setattr(P, "MANIFEST", outputs / "manifest.csv")
    return derived


def test_manifest_verifies_clean(tmp_path, monkeypatch):
    _manifest_over(tmp_path, monkeypatch, {"orderings_A.json": b'{"n": 1696}'})
    P.update_manifest()
    ok, problems = P.verify_manifest()
    assert ok, problems


def test_manifest_detects_a_modified_dump(tmp_path, monkeypatch):
    derived = _manifest_over(tmp_path, monkeypatch, {"o.json": b'{"n": 1696}'})
    P.update_manifest()
    (derived / "o.json").write_bytes(b'{"n": 1697}')     # one digit

    ok, problems = P.verify_manifest()
    assert not ok
    assert any("differs from manifest" in p for p in problems)


def test_manifest_detects_a_missing_dump(tmp_path, monkeypatch):
    derived = _manifest_over(tmp_path, monkeypatch, {"o.json": b'{"n": 1696}'})
    P.update_manifest()
    (derived / "o.json").unlink()

    ok, problems = P.verify_manifest()
    assert not ok and any("missing" in p for p in problems)


def test_manifest_detects_an_untracked_dump(tmp_path, monkeypatch):
    derived = _manifest_over(tmp_path, monkeypatch, {"o.json": b'{"n": 1696}'})
    P.update_manifest()
    (derived / "stray.json").write_bytes(b"{}")

    ok, problems = P.verify_manifest()
    assert not ok and any("not in manifest" in p for p in problems)


def test_manifest_detects_a_changed_spec(tmp_path, monkeypatch):
    """The most important one: if the spec moves, every artefact is stale."""
    _manifest_over(tmp_path, monkeypatch, {"o.json": b'{"n": 1696}'})
    P.update_manifest()

    monkeypatch.setattr(T, "spec_hash", lambda *a, **k: "0" * 64)
    ok, problems = P.verify_manifest()
    assert not ok
    assert any("spec changed" in p for p in problems)


# --- content hashing: regeneration must not look like tampering ------------

def test_content_hash_ignores_the_timestamp(tmp_path, monkeypatch):
    """Two writes of identical data differ in bytes but not in content."""
    a, b = tmp_path / "a.json", tmp_path / "b.json"
    payload = {"orderings": [["A", "B"], ["B", "A"]]}
    P.write_json(a, payload)
    import time; time.sleep(1.1)
    P.write_json(b, payload)

    assert a.read_bytes() != b.read_bytes(), "timestamps should differ"
    assert P.content_hash(a) == P.content_hash(b)
    assert P.sha256_file(a) != P.sha256_file(b)


def test_content_hash_still_detects_changed_data(tmp_path):
    a, b = tmp_path / "a.json", tmp_path / "b.json"
    P.write_json(a, {"orderings": [["A", "B"]]})
    P.write_json(b, {"orderings": [["B", "A"]]})
    assert P.content_hash(a) != P.content_hash(b)


def test_content_hash_ignores_csv_provenance_lines(tmp_path):
    a, b = tmp_path / "a.csv", tmp_path / "b.csv"
    rows = [{"k": 2, "n": 14}]
    P.write_csv(a, rows)
    import time; time.sleep(1.1)
    P.write_csv(b, rows)
    assert P.content_hash(a) == P.content_hash(b)


def test_regeneration_verifies_clean(tmp_path, monkeypatch):
    """The end-to-end case: write, manifest, rewrite, verify."""
    derived = _manifest_over(tmp_path, monkeypatch, {})
    P.write_json(derived / "o.json", {"count": 1696})
    P.update_manifest()

    import time; time.sleep(1.1)
    P.write_json(derived / "o.json", {"count": 1696})     # same data, later
    ok, problems = P.verify_manifest()
    assert ok, problems
