"""
Step 3 acceptance tests.

The important one is test_survives_hash_randomisation: it re-runs the sampler
in fresh subprocesses under different PYTHONHASHSEED values and requires
byte-identical output. A fixed RNG seed alone does not pass that test.

Run:  pytest tests/ -v
"""

import os
import subprocess
import sys
import textwrap

import config


# Node labels from the reference topology. Strings, therefore hash-randomised.
NODES = {"ATLA", "CHIN", "DNVR", "HSTN", "IPLS", "KSCY",
         "LOSA", "NYCM", "SNVA", "STTL", "WASH"}


def test_stable_is_sorted_and_total():
    assert config.stable(NODES) == tuple(sorted(NODES))
    assert len(config.stable(NODES)) == len(NODES)


def test_same_label_reproduces():
    a = [config.draw_uniform(config.rng_for("SNVA-DNVR"), NODES) for _ in range(20)]
    b = [config.draw_uniform(config.rng_for("SNVA-DNVR"), NODES) for _ in range(20)]
    assert a == b


def test_different_labels_are_independent():
    a = [config.draw_uniform(config.rng_for("SNVA-DNVR"), NODES) for _ in range(50)]
    b = [config.draw_uniform(config.rng_for("ATLA-HSTN"), NODES) for _ in range(50)]
    assert a != b, "distinct failure locations must not share a stream"


def test_label_order_does_not_matter():
    """Processing locations in a different order must not change any result."""
    forward = {lab: [config.draw_uniform(config.rng_for(lab), NODES) for _ in range(10)]
               for lab in ["A-B", "C-D", "E-F"]}
    reverse = {lab: [config.draw_uniform(config.rng_for(lab), NODES) for _ in range(10)]
               for lab in ["E-F", "C-D", "A-B"]}
    assert forward == reverse


def test_draw_uniform_rejects_empty():
    try:
        config.draw_uniform(config.rng_for("x"), set())
    except ValueError:
        return
    raise AssertionError("empty frontier must raise, not return silently")


def test_survives_hash_randomisation():
    """The acceptance check for Step 3.

    Fresh interpreter, different string-hash seed each time, identical output.
    """
    script = textwrap.dedent("""
        import config
        NODES = {"ATLA","CHIN","DNVR","HSTN","IPLS","KSCY",
                 "LOSA","NYCM","SNVA","STTL","WASH"}
        rng = config.rng_for("SNVA-DNVR")
        print(",".join(config.draw_uniform(rng, NODES) for _ in range(40)))
    """)

    src_dir = os.path.dirname(os.path.abspath(config.__file__))

    results = []
    for hashseed in ("0", "1", "42", "random"):
        env = {**os.environ, "PYTHONHASHSEED": hashseed, "PYTHONPATH": src_dir}
        out = subprocess.run(
            [sys.executable, "-c", script],
            capture_output=True, text=True, check=True, env=env,
        )
        results.append(out.stdout.strip())

    assert len(set(results)) == 1, (
        "sampler output varies with PYTHONHASHSEED — a set is being iterated "
        "or converted to a list somewhere without stable()"
    )
    assert results[0], "sampler produced no output"


def test_naive_approach_would_fail():
    """Guards the guard: confirms the hash-order bug is real in this
    interpreter, so test_survives_hash_randomisation is not passing vacuously."""
    script = textwrap.dedent("""
        import random
        NODES = {"ATLA","CHIN","DNVR","HSTN","IPLS","KSCY",
                 "LOSA","NYCM","SNVA","STTL","WASH"}
        rng = random.Random(20260819)
        print(",".join(rng.choice(list(NODES)) for _ in range(40)))
    """)
    results = []
    for hashseed in ("0", "1", "42"):
        env = {**os.environ, "PYTHONHASHSEED": hashseed}
        out = subprocess.run(
            [sys.executable, "-c", script],
            capture_output=True, text=True, check=True, env=env,
        )
        results.append(out.stdout.strip())

    assert len(set(results)) > 1, (
        "expected list(set) to be hash-order dependent; if this fails the "
        "determinism tests are not proving anything"
    )
