"""RFC 8333's delay on the testbed (src/hold.py): the targets, the plan, and
the holder itself, run here against a stand-in for `ip`."""

import os
import stat
import subprocess
import sys

import numpy as np
import pytest

import calibrate as C
import hold as H
import topology as T


def test_targets_are_the_plr_and_the_segment_destination():
    for f in C.LOOPING:
        assert H.TARGETS[f] == (C.plr_and_next_hop(f)[0], C.walk_for(f).dst)
    assert set(H.TARGETS) == set(C.LOOPING)
    assert H.target("LOSA-SNVA", T.load_graph()) == ("LOSA", ["fc00:0:9::/48", "fc00:aaaa::9/128"])


def test_plan_puts_the_controls_after_the_held_trials():
    items = H.plan({"LOSA-SNVA": 3, "DNVR-KSCY": 2}, 2, 10.77, np.random.default_rng(1))
    assert len(items) == 9
    for f, n in (("LOSA-SNVA", 3), ("DNVR-KSCY", 2)):
        mine = sorted((t, e) for g, t, e in items if g == f)
        assert mine == [(t, 10.77 if t < n else 0.0) for t in range(n + 2)]
    again = H.plan({"LOSA-SNVA": 3, "DNVR-KSCY": 2}, 2, 10.77, np.random.default_rng(1))
    assert items == again


def test_parse():
    old = "#!hold sched=fifo50\n#!hold add 100\nnoise\n#!hold new 250\n#!hold del 11020\n"
    got = H.parse(old)
    assert (got["sched"], got["add"], got["new"], got["del"], got["del1"]) == ("fifo50", 100, 250, 11020, None)
    two = "#!hold sched=fifo50\n#!hold add 0 100\n#!hold add 1 140\n#!hold new 0 250\n" \
          "#!hold new 1 290\n#!hold del 0 11020\n#!hold del 1 13100\n"
    got = H.parse(two)
    assert (got["add"], got["new"], got["del"], got["add1"], got["new1"], got["del1"]) == (
        100, 250, 11020, 140, 290, 13100)
    assert H.parse("#!hold sched=normal\n")["add"] is None


FAKE_IP = """#!/bin/sh
if [ "$2" = "monitor" ]; then
  echo "fc00:0:7::/48 nhid 3 via fe80::1 dev eth1 proto isis metric 20 pref medium"
  echo "Deleted fc00:aaaa::9 nhid 5705 via fe80::a dev eth12 proto isis metric 20 pref medium"
  echo "Deleted fc00:0:9::/48 nhid 5705 via fe80::a dev eth12 proto isis metric 20 pref medium"
  sleep 0.1
  echo "fc00:0:90::/48 nhid 9 via fe80::c dev eth10 proto isis metric 20 pref medium"
  echo "fc00:aaaa::90 nhid 9 via fe80::c dev eth10 proto isis metric 20 pref medium"
  echo "fc00:0:9::/48 nhid 26 via fe80::b dev eth10 proto isis metric 20 pref medium"
  sleep 0.003
  echo "fc00:aaaa::9 nhid 26 via fe80::b dev eth10 proto isis metric 20 pref medium"
  sleep 5
else
  echo "$@" >> "$LOG"
fi
"""


def test_the_holder_adds_the_rule_at_deletion_and_removes_it_eta_after_the_new_route(tmp_path):
    ip = tmp_path / "ip"
    ip.write_text(FAKE_IP)
    ip.chmod(ip.stat().st_mode | stat.S_IEXEC)
    log = tmp_path / "rules.log"
    env = dict(os.environ, PATH=f"{tmp_path}:{os.environ['PATH']}", LOG=str(log))
    out = subprocess.run([sys.executable, "-c", H.PY_HOLDER, "fc00:0:9::/48,fc00:aaaa::9/128", "10.77"],
                         env=env, capture_output=True, text=True, timeout=20).stdout
    got = H.parse(out)
    assert got["sched"] in ("fifo50", "nice-20", "normal")
    assert got["add"] < got["new"] < got["del"] and got["add1"] < got["new1"] < got["del1"]
    # each prefix is timed from its own route (the stand-in sleeps 3 ms between them; how soon
    # the second line is read depends on the machine, and a late read only lengthens that hold)
    assert (got["new1"] - got["new"]) / 1000 >= 2.5
    # each stamp follows the rule's removal, which costs a fork and an exec of ip
    for k in ("", "1"):
        assert 10.77 <= (got["del" + k] - got["new" + k]) / 1000 < 15.0
    assert sorted(log.read_text().splitlines()) == sorted([
        "-6 rule add to fc00:aaaa::9/128 lookup 100 pref 51", "-6 rule add to fc00:0:9::/48 lookup 100 pref 50",
        "-6 rule del pref 50", "-6 rule del pref 51"])
