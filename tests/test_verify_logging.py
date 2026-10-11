"""The router-logging check of testbed_verify (step 15), offline."""
import json
import subprocess
import sys

import testbed as TB
import testbed_verify as TV
import synthetic_episode as SE

ZF, IF = TB.LOG_FILES["zebra"], TB.LOG_FILES["isisd"]
RUNNING = "\n".join(["frr version 10.2.1", f"log file {ZF}", f"log file {IF}",
                     "log timestamp precision 6", *TB.DEBUG_CONFIG,
                     "router isis 1", " net 49.0001.0000.0000.0007.00",
                     " log-adjacency-changes", "exit"]) + "\n"
ZLINE = SE.fline("LOSA", SE.T0, "ZEBRA", SE.dp_send("fc00:0:9::/48")).split("\t", 1)[1]
ILINE = SE.fline("LOSA", SE.T0, "ISIS", SE.rcvd_head("eth10")).split("\t", 1)[1]


def summary(**over):
    files = {ZF: {"exists": True, "lines": 412, "tagged": 412, "last": ZLINE},
             IF: {"exists": True, "lines": 96, "tagged": 96, "last": ILINE}}
    for path, d in over.get("files", {}).items():
        files[path] = {**files.get(path, {}), **d}
    return {"zone": over.get("zone", "+0000"), "files": files}


def test_a_logging_router_passes():
    assert TV.logging_problems("LOSA", RUNNING, summary()) == []


def test_a_level_after_the_file_name_still_counts():
    running = RUNNING.replace(f"log file {ZF}", f"log file {ZF} debugging")
    assert TV.logging_problems("LOSA", running, summary()) == []


def test_a_rejected_line_is_reported():
    running = RUNNING.replace("debug zebra dplane detailed\n", "")
    assert TV.logging_problems("LOSA", running, summary()) == [
        "LOSA: running config lacks 'debug zebra dplane detailed'"]


def test_a_daemon_that_writes_nothing_is_reported():
    """The first pilot: every other check passed while isisd wrote nothing."""
    got = TV.logging_problems("LOSA", RUNNING, summary(files={IF: {"tagged": 0, "lines": 0}}))
    assert got == [f"LOSA: no ISIS lines in {IF}"]


def test_a_missing_log_and_a_local_clock_are_reported():
    got = TV.logging_problems("LOSA", RUNNING, summary(files={ZF: {"exists": False}}, zone="+0100"))
    assert got == [f"LOSA: {ZF} does not exist", "LOSA: container clock is UTC+0100, not UTC"]


def test_a_log_stamped_to_the_second_is_reported():
    coarse = ILINE.replace(ILINE[19:26], "", 1)        # drop ".ffffff"
    got = TV.logging_problems("LOSA", RUNNING, summary(files={IF: {"last": coarse}}))
    assert got == [f"LOSA: {IF} is stamped to 0 decimals, not 6"]


def test_the_container_summary_counts_each_daemons_lines(tmp_path):
    z = tmp_path / "z.log"
    z.write_text(ZLINE + "\n" + ILINE + "\n" + ZLINE + "\n")
    out = subprocess.run([sys.executable, "-c", TV.PY_LOG_SUMMARY, str(z), "ZEBRA",
                          str(tmp_path / "none"), "ISIS"], capture_output=True, text=True,
                         check=True, env={"TZ": "UTC", "PATH": "/usr/bin:/bin"}).stdout
    got = json.loads(out)
    assert got["zone"] == "+0000"
    assert got["files"][str(z)] == {"exists": True, "lines": 3, "tagged": 2, "last": ZLINE}
    assert got["files"][str(tmp_path / "none")]["exists"] is False
