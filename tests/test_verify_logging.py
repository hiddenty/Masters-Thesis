"""The router-logging check of testbed_verify (step 15), offline."""
import testbed as TB
import testbed_verify as TV
import synthetic_episode as SE

RUNNING = "\n".join(["frr version 10.2.1", "log file /tmp/frr.log",
                     "log timestamp precision 6", *TB.DEBUG_CONFIG,
                     "router isis 1", " net 49.0001.0000.0000.0007.00",
                     " log-adjacency-changes", "exit"]) + "\n"
TAIL = SE.fline("LOSA", SE.T0, "ISIS", SE.rcvd_head("eth10")).split("\t", 1)[1]


def test_a_logging_router_passes():
    assert TV.logging_problems("LOSA", RUNNING, TAIL + "\n", "+0000\n") == []


def test_a_level_after_the_file_name_still_counts():
    running = RUNNING.replace("log file /tmp/frr.log", "log file /tmp/frr.log debugging")
    assert TV.logging_problems("LOSA", running, TAIL, "+0000") == []


def test_a_rejected_line_is_reported():
    running = RUNNING.replace("debug zebra dplane detailed\n", "")
    assert TV.logging_problems("LOSA", running, TAIL, "+0000") == [
        "LOSA: running config lacks 'debug zebra dplane detailed'"]


def test_a_log_stamped_to_the_second_is_reported():
    coarse = TAIL.replace(TAIL[19:26], "", 1)        # drop ".ffffff"
    out = TV.logging_problems("LOSA", RUNNING, coarse, "+0000")
    assert out == ["LOSA: /tmp/frr.log is stamped to 0 decimals, not 6"]


def test_an_empty_log_and_a_local_clock_are_reported():
    out = TV.logging_problems("LOSA", RUNNING, "", "+0100")
    assert out == ["LOSA: /tmp/frr.log has no FRR line at its end: ''",
                   "LOSA: container clock is UTC+0100, not UTC"]
