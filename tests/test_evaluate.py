"""Step 9b: the record's integrity, the comparison it plans, and the checks
beyond it, on the repository's CSVs and on small synthetic sets."""

import pytest

import calibrate as C
import evaluate as E


def test_the_record_names_three_files_and_each_matches_its_checksum():
    rec = E.check_record()
    assert {r["file"] for r in rec} == {"outputs/calibration_predictions.csv",
                                        "outputs/calibration_parameters.csv",
                                        "outputs/evaluation_plan.csv"}
    assert all(r["ok"] for r in rec), rec


def test_the_record_parser_reads_the_checksum_under_each_file():
    text = ("Predictions: outputs/a.csv\n  sha256 " + "1" * 64 + "\n  produced by x\n"
            "Evaluation size: outputs/b.csv\n  sha256 " + "2" * 64 + "\n")
    assert E.recorded_files(text) == {"outputs/a.csv": "1" * 64, "outputs/b.csv": "2" * 64}


def test_the_probe_summary_reproduces_the_calibration_table():
    """claude/o1-calibration.md, 'Probes against the predicted loops (A9)',
    was made by episode_events.pooled over the kept episodes."""
    kept = C.subsets(C.load())["kept"]
    for session, want in ((1, (103, 54, 38, 55, 39, 5, 11)), (2, (88, 54, 37, 60, 40, 3, 16))):
        pr = E.probes([e for e in kept if e.session == session])
        bf, t = pr["by_failure"], pr["totals"]
        got = (sum(d.get("loops", 0) for d in bf.values()), sum(d.get("sent", 0) for d in bf.values()),
               sum(d.get("caught", 0) for d in bf.values()), t["in_loop"], t["te_in_loop"],
               t["lost_in_loop"], t["delivered_in_loop"])
        assert got == want


def test_the_model_cycles_are_those_of_the_specification():
    def named(f):
        return {"-".join(sorted(c)): k for c, k in E.model_cycles(f).items()}
    assert named("LOSA-SNVA") == {"HSTN-LOSA": "local"}
    assert named("DNVR-KSCY") == {"DNVR-SNVA": "local", "LOSA-SNVA": "remote"}
    assert named("IPLS-KSCY") == {"HSTN-KSCY": "local"}
    assert named("CHIN-IPLS") == {"ATLA-IPLS": "local"}
    for f in E.NO_LOOP:
        assert named(f) == {}


def _ep(f, i, loop_ms, local_ms=None, spans=""):
    local_ms = loop_ms if local_ms is None else local_ms
    seg = {"segment": "S", "loop_us": str(round(loop_ms * 1000)),
           "local_us": str(round(local_ms * 1000)),
           "remote_us": str(round((loop_ms - local_ms) * 1000)), "spans": spans}
    return E.Episode(session="evaluation", position=i + 1, failure=f, trial=i, status="ok",
                     flags=(), stall_ms=1.0, probe_late_ms=None, t0_late_ms=0.0,
                     rows={}, segments=[seg])


def _preds(value):
    out = {}
    for f, k in E.COMPARED:
        row = {"calibration_mean": value, "calibration_lo": value - 0.2,
               "calibration_hi": value + 0.2}
        for n in E.PREDICTORS:
            row.update({n: value, f"{n} lo": value - 0.1, f"{n} hi": value + 0.1})
        out[(f, k)] = row
    return out


def test_a_prediction_inside_the_interval_is_marked_and_one_far_outside_is_not():
    eps = [_ep(f, i, 1.0 + 0.1 * (i % 5), 0.6 + 0.1 * (i % 5) if f == "DNVR-KSCY" else None)
           for f in C.LOOPING for i in range(40)]
    rows = {(r["failure"], r["kind"]): r for r in E.compare(eps, _preds(1.2))}
    r = rows[("LOSA-SNVA", "any")]
    assert r["n"] == 40 and r["with_loop"] == 40
    assert r["observed"] == pytest.approx(1.2)
    assert r["P1 node inside"] and abs(r["P1 node z"]) < 1e-9
    far = {(r["failure"], r["kind"]): r for r in E.compare(eps, _preds(3.0))}
    assert not far[("LOSA-SNVA", "any")]["P2t inside"]
    assert far[("LOSA-SNVA", "any")]["P2t z"] > 1.96
    assert rows[("DNVR-KSCY", "remote")]["observed"] == pytest.approx(0.4)


def test_no_loop_in_twenty_bounds_the_loop_probability_below_fourteen_percent():
    eps = [_ep(f, i, 0.0) for f in E.NO_LOOP for i in range(20)]
    for r in E.no_loop(eps):
        assert r["with_loop"] == 0 and r["loop_probability_95"] == pytest.approx(1 - 0.05 ** (1 / 20))


def test_loop_cycles_are_read_from_the_spans():
    eps = [_ep("CHIN-IPLS", 0, 0.5, spans="repair IPLS 0.000..119.019; loop IPLS-ATLA "
                                          "119.019..119.557; delivered 119.557..6000.000"),
           _ep("CHIN-IPLS", 1, 0.0, spans="delivered 0.000..6000.000")]
    assert E.observed_cycles(eps) == {("CHIN-IPLS", "S", frozenset({"IPLS", "ATLA"})): 1}


def test_an_evaluation_episode_is_near_wifi_only_by_the_evaluations_own_changes(monkeypatch):
    ep = _ep("LOSA-SNVA", 29, 1.0)                 # position 30: a calibration Wi-Fi position
    assert not ep.near_wifi
    ep.rows = {"X": {"t0_epoch_us": str(1_800_000_000 * 1_000_000)}}
    assert not ep.near_wifi
    monkeypatch.setattr(E, "WIFI_CHANGES_S", (1_800_000_030,))
    assert ep.near_wifi and ep.disturbed


def test_the_benchmark_of_an_evaluation_episode_is_its_own():
    """Trial numbers repeat between calibration and evaluation."""
    b = E.bench(E.OUT, E.SESSIONS + C.SESSIONS)
    ev = {(r["failure"], int(r["trial"])): float(r["bench_ms"])
          for r in C._rows(E.OUT / "episodes-evaluation.csv")}
    assert all(b[("evaluation", f, t)] == v for (f, t), v in ev.items())
    assert ("evaluation", "LOSA-SNVA", 53) in b and (1, "LOSA-SNVA", 53) in b


def test_the_ladder_starts_at_the_recorded_p1_and_its_steps_add_up():
    """The chain refitted to the calibration reproduces the recorded P1, and
    the steps sum to P1 minus the observed mean."""
    cal = C.subsets(C.load())["kept"]
    rows = E.compare(C.subsets(E.load())["kept"], E.predictions())
    lad = E.ladder(cal, rows, draws=200)
    pred = E.predictions()
    for r in lad:
        assert r["P1"] == pytest.approx(pred[(r["failure"], r["kind"])]["P1 node"], rel=1e-12)
        assert sum(r[n] for n in E.STEPS) == pytest.approx(r["P1"] - r["observed"])


def test_simulated_clocks_separate_on_the_two_sender_routers():
    """The node form credits the first neighbour to send every time; the
    link form lets routers with two sending neighbours win more often."""
    cal = C.subsets(C.load())["kept"]
    c, _ = E.calibration_constants()
    cs = E.clock_by_simulation(cal[:120], c, n=40)
    assert cs["node"]["first_share"] > 0.99
    assert cs["link"]["first_share"] < 0.9
    assert cs["link"]["ratio"][2] > cs["node"]["ratio"][2] + 0.1
