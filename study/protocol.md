# Main study protocol

Agreed 31 Oct 2026 (Femi): every testbed campaign of Chapter 4 is run again from scratch, the calibration included, as one study planned in advance. This text is `study/protocol.md` in the repository; `study/outputs/study_record.txt` names its sha256, the code commit and every campaign's order, and is committed before the first episode. The campaigns of 12 to 27 Oct are the pilot. They are not pooled with the study. They settled the session rules and gave the spreads used to size the counts, and Chapter 4 reports them as the pilot.

## 1. Fixed for the whole study

- Topology, chain, TI-LFA repairs, mitigation helpers and model as in Chapters 3 and 4. Spec hash c9731ff146e1….
- Platform as in the experiment guide, Table 1: Ubuntu VM with 6 vCPUs and 5.2 GiB, Containerlab 0.78.2, FRR 10.2.1 (image e47e67bd6120).
- Code: the study commit named in the record. The instruments, the campaign and the helpers do not change during the study. Analysis code (the fit, the records of predictions, the evaluators) may be added or changed; each change is committed with its reason and implements the criteria of this protocol as written.
- Data: the study writes to `study/outputs` and `study/capture` (`THESIS_DATA=study`); the campaign refuses to run a phase into the pilot's `outputs/` and `capture/`.

## 2. Session rules

- Host on mains power in best-performance mode, sleep off, lid open, the PowerShell 1 ms timer request held open, Wi-Fi off from before the practice episodes to the end of the session, nothing else running on the host or in the VM.
- Before the first episode: `timer_check.py --quick` reports PRECISE; `testbed_verify.py` passes all 15 checks; `repairs.py --check` and both probe checks pass; three practice episodes at DNVR–SNVA run without a flag and are not counted; the working tree is clean.
- Every session runs with `--bench-max 13.5` and holds at most 205 episodes.

## 3. Campaigns, in this order

| # | Campaign | Episodes | Sessions |
|---|---|---|---|
| 1 | Calibration: 60 at each of LOSA–SNVA, DNVR–KSCY, IPLS–KSCY, CHIN–IPLS, DNVR–SNVA; 30 at each of ATLA–WASH, NYCM–WASH | 360 | 2 (positions 1–180, 181–360) |
| 2 | Fit the rates and η, write the predictions; commit them before campaign 3 | none | |
| 3 | Evaluation: 80 at each of LOSA–SNVA, DNVR–KSCY, IPLS–KSCY, CHIN–IPLS; 30 at each of DNVR–SNVA, ATLA–WASH, NYCM–WASH | 410 | 2 (1–205, 206–410) |
| 4 | Locator: 30 with each of SNVA, KSCY, CHIN advertising | 90 | 1 |
| 5 | Live, delay at the PLR (locator and loopback held for η): 60 delayed + 30 controls at each of LOSA–SNVA, IPLS–KSCY, CHIN–IPLS; 30 delayed (delay alone) + 30 controls at DNVR–KSCY | 330 | 2 (1–165, 166–330) |
| 6 | Live, delay at the PLR and wrap at SNVA for η, at DNVR–KSCY: 100 delayed + 50 controls | 150 | 1 |
| | Total | 1,340 | 8, about 7.5 hours |

The episodes of each campaign run in a random order drawn from the project seed through the study's own streams (`study:campaign:<phase>:order`), so the study does not repeat the pilot's order; delayed episodes and controls are mixed together. The record lists each campaign's order. No campaign is extended once its results have been seen.

## 4. Exclusions

- Flags as in the experiment guide, Section 7: slow (benchmark over 1.5 times the session's), timer (over 1% of stall-watch sleeps more than 2 ms late), stall (a wait over 20 ms), a monitor not at SCHED_FIFO 50, CPU busy over 50% or steal over 5%, router-log problems, a probe run that timed out, unparsed monitor lines.
- Flagged and aborted episodes are kept on record, left out of the analysis and not replaced. Three aborts or three timer flags in a row halt the session. After the cause is fixed, it resumes at the next position, and the plan is not redrawn.
- If more than 20% of a session's episodes are flagged, the whole session is set aside and run again.
- Each campaign reports its planned and kept counts and the flags by type. It also checks whether including the flagged episodes would change any verdict.

## 5. Analysis and criteria

The following are fixed now. Each criterion is reported as met or not met as written. Anything examined beyond this record is reported as found after it.

### Calibration (estimates, no pass or fail)

- λ by maximum likelihood under the node clock; δ as the smallest delay from information to installation at a router other than the endpoints; μ as one over the mean excess over δ; κ = μ/λ; ℓ as the PLR's origination after its detection. 95% bootstrap intervals with 2,000 draws.
- The node clock against the link clock, by the winner test. The installation excess, gamma against exponential (Kolmogorov–Smirnov).
- η from Equations (3.16) and (3.17) with a 1% target. The larger value is the timer, rounded to 0.01 ms, and both live campaigns use it. Its 95% bootstrap interval is reported.

### Evaluation (model fitted on the calibration only)

- E1. Every loop is on a pair of Table 3.4, of the predicted kind, and no loop is on any other cycle.
- E2. No loop at DNVR–SNVA, ATLA–WASH or NYCM–WASH: the one-sided 95% upper bound over their 90 episodes is below 5%.
- E3. In every kept episode, the loop time found by walking the forwarding tables equals the sum of max(θᵥ − θᵤ, 0) over the pairs (Lemma 3.1).
- E4. The model's mean loop time is not below the measured 95% interval at any pair.
- E5. The network chain started at both endpoints lies between the lower end of the measured reconvergence time's 95% interval and 2.0 ms above its mean, at each of the five chain failures.
- Reported without a criterion: the looping shares against Propositions 3.3 and 3.4, the drop without TI-LFA against ℓ + δ + 1/μ, and the node-clock test on the evaluation's receipts.

### Locator

- L1. The network chain lies between the lower end of the measured mean's 95% interval and 2.0 ms above the mean, for every other router and for each segment.
- L2. The path chain is at or above the lower end of each segment's 95% interval (Proposition 3.1).
- L3. At least 95% of kept episodes are complete at each router.
- L4. With the installation rate measured in this campaign, the network chain is within 0.6 ms of each segment's measured mean. The pilot found that the failure rates overstate a locator's installation time; L4 tests that explanation on new data.

### Live, delay at the PLR

- H1. Local loops with the delay, LOSA–SNVA, IPLS–KSCY and CHIN–IPLS together: the one-sided 95% upper bound is below 5%. Each failure is also reported on its own.
- H2. At each of these failures, the mean loop time is down by at least 95% against the session's controls.
- H3. DNVR–KSCY with the delay alone: no local loop, or an upper bound below 10%. The remote pair still loops, with the lower end of its looping share's 95% interval above 25%.
- H4. In delayed episodes, at most one would-be loop catches an expiring probe; in the controls, at least three do.
- H5. In at least 95% of delayed episodes, the rule comes out between 0.2 ms before and 3.0 ms after η past the PLR's installation.

### Live, delay and wrap

- W1. Remote loops with the delay and wrap: the one-sided 95% upper bound is below 5%.
- W2. Local loops: the same bound is below 5%.
- W3. In delayed episodes, at most one would-be loop catches an expiring probe.
- W4. In at least 90% of delayed episodes, the hold ran as in H5, the wrap went in within 3.0 ms of SNVA's installation, and the wrap's rule came out between 0.2 ms before and 3.0 ms after η past it.
- W5. The mean loop time is down by at least 95% against the session's controls.

### Comparison with existing algorithms (descriptive)

Replay on every kept calibration and evaluation episode at the four looping failures. The algorithms and settings are those of Chapter 4: no mitigation; RFC 8333 at 5,000 ms, at the longest convergence observed and at η; chained delays; SR micro-loop avoidance at η, 1,500 ms and 5,000 ms; oFIB at M = η and at the longest FIB update observed; the proposed algorithm. Each is also compared at equal PLR repair time at DNVR–KSCY.

## 6. What the counts give

| Claim | Count | Bound or precision |
|---|---|---|
| No loop where none is predicted | 90 | 0 loops gives 3.3%, 1 loop 5.2% |
| Loop share and loop time against the model | 80 per looping failure | share ±9–11 points; mean loop time ±15–26% (scaled from the pilot) |
| Local loops removed by the delay | 180 delayed | 0 loops gives 1.7%; up to 3 stay below 5% |
| Remote loop survives the delay alone | 30 delayed | 20 of 30 would give 49–81% |
| Both loops removed by the delay and wrap | 100 delayed | 0 loops gives 3.0%, 1 loop 4.7% |
| Rates and η | 360 | μ and η to about ±8%; η about 9.9–11.6 ms if the rates match the pilot |

One-sided 95% upper bounds are Clopper–Pearson. In the pilot, the PLR's next hop installed more than η later in 0.21% of local races (the model gives 0.74%). At that rate, the chance of four or more leftover loops in 180 delayed episodes is 0.06%.

## 7. Before the first session

- Done: the study writes to its own outputs and captures, and the campaign refuses a phase aimed at the pilot's; the study draws its own orders; the record is written from a clean commit.
- Before the fit (after campaign 1): the fit, η, the predictions and the evaluators read the study's files, and the criteria above go into the records of campaigns 3 to 6 (H3 and L4 are new). These are analysis code under Section 1.
