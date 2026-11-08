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

## 8. Addendum of 7 Nov 2026

Agreed 7 Nov 2026 (Femi): one live campaign and two analyses are added to Chapter 4. This section is appended to `study/protocol.md` and committed before campaign 7's first episode; `study/outputs/addendum_record.txt` names the protocol's new sha256, the code commit and campaign 7's order. Sections 1, 2 and 4 apply unchanged unless stated here. Chapter 4 numbers campaigns 1, 3, 4, 5 and 6 as Exp. 1 to 5; campaign 7 is Exp. 6.

### 8.1 Campaign 7 (Exp. 6): live comparison with SR micro-loop avoidance

| Failure | SR avoidance at C = η | Proposed (delay and wrap) | RFC 8333 alone (delay) | Controls | Episodes |
|---|---|---|---|---|---|
| DNVR–KSCY | 60 | 60 | 30 | 30 | 180 |
| LOSA–SNVA | 30 | 0 | 0 | 15 | 45 |
| IPLS–KSCY | 30 | 0 | 0 | 15 | 45 |
| CHIN–IPLS | 30 | 0 | 0 | 15 | 45 |
| Total | 150 | 60 | 30 | 75 | 315 |

- Two sessions: DNVR–KSCY's 180 episodes, then the other 135. The order is drawn from `study:campaign:7:order`, with the arms mixed.
- Every timer is η = 7.93 ms. The proposed and RFC 8333 arms use campaigns 5 and 6's helpers unchanged.
- SR avoidance runs as a helper (`src/srpaths.py`) on every router whose next hop to the segment's destination changes, for the destination's locator and loopback (the prefixes the PLR's holder covers), in table 102 behind policy rules at preferences 50 and 51, like the other helpers.
  - It installs a temporary path when the router's own route monitor sees the new route installed. This is the wrap's trigger and the wrap's code, so both arms carry the same helper lateness. It removes the path η later.
  - Until then table 102 holds a copy of the router's old route, or at the PLR a copy of its repair from the moment the old route is deleted. The helper's lateness therefore delays the router's leaving its old path, never its taking a looping one.
  - The temporary path follows the router's post-convergence path. It is cut greedily into pieces whose shortest path the failure leaves unchanged and ends at a router whose own route is unchanged, where End.DT6 decapsulates (the cut of `race.wrap`). At the PLR it takes over from the repair at the PLR's installation.
  - A two-SID path uses an End SID at the middle router, fc00:0:<i>:fff1::, which `repairs.py` installs on every router beside its End.DT6. Over the four failures there are 14 helpers, 5 of them with two SIDs.
- Encapsulation is `mode encap`, as the repairs and the wrap use, so the arms differ only in where they encapsulate.
- The stream:
  - Each chain segment whose path crosses the failed link carries one, from the segment's source router to an address inside the destination's locator, on a dummy interface that IS-IS does not advertise.
  - Each packet is a 64-byte UDP payload holding a sequence number and the send time, sent every 0.5 ms with hop limit 64.
  - It starts 1 s before the failure and stops 1 s after the last timer expires. The receiver logs each sequence number and arrival time.
  - The probes of campaigns 5 and 6 continue.
- Before the first episode, in addition to Section 2:
  - `srpaths.py --check` sends pings over every temporary path on the converged network at each of the four failures; all come back, and each SID's packet counter rises by at least the replies counted;
  - a 10 s stream on the converged network loses and reorders nothing.
- Exclusions are those of Section 4, plus any episode whose receiver log is missing or cut short.

Loops are judged as in campaign 6 (`hold_eval.wrap_episode`): from the route events, with every helper's stamps applied. A pair a → b loops from when a starts sending to b natively to when b stops sending back to a. Under SR avoidance a sends natively once its temporary path comes out, and b stops sending back once its temporary path goes in, so the pair loops for max(wrap_b − del_a, 0).

Criteria, each reported as met or not met:

- S1. SR avoidance at the four failures together: the one-sided 95% upper bound on episodes with a loop is below 5% (150 episodes; 0 loops gives 2.0%).
- S2. Proposed algorithm at DNVR–KSCY: the same bound is below 5% (60 episodes; 0 loops gives 4.9%).
- S3. RFC 8333 alone at DNVR–KSCY: the remote pair still loops, with the lower end of its looping share's 95% interval above 25%.
- S4. Mean stream loss per episode in the SR avoidance and proposed arms is down by at least 95% against the session's controls.
- S5. In at least 90% of SR avoidance episodes, every temporary path for the destination's locator went in within 3.0 ms of its router's installation and came out between 0.2 ms before and 3.0 ms after η past it. The loopback's paths are reported beside it without a criterion. The helper handles the two prefixes in turn, and in campaign 6 the wrap's second prefix came out more than 3.0 ms after η in over 10% of episodes (90th percentile 3.4 ms, from the helper's own sighting of the new route).

The following are reported without a criterion: routers acting, temporary paths and header bytes per episode, extra time before the final route, and stream loss, delay and reordering per arm.

### 8.2 Analysis L: the network under traffic load (Abilene)

Fixed now; the analysis is descriptive apart from Gate 2.

- Episodes: every kept episode of campaign 3 at LOSA–SNVA, DNVR–KSCY, IPLS–KSCY, CHIN–IPLS and DNVR–SNVA. Each router's installation time for every locator comes from the capture. Where a locator was not logged, the router's installation time for the chain's locator stands for it, since one SPF run installs both; the episodes file marks which.
- Traffic: Zhang's Abilene matrices (24 weekly files of 5-minute matrices, 2004).
  - ATLA-M5 is merged into ATLA and self-traffic is dropped.
  - Each entry × 800 / 300 gives bit/s.
  - Two matrices are used: the one with the largest total ("busiest") and the one at the median total ("median").
- Links:
  - 10 Gbit/s in each direction, with 2.5 Gbit/s on IPLS–ATLA;
  - no propagation delay;
  - FIFO buffers of 10 ms and 50 ms at link rate.
- Packets: mean sizes of 400 and 1,000 bytes. An encapsulated packet carries 40 + 8 + 16n bytes more for n SIDs (`mode encap`).
- Load levels: the unscaled matrix, and the matrix scaled per failure so that the busiest link after the failure carries 50%, 80%, 90%, 95%, 100% and 105% of its capacity. The busiest link is the controls arm's, after convergence.
- Arms, each covering every destination:

  | Arm | What it does | Timers |
  |---|---|---|
  | Controls | TI-LFA alone | None |
  | RFC 8333 | Every repaired prefix held at the PLR | η and 5,000 ms |
  | Chained delays | As in Section 5's replay | As in Section 5 |
  | SR avoidance | A temporary path at every mover for every changed locator, from its installation | η, 1,500 ms and 5,000 ms |
  | Proposed | The PLR delay on every repaired prefix, plus a wrap at the upstream router of every remote pair, from its installation | η |

- Flows: every origin–destination pair of the matrix is a fluid, and the chain's moved segments also carry a 2,000 packet/s stream.
- Loops: while a pair is in its loop state, a flow that reaches it is lost. Each direction of the loop's links carries the flow's rate times (64 − hops already taken) / 2.
- Queues: an offered rate above capacity fills the buffer. Overflow is lost in proportion to each flow's rate.
- Measures, from the failure to 1 s after the last timer expires:
  - loss by cause (the failure instant, loops, congestion) for the stream and for the background traffic;
  - peak queueing delay per link;
  - the share of each link's bytes that is encapsulated;
  - header bytes.

Gate 2, which must pass before any load result is reported:

- G2a. At zero background load, each episode's modelled stream loss equals the stream rate times its loop time from Lemma 3.1, to within one packet.
- G2b. In every run, bytes offered equal bytes delivered plus lost plus queued at the end of the window, to within 1e-9 of the bytes offered.
- G2c. The toy cases in `tests/test_queue.py` give their hand-worked values. One is a single link at 110% for 1 s behind a 50 ms buffer, which loses 4.55% of the bytes offered. Another is a two-router loop open for 1 ms, which loses exactly the rate × 1 ms of the flow through it.

### 8.3 Analysis G: GEANT through the model

Gate 1 decides between the two input routes by this rule:

- Route A applies if the TOTEM archive holds a topology whose node IDs match the matrices', with capacities and IS-IS metrics, and a shortest-path tie after a single failure touches at most 10% of its looping failures. Topology, capacities, metrics and matrices then all come from the archive.
- Otherwise route B applies, using SNDlib's geant (22 routers, 36 links):
  - metrics of max(1, round(km / 10)) from great-circle distances between its coordinates;
  - capacities from GÉANT's 2004 10 Gbit/s map, with the mapping of SNDlib links to map links listed in the record, and links missing from the map at 2.5 Gbit/s;
  - SNDlib's demand matrix, labelled as design demands unless its documentation ties it to measured data.
- Either way, failures with a post-failure tie on a looping destination are left out and counted.

Refit from campaign 1 (estimates, no pass or fail):

- origination after detection at each end of the failed link, as an empirical distribution that is resampled;
- λ, as in Section 5;
- μ, from installation after the router's information time, less δ, fitted both as exponential and as gamma. The information time is the router's first receipt of either LSP; at an end of the failed link it is the earlier of its own origination and the other end's LSP;
- a per-episode shared factor, lognormal with mean 1, with its variance from the within-episode correlation of the installation excess.

Generator:

- In each episode both ends originate, and each LSP floods under the node clock at λ.
- Each router installs every changed locator at its information time + δ + the shared factor × a draw from μ, under either law.
- 200 episodes are generated per failure and per law, with seeds from `study:geant:<failure>:episodes` (gamma) and `study:geant:<failure>:episodes:exp`.

Amended 7 Nov 2026, from the refit and before any generated episode went through the model: the generator was to anchor on the later of the two LSPs (μ₂), but the second LSP does not set the installation. In campaign 1, installation after the later LSP runs from −2.0 to 20.3 ms (median 10.4 ms), below δ for over half the routers. Installation after the first receipt has its floor at δ = 10.68 ms (median 12.0 ms). The second LSP arrives inside the SPF wait, so routers install after both LSPs without the second deciding when. The generator therefore anchors on the information time, as Section 5 does.

Gate 3, run on Abilene before any GEANT load result:

- 200 gamma-law episodes are generated at each failure of Analysis L and run through Analysis L's model, at its arms and load levels, with the 50 ms buffer and 400-byte packets. The exponential law is reported beside them.
- The gate passes if both hold:
  - in at least 90% of the (failure, arm, load level) cells, the generated mean stream loss per episode lies inside the trace-driven 95% bootstrap interval, each matrix's load levels counting as cells of their own;
  - the median generated installation at the PLR lies within the measured 117.6 to 118.7 ms after detection.
- Loop time per pair is reported as a diagnostic.
- The generated-minus-trace difference per arm and load level becomes GEANT's error band.

GEANT runs:

- The arms are Analysis L's, extended to GEANT by these rules:
  - a wrap is the shortest greedy cut past the downstream router to a router whose own route is unchanged, with up to two SIDs, and the two-SID cases are counted;
  - each pair gets its own mechanism;
  - a router that is downstream in one pair and upstream in another starts its wrap at its own installation.
- Timers:
  - η_A = 7.93 ms;
  - η_G is the smallest delay that leaves at most 1% of the mean loop time at every GEANT pair under the exponential generator, rounded to 0.01 ms.
- Load levels, buffers and packet sizes are Analysis L's.
- Table 4.8's coverage counts come from Algorithm 3.1 under the same rules. They need no generator and stand even if Gate 1 or Gate 3 fails.
- No run made after Tue 10 Nov 00:00 enters Chapter 4.

### 8.4 Changes to Section 5

- oFIB is removed from the comparison.
- The rest of Section 5's replay comparison stands.

### 8.5 Amendment of 8 Nov 2026, before campaign 7's first episode

The 0.5 ms stream and its receiver were not built in time, so campaign 7 runs without them. Withdrawn with them: S4, the exclusion for a missing or cut-short receiver log, the 10 s stream check before the first episode, and the stream measures in the list reported without a criterion. Loops are still judged as in 8.1, from the route events with every helper's stamps applied, and the probes of campaigns 5 and 6 still run in every episode. Each arm's stream loss is taken instead from Analysis L's model at zero background load, where G2a ties it to the loop time, and is reported as modelled.
