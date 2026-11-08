"""Pick the busiest and the median 5-minute matrix from Zhang's Abilene files (X01.gz ... X24.gz).

Usage:  python select_matrices.py X*.gz --out ~/handoff

Each line of an X file is one 5-minute matrix: 144 origin-destination pairs x 5 values = 720 numbers,
in units of 100 bytes per 5 minutes (the 100 undoes the 1-in-100 packet sampling).
Assumed, to confirm against readme.txt before use:
  ROUTERS  the 12 routers in this order, origin-major (pair k = origin k // 12, destination k % 12)
  VALUE    which of the 5 values per pair is the measured matrix (0 = the first)
Writes, in bit/s (entry x 800 / 300), with ATLA-M5 merged into ATLA and self-traffic dropped:
  tm_busiest.csv, tm_median.csv   11 x 11, thesis router names, rows = origin
  tm_totals.csv                   every matrix's file, line and total, for the record
"""
import argparse, csv, gzip, os, statistics

ROUTERS = ['ATLA-M5', 'ATLAng', 'CHINng', 'DNVRng', 'HSTNng', 'IPLSng',
           'KSCYng', 'LOSAng', 'NYCMng', 'SNVAng', 'STTLng', 'WASHng']
VALUE = 0
THESIS = ['ATLA', 'CHIN', 'DNVR', 'HSTN', 'IPLS', 'KSCY', 'LOSA', 'NYCM', 'SNVA', 'STTL', 'WASH']
TO_THESIS = {r: ('ATLA' if r.startswith('ATLA') else r[:-2]) for r in ROUTERS}

def matrices(path):
    with gzip.open(path, 'rt') as f:
        for n, line in enumerate(f):
            vals = line.split()
            if len(vals) != 720:
                raise SystemExit(f"{path} line {n}: {len(vals)} values, expected 720; check the format")
            yield n, [float(vals[5 * k + VALUE]) for k in range(144)]

def to_thesis(m):
    out = {a: {b: 0.0 for b in THESIS} for a in THESIS}
    for k, v in enumerate(m):
        a, b = TO_THESIS[ROUTERS[k // 12]], TO_THESIS[ROUTERS[k % 12]]
        if a != b:
            out[a][b] += v * 800 / 300          # bit/s
    return out

def write(m, path):
    with open(path, 'w', newline='') as f:
        w = csv.writer(f); w.writerow(['origin'] + THESIS)
        for a in THESIS:
            w.writerow([a] + [f"{m[a][b]:.1f}" for b in THESIS])

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('files', nargs='+'); ap.add_argument('--out', default='.')
    a = ap.parse_args(); os.makedirs(a.out, exist_ok=True)
    # Ranked by the traffic between routers (self-traffic inside a PoP never crosses a link).
    # A matrix is skipped if any entry is negative (a gap) or any entry exceeds 10 Gbit/s,
    # which no single flow can carry on Abilene's 10 Gbit/s links (a corrupt line).
    kept, skipped = [], []
    for p in sorted(a.files):
        for n, m in matrices(p):
            if any(v < 0 for v in m):
                skipped.append((p, n, 'negative entry')); continue
            if max(m) * 800 / 300 > 10e9:
                skipped.append((p, n, f'entry of {max(m) * 800 / 300 / 1e9:.1f} Gbit/s')); continue
            th = to_thesis(m)
            kept.append((sum(v for row in th.values() for v in row.values()), p, n))
    kept.sort()
    busiest, median = kept[-1], kept[len(kept) // 2]
    with open(os.path.join(a.out, 'tm_totals.csv'), 'w', newline='') as f:
        w = csv.writer(f); w.writerow(['file', 'line', 'between_routers_bit_s', 'skipped'])
        for t, p, n in kept:
            w.writerow([os.path.basename(p), n, f"{t:.1f}", ''])
        for p, n, why in skipped:
            w.writerow([os.path.basename(p), n, '', why])
    for label, (t, p, n) in [('busiest', busiest), ('median', median)]:
        m = next(mm for k, mm in matrices(p) if k == n)
        write(to_thesis(m), os.path.join(a.out, f"tm_{label}.csv"))
        print(f"{label:8s} {os.path.basename(p)} line {n}: {t / 1e9:.3f} Gbit/s between routers")
    print(f"{len(kept)} matrices kept, {len(skipped)} skipped "
          f"(listed in tm_totals.csv); median {statistics.median(t for t, _, _ in kept) / 1e9:.3f} Gbit/s")

if __name__ == '__main__':
    main()
