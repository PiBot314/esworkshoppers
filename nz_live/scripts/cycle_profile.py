#!/usr/bin/env python3
"""Summarise a cycle_profile.sh capture (also reads the .txt.gz files in nz_live/runs/cycle_profile_27nov/).

Prints: baseline board load; per runner its lifetime, CPU and peak RSS; the busy windows (> 0.9 cores or > 55 degC)
with the top processes when sampled; and per window the CPU of the board, the Bun dashboard and llama-server.
CPU times are from /proc/<pid>/stat (USER_HZ 100 on the board). Times are IST.
"""
import datetime
import gzip
import sys

HZ = 100


def load(path):
    op = gzip.open if path.endswith('.gz') else open
    T, cur = [], None
    for line in op(path, 'rt'):
        k, _, r = line.rstrip('\n').partition(' ')
        if k == 'T':
            cur = {'t': float(r), 'p': {}, 'q': []}
            T.append(cur)
        elif cur is None:
            continue
        elif k == 'P' and '(' in r:
            pid = int(r.split()[0])
            name = r[r.index('(') + 1:r.rindex(')')]
            f = r[r.rindex(')') + 2:].split()
            cur['p'][pid] = dict(name=name, cpu=int(f[11]) + int(f[12]), kids=int(f[13]) + int(f[14]),
                                 rss=int(f[21]) * 4096 / 2**20)
        elif k == 'S':
            v = list(map(int, r.split()[1:]))
            cur['busy'] = sum(v) - v[3] - v[4]
        elif k == 'M':
            cur['avail'] = int(r.split()[1]) / 2**20
        elif k == 'C' and r.strip():
            cur['temp'] = int(r) / 1000
        elif k == 'Q':
            cur['q'].append(' '.join(r.split()))
    return [x for x in T if 'busy' in x and 'temp' in x and 'avail' in x]


def ist(t):
    return (datetime.datetime.fromtimestamp(t, datetime.UTC) + datetime.timedelta(hours=5, minutes=30)).strftime('%H:%M:%S')


def proc_cpu(W, name):
    """CPU seconds of the (single) process called `name` over the samples W."""
    pids = [p for p, v in W[0]['p'].items() if v['name'] == name and p in W[-1]['p']]
    return sum(W[-1]['p'][p]['cpu'] - W[0]['p'][p]['cpu'] for p in pids) / HZ


def main(path):
    T = load(path)
    print(f'{len(T)} samples, {ist(T[0]["t"])} .. {ist(T[-1]["t"])} IST')
    loads = [(y['t'], (y['busy'] - x['busy']) / HZ / (y['t'] - x['t']), y) for x, y in zip(T, T[1:])]
    quiet = sorted(c for _, c, _ in loads)[len(loads) // 2]
    print(f'median board load {quiet:.2f} cores; MemAvailable min {min(x["avail"] for x in T):.2f} GB, '
          f'max {max(x["avail"] for x in T):.2f} GB; hottest cpu sensor max {max(x["temp"] for x in T):.1f} C')

    R = {}
    for x in T:
        for pid, v in x['p'].items():
            if v['name'] == 'nz_runner':
                r = R.setdefault(pid, {'first': x['t'], 'rss': 0})
                r['last'], r['cpu'], r['rss'] = x['t'], v['cpu'], max(r['rss'], v['rss'])
    if R:
        print(f'\n{len(R)} nz_runner processes (CPU = their total at the last sample, incl. before the first):')
        for pid, r in sorted(R.items()):
            print(f'  {pid}: {ist(r["first"])} .. {ist(r["last"])}  CPU {r["cpu"] / HZ:.2f} s  RSS {r["rss"]:.0f} MB')
        print(f'  total CPU {sum(r["cpu"] for r in R.values()) / HZ:.2f} s, RSS together '
              f'{sum(r["rss"] for r in R.values()) / 1024:.2f} GB')

    # busy windows: consecutive intervals above 0.9 cores or 55 degC, merged across gaps < 4 s
    hot = [(t, c, y) for t, c, y in loads if c > 0.9 or y['temp'] > 55]
    wins = []
    for t, c, y in hot:
        if wins and t - wins[-1][-1][0] < 4:
            wins[-1].append((t, c, y))
        else:
            wins.append([(t, c, y)])
    print('\nbusy windows:')
    for w in wins:
        a, b = w[0][0], w[-1][0]
        W = [x for x in T if a - 1 <= x['t'] <= b]
        cs = (W[-1]['busy'] - W[0]['busy']) / HZ
        tops = sorted({q for _, _, y in w for q in y['q'][:2]})
        print(f'  {ist(a)} .. {ist(b)}: board {cs:.1f} CPU-s ({max(c for _, c, _ in w):.2f} cores peak), '
              f'max {max(y["temp"] for _, _, y in w):.1f} C, MemAvailable min {min(x["avail"] for x in W):.2f} GB; '
              f'bun {proc_cpu(W, "ld-musl-aarch64"):.2f} s, llama {proc_cpu(W, "llama-server"):.2f} s'
              + (f'\n      top: {" | ".join(tops)}' if tops else ''))


if __name__ == '__main__':
    main(sys.argv[1])
