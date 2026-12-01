# Tiny checkers engine (MIT, see LICENSE): 8x8 English draughts, bitboard
# negamax + alpha-beta + transposition table + killers/history, capture
# quiescence, iterative deepening to a fixed node budget per move (never a
# clock, so a replay plays the same moves). Talks to the env at
# MAKEFUN_ENV_URL: POST /game {} serves the game in play, POST /move
# {game, move} plays a move; the loop ends when the env answers "done".
# Only the standard library; main.py alone is the engine.

import json
import os
import sys
import urllib.error
import urllib.request

ENV_URL = os.environ.get("MAKEFUN_ENV_URL") or sys.exit("MAKEFUN_ENV_URL is not set")
NODES = 12000         # node budget per move (total over all iterations)
MAXD = 40             # iterative-deepening cap
MATE = 100000
FILES = "abcdefgh"

# ---- board tables: square s = rank*4 + file//2, rank = s>>2 ----
STEP = [-1] * 128
JUMP = [-1] * 128
for _s in range(32):
    _r = _s >> 2
    _f = (_s & 3) * 2 + (_r & 1)
    for _d in range(4):
        _dr = 1 if _d < 2 else -1
        _df = -1 if _d % 2 == 0 else 1
        _r1 = _r + _dr
        _f1 = _f + _df
        if 0 <= _r1 < 8 and 0 <= _f1 < 8:
            STEP[_s * 4 + _d] = _r1 * 4 + (_f1 >> 1)
        _r2 = _r + 2 * _dr
        _f2 = _f + 2 * _df
        if 0 <= _r2 < 8 and 0 <= _f2 < 8:
            JUMP[_s * 4 + _d] = _r2 * 4 + (_f2 >> 1)
BIT = [1 << i for i in range(32)]
CR = [0xF0000000, 15]  # crowning squares: black rank 8, white rank 1

# piece-square tables, black's view (white mirrors with 31-sq)
_ADV = [0, 0, 2, 4, 7, 11, 16, 0]
MP = [0] * 32
KP = [0] * 32
for _s in range(32):
    _r = _s >> 2
    _f = (_s & 3) * 2 + (_r & 1)
    _v = _ADV[_r]
    if 2 <= _r <= 5 and 2 <= _f <= 5:
        _v += 3
    if _f == 0 or _f == 7:
        _v -= 1
    if _r == 0:
        _v += 8 if _f in (2, 6) else (4 if _f == 4 else 0)
    MP[_s] = _v
    _c = min(_f, 7 - _f) + min(_r, 7 - _r)
    KP[_s] = 3 * _c - 6

# per-ply move lists (packed move, captured mask); move = from | to<<5 | crown<<10
MV = [[0] * 128 for _ in range(129)]
CP = [[0] * 128 for _ in range(129)]
KIL = [[0, 0] for _ in range(129)]   # killer (move, caps) per ply
HIST = [0] * 2048
TT = {}
NCOUNT = [0]
NLIMIT = [0]


class Abort(Exception):
    pass


def _add(ply, n, frm, to, caps, crown):
    mv = frm | (to << 5) | (crown << 10)
    for i in range(n):
        if MV[ply][i] == mv and CP[ply][i] == caps:
            return n
    MV[ply][n] = mv
    CP[ply][n] = caps
    return n + 1


def _jumps(sq, start, king, d0, d1, occ, them, taken, crown, ply, n):
    anyj = False
    for d in range(d0, d1 + 1):
        land = JUMP[sq * 4 + d]
        if land < 0 or (occ >> land) & 1:
            continue
        mid = STEP[sq * 4 + d]
        if not (them >> mid) & 1:
            continue
        anyj = True
        t = taken | BIT[mid]
        if not king and (crown >> land) & 1:
            n = _add(ply, n, start, land, t, 1)
        else:
            n = _jumps(land, start, king, d0, d1, occ & ~BIT[mid],
                       them & ~BIT[mid], t, crown, ply, n)
    if not anyj and taken:
        n = _add(ply, n, start, sq, taken, 0)
    return n


def gen(b, w, k, side, ply):
    """Fill MV/CP at ply with the side's legal moves; return their count.
    Captures first (all of them) when any exist, else quiet steps."""
    us = b if side == 0 else w
    them = w if side == 0 else b
    occ = b | w
    crown = CR[side]
    n = 0
    m = us
    while m:
        l = m & -m
        sq = l.bit_length() - 1
        m ^= l
        king = (k >> sq) & 1
        d0, d1 = (0, 3) if king else ((0, 1) if side == 0 else (2, 3))
        n = _jumps(sq, sq, king, d0, d1, occ & ~l, them, 0, crown, ply, n)
    if n:
        return n
    m = us
    while m:
        l = m & -m
        sq = l.bit_length() - 1
        m ^= l
        king = (k >> sq) & 1
        d0, d1 = (0, 3) if king else ((0, 1) if side == 0 else (2, 3))
        for d in range(d0, d1 + 1):
            to = STEP[sq * 4 + d]
            if to >= 0 and not (occ >> to) & 1:
                MV[ply][n] = sq | (to << 5) | (((crown >> to) & 1 and not king) << 10)
                CP[ply][n] = 0
                n += 1
    return n


def ev(b, w, k, side):
    """Static score, side-to-move relative: man 100, king 300, PST, trade."""
    s = 0
    mat = 0
    m = b
    while m:
        l = m & -m
        q = l.bit_length() - 1
        m ^= l
        if (k >> q) & 1:
            s += 300 + KP[q]
            mat += 300
        else:
            s += 100 + MP[q]
            mat += 100
    m = w
    while m:
        l = m & -m
        q = l.bit_length() - 1
        m ^= l
        if (k >> q) & 1:
            s -= 300 + KP[31 - q]
            mat -= 300
        else:
            s -= 100 + MP[31 - q]
            mat -= 100
    pcs = (b | w).bit_count()
    s += int(mat * (24 - pcs) / 96)
    return s if side == 0 else -s


def _domove(b, w, k, side, frm, to, caps, crown):
    if side == 0:
        nb = (b & ~BIT[frm]) | BIT[to]
        nw = w & ~caps
    else:
        nw = (w & ~BIT[frm]) | BIT[to]
        nb = b & ~caps
    nk = k & ~caps
    if (k >> frm) & 1:
        nk = (nk & ~BIT[frm]) | BIT[to]
    elif crown:
        nk |= BIT[to]
    return nb, nw, nk


def search(b, w, k, side, quiet, depth, alpha, beta, ply, capleft):
    NCOUNT[0] += 1
    if NLIMIT[0] and NCOUNT[0] > NLIMIT[0]:
        raise Abort
    if quiet >= 40 or ply >= capleft:
        return 0
    key = b | (w << 32) | (k << 64) | (side << 96) | (quiet << 97)
    e = TT.get(key)
    ttm = -1
    ttc = 0
    if e is not None and e[1] >= depth:
        sc = e[0]
        sc = sc - ply if sc > MATE - 129 else (sc + ply if sc < -MATE + 129 else sc)
        if e[2] == 1 or (e[2] == 2 and sc >= beta) or (e[2] == 3 and sc <= alpha):
            return sc
        ttm, ttc = e[3], e[4]
    n = gen(b, w, k, side, ply)
    if n == 0:
        return -MATE + ply
    if depth <= 0 and not CP[ply][0]:
        return ev(b, w, k, side)
    if depth < 0:
        depth = 0
    # order: TT move, captures, crowns, killers, history
    ks = [0] * n
    for i in range(n):
        mv = MV[ply][i]
        c = CP[ply][i]
        if mv == ttm and c == ttc:
            ks[i] = 6000000
        elif c:
            ks[i] = 5000000 + c.bit_count() * 10 + (c & k).bit_count() + ((mv >> 10) & 1)
        elif (mv >> 10) & 1:
            ks[i] = 4000000
        elif mv == KIL[ply][0] and c == KIL[ply][1]:
            ks[i] = 3000000
        else:
            ks[i] = HIST[side * 1024 + (mv & 1023)]
    idx = sorted(range(n), key=ks.__getitem__, reverse=True)
    alpha0 = alpha
    best = -MATE - 1
    bestm = MV[ply][0]
    bestc = CP[ply][0]
    for i in idx:
        mv = MV[ply][i]
        c = CP[ply][i]
        frm = mv & 31
        to = (mv >> 5) & 31
        nb, nw, nk = _domove(b, w, k, side, frm, to, c, (mv >> 10) & 1)
        sc = -search(nb, nw, nk, side ^ 1, 0 if c else quiet + 1,
                     depth - 1, -beta, -alpha, ply + 1, capleft)
        if sc > best:
            best = sc
            bestm = mv
            bestc = c
        if sc > alpha:
            alpha = sc
        if alpha >= beta:
            if not c and not ((mv >> 10) & 1):
                KIL[ply][1] = KIL[ply][0]
                KIL[ply][0] = mv
                HIST[side * 1024 + (mv & 1023)] += depth * depth + 1
            break
    flag = 3 if best <= alpha0 else (2 if best >= beta else 1)
    sc = best + ply if best > MATE - 129 else (best - ply if best < -MATE + 129 else best)
    TT[key] = (sc, depth, flag, bestm, bestc)
    return best


def choose(b, w, k, side, quiet, capleft, legal):
    """legal: [(from, to, caps, text)] from the env; return the text to play."""
    NCOUNT[0] = 0
    NLIMIT[0] = 0
    if len(legal) == 1:
        return legal[0][3]
    order = list(range(len(legal)))
    scores = [0] * len(legal)
    best = legal[0]
    for d in range(1, MAXD + 1):
        if d > 1:
            NLIMIT[0] = NODES
        alpha = -MATE - 1
        try:
            for j in order:
                frm, to, caps, _t = legal[j]
                crown = 1 if ((CR[side] >> to) & 1) and not ((k >> frm) & 1) else 0
                nb, nw, nk = _domove(b, w, k, side, frm, to, caps, crown)
                scores[j] = -search(nb, nw, nk, side ^ 1, 0 if caps else quiet + 1,
                                    d - 1, -MATE - 1, -alpha, 1, capleft)
                if scores[j] > alpha:
                    alpha = scores[j]
        except Abort:
            break
        order.sort(key=lambda j: -scores[j])
        best = legal[order[0]]
        if scores[order[0]] >= MATE - 129:
            break
    return best[3]


# ---- env plumbing (same lifecycle as the starter) ----

def post(path, body):
    req = urllib.request.Request(
        ENV_URL + path,
        data=json.dumps(body).encode(),
        headers={"content-type": "application/json"},
    )
    try:
        with urllib.request.urlopen(req) as res:
            return json.load(res)
    except urllib.error.HTTPError as e:
        sys.exit(f"{path}: HTTP {e.code} {e.read().decode(errors='replace')}")


def _sq(name):
    return (int(name[1]) - 1) * 4 + ((ord(name[0]) - 97) >> 1)


def parse_pos(position):
    parts = position.split()
    b = w = k = 0
    for i, ch in enumerate(parts[0]):
        if ch == 'b':
            b |= 1 << i
        elif ch == 'B':
            b |= 1 << i
            k |= 1 << i
        elif ch == 'w':
            w |= 1 << i
        elif ch == 'W':
            w |= 1 << i
            k |= 1 << i
    return b, w, k, 0 if parts[1] == 'b' else 1, int(parts[2])


def parse_legal(legal):
    out = []
    for mv in legal:
        sqs = [_sq(mv[i:i + 2]) for i in range(0, len(mv), 2)]
        caps = 0
        for a, c in zip(sqs, sqs[1:]):
            if abs((a >> 2) - (c >> 2)) == 2:
                ra, fa = a >> 2, (a & 3) * 2 + ((a >> 2) & 1)
                rc, fc = c >> 2, (c & 3) * 2 + ((c >> 2) & 1)
                caps |= 1 << (((ra + rc) // 2) * 4 + (((fa + fc) // 2) >> 1))
        out.append((sqs[0], sqs[-1], caps, mv))
    return out


def main():
    while True:
        g = post("/game", {})
        if g["status"] == "done":
            break
        while g["status"] == "your_move":
            b, w, k, side, quiet = parse_pos(g["position"])
            capleft = g.get("max_plies", 400) - g.get("plies", 0)
            move = choose(b, w, k, side, quiet, capleft,
                          parse_legal(g["legal_moves"]))
            g = post("/move", {"game": g["game"], "move": move})
        print(f"game {g['game']}: {g['outcome']} by {g['reason']}", file=sys.stderr)
    print(f"done: {g.get('wins')} won, {g.get('draws')} drawn, {g.get('losses')} lost",
          file=sys.stderr)


if __name__ == "__main__":
    main()
