"""이동 후보 점수(프레임이 들어올 때마다 증분 계산)와 전역 최적화(최소 비용 흐름 LP).

모델: 5캐릭터는 슬롯에 있거나 슬롯 a→b 로 이동 중이다. 이동은 시작 프레임 f(슬롯 a 위)부터
f+D(슬롯 b 위)까지 궤도 모양·높이를 따른다. 한 슬롯에는 한 프레임에 한 캐릭터만 있다.
슬롯×프레임 격자에서 5개의 흐름으로 풀면 각 흐름이 캐릭터 하나의 경로가 된다.
"""
from dataclasses import dataclass, field

import numpy as np
from scipy.optimize import linprog
from scipy.sparse import coo_matrix

from .config import Config
from .motion import arc_points, shape_funcs

PAIRS = [(a, b) for a in range(5) for b in range(5) if a != b]


@dataclass
class Move:
    src: int
    dst: int
    f: int            # 라운드 기준 출발 프레임(이 프레임에는 아직 src 위)
    D: int            # 도착 프레임 = f + D
    h: float          # 작업 해상도 px, 위쪽이 +
    shape: str
    score: float


class MoveScorer:
    """새 프레임 t 가 들어오면 t 에 도착하는 모든 (a,b,D,모양,높이) 후보를 점수 매긴다."""

    def __init__(self, slots, P, size, cfg: Config):
        self.cfg, self.slots, self.P = cfg, np.asarray(slots, float), P
        self.W, self.H = size
        self.Dmin = max(2, cfg.min_move_frames)
        self.Dmax = max(self.Dmin, cfg.frames(cfg.max_move_sec))
        self.L = self.Dmax + 1
        self.ring = np.zeros((self.L, self.H, self.W), np.float32)
        if not 0 <= cfg.height_min <= cfg.height_max or cfg.height_step <= 0:
            raise ValueError("expected 0 <= height_min <= height_max and height_step > 0")
        magnitudes = np.arange(cfg.height_min, cfg.height_max, cfg.height_step)
        magnitudes = np.append(magnitudes, cfg.height_max)
        self.heights = np.unique(np.r_[-magnitudes, magnitudes]) * P
        self.shapes = list(cfg.shapes)
        self.tables = {}
        for D in range(self.Dmin, self.Dmax + 1):
            self.tables[D] = self._table(D)
        self.moves = []
        self.S = []          # 프레임별 슬롯 점유 증거 (5,)
        self.n = 0

    def _table(self, D):
        cfg, sl = self.cfg, self.slots
        u = np.arange(1, D) / D
        nS, nH = len(self.shapes), len(self.heights)
        X = np.zeros((20, nS, 1, D - 1))
        Y = np.zeros((20, nS, nH, D - 1))
        for i, (a, b) in enumerate(PAIRS):
            for j, sh in enumerate(self.shapes):
                g, k = shape_funcs(sh, u)
                X[i, j, 0] = sl[a, 0] + (sl[b, 0] - sl[a, 0]) * g
                Y[i, j] = sl[a, 1] + (sl[b, 1] - sl[a, 1]) * g - self.heights[:, None] * k[None]
        X = np.broadcast_to(X, Y.shape)
        xi, yi = np.rint(X).astype(np.int64), np.rint(Y).astype(np.int64)
        valid = (xi >= 0) & (xi < self.W) & (yi >= 0) & (yi < self.H)
        pix = np.clip(yi, 0, self.H - 1) * self.W + np.clip(xi, 0, self.W - 1)
        dmin = np.min(np.hypot(X[..., None] - sl[:, 0], Y[..., None] - sl[:, 1]), axis=-1)
        w = np.where(dmin < cfg.near_slot_radius * self.P, cfg.near_slot_weight, 1.0)
        return pix.astype(np.int64), valid.astype(np.float32), w.astype(np.float32)

    def slot_evidence(self, E):
        sx = np.clip(np.rint(self.slots[:, 0]).astype(int), 0, self.W - 1)
        sy = np.clip(np.rint(self.slots[:, 1]).astype(int), 0, self.H - 1)
        return E[sy, sx]

    def push(self, E):
        t = self.n
        self.ring[t % self.L] = E
        self.S.append(self.slot_evidence(E))
        flat = self.ring.reshape(-1)
        HW = self.H * self.W
        tau = self.cfg.tau
        for D, (pix, valid, w) in self.tables.items():
            f = t - D
            if f < 0:
                break
            off = (((f + np.arange(1, D)) % self.L) * HW).astype(np.int64)
            v = flat[pix + off] * valid
            sc = ((v - tau) * w).sum(axis=-1)                 # (20, nS, nH)
            best = sc.reshape(20, -1)
            idx = best.argmax(axis=1)
            vals = best[np.arange(20), idx]
            for i in np.nonzero(vals > self.cfg.keep_min)[0]:
                j, hh = divmod(int(idx[i]), len(self.heights))
                a, b = PAIRS[i]
                self.moves.append(Move(a, b, f, D, float(self.heights[hh]), self.shapes[j], float(vals[i])))
        self.n += 1

    def position(self, m: Move, t):
        """이동 m 의 프레임 t 위치(작업 해상도)."""
        u = np.clip((t - m.f) / m.D, 0, 1)
        return arc_points(self.slots[m.src], self.slots[m.dst], m.h, m.shape, u)


@dataclass
class Solution:
    T: int
    paths: list              # 시작 슬롯 i 의 캐릭터 경로: [('stay', s, t) | ('move', Move)]
    final: list              # 시작 슬롯 i → 마지막 슬롯
    cost: float
    moves: list = field(default_factory=list)


def solve_flow(scorer: MoveScorer, T, banned=None, cfg: Config = None):
    """프레임 0..T-1 구간을 푼다. banned(Move→bool) 는 대안 해 탐색용."""
    cfg = cfg or scorer.cfg
    S = np.asarray(scorer.S[:T])
    moves = [m for m in scorer.moves if m.f + m.D <= T - 1 and not (banned and banned(m))]
    nstay = 5 * (T - 1)
    nv = nstay + len(moves)

    def node(s, t):
        return t * 5 + s

    cost = np.zeros(nv)
    rows_eq, cols_eq, vals_eq = [], [], []
    rows_in, cols_in = [], []
    for t in range(T - 1):
        for s in range(5):
            v = t * 5 + s
            cost[v] = -(S[t + 1, s] - cfg.tau)
            rows_eq += [node(s, t), node(s, t + 1)]; cols_eq += [v, v]; vals_eq += [-1.0, 1.0]
            rows_in.append(node(s, t + 1)); cols_in.append(v)
    for k, m in enumerate(moves):
        v = nstay + k
        cost[v] = -m.score + cfg.move_cost
        rows_eq += [node(m.src, m.f), node(m.dst, m.f + m.D)]; cols_eq += [v, v]; vals_eq += [-1.0, 1.0]
        rows_in.append(node(m.dst, m.f + m.D)); cols_in.append(v)
    nn = 5 * T
    b_eq = np.zeros(nn)
    for s in range(5):
        b_eq[node(s, 0)] = -1        # 공급: inflow - outflow = -1
        b_eq[node(s, T - 1)] = 1     # 수요
    A_eq = coo_matrix((vals_eq, (rows_eq, cols_eq)), shape=(nn, nv)).tocsr()
    A_ub = coo_matrix((np.ones(len(rows_in)), (rows_in, cols_in)), shape=(nn, nv)).tocsr()
    res = linprog(cost, A_ub=A_ub, b_ub=np.ones(nn), A_eq=A_eq, b_eq=b_eq,
                  bounds=(0, 1), method="highs")
    if res.status != 0:
        return None
    x = res.x
    out = {}
    for t in range(T - 1):
        for s in range(5):
            if x[t * 5 + s] > 0.5:
                out[(s, t)] = ("stay", s, t)
    for k, m in enumerate(moves):
        if x[nstay + k] > 0.5:
            out[(m.src, m.f)] = ("move", m)
    paths, final = [], []
    for s0 in range(5):
        s, t, path = s0, 0, []
        while t < T - 1:
            e = out.get((s, t))
            if e is None:          # LP 해가 정수가 아닌 드문 경우: 머무는 것으로 본다
                e = ("stay", s, t)
            path.append(e)
            if e[0] == "stay":
                t += 1
            else:
                s, t = e[1].dst, e[1].f + e[1].D
        paths.append(path)
        final.append(s)
    chosen = [e[1] for e in out.values() if e[0] == "move"]
    return Solution(T=T, paths=paths, final=final, cost=float(res.fun), moves=chosen)


def path_positions(scorer: MoveScorer, path, T):
    """경로 → 프레임별 위치 (T, 2), 프레임별 진행 중 이동(없으면 None)."""
    pos = np.zeros((T, 2))
    cur = [None] * T
    for e in path:
        if e[0] == "stay":
            s, t = e[1], e[2]
            pos[t] = scorer.slots[s]
            pos[t + 1] = scorer.slots[s]
        else:
            m = e[1]
            for t in range(m.f, m.f + m.D + 1):
                pos[t] = scorer.position(m, t)
                if t < m.f + m.D:
                    cur[t] = m
    return pos, cur


def alternatives(scorer, sol: Solution, start_slot, T, cfg: Config):
    """정답 경로의 이동을 하나씩 금지하고 다시 풀어 최종 슬롯이 바뀌는 최소 비용 차를 구한다."""
    alts = {}
    target_moves = [e[1] for e in sol.paths[start_slot] if e[0] == "move"]
    for m in target_moves[: cfg.alt_checks]:
        def banned(c, m=m):
            return {c.src, c.dst} == {m.src, m.dst} and abs(c.f - m.f) <= 2
        alt = solve_flow(scorer, T, banned, cfg)
        if alt is None:
            continue
        ans = alt.final[start_slot]
        if ans != sol.final[start_slot]:
            d = alt.cost - sol.cost
            alts[ans] = min(alts.get(ans, np.inf), d)
    return alts
