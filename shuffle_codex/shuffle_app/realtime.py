"""실시간 처리: 프레임을 하나씩 넣으면 단계를 판정하고, 게임이 끝나면 정답(1~5)을 낸다.

단계는 시간이 아니라 관측으로 넘어간다.
  IDLE   : 메달을 기다린다.
  MEDAL  : 메달이 보인다. 첫 메달 프레임에서 슬롯·템플릿을 자동 보정하고 정답 캐릭터를 기록한다.
  READY  : 메달이 사라졌고 아직 아무도 움직이지 않았다.
  MOVING : 슬롯이 비기 시작했다. 프레임마다 이동 후보를 증분 계산한다.
  (끝)   : 5슬롯이 모두 still_sec 동안 찼으면 전역 최적화로 풀고 IDLE 로 돌아간다.
"""
from collections import deque
from dataclasses import dataclass, field
import time

import numpy as np

from .config import Config
from .solver import MoveScorer, alternatives, path_positions, solve_flow
from .vision import Evidence, calibrate, find_medal


@dataclass
class RoundResult:
    answer: int                 # 1~5 (왼쪽부터)
    start_slot: int             # 1~5, 메달이 있던 슬롯
    frame_start: int            # 라운드 0번 프레임의 전체 프레임 번호
    frame_end: int              # 마지막 정지 프레임(전체 프레임 번호)
    decided_at: int             # 정답을 낸 프레임 번호
    solve_ms: float
    moves: int                  # 정답 캐릭터의 이동 횟수
    total_moves: int
    alternatives: dict = field(default_factory=dict)   # {다른 정답(1~5): 비용 차}
    uncertain: bool = False
    # 시각화용(작업 해상도 → 원본 좌표로 변환한 값)
    track: np.ndarray = None    # (T, 5, 2) 시작 슬롯별 캐릭터 위치
    moving: list = None         # (T, 5) 진행 중 이동의 남은 궤도 점 목록 또는 None
    slots: np.ndarray = None    # (5, 2)
    events: list = None         # 찾은 이동 [{char, src, dst, start, end, height_P, shape, score}] (슬롯·캐릭터 1~5)


class RealtimeSolver:
    def __init__(self, cfg: Config = None):
        self.cfg = cfg or Config()
        self.frame_no = -1
        self.results = []
        self.log = []               # 프레임별 (frame_no, state)
        self._reset()

    def _reset(self):
        self.state = "IDLE"
        self.cal = None
        self.ev = None
        self.scorer = None
        self.medal_on = 0
        self.medal_off = 0
        self.pre = deque(maxlen=self.cfg.frames(self.cfg.pre_roll_sec) + 2)
        self.empty_run = 0
        self.still_run = 0
        self.round_start = None
        self.medal_slot = None

    # ------------------------------------------------------------------
    def push(self, bgr):
        """프레임 하나를 넣는다. 게임이 끝난 프레임이면 RoundResult, 아니면 None."""
        self.frame_no += 1
        cfg = self.cfg
        res = None
        if self.state == "IDLE":
            medal = find_medal(bgr, cfg)
            self.medal_on = self.medal_on + 1 if medal else 0
            if self.medal_on >= cfg.frames(cfg.medal_on_sec):
                cal = calibrate(bgr, medal, cfg)
                if cal is not None and cal.medal_slot >= 0:
                    self.cal, self.ev = cal, Evidence(cal, cfg)
                    self.medal_slot = cal.medal_slot
                    self.state = "MEDAL"
                    self.medal_off = 0
        elif self.state in ("MEDAL", "READY"):
            if self.state == "MEDAL":
                medal = find_medal(bgr, cfg)
                self.medal_off = 0 if medal else self.medal_off + 1
                if self.medal_off >= cfg.frames(cfg.medal_off_sec):
                    self.state = "READY"
            E, _ = self.ev(bgr)
            self.pre.append(E)
            S = self._slot_ev(E)
            self.empty_run = self.empty_run + 1 if (S < cfg.occ_thresh).any() else 0
            if self.empty_run >= cfg.frames(cfg.motion_confirm_sec):
                self._start_round()
        elif self.state == "MOVING":
            E, _ = self.ev(bgr)
            self.scorer.push(E)
            S = self.scorer.S[-1]
            self.still_run = self.still_run + 1 if (S >= cfg.occ_thresh).all() else 0
            if self.still_run >= cfg.frames(cfg.still_sec):
                T = self.scorer.n - self.still_run + min(self.still_run, 3)
                res = self._finish_round(T)
        self.log.append((self.frame_no, self.state))
        return res

    def finish(self):
        """입력이 끝났을 때 진행 중 라운드를 마지막으로 모든 슬롯이 찼던 프레임까지로 푼다."""
        if self.state != "MOVING" or self.scorer is None:
            return None
        S = np.asarray(self.scorer.S)
        full = np.nonzero((S >= self.cfg.occ_thresh).all(axis=1))[0]
        if len(full) == 0:
            return None
        return self._finish_round(int(full[-1]) + 1)

    # ------------------------------------------------------------------
    def _slot_ev(self, E):
        sl = self.cal.slots
        H, W = E.shape
        return E[np.clip(np.rint(sl[:, 1]).astype(int), 0, H - 1),
                 np.clip(np.rint(sl[:, 0]).astype(int), 0, W - 1)]

    def _start_round(self):
        c = self.cal
        self.scorer = MoveScorer(c.slots, c.P, c.work_size, self.cfg)
        pre = list(self.pre)
        self.round_start = self.frame_no - len(pre) + 1
        for E in pre:
            self.scorer.push(E)
        self.state = "MOVING"
        self.still_run = 0

    def _finish_round(self, T):
        cfg, sc, c = self.cfg, self.scorer, self.cal
        self.last_scorer, self.last_cal = sc, c
        t0 = time.perf_counter()
        sol = solve_flow(sc, T, cfg=cfg)
        res = None
        if sol is not None:
            ms = (time.perf_counter() - t0) * 1000
            alts = alternatives(sc, sol, self.medal_slot, T, cfg) if cfg.alt_checks else {}
            track = np.zeros((T, 5, 2))
            moving = [[None] * 5 for _ in range(T)]
            for i in range(5):
                pos, cur = path_positions(sc, sol.paths[i], T)
                track[:, i] = pos / c.ws
                for t in range(T):
                    m = cur[t]
                    if m is not None:
                        u = np.linspace((t - m.f) / m.D, 1, 12)
                        from .motion import arc_points
                        pts = arc_points(sc.slots[m.src], sc.slots[m.dst], m.h, m.shape, u)
                        moving[t][i] = pts / c.ws
            nm = sum(1 for e in sol.paths[self.medal_slot] if e[0] == "move")
            events = []
            for i in range(5):
                for e in sol.paths[i]:
                    if e[0] == "move":
                        m = e[1]
                        events.append(dict(char=i + 1, src=m.src + 1, dst=m.dst + 1,
                                           start=self.round_start + m.f, end=self.round_start + m.f + m.D,
                                           height_P=round(m.h / c.P, 2), shape=m.shape, score=round(m.score, 2)))
            events.sort(key=lambda e: (e["start"], e["char"]))
            margin = min(alts.values()) if alts else np.inf
            res = RoundResult(
                answer=sol.final[self.medal_slot] + 1, start_slot=self.medal_slot + 1,
                frame_start=self.round_start, frame_end=self.round_start + T - 1,
                decided_at=self.frame_no, solve_ms=ms, moves=nm, total_moves=len(sol.moves),
                alternatives={k + 1: round(float(v), 2) for k, v in alts.items()},
                uncertain=bool(margin < cfg.uncertain_margin),
                track=track, moving=moving, slots=c.slots / c.ws, events=events)
            self.results.append(res)
        self._reset()
        return res
