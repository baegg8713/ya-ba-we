"""프레임 → 메달 검출, 자동 보정(슬롯·템플릿·색), 캐릭터 증거 지도."""
from dataclasses import dataclass

import cv2
import numpy as np

from .config import Config


def medal_mask(bgr, cfg: Config):
    hsv = cv2.cvtColor(bgr, cv2.COLOR_BGR2HSV)
    h, s, v = cv2.split(hsv)
    lo, hi = cfg.medal_hue
    m = (h >= lo) & (h <= hi) & (s >= cfg.medal_sat_min) & (v >= cfg.medal_val_min)
    if m.any():
        # 캐릭터 색이 금색 계열일 수 있다: 배경이 아닌 픽셀 대부분(=캐릭터)의 색과 가까우면 뺀다.
        border = np.concatenate([bgr[:2].reshape(-1, 3), bgr[-2:].reshape(-1, 3)])
        bg = np.median(border, axis=0)
        nonbg = np.abs(bgr.astype(np.int16) - bg.astype(np.int16)).max(axis=2) > 60
        if nonbg.sum() > 20:
            fg = np.median(bgr[nonbg], axis=0)
            m &= np.linalg.norm(bgr.astype(np.float32) - fg, axis=2) > cfg.medal_char_dist
    return m


def find_medal(bgr, cfg: Config):
    """가장 큰 금색 덩어리의 (중심 x, 중심 y, 면적) 또는 None."""
    m = medal_mask(bgr, cfg).astype(np.uint8)
    if m.sum() < cfg.medal_min_frac * m.size:
        return None
    n, lab, st, c = cv2.connectedComponentsWithStats(m)
    if n <= 1:
        return None
    i = 1 + int(np.argmax(st[1:, 4]))
    if st[i, 4] < cfg.medal_min_frac * m.size:
        return None
    return float(c[i, 0]), float(c[i, 1]), int(st[i, 4])


def opacity(bgr, bg, fg):
    """배경색→캐릭터색 방향으로 투영한 불투명도(0=배경, 1=캐릭터)."""
    d = (bg - fg).astype(np.float32)
    x = bg.astype(np.float32) - bgr.astype(np.float32)
    a = (x @ d) / max(float(d @ d), 1.0)
    return np.clip(a, 0, 1)


@dataclass
class Calib:
    bg: np.ndarray          # BGR
    fg: np.ndarray          # BGR
    ws: float               # 작업 해상도 배율(원본 × ws)
    work_size: tuple        # (W, H) 작업 해상도
    P: float                # 작업 해상도의 슬롯 간격
    slots: np.ndarray       # (5, 2) 작업 해상도 슬롯 기준점(머리 중심)
    template: np.ndarray    # 작업 해상도 불투명 템플릿(0~1)
    anchor: tuple           # 템플릿 안의 기준점 (x, y)
    medal_slot: int


def _soft(a, cfg):
    return np.clip((a - cfg.alpha_lo) / (cfg.alpha_hi - cfg.alpha_lo), 0, 1).astype(np.float32)


def calibrate(bgr, medal, cfg: Config):
    """메달이 보이는 정지 화면에서 슬롯·템플릿을 잡는다. 실패하면 None."""
    H, W = bgr.shape[:2]
    border = np.concatenate([bgr[:3].reshape(-1, 3), bgr[-3:].reshape(-1, 3),
                             bgr[:, :3].reshape(-1, 3), bgr[:, -3:].reshape(-1, 3)])
    bg = np.median(border, axis=0)
    diff = np.abs(bgr.astype(np.int16) - bg.astype(np.int16)).max(axis=2)
    gold = cv2.dilate(medal_mask(bgr, cfg).astype(np.uint8), np.ones((5, 5), np.uint8)) > 0
    nonbg = ((diff > 60) & ~gold).astype(np.uint8)
    dt = cv2.distanceTransform(nonbg, cv2.DIST_L2, 5)
    if dt.max() < 3:
        return None
    core = dt >= max(2.0, 0.35 * dt.max())
    fg = np.median(bgr[core], axis=0)
    if np.linalg.norm(fg - bg) < 60:
        return None
    a = opacity(bgr, bg, fg)
    opaque = (a > 0.6).astype(np.uint8)
    dt = cv2.distanceTransform(opaque, cv2.DIST_L2, 5)
    r = float(dt.max())
    if r < 3:
        return None
    # 굵은 부분(머리)의 극대점에서 같은 줄에 있는 5개를 고른다.
    k = max(3, int(r * 1.5) | 1)
    peaks = (dt == cv2.dilate(dt, np.ones((k, k), np.uint8))) & (dt > 0.6 * r)
    ys, xs = np.nonzero(peaks)
    order = np.argsort(-dt[ys, xs])
    pts = []
    for i in order:
        p = np.array([xs[i], ys[i]], float)
        if all(np.linalg.norm(p - q) > 2.2 * r for q in pts):
            pts.append(p)
    if len(pts) < 5:
        return None
    pts = np.array(pts[:12])
    best = None
    for yref in pts[:, 1]:
        row = pts[np.abs(pts[:, 1] - yref) < 1.2 * r]
        if len(row) < 5:
            continue
        row = row[np.argsort(-dt[row[:, 1].astype(int), row[:, 0].astype(int)])][:5]
        row = row[np.argsort(row[:, 0])]
        sp = np.diff(row[:, 0])
        if sp.min() <= 0 or sp.max() / sp.min() > 1.35:
            continue
        score = dt[row[:, 1].astype(int), row[:, 0].astype(int)].sum()
        if best is None or score > best[0]:
            best = (score, row)
    if best is None:
        return None
    slots = best[1]
    P0 = float(np.mean(np.diff(slots[:, 0])))
    medal_slot = int(np.argmin(np.abs(slots[:, 0] - medal[0]))) if medal else -1

    ws = min(1.0, cfg.work_spacing / P0)
    Ww, Hw = max(8, round(W * ws)), max(8, round(H * ws))
    small = cv2.resize(bgr, (Ww, Hw), interpolation=cv2.INTER_AREA)
    O = _soft(opacity(small, bg, fg), cfg)
    P = P0 * ws
    sl = slots * ws

    # 템플릿: 각 슬롯 창을 자기 연결 성분으로 가린 뒤(이웃의 칼 제외) 픽셀 중앙값.
    x0, x1 = -int(1.05 * P), int(0.65 * P)
    y0, y1 = -int(0.65 * P), int(1.05 * P)
    lab = cv2.connectedComponents((O > 0.3).astype(np.uint8), connectivity=8)[1]
    crops = []
    for i, (sx, sy) in enumerate(sl):
        if i == medal_slot:
            continue
        cx, cy = int(round(sx)), int(round(sy))
        win = np.zeros((y1 - y0, x1 - x0), np.float32)
        ya, yb = max(0, cy + y0), min(Hw, cy + y1)
        xa, xb = max(0, cx + x0), min(Ww, cx + x1)
        if ya >= yb or xa >= xb:
            continue
        sub = O[ya:yb, xa:xb]
        L = lab[ya:yb, xa:xb]
        own = lab[cy, cx] if 0 <= cy < Hw and 0 <= cx < Ww else 0
        others = [lab[int(round(q[1])), int(round(q[0]))] for j, q in enumerate(sl) if j != i]
        if own and own not in others:
            sub = sub * (L == own)
        win[ya - (cy + y0):yb - (cy + y0), xa - (cx + x0):xb - (cx + x0)] = sub
        crops.append(win)
    if len(crops) < 2:
        return None
    T = np.median(np.stack(crops), axis=0) if len(crops) > 2 else np.minimum(*crops)
    ys, xs = np.nonzero(T > 0.2)
    if len(xs) < 10:
        return None
    ty0, ty1 = max(0, ys.min() - 2), min(T.shape[0], ys.max() + 3)
    tx0, tx1 = max(0, xs.min() - 2), min(T.shape[1], xs.max() + 3)
    T = T[ty0:ty1, tx0:tx1].copy()
    anchor = (-x0 - tx0, -y0 - ty0)
    cal = Calib(bg=bg, fg=fg, ws=ws, work_size=(Ww, Hw), P=P, slots=sl.copy(),
                template=T, anchor=anchor, medal_slot=medal_slot)
    # 기준점을 증거 지도의 최대점으로 다듬는다.
    ev = Evidence(cal, cfg)
    E = ev.raw(O)
    rad = max(1, int(0.15 * P))
    for i, (sx, sy) in enumerate(sl):
        cx, cy = int(round(sx)), int(round(sy))
        ya, xa = max(0, cy - rad), max(0, cx - rad)
        sub = E[ya:cy + rad + 1, xa:cx + rad + 1]
        if sub.size:
            yy, xx = np.unravel_index(np.argmax(sub), sub.shape)
            cal.slots[i] = (xa + xx, ya + yy)
    return cal


class Evidence:
    """작업 해상도 프레임 → '이 위치에 캐릭터 기준점이 있다'는 증거 지도(0~1)."""

    def __init__(self, cal: Calib, cfg: Config):
        self.cal, self.cfg = cal, cfg
        self.kernels = []
        T = cal.template
        for s in cfg.scales:
            Ts = cv2.resize(T, (max(3, round(T.shape[1] * s)), max(3, round(T.shape[0] * s))),
                            interpolation=cv2.INTER_AREA)
            m = max(1, round(0.1 * cal.P * s))
            Tp = np.pad(Ts, m)
            inside = Tp / max(Tp.sum(), 1e-6)
            outside = (1 - Tp)
            outside = outside / max(outside.sum(), 1e-6)
            K = (inside - cfg.spill_weight * outside).astype(np.float32)
            ax = int(round(cal.anchor[0] * s)) + m
            ay = int(round(cal.anchor[1] * s)) + m
            ax, ay = min(ax, K.shape[1] - 1), min(ay, K.shape[0] - 1)
            self.kernels.append((K, (ax, ay)))
        r = max(1, int(round(cfg.tol_radius * cal.P)))
        self.tol = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * r + 1, 2 * r + 1))
        r = max(1, int(round(cfg.nms_radius * cal.P)))
        self.nms = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * r + 1, 2 * r + 1))

    def opaque(self, bgr):
        c = self.cal
        if bgr.shape[1] != c.work_size[0] or bgr.shape[0] != c.work_size[1]:
            bgr = cv2.resize(bgr, c.work_size, interpolation=cv2.INTER_AREA)
        return _soft(opacity(bgr, c.bg, c.fg), self.cfg)

    def raw(self, O):
        E = None
        for K, anc in self.kernels:
            e = cv2.filter2D(O, cv2.CV_32F, K, anchor=anc, borderType=cv2.BORDER_CONSTANT)
            E = e if E is None else np.maximum(E, e)
        return np.clip(E, 0, 1)

    def __call__(self, bgr):
        """(허용 반경 최대 필터를 거친 증거 지도, 불투명 지도)."""
        O = self.opaque(bgr)
        E = self.raw(O)
        if self.cfg.nms_beta > 0:
            # 부드러운 비최대 억제: 근처 최대값보다 낮은 만큼 더 깎는다(정지 캐릭터 주변의 번짐 제거).
            M = cv2.dilate(E, self.nms)
            E = np.clip(E - self.cfg.nms_beta * (M - E), 0, 1)
        return cv2.dilate(E, self.tol), O
