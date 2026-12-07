"""실게임과 비슷한 합성 영상 생성기(채점용 truth 포함).

- 캐릭터·메달 스프라이트는 reference_images 의 실제 스크린샷에서 잘라 왔다(assets/).
- 단계 길이(메달 전 대기, 메달 표시, 메달 후 대기, 섞기, 종료 후 정지)는 매번 무작위다.
- 이동은 개별 비동기: 한 라운드는 쉬는 캐릭터 2~4명의 슬롯을 순열(교환·순환)로 섞고,
  캐릭터마다 출발 지연·시간·높이·궤도 모양이 다르다. 도착 즉시 다음 라운드로 재출발할 수 있어
  0→2→1→4 같은 슬롯 경유가 생긴다. 동시 이동은 최대 4명.
- 도착 규칙: 도착 프레임에 그 슬롯의 이전 주인은 이미 떠나 있어야 한다(슬롯당 1명).
- 원근: 위로 갈수록 작고 아래로 갈수록 크다. 반투명 잔상, 마우스 커서, mp4 압축.
"""
import argparse
import json
import random
from pathlib import Path

import cv2
import numpy as np

from .motion import arc_points

ASSETS = Path(__file__).parent / "assets"
REF_SPACING = 146.0          # 스크린샷의 슬롯 간격(px)
REF_ANCHOR = (113, 41)       # char.png 안의 머리 중심
MEDAL_DX, MEDAL_BOTTOM = 11, -43   # 머리 중심 기준 메달 위치(스크린샷 px)


def _ink(path):
    im = cv2.imread(str(path), cv2.IMREAD_UNCHANGED)
    return (255 - im.min(axis=2)).astype(np.float32) / 255.0


def _cursor(size):
    s = size / 24.0
    pts = np.array([[0, 0], [0, 17], [4, 13], [7, 20], [10, 19], [7, 12], [12, 12]], np.float32) * s
    w, h = int(13 * s) + 3, int(21 * s) + 3
    a = np.zeros((h, w), np.float32); c = np.zeros((h, w), np.float32)
    p = np.round(pts + 1).astype(np.int32)
    cv2.fillPoly(a, [p], 1.0)
    cv2.fillPoly(c, [p], 1.0)
    cv2.polylines(c, [p], True, 0.0, max(1, round(s)))
    return a, c          # alpha, 밝기(1=흰색)


def generate(out, seed=0, size=(500, 450), fps=20, shapes=("parabola",),
             color=None, trail=None, cursor=None, save_frames=False):
    r = random.Random(seed)
    W, H = size
    out = Path(out); out.mkdir(parents=True, exist_ok=True)
    P = W * r.uniform(0.165, 0.19)
    Y0 = H * r.uniform(0.38, 0.5)
    X = W / 2 + (np.arange(5) - 2) * P
    slots = np.stack([X, np.full(5, Y0)], axis=1)
    persp = r.uniform(3.0, 5.0) * P
    base = P / REF_SPACING * r.uniform(0.95, 1.05)
    char_ink = _ink(ASSETS / "char.png")
    medal = cv2.imread(str(ASSETS / "medal.png"), cv2.IMREAD_UNCHANGED).astype(np.float32)
    if color is None:
        color = (0, 0, 0) if r.random() < 0.6 else tuple(r.randint(0, 140) for _ in range(3))
    color = np.array(color, np.float32)
    bg = np.array([r.randint(245, 255)] * 3, np.float32)
    trail = r.uniform(0.08, 0.35) if trail is None else trail
    use_cursor = r.random() < 0.5 if cursor is None else cursor

    sec = lambda a, b: max(1, round(r.uniform(a, b) * fps))
    pre, medal_len, gap = sec(0.3, 1.5), sec(2.5, 5.0), sec(0.2, 1.2)
    shuffle_len, still = sec(13, 15), sec(1.3, 2.5)
    target = r.randrange(5)

    # ---- 이동 일정 ----
    slot_of = list(range(5))            # 캐릭터 → 현재(또는 도착 예정) 슬롯
    busy = [0] * 5                      # 캐릭터가 다시 쉬게 되는 프레임
    events = []
    f, next_round = 0, 0
    while True:
        idle = [c for c in range(5) if busy[c] <= f]
        active = 5 - len(idle)
        if f >= shuffle_len and active == 0:
            break
        if f < shuffle_len and f >= next_round:
            kmax = min(4 - active, len(idle))
            if kmax >= 2:
                k = r.choices([2, 3, 4], weights=[60, 25, 15])[0]
                k = min(k, kmax)
                mem = r.sample(idle, k)
                src = [slot_of[c] for c in mem]
                while True:
                    perm = r.sample(range(k), k)
                    if all(perm[i] != i for i in range(k)):
                        break
                for _ in range(100):
                    plan = []
                    for i, c in enumerate(mem):
                        start = f + (0 if r.random() < 0.6 else r.randint(1, 3))
                        D = r.choice([3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13] * 3 + [14, 16, 18, 20])
                        hmag = r.uniform(0.5, 1.7) * P
                        plan.append(dict(id=c, src=src[i], dst=src[perm[i]], start=start, end=start + D,
                                         height=r.choice([-1, 1]) * hmag, shape=r.choice(shapes)))
                    by_src = {p["src"]: p for p in plan}
                    if all(p["end"] > by_src[p["dst"]]["start"] for p in plan):
                        break
                for p in plan:
                    events.append(p)
                    slot_of[p["id"]] = p["dst"]
                    busy[p["id"]] = p["end"]
                # About half the old round rate. Bound the pause after arrival
                # so that a pause between groups does not look like round end.
                next_round = min(f + sec(0.8, 1.2), max(busy) + sec(0.3, 0.65))
        f += 1
    move_end = max(e["end"] for e in events)

    # ---- 프레임별 위치 ----
    off = pre + medal_len + gap
    total = off + move_end + still
    pos = np.zeros((total, 5, 2))
    cur = list(range(5))
    for t in range(total):
        pos[t] = slots[[cur[c] for c in range(5)]]
    for e in sorted(events, key=lambda e: e["start"]):
        s0, s1 = slots[e["src"]], slots[e["dst"]]
        for tt in range(e["start"], total - off):
            u = min(1.0, (tt - e["start"]) / (e["end"] - e["start"]))
            pos[off + tt, e["id"]] = arc_points(s0, s1, e["height"], e["shape"], u)
    order = list(range(5))
    for e in sorted(events, key=lambda e: e["end"]):
        order[e["dst"]] = e["id"]
    answer = order.index(target)

    cur_a, cur_c = _cursor(r.uniform(18, 26) * W / 500)
    cpos = np.array([r.uniform(0.2, 0.8) * W, r.uniform(0.3, 0.8) * H])
    cvel = np.array([r.uniform(-1, 1), r.uniform(-1, 1)]) * (r.random() < 0.5) * 2

    video = cv2.VideoWriter(str(out / "game.mp4"), cv2.VideoWriter_fourcc(*"mp4v"), fps, (W, H))
    if save_frames:
        (out / "frames").mkdir(exist_ok=True)

    def stamp(img, ink, x, y, s, alpha):
        hh, ww = ink.shape
        sw, sh = max(2, round(ww * s)), max(2, round(hh * s))
        a = cv2.resize(ink, (sw, sh), interpolation=cv2.INTER_AREA) * alpha
        x0 = round(x - REF_ANCHOR[0] * s); y0 = round(y - REF_ANCHOR[1] * s)
        xa, ya, xb, yb = max(0, x0), max(0, y0), min(W, x0 + sw), min(H, y0 + sh)
        if xa >= xb or ya >= yb:
            return
        a = a[ya - y0:yb - y0, xa - x0:xb - x0, None]
        roi = img[ya:yb, xa:xb]
        roi[:] = roi * (1 - a) + color * a

    def scale_at(y):
        return base * float(np.clip(1 + (y - Y0) / persp, 0.45, 1.9))

    for t in range(total):
        img = np.empty((H, W, 3), np.float32); img[:] = bg
        if trail > 0:
            for lag, al in ((2, trail * 0.45), (1, trail)):
                if t - lag < 0:
                    continue
                for c in range(5):
                    p0, p1 = pos[t - lag, c], pos[t, c]
                    if np.hypot(*(p0 - p1)) > 2:
                        stamp(img, char_ink, p0[0], p0[1], scale_at(p0[1]), al)
        for c in sorted(range(5), key=lambda c: pos[t, c, 1]):
            x, y = pos[t, c]
            s = scale_at(y)
            stamp(img, char_ink, x, y, s, 1.0)
            if pre <= t < pre + medal_len and c == target:
                ms = s
                mh, mw = medal.shape[:2]
                sw, sh = max(2, round(mw * ms)), max(2, round(mh * ms))
                m = cv2.resize(medal, (sw, sh), interpolation=cv2.INTER_AREA)
                x0 = round(x + MEDAL_DX * ms - sw / 2); y0 = round(y + MEDAL_BOTTOM * ms - sh)
                xa, ya, xb, yb = max(0, x0), max(0, y0), min(W, x0 + sw), min(H, y0 + sh)
                if xa < xb and ya < yb:
                    mm = m[ya - y0:yb - y0, xa - x0:xb - x0]
                    a = mm[..., 3:4] / 255
                    img[ya:yb, xa:xb] = img[ya:yb, xa:xb] * (1 - a) + mm[..., :3] * a
        if use_cursor:
            cpos = np.clip(cpos + cvel, [0, 0], [W - 30, H - 30])
            x0, y0 = int(cpos[0]), int(cpos[1])
            ch, cw = cur_a.shape
            roi = img[y0:y0 + ch, x0:x0 + cw]
            a = cur_a[:roi.shape[0], :roi.shape[1], None]
            roi[:] = roi * (1 - a) + (cur_c[:roi.shape[0], :roi.shape[1], None] * 255) * a
        frame = np.clip(img, 0, 255).astype(np.uint8)
        video.write(frame)
        if save_frames:
            cv2.imwrite(str(out / "frames" / f"{t:05d}.png"), frame)
    video.release()
    truth = dict(seed=seed, size=[W, H], fps=fps, target=target, answer=answer,
                 target_1based=target + 1, answer_1based=answer + 1,
                 frames=total, medal_start=pre, medal_end=pre + medal_len, move_start=off,
                 move_end=off + move_end, individual_moves=len(events),
                 max_active=max(sum(1 for e in events if e["start"] <= t < e["end"]) for t in range(move_end)),
                 spacing=P, slots=slots.tolist(), trail=trail, cursor=use_cursor,
                 color=[float(v) for v in color], shapes=list(shapes),
                 events=[dict(e, start=e["start"] + off, end=e["end"] + off) for e in events])
    (out / "truth.json").write_text(json.dumps(truth, indent=1))
    return truth


def main(argv=None):
    p = argparse.ArgumentParser(description="실게임 유사 합성 영상 생성")
    p.add_argument("--out", default="sim_out")
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--size", default="500x450")
    p.add_argument("--shapes", default="parabola")
    p.add_argument("--frames", action="store_true")
    a = p.parse_args(argv)
    W, H = map(int, a.size.lower().split("x"))
    t = generate(a.out, a.seed, (W, H), shapes=tuple(a.shapes.split(",")), save_frames=a.frames)
    print({k: v for k, v in t.items() if k not in ("events", "slots")})


if __name__ == "__main__":
    main()
