"""실게임(rejection_* 캡처)을 본뜬 쌍 교환 합성 게임 생성기. 채점용 truth.json 을 함께 쓴다.

실캡처에서 잰 특성:
- 보드 418x327(크롭) → 추적기가 418x317 로 줄인다. 슬롯 간격 ≈75px, 슬롯 y ≈117, 머리 반지름 ≈18px.
- 이동은 언제나 두 캐릭터의 자리 교환. 한 교환 1.3~1.8s, 다음 교환은 0.7~1.2s 뒤 출발(최대 2쌍 동시).
- 한 쌍은 보통 한쪽이 위로, 다른 쪽이 아래로 포물선(높이 40~200px, 화면 밖으로 잘림).
- 캐릭터 색은 프레임마다 바뀌고(옅은 분홍·하늘색 포함) 아래로 갈수록 커진다(원근).
- 반투명 잔상, 13~20fps 의 불규칙한 전송 간격과 가끔 0.3s 의 끊김, JPEG 압축.

--mode general 은 실게임보다 넓은 조건(같은 방향 포물선, 0.5~2.5s 의 서로 다른 이동 시간,
매우 높은/낮은 궤적, 즉시 재출발)을 만든다.

python realsim.py --out sim_real/0001 --seed 1 [--mode general]
"""

import argparse
import json
import random
from pathlib import Path

import cv2
import numpy as np

ASSETS = Path(__file__).parent / "shuffle_app" / "assets"
W, H = 418, 327
ANCHOR = (113, 41)  # char.png 안의 머리 중심
REF_SPACING = 146.0  # char.png 를 자른 스크린샷의 슬롯 간격
PALETTE_DARK = [(0, 0, 0), (40, 10, 10), (60, 0, 60), (0, 60, 0), (90, 20, 0), (0, 0, 90), (20, 40, 60)]


def _ink():
    im = cv2.imread(str(ASSETS / "char.png"))
    return (255 - im.min(axis=2)).astype(np.float32) / 255.0


def _random_color(r):
    kind = r.random()
    if kind < 0.35:
        return np.array(r.choice(PALETTE_DARK), np.float32)
    if kind < 0.85:  # 진한 원색
        hsv = np.uint8([[[r.randrange(180), r.randint(150, 255), r.randint(60, 220)]]])
    else:  # 옅은 색(분홍·하늘색): 최소 채널이 180 근처까지 올라간다
        hsv = np.uint8([[[r.randrange(180), r.randint(60, 120), r.randint(225, 255)]]])
    return cv2.cvtColor(hsv, cv2.COLOR_HSV2BGR)[0, 0].astype(np.float32)


def schedule(r, mode):
    """(start_s, a, b, dur_ab, dur_ba, h_ab, h_ba, ease) 목록. h>0 은 화면 아래쪽."""
    busy = [0.0] * 5  # 슬롯 → 그 슬롯의 캐릭터가 쉬게 되는 시각(도착 슬롯 기준)
    t, end = 0.0, r.uniform(12.5, 15.5)
    moves = []
    while t < end:
        idle = [s for s in range(5) if busy[s] <= t + 1e-9]
        active = sum(1 for m in moves if m[0] <= t < m[0] + max(m[3], m[4]))
        if len(idle) >= 2 and active < 2:
            a, b = r.sample(idle, 2)
            if mode == "real":
                d = r.uniform(1.25, 1.85)
                dab, dba = d * r.uniform(0.97, 1.03), d * r.uniform(0.97, 1.03)
                s = r.choice([-1, 1])
                hab, hba = s * r.uniform(40, 200), -s * r.uniform(40, 200)
                ease = 0
            else:
                dab, dba = r.uniform(0.45, 2.5), r.uniform(0.45, 2.5)
                if r.random() < 0.5:
                    dba = dab * r.uniform(0.8, 1.25)
                hab = r.choice([-1, 1]) * r.uniform(30, 230)
                hba = r.choice([-1, 1]) * r.uniform(30, 230)
                ease = r.random() < 0.4
            moves.append((t, a, b, dab, dba, hab, hba, ease))
            busy[a] = t + dba  # a 슬롯에는 b 의 캐릭터가 dba 뒤 도착
            busy[b] = t + dab
        if mode == "real":
            t += r.uniform(0.7, 1.2)
        else:
            t += r.choice([r.uniform(0.0, 0.3), r.uniform(0.3, 1.2)])
            # 도착 즉시 재출발을 만들려고 가끔 다음 도착 시각에 맞춘다
            pending = [x for x in busy if x > t]
            if pending and r.random() < 0.3:
                t = min(pending)
    return moves


def generate(out, seed=0, mode="real", fps_range=(13, 20)):
    if mode.endswith("_lowfps"):  # 여유 확인용: 10~13fps
        mode, fps_range = mode[: -len("_lowfps")], (10, 13)
    r = random.Random(seed)
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    ink = _ink()
    medal = cv2.imread(str(ASSETS / "medal.png"), cv2.IMREAD_UNCHANGED).astype(np.float32)
    pitch = r.uniform(72, 78)
    y0 = r.uniform(112, 124) * H / 317
    xs = W / 2 + (np.arange(5) - 2) * pitch
    slots = np.stack([xs, np.full(5, y0)], 1)
    base = pitch / REF_SPACING * r.uniform(1.0, 1.08)
    persp = r.uniform(230, 290)
    trail = r.uniform(0.1, 0.3)
    target = r.randrange(5)
    # 캡처는 메달이 보이는 중에 시작하기도 한다. 메달이 꺼지면 곧바로 섞기가 시작된다.
    t_medal, medal_len = r.choice([0.0, r.uniform(0.1, 0.8)]), r.uniform(1.0, 4.0)
    t_shuffle = t_medal + medal_len + r.uniform(0.0, 0.4)
    moves = schedule(r, mode)
    t_stop = t_shuffle + max(m[0] + max(m[3], m[4]) for m in moves)
    t_end = t_stop + r.uniform(1.8, 2.6)

    # 캐릭터별 다리(leg) 목록: (t0, t1, src, dst, h, ease)
    who = list(range(5))  # 슬롯 → 캐릭터(출발 시점 기준으로 갱신)
    legs = {c: [] for c in range(5)}
    for t0, a, b, dab, dba, hab, hba, ease in sorted(moves):
        ca, cb = who[a], who[b]
        legs[ca].append((t_shuffle + t0, t_shuffle + t0 + dab, a, b, hab, ease))
        legs[cb].append((t_shuffle + t0, t_shuffle + t0 + dba, b, a, hba, ease))
        who[a], who[b] = cb, ca
    answer = who.index(target)

    def pose(c, t):
        slot = c
        for t0, t1, s, d, h, ease in legs[c]:
            if t < t0:
                break
            if t >= t1:
                slot = d
                continue
            u = (t - t0) / (t1 - t0)
            g = u * u * (3 - 2 * u) if ease else u
            p = slots[s] + g * (slots[d] - slots[s])
            return np.array([p[0], p[1] + h * 4 * g * (1 - g)]), (slots[d][0] - slots[s][0]) < 0
        return slots[slot].copy(), False

    def stamp(img, x, y, color, alpha, flip):
        s = base * float(np.exp((y - y0) / persp))
        a_ink = ink[:, ::-1] if flip else ink
        ax = ink.shape[1] - 1 - ANCHOR[0] if flip else ANCHOR[0]
        hh, ww = a_ink.shape
        sw, sh = max(2, round(ww * s)), max(2, round(hh * s))
        a = cv2.resize(a_ink, (sw, sh), interpolation=cv2.INTER_AREA) * alpha
        x0, y_0 = round(x - ax * s), round(y - ANCHOR[1] * s)
        xa, ya, xb, yb = max(0, x0), max(0, y_0), min(W, x0 + sw), min(H, y_0 + sh)
        if xa >= xb or ya >= yb:
            return
        a = a[ya - y_0 : yb - y_0, xa - x0 : xb - x0, None]
        img[ya:yb, xa:xb] = img[ya:yb, xa:xb] * (1 - a) + color * a

    # 전송 시각: 13~20fps 평균, 프레임마다 흔들림, 가끔 끊김
    fps = r.uniform(*fps_range)
    times, t = [], 0.0
    while t < t_end:
        times.append(t)
        dt = r.uniform(0.6, 1.4) / fps
        if r.random() < 0.02:
            dt = r.uniform(0.2, 0.35)
        t += dt
    records = []
    prev = None
    ns0 = 1_700_000_000_000_000_000 + seed * 10**12
    for i, t in enumerate(times):
        img = np.full((H, W, 3), 252 + r.random() * 3, np.float32)
        for corner in (6, W - 7):  # 보드 모서리 장식
            cv2.ellipse(img, (corner, H - 4), (5, 7), 0, 180, 360, (90, 90, 90), -1)
        cur = [pose(c, t) for c in range(5)]
        if prev is not None and trail > 0:
            for c in range(5):
                p0 = prev[c][0]
                if np.hypot(*(p0 - cur[c][0])) > 2:
                    stamp(img, p0[0], p0[1], _random_color(r) * 0.6, trail, prev[c][1])
        for c in sorted(range(5), key=lambda c: cur[c][0][1]):
            (x, y), flip = cur[c]
            moving = any(t0 <= t < t1 for t0, t1, *_ in legs[c])
            # 섞는 동안만 색이 프레임마다 바뀐다. 전후는 검은 실루엣이다
            color = _random_color(r) if t_shuffle <= t < t_stop else np.zeros(3, np.float32)
            if moving:  # 진행 반대쪽 테두리의 어두운 그림자
                stamp(img, x - 3 * (1 - 2 * flip), y - 2, np.zeros(3, np.float32), 0.8, flip)
            stamp(img, x, y, color, 1.0, flip)
            if c == target and t_medal <= t < t_medal + medal_len:
                ms = base * 0.9
                mh, mw = medal.shape[:2]
                sw, sh = round(mw * ms), round(mh * ms)
                m = cv2.resize(medal, (sw, sh), interpolation=cv2.INTER_AREA)
                bob = 6 + 6 * np.sin(2 * np.pi * t / 0.9)  # 실캡처의 메달은 머리에 닿을 만큼 위아래로 흔들린다
                mx, my = round(x + 6 * ms - sw / 2), round(y - 40 * ms - sh + bob)
                a = m[..., 3:4] / 255
                img[my : my + sh, mx : mx + sw] = img[my : my + sh, mx : mx + sw] * (1 - a) + m[..., :3] * a
        prev = cur
        frame = np.clip(img, 0, 255).astype(np.uint8)
        frame = cv2.GaussianBlur(frame, (3, 3), 0.6)
        ns = ns0 + round(t * 1e9)
        name = f"{i:06d}_{ns}.jpg"
        cv2.imwrite(str(out / name), frame, [cv2.IMWRITE_JPEG_QUALITY, r.randint(70, 92)])
        records.append({"sequence": i, "sender_ns": ns, "image": name})
    with (out / "frames.jsonl").open("w", encoding="utf8") as f:
        for rec in records:
            f.write(json.dumps(rec) + "\n")
    truth = {
        "seed": seed,
        "mode": mode,
        "fps": fps,
        "start_slot": target + 1,
        "answer": answer + 1,
        "slots": slots.tolist(),
        "exchanges": [
            {"start_s": round(t_shuffle + m[0], 3), "slots": [m[1] + 1, m[2] + 1],
             "dur": [round(m[3], 3), round(m[4], 3)], "height": [round(m[5]), round(m[6])]}
            for m in sorted(moves)
        ],
    }
    (out / "truth.json").write_text(json.dumps(truth, indent=1), encoding="utf8")
    return truth


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--out", required=True)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--mode", choices=("real", "general", "real_lowfps", "general_lowfps"), default="real")
    a = p.parse_args()
    t = generate(a.out, a.seed, a.mode)
    print({k: t[k] for k in ("seed", "mode", "start_slot", "answer")}, len(t["exchanges"]), "exchanges")


if __name__ == "__main__":
    main()
