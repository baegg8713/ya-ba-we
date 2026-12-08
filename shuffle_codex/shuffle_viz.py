"""shuffle_live 추적 결과를 사람이 확인할 수 있게 그린다.

프레임을 스트림처럼 한 장씩 ShuffleTracker 에 넣어 답을 얻은 뒤(추론은 실시간과 같다),
확정된 교환과 그 궤적으로 다섯 캐릭터의 위치를 프레임마다 복원해 그린다.

출력(--out 폴더):
  tracked.mp4   원본 크롭 위에 캐릭터별 위치·시작 슬롯 번호, 메달 캐릭터의 궤적, 진행 중인 교환, 최종 답
  summary.png   시간-슬롯 땋은 그림(누가 언제 어느 슬롯으로 갔는지)과 교환 목록, 최종 답
  report.json   교환 목록과 답

python shuffle_viz.py --source rejection_1796647975679074952 --crop 430 218 418 327 --out viz/rejection_1796647975679074952
"""

import argparse
import json
from pathlib import Path

import cv2
import numpy as np

import shuffle_live as S

# 캐릭터(시작 슬롯) 색. 범주형 팔레트(색각 이상 검증 통과) BGR. 색만으로 구분하지 않도록 번호를 함께 쓴다.
CHAR_BGR = [(214, 120, 42), (52, 104, 235), (122, 175, 27), (0, 161, 237), (164, 123, 232)]
INK = (40, 40, 40)
MUTED = (120, 120, 120)
GOLD = (0, 200, 255)
FONTS = [
    "/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc",
    "C:/Windows/Fonts/malgun.ttf",
    "/System/Library/Fonts/AppleSDGothicNeo.ttc",
]


class Text:
    """한글이 되면 FreeType, 안 되면 Hershey(영문)로 쓴다."""

    def __init__(self):
        self.ft = None
        for path in FONTS:
            if Path(path).exists() and hasattr(cv2, "freetype"):
                self.ft = cv2.freetype.createFreeType2()
                self.ft.loadFontData(path, 0)
                break

    def __call__(self, img, text, org, size, color, ascii_text=None, outline=True):
        x, y = map(int, org)
        if self.ft is not None:
            if outline:
                self.ft.putText(img, text, (x, y), size, (255, 255, 255), 3, cv2.LINE_AA, True)
            self.ft.putText(img, text, (x, y), size, color, -1, cv2.LINE_AA, True)
        else:
            s = ascii_text or text
            scale = size / 30
            if outline:
                cv2.putText(img, s, (x, y), cv2.FONT_HERSHEY_SIMPLEX, scale, (255, 255, 255), 4, cv2.LINE_AA)
            cv2.putText(img, s, (x, y), cv2.FONT_HERSHEY_SIMPLEX, scale, color, 1, cv2.LINE_AA)


def run_tracker(source, crop, fps):
    tracker = S.ShuffleTracker(fps)
    frames, answer = [], None
    stream = S.read_frames(source, fps)
    try:
        for t, im in stream:
            g = S.crop_game(im, crop)
            frames.append((t, g))
            answer = tracker.push(g, t)
            if answer is not None:
                break
        # 답이 나온 뒤 1초를 더 보여 준다(추적에는 쓰지 않는다)
        for t, im in stream:
            if t > frames[-1][0] + 1.0:
                break
            frames.append((t, S.crop_game(im, crop)))
    finally:
        stream.close()
    return tracker, frames, answer


def character_tracks(tracker, n):
    """프레임마다 다섯 캐릭터(시작 슬롯 0..4)의 위치와 표시 종류.

    교환이 없으면 지금 슬롯에 앉아 있고, 교환 중에는 그 다리의 관측(또는 예측) 위치를 따른다."""
    slots = tracker.slots.astype(float)
    who = list(range(5))  # slot -> character
    pos = np.repeat(slots[who][None], n, axis=0)
    kind = np.full((n, 5), "seat", dtype=object)
    legs = []  # (character, lo, hi, src, dst, path)
    pairs = sorted(tracker.pairs, key=lambda p: (p["event"]["start_frame"], p["event"]["end_frame"]))
    for p in pairs:
        (a, a_lo, a_hi), (b, b_lo, b_hi) = p["spans"]
        ca, cb = who[a.slot], who[b.slot]
        legs.append((ca, a_lo, b_hi, a.slot, b.slot, p["paths"][0]))
        legs.append((cb, b_lo, a_hi, b.slot, a.slot, p["paths"][1]))
        who[a.slot], who[b.slot] = cb, ca
    for c, lo, hi, src, dst, path in sorted(legs, key=lambda leg: leg[1]):
        pos[lo:, c] = slots[dst]
        kind[lo:, c] = "seat"
        known = {f: (x, y, k) for f, x, y, k in path}
        for f in range(lo, min(hi, n - 1) + 1):
            if f in known:
                x, y, k = known[f]
                pos[f, c] = (x, y)
                kind[f, c] = "moving" if k == "observed" else ("predicted" if k == "predicted" else "seat")
            else:
                u = (f - lo) / max(1, hi - lo)
                pos[f, c] = slots[src] + u * (slots[dst] - slots[src])
                kind[f, c] = "predicted"
    return pos, kind


def draw_video(tracker, frames, answer, out, text):
    n = len(frames)
    first = min(tracker.times) if tracker.times else 0  # 슬롯을 처음 안 프레임
    pos, kind = character_tracks(tracker, n)
    target = tracker.target
    scale = 2
    h, w = frames[0][1].shape[:2]
    header, footer = 70, 44
    W, H = w * scale, h * scale + header + footer
    fps = (n - 1) / max(1e-6, frames[-1][0] - frames[0][0])
    vw = cv2.VideoWriter(str(out / "tracked.mp4"), cv2.VideoWriter_fourcc(*"mp4v"), fps, (W, H))
    done_frame = tracker.frame
    trail = []
    for f, (t, im) in enumerate(frames):
        canvas = np.full((H, W, 3), 255, np.uint8)
        big = cv2.resize(im, (w * scale, h * scale), interpolation=cv2.INTER_LINEAR)
        big = cv2.addWeighted(big, 0.75, np.full_like(big, 255), 0.25, 0)
        canvas[header : header + h * scale] = big
        off = np.array([0, header])
        # 슬롯 번호
        if tracker.slots is not None:
            for i, (x, y) in enumerate(tracker.slots):
                cx = int(x * scale)
                cv2.line(canvas, (cx, H - footer), (cx, H - footer + 8), MUTED, 2)
                text(canvas, f"{i + 1}", (cx - 6, H - 8), 24, INK, outline=False)
        tracking = tracker.slots is not None and f >= first
        if tracking:
            p = pos[f] * scale + off
            if target is not None:
                trail.append(tuple(np.int32(p[target])))
                trail = trail[-int(fps * 1.6) :]
                for i in range(1, len(trail)):
                    cv2.line(canvas, trail[i - 1], trail[i], GOLD, 3, cv2.LINE_AA)
            for c in range(5):
                q = tuple(np.int32(p[c]))
                r = 13 if c != target else 17
                if kind[f, c] == "predicted":  # 가려져 보이지 않는 동안은 예측(속이 빈 점선 원)
                    for a0 in range(0, 360, 40):
                        cv2.ellipse(canvas, q, (r, r), 0, a0, a0 + 22, CHAR_BGR[c], 3, cv2.LINE_AA)
                else:
                    cv2.circle(canvas, q, r, (255, 255, 255), -1, cv2.LINE_AA)
                    cv2.circle(canvas, q, r, CHAR_BGR[c], 4, cv2.LINE_AA)
                if c == target:
                    cv2.circle(canvas, q, r + 6, GOLD, 3, cv2.LINE_AA)
                text(canvas, str(c + 1), (q[0] - 6, q[1] + 8), 22, INK, outline=False)
        # 머리말
        state = "메달 확인 중" if not tracking else "추적 중"
        active = [
            "↔".join(map(str, e["slots"]))
            for e in tracker.events
            if e["start_frame"] <= f <= e["end_frame"]
        ]
        text(canvas, f"t={t - frames[0][0]:5.2f}s  {state}", (12, 30), 24, INK, f"t={t - frames[0][0]:5.2f}s")
        if tracking:
            here = int(np.argmin(np.abs(tracker.slots[:, 0] - pos[f, target, 0]))) + 1
            msg = f"메달 캐릭터(시작 {target + 1}번) → 지금 {here}번 근처"
            text(canvas, msg, (12, 60), 22, INK, f"medal char (start {target + 1}) near slot {here}")
            if active:
                text(canvas, "교환 " + ", ".join(active), (W - 260, 30), 22, INK, "swap " + ", ".join(active))
        if answer is not None and f >= done_frame:
            cv2.rectangle(canvas, (W - 250, 38), (W - 10, 66), GOLD, -1)
            text(canvas, f"정답: {answer}번", (W - 235, 62), 24, INK, f"ANSWER: {answer}", outline=False)
        vw.write(canvas)
    vw.release()


def draw_summary(tracker, frames, answer, out, text, truth=None):
    """시간(가로) × 슬롯(세로) 땋은 그림. 굵은 금색 테두리 선이 메달 캐릭터다."""
    n = len(frames)
    first = min(tracker.times)
    t0 = frames[first][0]
    t1 = frames[-1][0]
    W, H = 1400, 600
    left, right, top, lane = 110, 140, 90, 80
    img = np.full((H, W, 3), 255, np.uint8)
    who = list(range(5))
    lanes = {}
    for c in range(5):
        lanes[c] = [(t0, c)]
    pairs = sorted(tracker.pairs, key=lambda p: (p["event"]["start_frame"], p["event"]["end_frame"]))
    for p in pairs:
        (a, a_lo, a_hi), (b, b_lo, b_hi) = p["spans"]
        ca, cb = who[a.slot], who[b.slot]
        lanes[ca] += [(frames[a_lo][0], a.slot), (frames[min(b_hi, n - 1)][0], b.slot)]
        lanes[cb] += [(frames[b_lo][0], b.slot), (frames[min(a_hi, n - 1)][0], a.slot)]
        who[a.slot], who[b.slot] = cb, ca

    def X(t):
        return int(left + (t - t0) / max(1e-6, t1 - t0) * (W - left - right))

    def Y(s):
        return int(top + s * lane)

    # 격자: 슬롯 가로선과 1초 눈금
    for s in range(5):
        cv2.line(img, (left, Y(s)), (W - right, Y(s)), (232, 232, 232), 1)
        text(img, f"슬롯 {s + 1}", (18, Y(s) + 8), 22, INK, f"slot {s + 1}", outline=False)
    for sec in range(int(np.ceil(t0 - frames[0][0])), int(t1 - frames[0][0]) + 1):
        x = X(frames[0][0] + sec)
        cv2.line(img, (x, top + 4 * lane + 18), (x, top + 4 * lane + 24), MUTED, 1)
        text(img, f"{sec}s", (x - 10, top + 4 * lane + 46), 18, MUTED, outline=False)
    for c in sorted(range(5), key=lambda c: c == tracker.target):
        pts = [(X(t), Y(s)) for t, s in sorted(lanes[c])] + [(X(t1), Y(sorted(lanes[c])[-1][1]))]
        thick = 2
        if c == tracker.target:
            cv2.polylines(img, [np.int32(pts)], False, GOLD, 9, cv2.LINE_AA)
        cv2.polylines(img, [np.int32(pts)], False, CHAR_BGR[c], thick + (2 if c == tracker.target else 0), cv2.LINE_AA)
        end = pts[-1]
        label = f"시작 {c + 1}번" + (" (메달)" if c == tracker.target else "")
        text(img, label, (end[0] + 10, end[1] + 7), 20, INK, f"start {c + 1}" + (" MEDAL" if c == tracker.target else ""), outline=False)
    title = f"정답: {answer}번   (메달 시작 {tracker.target + 1}번, 교환 {len(tracker.events)}회"
    title += ", 불확실 없음)" if not tracker.fallback else f", 미해결 {len(tracker.unresolved)}건)"
    if truth is not None:
        title += f"   실제 정답 {truth}번 → {'일치' if truth == answer else '불일치'}"
    text(img, title, (left, 42), 28, INK, f"ANSWER {answer} (start {tracker.target + 1})", outline=False)
    swaps = [
        f"{e['start_s'] - frames[0][0]:.1f}s {e['slots'][0]}↔{e['slots'][1]}"
        for e in sorted(tracker.events, key=lambda e: e["start_frame"])
    ]
    text(img, "교환(출발 시각, 슬롯):", (left, top + 4 * lane + 84), 18, INK, "swaps:", outline=False)
    for i in range(0, len(swaps), 9):
        line = "    ".join(swaps[i : i + 9])
        text(img, line, (left, top + 4 * lane + 112 + 26 * (i // 9)), 18, MUTED, outline=False)
    cv2.imwrite(str(out / "summary.png"), img)


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--source", required=True)
    p.add_argument("--crop", nargs=4, type=int, metavar=("X", "Y", "W", "H"))
    p.add_argument("--fps", type=float, default=20.0)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--truth", type=int, help="채점용 실제 정답(그림에 일치 여부만 표시, 추론에는 쓰지 않음)")
    a = p.parse_args()
    a.out.mkdir(parents=True, exist_ok=True)
    tracker, frames, answer = run_tracker(a.source, a.crop, a.fps)
    if tracker.slots is None:
        raise SystemExit("메달을 찾지 못했다(크롭을 확인)")
    text = Text()
    draw_video(tracker, frames, answer, a.out, text)
    draw_summary(tracker, frames, answer, a.out, text, a.truth)
    report = {
        "answer": answer,
        "start_slot": tracker.target + 1,
        "confident": not tracker.fallback,
        "events": sorted(tracker.events, key=lambda e: e["start_frame"]),
        "unresolved": tracker.unresolved,
    }
    (a.out / "report.json").write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf8")
    print(answer)


if __name__ == "__main__":
    main()
