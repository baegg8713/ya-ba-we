"""검증 모드: 영상을 끝까지 처리한 뒤 정답 캐릭터의 궤도를 영상 위에 그려 저장한다.

- 지나온 궤도: 라운드 시작부터 현재까지(실선, 오래된 부분은 옅게)
- 예측 궤도: 지금 진행 중인 이동의 남은 부분(점선) — 라운드 전체를 푼 결과(사후 적합)다
- 다른 4캐릭터: 회색 점과 시작 슬롯 번호
- 상태(IDLE/MEDAL/READY/MOVING), 슬롯 번호 1~5, 결과(정답, 대안, truth 가 있으면 정오)
"""
import json
from pathlib import Path

import cv2
import numpy as np

from .config import Config
from .realtime import RealtimeSolver

TARGET = (0, 0, 255)
PRED = (255, 120, 0)
OTHER = (150, 150, 150)
STATE_COLOR = {"IDLE": (128, 128, 128), "MEDAL": (0, 170, 255), "READY": (0, 200, 0),
               "MOVING": (255, 80, 0)}


def _dashed(img, pts, color, th):
    pts = np.asarray(pts)
    for i in range(0, len(pts) - 1, 2):
        cv2.line(img, tuple(np.int32(pts[i])), tuple(np.int32(pts[i + 1])), color, th, cv2.LINE_AA)


def _text(img, s, org, scale, color, th=1):
    cv2.putText(img, s, org, cv2.FONT_HERSHEY_SIMPLEX, scale, (255, 255, 255), th + 3, cv2.LINE_AA)
    cv2.putText(img, s, org, cv2.FONT_HERSHEY_SIMPLEX, scale, color, th, cv2.LINE_AA)


def verify(video, out_video, cfg: Config = None, truth=None, scale=1.0, show=False):
    cfg = cfg or Config(alt_checks=8)
    cap = cv2.VideoCapture(str(video))
    fps = cap.get(cv2.CAP_PROP_FPS) or cfg.fps
    solver = RealtimeSolver(cfg)
    while True:
        ok, im = cap.read()
        if not ok:
            break
        solver.push(im)
    solver.finish()
    cap.release()
    states = dict(solver.log)
    results = solver.results
    truth = json.loads(Path(truth).read_text()) if truth else None

    cap = cv2.VideoCapture(str(video))
    writer = None
    n = 0
    hold = int(round(2 * fps))
    while True:
        ok, im = cap.read()
        if not ok:
            break
        if scale != 1.0:
            im = cv2.resize(im, None, fx=scale, fy=scale, interpolation=cv2.INTER_LINEAR)
        H, W = im.shape[:2]
        th = max(1, round(W / 400))
        fs = W / 900
        st = states.get(n, "IDLE")
        rnd = next((r for r in results if n <= r.decided_at + hold), None)
        if rnd is not None and n < rnd.frame_start:
            if st in ("MEDAL", "READY"):      # 섞기 전: 보정한 슬롯과 메달 캐릭터 표시
                for i, (x, y) in enumerate(rnd.slots * scale):
                    c = TARGET if i == rnd.start_slot - 1 else (0, 160, 0)
                    cv2.circle(im, (int(x), int(y)), max(6, th * 6) if c == TARGET else max(3, th * 3), c, th + 1, cv2.LINE_AA)
                x, y = rnd.slots[rnd.start_slot - 1] * scale
                _text(im, f"TARGET {rnd.start_slot}", (int(x) - 40, int(y) + int(60 * fs * 1.5)), fs * 1.2, TARGET, th)
            rnd = None
        if rnd is not None:
            for i, (x, y) in enumerate(rnd.slots * scale):
                cv2.circle(im, (int(x), int(y)), max(3, th * 3), (0, 160, 0), th, cv2.LINE_AA)
                _text(im, str(i + 1), (int(x) - 6, int(y + 0.9 * (rnd.slots[1, 0] - rnd.slots[0, 0]) * scale)),
                      fs * 1.2, (0, 140, 0), th)
            k = rnd.start_slot - 1
            t = min(n - rnd.frame_start, len(rnd.track) - 1)
            if t >= 0:
                tr = rnd.track * scale
                for i in range(5):
                    if i != k:
                        p = tr[t, i]
                        cv2.circle(im, (int(p[0]), int(p[1])), max(3, th * 3), OTHER, -1, cv2.LINE_AA)
                keep = int(fps * 3)                 # 최근 3초만 그린다
                j0 = max(0, t - keep)
                past = tr[: t + 1, k]
                for j in range(j0 + 1, len(past)):
                    a = max(0.0, 1 - (t - j) / keep)
                    c = tuple(int(255 - (255 - v) * a) for v in TARGET)
                    cv2.line(im, tuple(np.int32(past[j - 1])), tuple(np.int32(past[j])), c, th + 1, cv2.LINE_AA)
                mv = rnd.moving[t][k]
                if mv is not None:
                    _dashed(im, mv * scale, PRED, th + 1)
                    cv2.circle(im, tuple(np.int32(mv[-1] * scale)), max(4, th * 4), PRED, th, cv2.LINE_AA)
                p = tr[t, k]
                cv2.circle(im, (int(p[0]), int(p[1])), max(6, th * 6), TARGET, th + 1, cv2.LINE_AA)
            if n >= rnd.decided_at:
                s = f"ANSWER {rnd.answer}"
                if truth is not None:
                    ok_ = rnd.answer == truth["answer"] + 1
                    s += f"  truth {truth['answer'] + 1} " + ("OK" if ok_ else "WRONG")
                _text(im, s, (10, H - 20), fs * 1.6, (0, 0, 200), th + 1)
                if rnd.alternatives:
                    _text(im, "alt " + str(rnd.alternatives), (10, H - 50), fs, (60, 60, 60), th)
        _text(im, f"{n:5d} {st}", (10, int(30 * fs * 1.5)), fs * 1.2, STATE_COLOR.get(st, (0, 0, 0)), th)
        if writer is None:
            writer = cv2.VideoWriter(str(out_video), cv2.VideoWriter_fourcc(*"mp4v"), fps, (W, H))
        writer.write(im)
        if show:
            cv2.imshow("verify", im)
            if cv2.waitKey(max(1, int(1000 / fps))) & 0xFF in (27, ord("q")):
                show = False
                cv2.destroyAllWindows()
        n += 1
    cap.release()
    if writer is not None:
        writer.release()
    return solver
