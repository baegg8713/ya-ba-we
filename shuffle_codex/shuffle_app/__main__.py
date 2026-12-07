"""야바위 추적 앱.

  검증 모드(영상 → 궤도 오버레이 영상 + JSON):
    python -m shuffle_app verify game.mp4 --out overlay.mp4 [--truth truth.json] [--show]

  실사용 모드(프레임을 순서대로 넣으면 게임이 끝날 때 정답만 출력):
    python -m shuffle_app live --source game.mp4        # 영상 파일
    python -m shuffle_app live --source frames_dir      # 이미지 폴더(파일 이름 순)
    python -m shuffle_app live --source 0               # 카메라/캡처 장치 번호
  코드에서 직접 쓰려면 shuffle_app.RealtimeSolver().push(frame) (README 참고).

  합성 영상 / 벤치마크:
    python -m shuffle_app sim --out sim_out --seed 1
    python -m shuffle_app bench --seeds 1000-1099 --jobs 8
"""
import argparse
import json
import sys
import time
from pathlib import Path

import cv2
import numpy as np

from .config import Config
from .realtime import RealtimeSolver

IMG_EXT = {".png", ".jpg", ".jpeg", ".bmp", ".webp"}


def frames_from(source):
    """영상 파일·이미지 폴더·장치 번호에서 BGR 프레임을 차례로 낸다."""
    p = Path(source)
    if p.is_dir():
        for f in sorted(x for x in p.iterdir() if x.suffix.lower() in IMG_EXT):
            im = cv2.imread(str(f))
            if im is not None:
                yield im
        return
    cap = cv2.VideoCapture(int(source) if str(source).isdigit() else str(source))
    if not cap.isOpened():
        raise SystemExit(f"cannot open source: {source}")
    try:
        while True:
            ok, im = cap.read()
            if not ok:
                break
            yield im
    finally:
        cap.release()


def result_json(r):
    return dict(answer=r.answer, start_slot=r.start_slot, frame_start=r.frame_start, frame_end=r.frame_end,
                decided_at=r.decided_at, solve_ms=round(r.solve_ms, 1), target_moves=r.moves,
                total_moves=r.total_moves, uncertain=r.uncertain, alternatives=r.alternatives,
                slots=np.round(r.slots, 1).tolist(), events=r.events)


def phases(log):
    """프레임별 상태 → 상태가 바뀐 프레임 목록."""
    out, prev = [], None
    for f, s in log:
        if s != prev:
            out.append(dict(frame=f, state=s))
            prev = s
    return out


def cmd_verify(a, cfg):
    from .overlay import verify
    out = a.out or str(Path(a.video).with_suffix("")) + "_overlay.mp4"
    t0 = time.time()
    solver = verify(a.video, out, cfg, truth=a.truth, scale=a.scale, show=a.show)
    rep = dict(video=str(a.video), overlay=out, fps=cfg.fps, phases=phases(solver.log),
               rounds=[result_json(r) for r in solver.results], wall_sec=round(time.time() - t0, 2))
    if a.truth:
        t = json.loads(Path(a.truth).read_text())
        rep["truth_answer"] = t["answer"] + 1
        rep["correct"] = bool(solver.results) and solver.results[0].answer == t["answer"] + 1
    js = a.json or str(Path(out).with_suffix(".json"))
    Path(js).write_text(json.dumps(rep, indent=1, ensure_ascii=False))
    for r in solver.results:
        print(f"ANSWER {r.answer}  (start {r.start_slot}, frames {r.frame_start}-{r.frame_end}, "
              f"target moves {r.moves}, alternatives {r.alternatives or '-'}{', UNCERTAIN' if r.uncertain else ''})")
    if not solver.results:
        print("no completed round found")
    if "correct" in rep:
        print(f"truth {rep['truth_answer']} -> {'OK' if rep['correct'] else 'WRONG'}")
    print(f"overlay: {out}\njson: {js}")


def cmd_live(a, cfg):
    solver = RealtimeSolver(cfg)
    period = 1.0 / cfg.fps
    ts = []
    t_next = time.perf_counter()
    prev = None
    for im in frames_from(a.source):
        if a.realtime:          # 파일 입력을 실제 fps 속도로 흉내 낸다
            t_next += period
            time.sleep(max(0.0, t_next - time.perf_counter()))
        t = time.perf_counter()
        r = solver.push(im)
        ts.append((time.perf_counter() - t) * 1000)
        if a.verbose and solver.state != prev:
            print(f"[{solver.frame_no}] {solver.state}", flush=True)
            prev = solver.state
        if r is not None:
            emit(r, a)
    r = solver.finish()
    if r is not None:
        emit(r, a, eos=True)
    if a.verbose and ts:
        ts = np.array(ts)
        print(f"frames {len(ts)}, per-frame ms mean {ts.mean():.1f} p95 {np.percentile(ts, 95):.1f} max {ts.max():.1f}")


def emit(r, a, eos=False):
    if a.json:
        print(json.dumps(dict(result_json(r), end_of_stream=eos), ensure_ascii=False), flush=True)
    else:
        flag = " UNCERTAIN" if r.uncertain else ""
        print(f"ANSWER {r.answer}{flag}", flush=True)


def main(argv=None):
    p = argparse.ArgumentParser(prog="shuffle_app", description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--fps", type=float, default=20.0)
    p.add_argument("--legacy-motion", action="store_true",
                   help="기존 영상용: 수평에 가까운 이동 및 타원 후보도 탐색")
    p.add_argument("--cfg", default="{}", help='Config 덮어쓰기 JSON, 예: {"still_sec": 1.0}')
    sub = p.add_subparsers(dest="cmd", required=True)
    v = sub.add_parser("verify", help="영상 위에 정답 캐릭터 궤도를 그려 저장")
    v.add_argument("video")
    v.add_argument("--out")
    v.add_argument("--json")
    v.add_argument("--truth", help="(선택) 채점용 truth.json")
    v.add_argument("--scale", type=float, default=1.0, help="출력 영상 배율")
    v.add_argument("--show", action="store_true", help="처리 후 창으로 재생")
    v.add_argument("--alt", type=int, default=8, help="대안 해 검사 횟수(0=끔)")
    lv = sub.add_parser("live", help="프레임을 순서대로 넣고 정답만 출력")
    lv.add_argument("--source", required=True)
    lv.add_argument("--realtime", action="store_true", help="파일 입력을 fps 속도로 재생")
    lv.add_argument("--json", action="store_true")
    lv.add_argument("--alt", type=int, default=0)
    lv.add_argument("-v", "--verbose", action="store_true")
    sub.add_parser("sim", help="합성 영상 생성", add_help=False)
    sub.add_parser("bench", help="합성 영상 벤치마크", add_help=False)

    argv = list(sys.argv[1:] if argv is None else argv)
    if argv and argv[0] in ("sim", "bench"):
        mod = __import__(f"shuffle_app.{argv[0]}", fromlist=["main"])
        return mod.main(argv[1:])
    a = p.parse_args(argv)
    motion = {"height_min": 0.0, "shapes": ("parabola", "ellipse")} if a.legacy_motion else {}
    motion.update(json.loads(a.cfg))
    cfg = Config(fps=a.fps, alt_checks=a.alt, **motion)
    if a.cmd == "verify":
        cmd_verify(a, cfg)
    else:
        cmd_live(a, cfg)


if __name__ == "__main__":
    main()
