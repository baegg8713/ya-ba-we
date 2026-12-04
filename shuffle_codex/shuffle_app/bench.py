"""합성 영상 여러 개로 정확도를 잰다. truth 는 채점에만 쓴다(추론 코드는 읽지 않는다).

    python -m shuffle_app.bench --seeds 0-99 --out bench_out --jobs 8
"""
import argparse
import json
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import cv2
import numpy as np

from .config import Config
from .realtime import RealtimeSolver
from .sim import generate


def run_video(path, cfg):
    r = RealtimeSolver(cfg)
    cap = cv2.VideoCapture(str(path))
    ts = []
    while True:
        ok, im = cap.read()
        if not ok:
            break
        t = time.perf_counter()
        r.push(im)
        ts.append(time.perf_counter() - t)
    r.finish()
    return r, np.array(ts) * 1000




def one(args):
    seed, out, kw, cfgkw = args
    d = Path(out) / f"{seed:04d}"
    if not (d / "truth.json").exists():
        generate(d, seed, **kw)
    truth = json.loads((d / "truth.json").read_text())
    r, ts = run_video(d / "game.mp4", Config(**cfgkw))
    res = r.results[0] if r.results else None
    row = dict(seed=seed, truth=truth["answer"] + 1, target=truth["target"] + 1,
               moves=truth["individual_moves"],
               pred=res.answer if res else None, start=res.start_slot if res else None,
               found_moves=res.total_moves if res else None,
               uncertain=res.uncertain if res else None,
               alternatives=res.alternatives if res else None,
               solve_ms=round(res.solve_ms) if res else None,
               frame_ms_mean=round(float(ts.mean()), 1), frame_ms_p95=round(float(np.percentile(ts, 95)), 1),
               rounds=len(r.results),
               end_frame=res.frame_end if res else None, true_end=truth["move_end"])
    row["correct"] = row["pred"] == row["truth"]
    row["first_err_frame"] = None
    # 정답 캐릭터 경로의 첫 오류 프레임(진단용)
    if res is not None:
        pos = np.zeros((truth["frames"], 2))
        sl = np.array(truth["slots"])
        cur = sl[truth["target"]].copy()
        from .motion import arc_points
        pos[:] = cur
        for e in sorted(truth["events"], key=lambda e: e["start"]):
            if e["id"] != truth["target"]:
                continue
            for t in range(e["start"], truth["frames"]):
                u = min(1, (t - e["start"]) / (e["end"] - e["start"]))
                pos[t] = arc_points(sl[e["src"]], sl[e["dst"]], e["height"], e["shape"], u)
        tr = res.track[:, res.start_slot - 1]
        err = None
        for i in range(len(tr)):
            fno = res.frame_start + i
            if fno < len(pos) and np.hypot(*(tr[i] - pos[fno])) > 0.25 * truth["spacing"]:
                err = fno
                break
        row["first_err_frame"] = err
    return row


def parse_seeds(s):
    out = []
    for part in s.split(","):
        if "-" in part:
            a, b = map(int, part.split("-"))
            out += list(range(a, b + 1))
        else:
            out.append(int(part))
    return out


def main(argv=None):
    p = argparse.ArgumentParser()
    p.add_argument("--seeds", default="0-19")
    p.add_argument("--out", default="bench_out")
    p.add_argument("--jobs", type=int, default=4)
    p.add_argument("--shapes", default="parabola,ellipse")
    p.add_argument("--size", default="500x450")
    p.add_argument("--cfg", default="{}", help='Config 덮어쓰기 JSON, 예: {"tau":0.3}')
    p.add_argument("--report", default=None)
    a = p.parse_args(argv)
    W, H = map(int, a.size.lower().split("x"))
    kw = dict(size=(W, H), shapes=tuple(a.shapes.split(",")))
    cfgkw = json.loads(a.cfg)
    seeds = parse_seeds(a.seeds)
    rows = []
    t0 = time.time()
    with ProcessPoolExecutor(a.jobs) as ex:
        for row in ex.map(one, [(s, a.out, kw, cfgkw) for s in seeds]):
            rows.append(row)
            print(json.dumps({k: row[k] for k in ("seed", "truth", "pred", "correct", "moves", "found_moves",
                                                    "first_err_frame", "uncertain", "frame_ms_mean")}), flush=True)
    n = len(rows)
    acc = sum(r["correct"] for r in rows)
    summ = dict(n=n, correct=acc, accuracy=round(acc / max(n, 1), 3),
                no_answer=sum(r["pred"] is None for r in rows),
                uncertain=sum(bool(r["uncertain"]) for r in rows),
                wrong_and_flagged=sum(bool(r["uncertain"]) and not r["correct"] for r in rows),
                frame_ms_mean=round(float(np.mean([r["frame_ms_mean"] for r in rows])), 1),
                frame_ms_p95=round(float(np.mean([r["frame_ms_p95"] for r in rows])), 1),
                solve_ms_mean=round(float(np.mean([r["solve_ms"] or 0 for r in rows]))),
                wall_sec=round(time.time() - t0, 1), cfg=cfgkw, gen=dict(size=a.size, shapes=a.shapes))
    print(json.dumps(summ))
    if a.report:
        Path(a.report).write_text(json.dumps(dict(summary=summ, rows=rows), indent=1))


if __name__ == "__main__":
    main()
