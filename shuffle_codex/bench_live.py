"""shuffle_live.ShuffleTracker 채점기. 실캡처 2개 + realsim 합성 게임을 스트림처럼 한 프레임씩 넣는다.

python bench_live.py                         # 실캡처 2개
python bench_live.py --sim 40 --mode real    # 합성 40게임(없으면 sim_bench/ 에 생성)
python bench_live.py --sim 40 --mode general

추론은 프레임과 전송 시각만 쓴다. truth.json 은 채점에만 읽는다.
"""

import argparse
import json
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import shuffle_live as S

HERE = Path(__file__).parent
REAL = {  # AGENTS.md 의 정답(시작 슬롯, 최종 슬롯)
    "rejection_1796647975679074952": (2, 5),
    "rejection_1796668674573310951": (2, 5),
}
REAL_CROP = (430, 218, 418, 327)
SIM_CROP = (0, 0, 418, 327)


def run(job):
    path, crop, start, answer = job
    if start is None:  # 합성 게임: 없으면 이 작업자에서 만든다
        import realsim

        if not (path / "truth.json").exists():
            realsim.generate(path, int(path.name), path.parent.name)
        t = json.loads((path / "truth.json").read_text(encoding="utf8"))
        start, answer = t["start_slot"], t["answer"]
    tracker = S.ShuffleTracker(fps=20)
    result = None
    for t, im in S.read_frames(str(path), 20):
        result = tracker.push(S.crop_game(im, crop), t)
        if result is not None:
            break
    return {
        "game": str(path),
        "ok": result == answer,
        "start_ok": tracker.target is not None and tracker.target + 1 == start,
        "answer": result,
        "truth": answer,
        "confident": not tracker.fallback,
        "events": len(tracker.events),
        "unresolved": len(tracker.unresolved),
        "min_margin": min(tracker.margins, default=9),
    }


def sim_jobs(n, mode, root, first=1):
    return [(root / mode / f"{seed:04d}", SIM_CROP, None, None) for seed in range(first, first + n)]


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--sim", type=int, default=0, help="합성 게임 수(0 이면 실캡처만)")
    p.add_argument("--mode", choices=("real", "general", "real_lowfps", "general_lowfps"), default="real")
    p.add_argument("--first", type=int, default=1, help="첫 seed")
    p.add_argument("--root", type=Path, default=HERE / "sim_bench")
    p.add_argument("--workers", type=int, default=8)
    a = p.parse_args()
    if a.sim:
        jobs = sim_jobs(a.sim, a.mode, a.root, a.first)
    else:
        jobs = [(HERE / k, REAL_CROP, *v) for k, v in REAL.items()]
    with ProcessPoolExecutor(a.workers) as ex:
        rows = list(ex.map(run, jobs))
    for r in rows:
        flag = "OK " if r["ok"] else "BAD"
        print(f"{flag} {Path(r['game']).name:32s} answer={r['answer']} truth={r['truth']} "
              f"start_ok={r['start_ok']} confident={r['confident']} events={r['events']} "
              f"unresolved={r['unresolved']} min_margin={r['min_margin']}")
    ok = sum(r["ok"] for r in rows)
    print(f"accuracy {ok}/{len(rows)} = {ok / len(rows):.1%}")
    return 0 if ok == len(rows) else 1


if __name__ == "__main__":
    sys.exit(main())
