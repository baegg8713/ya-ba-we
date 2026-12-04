"""야바위(5캐릭터 섞기) 추적기.

    from shuffle_app import RealtimeSolver
    solver = RealtimeSolver()
    for frame in frames:              # BGR numpy 배열, 20fps
        r = solver.push(frame)
        if r is not None:
            print(r.answer)           # 1~5 (왼쪽부터)
"""
from .config import Config
from .realtime import RealtimeSolver, RoundResult

__all__ = ["Config", "RealtimeSolver", "RoundResult"]
