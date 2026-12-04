"""슬롯 사이 이동 궤도 모델.

u∈[0,1] 에서 x 진행률 g(u) 와 높이 형태 k(u) 를 준다. 높이 h>0 은 화면 위쪽이다.
"""
import numpy as np


def shape_funcs(shape: str, u):
    u = np.asarray(u, dtype=np.float64)
    if shape == "parabola":      # x 등속, y 포물선
        return u, 4 * u * (1 - u)
    if shape == "ellipse":       # 반원/반타원, 각속도 등속
        return (1 - np.cos(np.pi * u)) / 2, np.sin(np.pi * u)
    if shape == "ease":          # x 가감속, y 포물선(시뮬레이터의 모델 불일치 시험용)
        return u * u * (3 - 2 * u), 4 * u * (1 - u)
    raise ValueError(shape)


def arc_points(p0, p1, h, shape, u):
    g, k = shape_funcs(shape, u)
    x = p0[0] + (p1[0] - p0[0]) * g
    y = p0[1] + (p1[1] - p0[1]) * g - h * k
    return np.stack([x, y], axis=-1)
