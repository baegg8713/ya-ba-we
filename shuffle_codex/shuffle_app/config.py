"""추적기 설정.

시간 값은 모두 초 단위로 두고 fps 로 프레임 수를 계산한다(게임 단계의 길이는 설정이 아니라
관측으로 정한다). 공간 값은 모두 슬롯 간격 P 의 배수로 둔다(입력 해상도와 무관하게 하기 위해).
"""
from dataclasses import dataclass, field


@dataclass
class Config:
    fps: float = 20.0

    # 작업 해상도: 슬롯 간격이 이 픽셀 수가 되도록 축소한다(확대는 하지 않는다).
    work_spacing: float = 48.0

    # 메달(금색) 검출. OpenCV HSV(H 0~180).
    medal_hue: tuple = (8, 40)
    medal_sat_min: int = 90
    medal_val_min: int = 110
    medal_char_dist: float = 70.0       # 캐릭터 색과 이 거리(BGR) 안이면 메달이 아니다
    medal_min_frac: float = 0.0004      # 프레임 면적 대비 최소 금색 픽셀 비율
    medal_on_sec: float = 0.15          # 이만큼 연속으로 보여야 메달로 인정
    medal_off_sec: float = 0.15         # 이만큼 연속으로 없어야 사라진 것으로 인정

    # 단계 판정
    still_sec: float = 1.0              # 5캐릭터가 모두 슬롯에 이만큼 멈춰 있으면 종료
    motion_confirm_sec: float = 0.1     # 슬롯이 비는 상태가 이만큼 이어지면 이동 시작
    pre_roll_sec: float = 0.25          # 이동 시작 판정 이전에 포함할 프레임

    # 불투명도: 배경→캐릭터 색 방향의 투영. 반투명 잔상을 빼기 위해 lo~hi 사이를 0~1 로 편다.
    alpha_lo: float = 0.45
    alpha_hi: float = 0.75

    # 템플릿 증거: coverage - spill_weight * spill
    spill_weight: float = 1.0
    scales: tuple = (0.6, 0.7, 0.8, 0.9, 1.0, 1.12, 1.25, 1.4, 1.6)
    nms_radius: float = 0.3             # ×P, 부드러운 비최대 억제 반경
    nms_beta: float = 2.0
    tol_radius: float = 0.07            # ×P, 궤도 모델 오차 허용(최대 필터 반경)

    # 이동 후보
    min_move_frames: int = 2
    max_move_sec: float = 1.5
    height_max: float = 2.2             # ×P
    height_min: float = 0.42            # 생성 하한 0.5P에서 영상 보정 오차 허용
    height_step: float = 0.06           # ×P
    shapes: tuple = ("parabola",)
    near_slot_radius: float = 0.2       # ×P, 슬롯 근처 내부 점은 정지 캐릭터와 구분이 안 되므로
    near_slot_weight: float = 0.6       #     가중치를 낮춘다
    tau: float = 0.35                   # 증거 기준선(이보다 낮으면 음수 기여)
    move_cost: float = 0.5              # 이동 하나당 비용(작은 이동 여러 개로 설명하는 것을 막는다)
    keep_min: float = -0.4              # 이 점수 미만의 후보는 버린다
    occ_thresh: float = 0.5             # 슬롯 점유 판정

    # 신뢰도(대안 해) 검사: 정답 경로의 이동을 하나씩 금지하고 다시 푼다
    alt_checks: int = 0                 # 0 이면 하지 않는다(실시간 기본값)
    uncertain_margin: float = 1.5

    def frames(self, sec: float) -> int:
        return max(1, round(sec * self.fps))
