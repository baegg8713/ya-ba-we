# 야바위 추적 연구 인수인계

## 실제 게임의 쌍 교환 추적

단일 파일 `shuffle_live.py`는 OpenCV와 NumPy를 사용한다. 캡처를 시작할 때
`tracker = ShuffleTracker(fps=20)`를 한 번 만들고, 프레임마다
`tracker.push(frame, timestamp)`를 호출한다.
입력은 418×317 BGR 프레임이고 선택 인수 `timestamp`는 증가하는 초 단위 시각이다.
추적 중에는 `None`을, 정지 1초 뒤 결과 1~5를 한 번 반환한다(프레임당 약 10ms).

동작 원리:
1. 메달이 붙은 캐릭터와 다섯 슬롯 위치를 메달 프레임에서 찾는다.
2. 슬롯마다 비어 있는 구간(vacancy)을 기록한다. 출발 시각은 캐릭터가 슬롯에 마지막으로
   똑바로 앉아 있던 프레임으로 잡는다.
3. 서로 겹치는 vacancy 묶음이 끝나면, 그 묶음을 가장 잘 설명하는 짝짓기를 고른다.
   짝이 함께 출발했는지, 두 다리가 두 슬롯 사이의 위/아래 포물선을 따르는지를 점수로 보고,
   묶음 전체에서 가장 좋은 조합을 고른다. 1프레임짜리 빈칸(옅은 색, 가림)은 무시한다.
4. 짝이 없는 긴 vacancy는 나중에 다시 본다. 착지하자마자 다시 출발해 두 교환이 한
   vacancy로 붙은 경우는 split, 지나가던 캐릭터가 빈 슬롯을 스쳐 vacancy가 둘로 끊긴
   경우는 merge로 고친다.

답은 항상 최선의 추정이다. 설명되지 않은 vacancy가 남거나, 교환을 하나도 못 봤거나,
1등과 2등 짝짓기의 점수 차(`min_margin`)가 0.2보다 작으면 `fallback: true`(추측)로 표시한다.
예전처럼 기본값 4로 바꾸지 않는다.

```powershell
.\.venv\Scripts\python.exe shuffle_live.py --source rejection_1796647975679074952 --crop 430 218 418 327 --report 결과.json
```

장치 입력은 `--source 0 --fps 20`, Pi 스트림은 `--source -`(크롭된 418×317 BGR raw)로 준다.
프레임 폴더는 `frames.jsonl`의 전송 시각을 쓰고, 목록에는 있지만 파일이 없는 프레임은 끊긴 프레임으로 본다.

### 시각화

```powershell
.\.venv\Scripts\python.exe shuffle_viz.py --source rejection_1796647975679074952 --crop 430 218 418 327 --out viz\rejection_1796647975679074952 --truth 5
```

- `tracked.mp4`: 프레임마다 다섯 캐릭터의 위치에 시작 슬롯 번호를 붙여 보여 준다.
  금색 링과 꼬리는 메달 캐릭터다. 점선 원은 가려져서 예측한 위치다.
  진행 중인 교환과 최종 답도 함께 나온다.
- `summary.png`: 시간-슬롯 땋은 그림이다. 굵은 금색 선이 메달 캐릭터이고, 교환 목록과 답이 들어 있다.
- `--truth`는 그림에 일치 여부만 표시하며 추론에는 쓰지 않는다.

### 검증

```powershell
.\.venv\Scripts\python.exe bench_live.py                          # 실캡처 2개
.\.venv\Scripts\python.exe bench_live.py --sim 300 --workers 8     # 실게임 모사 합성 300게임
.\.venv\Scripts\python.exe bench_live.py --sim 200 --mode general  # 더 가혹한 조건
.\.venv\Scripts\python.exe -m unittest tests.test_shuffle_live_pairs tests.test_shuffle_live_games
```

`realsim.py`는 실캡처에서 잰 특성을 본뜬 합성 게임 생성기다. 쌍 교환만 있고, 교환 하나는
1.3~1.8s, 한쪽은 위·한쪽은 아래 포물선이다. 프레임마다 색이 바뀌고, 원근 때문에 크기가 달라지고,
잔상이 남는다. 13~20fps로 불규칙하게 받고 가끔 끊기며 JPEG로 압축한다. `truth.json`은 채점에만 쓴다.
`general` 모드는 같은 방향 포물선, 짝마다 다른 이동 시간(0.45~2.5s), 동시 출발, 즉시 재출발을 섞는다.
`real_lowfps`·`general_lowfps`는 10~13fps이다. 생성물은 `sim_bench/`(seed별로 다시 만들 수 있음)에 쓴다.

 이 폴더를 열고 AGENTS.md를 읽어 작업하도록 지시하세요.

## 포물선 테스트 영상 (PowerShell)

아래 명령은 seed 2026 영상을 생성하고 추적선을 그린다. `--truth`는 예측 후 채점할 때만 필요하다.

```powershell
.\.venv\Scripts\python.exe game.py --out arc_demo --seed 2026
.\.venv\Scripts\python.exe -m shuffle_app verify arc_demo/game.mp4 --truth arc_demo/truth.json --out arc_demo/tracked.mp4
Start-Process .\arc_demo\tracked.mp4
```

`game.py`는 메달 5초 이후 15초에 걸쳐 기본 26회 교환한다(캐릭터별 이동 합계 52회). 슬롯 간격은 195px이고 위·아래 포물선의 꼭짓점 높이는 98~290px이다. 20 FPS에서 홀수 프레임 간격의 이동은 꼭짓점 양옆을 촬영하므로 관측 높이는 조금 작을 수 있다.

`python -m shuffle_app sim --out arc_sim --seed 1001`은 스크린샷 기반 캐릭터로 비동기 교환·순환 영상을 생성한다. 이 생성기도 기본 궤적은 포물선이며 최소 높이는 슬롯 간격의 절반이다. 그룹 간 출발 간격을 늘려 밀도를 줄였고 개별 이동 수는 seed에 따라 달라진다.

`shuffle_app verify`와 `live`는 화면에서 측정한 슬롯 간격을 기준으로 위·아래 포물선을 탐색한다. 기본 최소 후보 높이는 슬롯 간격의 0.42배이며 이동 횟수는 관측으로 결정한다. 기존 수평·타원 영상을 분석하려면 `python -m shuffle_app --legacy-motion live --source game.mp4`로 실행한다. 출력 슬롯은 왼쪽부터 1~5이다.

## 실행 (Windows CMD / PowerShell)
Python 3.10 이상 권장. Python 및 패키지 버전에 따른 호환성은 별도 확인 필요.

```sh
python -m pip install -r requirements.txt
python game.py --out output --seed 42 --frames
python offline_v1.py game.mp4
python offline_v1.py benchmark/123/game.mp4
python offline_v1.py benchmark/456/game.mp4
python offline_v1.py benchmark/789/game.mp4
```

`--frames`는 PNG도 생성합니다. 영상의 truth.json은 채점 전용입니다. `benchmark.py`는 후속 실험판 offline.py를 사용하며, 실행 시 새 경로(`--out benchmark_new`)를 지정하여 기존 파일을 보호하세요. 이전 검증 버전은 offline_v1.py입니다.

```sh
python benchmark.py --seeds 123 456 789 --out benchmark_new
```

