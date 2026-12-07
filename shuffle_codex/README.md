# 야바위 추적 연구 인수인계

## 실제 게임의 쌍 교환 추적

단일 파일 `shuffle_live.py`는 OpenCV와 NumPy를 사용한다. 캡처를 시작할 때
`tracker = ShuffleTracker(fps=20)`를 한 번 만들고, 프레임마다
`tracker.push(frame, timestamp)`를 호출한다.
입력은 418×317 BGR 프레임이고 선택 인수 `timestamp`는 증가하는 초 단위 시각이다.
메달이 사라진 후 빈 슬롯을 따로 추적하고, 두 슬롯 사이의 왕복 궤적과 복귀를
확인해 교환을 확정한다. 정지 1초 후 결과 1~5를 한 번 반환한다. 추적 중에는
`None`을 반환한다. 해결되지 않은 이동이 있으면 기본값 4를 쓰며, 보고서에
`fallback`으로 표시한다.

```powershell
.\.venv\Scripts\python.exe shuffle_live.py --source rejection_1796647975679074952 --crop 430 218 418 327
```

장치 입력은 `--source 0 --fps 20`으로 지정한다. 프레임 폴더의 `frames.jsonl`에서는
파일명과 촬영 순서에 대응하는 전송 타임스탬프를 사용한다. `--report 결과.json`을
추가하면 확인된 교환별 마지막 출발 전 접촉 시각(`start_s`), 처음 슬롯이 빈
시각(`first_vacant_s`), 두 번째 복귀까지 관측한 시각(`end_s`)이 기록된다.

Codex에 이 폴더를 열고 AGENTS.md를 읽어 작업하도록 지시하세요.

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

기존 검증 결과는 AGENTS.md 및 JSON 파일을 참고하세요. 이번 ZIP은 기존 작업 파일을 보존하고 인수인계 문서를 추가한 것이며 알고리즘의 재검증은 수행하지 않았습니다.
