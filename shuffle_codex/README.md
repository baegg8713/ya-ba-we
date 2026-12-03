# 야바위 추적 연구 인수인계

Codex에 이 폴더를 열고 AGENTS.md를 읽어 작업하도록 지시하세요.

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
