# AI Agent Playground

ChatGPT/OpenAI API 기반의 AI agent 패턴을 **주피터 노트북으로 직접 구현하고 테스트해보는 실험 저장소**입니다.

이 레포의 중심은 패키지 구조가 아니라 **노트북 예제**입니다.
즉, 각 패턴은 가능한 한 노트북 안에서 끝까지 읽고, 실행하고, 비교해볼 수 있어야 합니다.

## 이 레포에서 다루는 것

- single-agent 패턴 실험
- multi-agent 패턴 실험
- single-turn / multi-turn 비교
- 간단한 evaluation 실험
- OpenAI API 기반의 예제 테스트

## 프로젝트 구조

```text
ai-agent-playground/
├── notebooks/
│   ├── 01_patterns/
│   ├── 02_turns/
│   ├── 03_use_cases/
│   └── 04_evals/
├── shared/              # 노트북에서 공통으로 가져다 쓰는 최소 헬퍼
├── data/                # 노트북 평가용 데이터셋
├── docs/
├── .env.example
├── pyproject.toml
└── README.md
```

## 원칙

- 노트북이 1급 산출물이다.
- 공통 코드는 반복 제거를 위한 최소한만 둔다.
- 예제별 orchestration은 가능하면 노트북 안에서 직접 보이게 둔다.
- 재사용성이 아니라 **실험성, 가독성, 빠른 비교**를 우선한다.

## 설치

```bash
curl -LsSf https://astral.sh/uv/install.sh | sh
uv sync
```

## 환경변수 설정

```bash
cp .env.example .env
```

필수 값:

- `OPENAI_API_KEY`
- `OPENAI_MODEL`

선택 값:

- `OPENAI_BASE_URL`
- `OPENAI_EMBEDDING_MODEL`

## 추천 실행 순서

1. `notebooks/01_patterns/01_single_agent_weather_time.ipynb`
2. `notebooks/01_patterns/02_multi_agent_health_support.ipynb`
3. `notebooks/02_turns/01_single_turn_privacy_masking.ipynb`
4. `notebooks/02_turns/02_multi_turn_session_memory.ipynb`
5. `notebooks/03_use_cases/01_synthetic_generation.ipynb`
6. `notebooks/04_evals/01_privacy_masking_eval.ipynb`

## 문서

- `docs/architecture.md`: 짧은 구조 요약
- `docs/ai_agent_architecture.md`: notebook-first 방향의 상세 설명
