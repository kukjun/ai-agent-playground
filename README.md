# AI Agent Playground

ChatGPT/OpenAI API를 기반으로 에이전트 패턴을 실험하고 평가하기 위한 저장소입니다.

이제 이 레포는 프레임워크별 예제 모음이 아니라, 다음을 중심으로 정리됩니다.

- single-agent / multi-agent 패턴 실험
- single-turn / multi-turn 검증
- agent 내부 부품 분리 실험
- quality-first evaluation

기존 LangGraph/LangChain/Google ADK 예제는 새 구조로 필요한 부분만 추출해 옮기고, 나머지는 이후 legacy 브랜치로 분리할 예정입니다.

## 프로젝트 구조

```text
ai-agent-playground/
├── agents/
│   ├── single/          # 완성된 단일 에이전트 실험체
│   └── multi/           # 완성된 멀티 에이전트 실험체
├── components/
│   ├── agents/          # 재사용 가능한 agent orchestration 조립부
│   └── parts/           # tool, routing, masking, synthetic helpers
├── runtime/             # 얇은 공통 계약(message, turn, session, stream)
├── providers/
│   └── openai/          # OpenAI provider adapter
├── evals/
│   ├── datasets/
│   ├── judges/
│   └── scenarios/
├── tests/
│   ├── single_turn/
│   ├── multi_turn/
│   ├── single_agent/
│   ├── multi_agent/
│   └── contracts/
├── use_cases/           # 실제 실험 시나리오 진입점
├── docs/
└── legacy examples...   # 추후 legacy 브랜치로 분리 예정
```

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
- `LANGCHAIN_*` observability variables
- `TAVILY_API_KEY`

## 현재 마이그레이션 상태

초기 리팩터링 단계에서 다음이 추가되었습니다.

- framework-light runtime contracts
- OpenAI provider config/client
- reusable single-agent / multi-agent building blocks
- masking / synthetic eval helpers
- pytest 기반 검증 구조

자세한 설계 원칙은 `docs/architecture.md`를 참고하세요.
