# AI 에이전트 아키텍처 가이드

## TL;DR

- 이 저장소의 주인공은 **노트북 예제**다.
- 각 패턴은 가능하면 `.ipynb` 안에서 바로 읽고, 수정하고, 실행하고, 비교할 수 있어야 한다.
- 공통 Python 코드는 `shared/` 아래에 최소한만 둔다.
- shared layer는 설정 반복 제거용이지, 아키텍처 프레임워크가 아니다.
- `single-agent / multi-agent`, `single-turn / multi-turn`, `evaluation`은 **노트북 카테고리**로 드러나야 한다.

---

## 1. 이 문서의 목적

이 문서는 현재 저장소를 **notebook-first 실험 저장소**로 이해하기 위한 기준 문서다.

핵심은 다음이다.

1. 무엇이 노트북에 있어야 하는가
2. 무엇만 shared helper로 남겨야 하는가
3. 이 저장소가 왜 package-first가 아니라 notebook-first여야 하는가

---

## 2. 왜 notebook-first인가

이 저장소의 목표는 에이전트 아키텍처를 라이브러리처럼 쌓는 것이 아니라,
**각 패턴을 주피터에서 직접 테스트하고 비교해보는 것**이다.

그래서 중요한 것은:

- 예제를 한 파일 안에서 끝까지 볼 수 있는가
- 셀 단위로 수정/재실행이 쉬운가
- 실험 비교가 쉬운가
- 초기 설정이 단순한가

반대로 덜 중요한 것은:

- 지나치게 일반화된 추상 계층
- 불필요한 재사용성
- 예제보다 구조가 더 앞서는 설계

---

## 3. 전체 구조

```mermaid
flowchart TD
    N[notebooks<br/>실험의 중심]
    S[shared<br/>최소 공통 헬퍼]
    D[data<br/>예제/평가용 데이터]
    DOC[docs<br/>설명 문서]

    S --> N
    D --> N
    DOC --> N
```

### 핵심 해석

- `notebooks/`가 1급 산출물이다.
- `shared/`는 노트북에서 반복되는 작은 코드만 제공한다.
- `data/`는 평가/샘플 입력을 제공한다.
- `docs/`는 노트북을 어떻게 읽고 확장할지 설명한다.

---

## 4. 디렉터리 책임

| 디렉터리 | 역할 | 들어가야 하는 것 | 들어가면 안 되는 것 |
|---|---|---|---|
| `notebooks/` | 예제 구현과 실험 | 패턴별 노트북, 실행 흐름, 결과 확인 셀 | 과도한 공통 프레임워크 의존 |
| `shared/` | 최소한의 공통 헬퍼 | OpenAI 설정, masking/synthetic helper, 작은 eval helper | 큰 orchestration 계층 |
| `data/` | 예제 입력/평가 데이터 | json dataset, 샘플 텍스트 | 코드 로직 |
| `docs/` | 의도와 사용법 설명 | 구조 설명, 노트북 읽는 순서 | 실제 예제 구현 본문 |

---

## 5. notebooks 구성 기준

현재 저장소는 다음 카테고리로 노트북을 나눈다.

```text
notebooks/
├── 01_patterns/
├── 02_turns/
├── 03_use_cases/
└── 04_evals/
```

### 5.1 `01_patterns/`

- single-agent 패턴
- multi-agent 패턴

### 5.2 `02_turns/`

- single-turn 예제
- multi-turn 예제

### 5.3 `03_use_cases/`

- privacy masking
- synthetic generation

### 5.4 `04_evals/`

- masking evaluation
- synthetic generation evaluation

---

## 6. shared 계층은 얼마나 작아야 하는가

shared 계층은 “여러 노트북에서 똑같이 반복되는 코드”만 담아야 한다.

현재 유지하는 shared helper는 다음 성격에 가깝다.

- OpenAI 설정/클라이언트 생성
- 단순 masking helper
- synthetic prompt helper
- toy tool 함수
- 작은 eval scoring 함수
- 간단한 session history 저장 helper

즉, shared는 notebook support layer이지, 내부 프레임워크가 아니다.

```mermaid
flowchart LR
    A[노트북 셀 코드] --> B[shared helper 호출]
    B --> C[반복 제거]
    C --> D[실험 가독성 유지]
```

### shared에 두지 말아야 하는 것

- 재사용을 위한 과도한 orchestration abstraction
- 예제별 흐름 전체를 감춘 wrapper
- 노트북에서 직접 보여주는 것이 더 나은 패턴 로직

---

## 7. single-agent / multi-agent는 어떻게 다루는가

이 구분은 **노트북 카테고리와 예제 흐름**으로 드러나야 한다.

### Single-agent

한 개의 모델 루프 또는 한 개의 tool-calling 흐름으로 충분한 경우다.

예:

- weather/time 질의
- 단순 tool 호출

### Multi-agent

여러 specialist 역할을 분리해서 비교하고 싶은 경우다.

예:

- health support routing
- specialist별 응답 조합

```mermaid
flowchart TD
    U[사용자 입력] --> R[router]
    R --> S1[exercise specialist]
    R --> S2[diet specialist]
    R --> S3[health specialist]
    S1 --> C[출력 수집]
    S2 --> C
    S3 --> C
    C --> O[최종 응답 확인]
```

중요한 점은, 이런 흐름이 패키지 내부에 숨지 않고 **노트북 셀에서 보이는 것**이다.

---

## 8. single-turn / multi-turn은 어떻게 다루는가

이 구분은 **상태 유지 여부**를 설명한다.

### Single-turn

- 한 번의 입력으로 끝나는 예제
- 이전 history 없이 실행 가능

### Multi-turn

- 이전 대화 history를 이어받는 예제
- session store를 써도 되지만, 최대한 단순해야 한다

```mermaid
sequenceDiagram
    participant U as User
    participant NB as Notebook
    participant S as Session Store

    U->>NB: 첫 번째 질문
    NB->>S: history 저장
    U->>NB: 두 번째 질문
    NB->>S: 이전 history 조회
    S-->>NB: history 반환
    NB-->>U: history 반영 응답
```

여기서 중요한 것은 “고급 메모리 시스템”이 아니라, **노트북에서 멀티턴 동작을 체감하고 비교할 수 있는가**다.

---

## 9. evaluation은 어떻게 둬야 하는가

evaluation도 패키지형 파이프라인보다 **노트북에서 직접 확인 가능한 흐름**이 더 중요하다.

```mermaid
flowchart LR
    D[data json] --> N[노트북 실행]
    N --> H[shared eval helper]
    H --> R[score / inspection 결과]
```

즉, `data/`와 `shared/evals.py`는 남길 수 있지만, 평가 시나리오 자체는 노트북에서 직접 보여주는 편이 맞다.

---

## 10. 이전 구조와의 차이

이전 구조는 아래처럼 package-first였다.

- `agents/`
- `components/`
- `runtime/`
- `providers/`
- `use_cases/`
- `evals/`
- `tests/`

그 구조는 재사용성과 계층 경계에는 좋지만,
이 저장소의 실제 목적이었던 “주피터에서 예제를 직접 테스트하고 비교하는 흐름”과는 맞지 않았다.

이번 구조에서는:

- 실험 surface는 노트북으로 이동하고,
- 공통 코드는 `shared/`로 축소하고,
- 데이터는 `data/`로 분리하고,
- 문서는 notebook-first 관점으로 다시 쓴다.

---

## 11. 새 코드는 어디에 넣어야 하는가

| 추가하려는 것 | 위치 |
|---|---|
| 새 패턴 실험 | `notebooks/01_patterns/` |
| 새 turn 실험 | `notebooks/02_turns/` |
| 새 use case 실험 | `notebooks/03_use_cases/` |
| 새 평가 실험 | `notebooks/04_evals/` |
| 여러 노트북에서 반복되는 작은 helper | `shared/` |
| 데이터셋 | `data/` |

### 실무 규칙

- 한 노트북에서만 쓰는 로직이면 노트북 안에 둔다.
- 세 개 이상 노트북에서 거의 그대로 반복되면 `shared/`로 올린다.
- 예제의 핵심 흐름은 wrapper 뒤에 숨기지 않는다.

---

## 12. 현재 한계와 허용 범위

현재 구조는 다음을 일부러 크게 만들지 않는다.

- 복잡한 내부 아키텍처
- 대규모 테스트 체계
- production deployment 구조
- 지나친 추상화

대신 다음을 우선한다.

- 빠른 실험
- 직접 수정 가능한 예제
- 패턴 비교의 쉬움
- notebook 가독성

---

## 13. 추천 읽기 순서

1. `README.md`
2. `notebooks/01_patterns/01_single_agent_weather_time.ipynb`
3. `notebooks/01_patterns/02_multi_agent_health_support.ipynb`
4. `notebooks/02_turns/01_single_turn_privacy_masking.ipynb`
5. `notebooks/02_turns/02_multi_turn_session_memory.ipynb`
6. `notebooks/03_use_cases/01_synthetic_generation.ipynb`
7. `notebooks/04_evals/01_privacy_masking_eval.ipynb`

---

## 14. 최종 요약

이 저장소는 라이브러리를 만드는 곳이 아니라,
**노트북으로 AI agent 패턴을 직접 실험하고 비교하는 곳**이다.

그래서 이 저장소의 중심은 package layer가 아니라 `notebooks/`이고,
`shared/`는 그 실험을 조금 덜 반복적으로 만들어주는 최소한의 헬퍼 계층이다.
