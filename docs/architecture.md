# Architecture

## Goals

- keep the repository notebook-first
- make each experiment runnable and understandable inside Jupyter
- keep shared Python code thin and obvious
- standardize OpenAI setup without turning the repo into a framework
- support single-turn, multi-turn, single-agent, multi-agent, and eval examples

## Directory responsibilities

- `notebooks/`: 실제 실험의 중심. 예제 구현, 실행, 비교, 메모를 담는다.
- `shared/`: 여러 노트북에서 반복되는 최소한의 설정/헬퍼만 둔다.
- `data/`: 평가나 예제에 사용하는 데이터셋을 둔다.
- `docs/`: 구조와 사용 의도를 설명한다.

## Principles

1. notebook가 먼저고 shared module은 나중이다.
2. 여러 노트북에서 같은 코드가 반복될 때만 공통 코드로 추출한다.
3. 예제별 흐름은 노트북 안에서 직접 보여야 한다.
4. package architecture보다 실험성과 가독성을 우선한다.
