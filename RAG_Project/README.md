# NLP RAG 프로젝트 · MMLU

`data/mmlu_samples.csv`에는 수업 연습 파일의 13~25번 MMLU 문항이 원래 순서대로 들어 있습니다. `data/test_samples.csv`와 `data/ewha.pdf`는 제공받은 원본이고, `eval.py`는 수업 채점기입니다.

## VS Code에서 시작하기

저장소를 클론하고 VS Code에서 `RAG_Project` 폴더를 엽니다. 아래 명령은 터미널의 현재 위치가 `RAG_Project`일 때 실행합니다. 터미널이 저장소 루트에서 열렸다면 먼저 `cd RAG_Project`로 이동합니다.

Python 3.12로 가상환경을 만듭니다.

```sh
python -m venv .venv
```

명령 팔레트의 **Python: Select Interpreter**에서 `.venv`를 선택합니다. 새 통합 터미널을 열고 의존성을 설치합니다.

```sh
python -m pip install -r requirements.txt
```

Python 3.12에서 OpenAI SDK 2.54.0, pandas 2.3.3, NumPy 2.5.5, FAISS CPU 1.16.0으로 검증했습니다.

## MMLU 문항과 기준점

아래 두 명령은 API 키 없이 실행할 수 있습니다. 첫 번째 명령으로 MMLU 연습 파일을 다시 만들 수 있고, 두 번째 명령은 문항마다 본문만 사용한 검색어와 선택지 텍스트까지 포함한 검색어를 JSONL에 기록합니다.

```sh
python -m mmlu.data_loader
python -m mmlu.query_builder
```

Solar를 쓰려면 `common/solar_client.py`의 `UPSTAGE_API_KEY`에 본인의 키를 붙여 넣습니다. 제출하거나 저장소에 올릴 때는 키를 예시 문구 `YOUR_UPSTAGE_API_KEY`로 바꿉니다.

인덱스가 없어도 같은 13문항으로 Solar Mini 4 단독 정확도와 오답을 계산할 수 있습니다.

```sh
python -m mmlu.evaluate_mmlu --methods llm-only
python eval.py results/responses_llm-only_none.csv data/mmlu_samples.csv
```

`run.py`는 한 가지 조건의 답변을 수업 형식인 `question_id,responses` CSV 한 개로 저장합니다. 입력 행마다 순서대로 한 줄을 만들며 정답 열이 없는 입력도 처리합니다.

```sh
python run.py --input data/mmlu_samples.csv --output results/responses.csv --method llm-only
```

## 팀 인덱스로 검색

저장소에 팀원의 `wiki_index/build_indexes.py`와 같은 빌드에서 나온 `wiki_index/full_build/` 파일 네 개가 들어 있습니다. 위키 문서 39편에서 만든 구절 1,590개를 검색에 사용합니다.

| 파일 | 용도 |
| --- | --- |
| `chunks.jsonl` | 공통 구절 ID, 본문, 제목, 출처 URL |
| `bm25_index.json` | `build_indexes.py`의 `search_bm25`에 전달할 키워드 인덱스 |
| `wiki.faiss` | 정규화된 문서 벡터를 담은 내적 인덱스 |
| `faiss_metadata.json` | FAISS 행 번호를 구절 ID로 바꾸는 `row_to_chunk_id` |

BM25는 빌드 스크립트의 `search_bm25` 함수를 사용합니다. FAISS는 `solar-embedding-2-query`로 만든 검색어 벡터를 정규화합니다. 하이브리드는 BM25와 FAISS에서 각각 10개 후보를 가져와 RRF로 합칩니다. 각 검색 방식은 최종 상위 3개까지 반환합니다.

```sh
python -m mmlu.evaluate_mmlu --methods bm25 --retrieval-only
python -m mmlu.evaluate_mmlu --methods bm25 faiss hybrid --retrieval-only
python -m mmlu.evaluate_mmlu --methods llm-only bm25 faiss hybrid
```

`--retrieval-only`는 검색 로그만 `results/retrieval/`에 저장합니다. BM25만 선택하면 API 키 없이 실행할 수 있고, FAISS와 하이브리드는 질문 임베딩을 위해 키가 필요합니다. `--query-modes question` 또는 `--query-modes full`을 지정해 한 가지 검색어 구성만 실행할 수 있습니다. 기본값은 두 가지 모두입니다.

답변 생성에는 과제 지정 모델 `solar-mini4-260922`를 사용하고 조건별 문항당 한 번 호출합니다. 원래 문제와 전체 선택지를 각 조건에 전달하며, 정답 열은 채점에 사용합니다.

## 인덱스 연결 테스트

아래 테스트는 MMLU 13문항의 두 가지 검색어로 BM25를 실행하고, 저장된 구절 벡터로 FAISS와 하이브리드의 결과 및 구절 ID 연결을 검사합니다. API 키 없이 실행할 수 있습니다.

```sh
python -m unittest discover -s tests
```

실제 검색어 임베딩과 Solar 정답률은 Upstage 키를 설정한 뒤 위의 비교 실험 명령으로 확인합니다.

## 결과 파일

| 파일 | 내용 |
| --- | --- |
| `results/experiment_results.csv` | 조건별 문항 수, 정답 수, 정확도, 잘못된 정답 태그 수 |
| `results/retrieval_logs.jsonl` | 문항별 검색어, 구절 순위·본문·제목·URL·점수, 모델 응답 |
| `results/error_analysis.csv` | 오답과 같은 문항을 맞힌 다른 조건, 근거 확인용 구절 ID |
| `results/responses_*.csv` | 조건별 수업 채점기 입력 |

채점할 때 응답 CSV와 `data/mmlu_samples.csv`를 함께 사용합니다. 수업 채점기는 행 순서로 정답을 비교합니다. 오답 원인은 검색 로그를 읽고 `review_category`와 `notes`에 적습니다. 인덱스의 근거 부족, Top-3에서의 누락, 근거가 제공된 뒤의 답변 오류를 확인할 수 있습니다. 실험을 각각 보관하려면 `--output-dir`로 서로 다른 폴더를 지정합니다.

API 요청 형식은 Upstage 공식 문서를 따릅니다. [Chat Completions](https://console.upstage.ai/api/chat) · [Embeddings](https://console.upstage.ai/api/embeddings)
