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

Solar와 Upstage 임베딩을 사용하려면 실행할 터미널에 `UPSTAGE_API_KEY` 환경변수를 설정한다.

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

## 검색어 전략 18개 조건 비교

아래 명령은 BM25, FAISS, 하이브리드 각각에 기준 검색어 `question`과 새 검색어 전략 5개를 적용합니다. 기본 입력은 연습 13문항입니다. 같은 실험을 26~50번 문항으로 실행할 때는 `--input data/mmlu_testset_26_50.csv`와 해당 실험의 출력 경로를 지정합니다.

```sh
python -m mmlu.evaluate_mmlu --methods bm25 faiss hybrid --query-modes question weighted keywords rewrite expand decompose --output-dir results/query_comparison
```

| 모드 | 검색어 구성 |
| --- | --- |
| `question` | 질문 본문 전체 |
| `weighted` | 질문 전체를 쓰고 BM25 핵심 토큰의 점수에 2를 곱하거나 FAISS 질문과 핵심 구절 벡터를 0.7 대 0.3으로 결합 |
| `keywords` | 질문에서 추출한 고유명사·핵심 구절 최대 6개 |
| `rewrite` | Solar가 재작성한 짧은 검색 문장 |
| `expand` | 질문 전체에 Solar가 제안한 관련 표현 최대 3개 추가 |
| `decompose` | Solar가 만든 하위 검색어 2~3개를 개별 검색하고 후보의 순위를 RRF로 결합 |

`rewrite`, `expand`, `decompose`의 Solar 호출은 문항·모드당 한 번이며, 세 검색 방식이 같은 검색어를 사용합니다. 검색만 비교하려면 명령에 `--retrieval-only`를 붙이고 별도의 출력 경로를 지정합니다. 이때도 검색어 생성과 FAISS 임베딩에는 `UPSTAGE_API_KEY`가 필요합니다.

채점 실행에서는 `experiment_results.csv`에 정확도 18행, `responses_*.csv`에 조건별 응답 18개 파일, `error_analysis.csv`에 조건별 오답이 저장됩니다. `retrieval_logs.jsonl`에는 실제 검색어, 후보 순위, 최종 상위 구절, 원문 검색으로 돌아간 사유가 기록됩니다.

## 위키 자료 균형 확장

위키 자료와 인덱스는 다음 위치에서 관리한다.

| 경로 | 역할 |
| --- | --- |
| `data/wiki/topics.json` | 법학·심리학·경영학·철학·역사의 하위 주제 5개씩과 문서 후보 목록 |
| `data/wiki/seed/` | 기존 문서 39편의 본문, 출처 목록, 실제 API 응답 원본 |
| `data/wiki/balanced/` | 확장 수집 결과. 문서 JSONL, 하위 주제별 수집량이 들어 있는 출처 목록, API 응답 원본 |
| `wiki_index/full_build/` | 기존 39편의 기준 인덱스 |
| `wiki_index/balanced_bm25/` | Upstage 키 없이 만드는 확장 BM25 인덱스 |
| `results/retrieval_balanced_bm25/` | 확장 BM25로 실행한 검색 로그 |
| `wiki_index/balanced_build/` | 확장 문서로 새로 생성하는 BM25·FAISS 인덱스 |

`collect_wiki.py`는 현재 문서가 가장 적은 분야와 하위 주제부터 요청한다. 하위 주제당 기본 목표는 4편이다. 이미 4편을 넘긴 하위 주제의 기존 원본도 유지하므로 최종 총량은 100편을 넘을 수 있다. 위키 요청이 제한되면 받은 자료를 보존하고 중단한다. 같은 명령을 다시 실행하면 이어서 수집한다.

```sh
# 네트워크 없이 기존 문서를 분류하고 수집 폴더를 만든다.
python collect_wiki.py --max-new 0

# 위키에 실제 요청한다. 연락처는 본인 이메일이나 프로젝트 URL로 바꾼다.
python collect_wiki.py --user-agent 'EwhaNLP-Wiki/1.0 (contact: YOUR_CONTACT)' --max-new 10

# Upstage 키 없이 BM25만 생성하고 검색한다.
python wiki_index/build_indexes.py --input data/wiki/balanced/wiki_documents.jsonl --output-dir wiki_index/balanced_bm25 --bm25-only
python -m mmlu.evaluate_mmlu --methods bm25 --index-dir wiki_index/balanced_bm25 --retrieval-only --output-dir results/retrieval_balanced_bm25

# UPSTAGE_API_KEY를 환경변수로 설정한 상태에서 두 인덱스를 생성한다.
python wiki_index/build_indexes.py --input data/wiki/balanced/wiki_documents.jsonl --output-dir wiki_index/balanced_build

# 확장 인덱스로 검색 결과를 확인한다.
python -m mmlu.evaluate_mmlu --methods bm25 --index-dir wiki_index/balanced_build --retrieval-only
```

`--max-new`는 한 번 실행에서 추가할 문서 수다. `data/wiki/balanced/sources.json`의 `coverage`에서 분야별·하위 주제별 분포를 확인한다. 빌드 경로에는 새 폴더나 빈 폴더를 사용한다. 기존 인덱스와 비교할 때는 검색 방식과 프롬프트를 고정하고 `--index-dir`로 인덱스만 바꾼다.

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
