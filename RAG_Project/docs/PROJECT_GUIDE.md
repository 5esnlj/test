# NLP RAG 프로젝트 · MMLU

`data/mmlu_eval.csv`는 기본 평가에 사용하는 MMLU 25문항입니다. `data/mmlu_samples.csv`의 기존 13문항 뒤에 `data/mmlu_testset_26_50.csv`에서 새로 나온 홀수 번호 12문항을 추가했습니다. 원본 문제 ID와 선택지 순서를 사용합니다.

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

아래 두 명령은 API 키 없이 실행할 수 있습니다. 첫 번째 명령으로 두 MMLU 원본에서 중복을 제거한 평가 파일을 다시 만들 수 있고, 두 번째 명령은 문항마다 본문만 사용한 검색어와 선택지 텍스트까지 포함한 검색어를 JSONL에 기록합니다.

```sh
python -m mmlu.data_loader
python -m mmlu.query_builder
```

Solar와 Upstage 임베딩을 사용하려면 실행할 터미널에 `UPSTAGE_API_KEY` 환경변수를 설정한다.

인덱스가 없어도 MMLU 25문항으로 Solar Mini 4 단독 정확도와 오답을 계산할 수 있습니다.

```sh
python -m mmlu.evaluate_mmlu --methods llm-only
python eval.py results/responses_llm-only_none.csv
```

`run.py`는 한 가지 조건의 답변을 수업 형식인 `question_id,responses` CSV 한 개로 저장합니다. 입력 행마다 순서대로 한 줄을 만들며 정답 열이 없는 입력도 처리합니다.

```sh
python run.py --output results/responses.csv --method llm-only
```

기존 13문항을 다시 실행할 때는 `--input data/mmlu_samples.csv`를 사용합니다. 기존 응답 CSV를 다시 채점할 때는 그 응답의 문항 파일을 `eval.py`의 두 번째 인자로 지정합니다. 이화 학칙을 포함한 수업 제공 파일은 `data/test_samples.csv`에 있습니다.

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

## 실험 A · 답변에 전달하는 구절 수 비교

기본 MMLU 25문항에서 `balanced_build`, `question`, `single`을 사용합니다. 하이브리드는 BM25와 FAISS에서 후보를 10개씩 가져와 RRF를 적용합니다. 같은 조건에서 최종 구절 수를 3, 5, 7로 바꾸고 세 검색 방식의 결과를 비교합니다.

`--top-k`의 기본값은 3이며, `--candidate-k`의 기본값은 10입니다. 하이브리드 후보 깊이는 두 값 중 큰 값이며, BM25나 FAISS만 실행할 때는 `--top-k`가 검색 깊이입니다. 두 옵션은 제출용 `run.py`에도 적용할 수 있습니다.

`UPSTAGE_API_KEY`를 설정하고 `RAG_Project`의 PowerShell에서 검색 결과를 먼저 확인합니다.

```powershell
foreach ($k in 3, 5, 7) {
    python -m mmlu.evaluate_mmlu --methods bm25 faiss hybrid --query-modes question --strategy single --top-k $k --candidate-k 10 --index-dir wiki_index/balanced_build --retrieval-only --output-dir "results/topk_a/retrieval_k$k"
    if ($LASTEXITCODE -ne 0) { throw "Top-$k retrieval failed" }
}

Get-Content results/topk_a/retrieval_k7/retrieval_logs.jsonl -Encoding UTF8 |
    ForEach-Object { $_ | ConvertFrom-Json } |
    Where-Object { $_.question_id -eq "row-0017" -and $_.method -eq "hybrid" } |
    ForEach-Object { $_.passages | Where-Object { $_.rank -gt 3 } | Format-List rank, title, chunk_id, text }
```

이후 같은 설정으로 답변을 생성하고 정확도 9개 조건을 확인합니다.

```powershell
foreach ($k in 3, 5, 7) {
    python -m mmlu.evaluate_mmlu --methods bm25 faiss hybrid --query-modes question --strategy single --top-k $k --candidate-k 10 --index-dir wiki_index/balanced_build --output-dir "results/topk_a/k$k"
    if ($LASTEXITCODE -ne 0) { throw "Top-$k evaluation failed" }
}

$scores = foreach ($k in 3, 5, 7) {
    Import-Csv "results/topk_a/k$k/experiment_results.csv"
}
$scores | Format-Table top_k, method, candidate_k, correct, questions, accuracy_pct
```

각 폴더의 `retrieval_logs.jsonl`에서 문항 ID별 최종 구절과 응답을 비교할 수 있습니다. `candidate_k`는 하이브리드에 지정한 후보 수를 기록합니다.

## 실험 C · 하이브리드 후보 재정렬

BM25와 FAISS에서 후보를 각각 10개 가져와 RRF로 합칩니다. Solar Mini 4가 RRF 상위 5개 구절을 보고, 질문 본문에 답하는 데 도움이 되는 정도를 0~3점으로 매깁니다. 가장 높은 3개를 답변에 전달하며, 동점은 RRF 순서대로 처리합니다. 점수 응답 형식이 잘못되면 RRF 순서를 사용합니다.

`RAG_Project`의 PowerShell에서 실험 B의 후보 10개 조건과 같은 인덱스, 문항, 검색어, 답변 전략을 사용합니다.

```powershell
python -m mmlu.evaluate_mmlu --methods hybrid --query-modes question --strategy single --top-k 3 --candidate-k 10 --index-dir wiki_index/balanced_build --rerank --rerank-k 5 --output-dir results/topk_c/c10_r5
Import-Csv results/topk_c/c10_r5/experiment_results.csv | Format-Table reranker, candidate_k, rerank_k, top_k, correct, questions, accuracy_pct
```

`retrieval_logs.jsonl`의 `reranking.candidates`에는 각 후보의 원래 RRF 순위, 본문, 관련성 점수가 들어 있습니다. `passages`는 재정렬 후 실제 전달된 세 구절입니다. `single` 조건에서 생성 API는 문항당 재정렬 1회와 답변 1회 호출합니다. `--retrieval-only`를 추가하면 재정렬까지 수행한 로그를 볼 수 있습니다. 제출용 `run.py`에서도 `--method hybrid --rerank --rerank-k 5`를 지정할 수 있습니다. 기존 후보 20개 실험은 `--candidate-k 20 --rerank-k 10`으로 다시 실행할 수 있습니다.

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

팀 저장소에는 확장 위키 문서 103편의 API 원본과 BM25·FAISS 인덱스(4,147개 구절)가 포함된다. 비교 실험은 `--index-dir wiki_index/balanced_build`로 바로 실행할 수 있다. 아래 수집·빌드 명령은 자료를 새로 만들 때 사용하며, 예시와 달리 기존 빌드가 있는 경우 새 출력 경로를 지정한다.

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

## MMLU 추론 전략 비교

검색 방식은 `--methods`로, 답변 생성 방식은 `--strategy`로 지정한다. 같은 문항, 인덱스, 검색 방식, 검색어 조건을 고정하고 추론 전략만 바꿔 실행한다.

| 전략 | 처리 방식 | 문항당 Solar 호출 |
| --- | --- | ---: |
| `single` | 기존 단일 응답으로 기준 정확도를 측정한다. | 1 |
| `self-consistency` | temperature 0.7로 독립 응답 5개를 생성하고 유효한 선택지에 투표한다. 동률이면 가장 먼저 나온 공동 1위 선택지를 채택한다. | 5 |
| `critic` | 최초 답변의 선택지 텍스트를 질문과 합쳐 팀 위키 인덱스에서 BM25 검증 검색을 한다. 새로 조회한 근거를 검토한 뒤 답변을 수정한다. | 3 |
| `self-refine` | 최초 답변을 만든 뒤, 추가 검색 없이 현재 답변에 대한 피드백과 수정 과정을 두 차례 수행한다. | 5 |

모든 생성 호출은 과제 지정 Solar Mini 4와 동일한 출력 한도(256 토큰)를 사용한다. CRITIC과 Self-Refine은 수정본의 답안 태그가 유효하지 않으면 마지막 유효한 답을 유지한다. CRITIC 검증은 로컬 인덱스를 사용하므로 BM25가 있는 인덱스 경로가 필요하다.

`RAG_Project`에서 `UPSTAGE_API_KEY`를 설정하고 아래 명령을 실행한다. `balanced_build`는 위의 인덱스 생성 절차로 미리 만든다.

```sh
for strategy in single self-consistency critic self-refine; do
  python -m mmlu.evaluate_mmlu \
    --methods hybrid --query-modes question --strategy "$strategy" \
    --index-dir wiki_index/balanced_build \
    --output-dir "results/reasoning_mmlu25/$strategy" || break
done
```

전략별 `experiment_results.csv`에서 정확도를 확인한다. `retrieval_logs.jsonl`의 `llm_calls`와 `reasoning_steps`에는 투표 후보, 피드백, 수정 응답, CRITIC의 검증 검색어와 근거가 기록된다. 제출용 `run.py`에도 동일한 `--strategy` 옵션을 사용할 수 있다.

참고 논문 · [Self-Consistency](https://arxiv.org/abs/2203.11171) · [CRITIC](https://proceedings.iclr.cc/paper_files/paper/2024/hash/fef126561bbf9d4467dbb8d27334b8fe-Abstract-Conference.html) · [Self-Refine](https://arxiv.org/abs/2303.17651)

## 인덱스 연결 테스트

아래 테스트는 기본 MMLU 25문항의 두 가지 검색어로 BM25를 실행하고, 저장된 구절 벡터로 FAISS와 하이브리드의 결과 및 구절 ID 연결을 검사합니다. API 키 없이 실행할 수 있습니다.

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

수업 채점기의 기본 답안은 `data/mmlu_eval.csv`이며, 행 순서로 정답을 비교합니다. 오답 원인은 검색 로그를 읽고 `review_category`와 `notes`에 적습니다. 인덱스의 근거 부족, Top-3에서의 누락, 근거가 제공된 뒤의 답변 오류를 확인할 수 있습니다. 실험을 각각 보관하려면 `--output-dir`로 서로 다른 폴더를 지정합니다.

API 요청 형식은 Upstage 공식 문서를 따릅니다. [Chat Completions](https://console.upstage.ai/api/chat) · [Embeddings](https://console.upstage.ai/api/embeddings)
