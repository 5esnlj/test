# NLP RAG 프로젝트

NLP 수업의 RAG 프로젝트다. 기본 평가는 `RAG_Project/data/mmlu_eval.csv`의 MMLU 25문항을 사용한다. VS Code에서 이 저장소를 열고 터미널에서 `RAG_Project/`로 이동하면 실행할 수 있다.

- [프로젝트 실행 가이드](RAG_Project/docs/PROJECT_GUIDE.md) · 환경 설정, 위키 수집, 인덱스 생성, MMLU 평가
- [위키 수집 주제](RAG_Project/data/wiki/topics.json) · 다섯 분야 및 하위 주제별 위키 문서 후보

```sh
cd RAG_Project
python -m mmlu.evaluate_mmlu --methods bm25 --retrieval-only
```

위 명령은 기존 인덱스로 BM25 검색을 확인한다. FAISS 검색과 Solar 답변 생성에는 `UPSTAGE_API_KEY` 환경변수가 필요하다.
