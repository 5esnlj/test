# test

## MMLU 평가 실행

VS Code의 PowerShell에서 현재 위치가 이 저장소의 루트라면 스크립트 경로로 실행합니다. 아래 명령은 API 키 없이 BM25 검색과 로그 생성을 확인합니다.

```powershell
python .\RAG_Project\evaluate_mmlu.py --methods bm25 --retrieval-only
```

같은 터미널에서 전체 평가를 실행하려면 `RAG_Project/common/solar_client.py`에 Upstage 키를 넣고 저장한 뒤 다음 명령을 사용합니다.

```powershell
python .\RAG_Project\evaluate_mmlu.py --methods llm-only bm25 faiss hybrid
```

`python -m mmlu.evaluate_mmlu`를 사용하는 명령은 `RAG_Project` 폴더 안에서 실행합니다. 환경 설정과 결과 파일은 [프로젝트 README](RAG_Project/README.md)에 설명되어 있습니다.
