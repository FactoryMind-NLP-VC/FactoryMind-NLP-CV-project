from pathlib import Path
from backend.eval.member3_benchmarks import run_all_member3_benchmarks
from backend.rag.rerank import CrossEncoderReranker


def test_reranker_and_50_case_benchmarks(tmp_path: Path):
    reranker = CrossEncoderReranker(use_model=False)
    hits = [
        {"chunk_id": "SOP-1", "normalized_text": "filler pressure drop", "rrf_score": 0.01},
        {"chunk_id": "SOP-2", "normalized_text": "capper tilted cap 6.0 bar", "rrf_score": 0.02},
    ]
    reranked = reranker.rerank("capper tilted cap", hits, top_k=2)
    assert reranked[0]["chunk_id"] == "SOP-2"

    report = run_all_member3_benchmarks(output_dir=tmp_path)
    assert (tmp_path / "member3_benchmark_report.json").exists()
    assert report["rag_50_questions"]["n_questions"] >= 50
    assert report["rag_50_questions"]["recall_at_5"] >= 0.85
    assert report["rag_50_questions"]["citation_validity"] >= 0.90
    assert report["agent_50_scenarios"]["n_scenarios"] == 50
    assert report["agent_50_scenarios"]["critical_unsupported_claims"] == 0
    assert report["agent_50_scenarios"]["agent_task_success_rate"] >= 0.80


def test_streamlit_app_compiles():
    app_path = Path("frontend/member3_app.py")
    assert app_path.exists()
    compile(app_path.read_text(encoding="utf-8"), str(app_path), "exec")
