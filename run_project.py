# -*- coding: utf-8 -*-
r"""
python run_project.py --test
python run_project.py
run_project.py
==============
FactoryMind v2 — ONE file to run the WHOLE integrated project:
  - Member 1 (CV Inspector: PatchCore + EfficientNet-B0)
  - Member 2 (Time-Series + SQLite Evidence Store + PELT/SPC)
  - Member 3 (Bilingual NLP + Hybrid RAG + Citation Verifier + Agent + PDF)
  - Unified FastAPI Backend (http://127.0.0.1:8000)
  - Unified Next.js Frontend (http://localhost:3000)

Usage (from d:\FactoryMind\FactoryMind-NLP-CV-project inside the `AI` conda env):
    python run_project.py                 # Seed DB + launch FastAPI (:8000) + Next.js Frontend (:3000)
    python run_project.py --all           # Run all ML/NLP/Benchmark pipelines, then launch Backend + Frontend
    python run_project.py --pipeline      # Run offline pipelines & benchmarks only (add --skip-dl to skip RNN/LSTM/GRU)
    python run_project.py --test          # Run pytest across Member 1 (CV), Member 2 (TS/DB), and Member 3 (NLP/RAG/Agent)
    python run_project.py --api-only      # Launch only the Unified FastAPI server (http://127.0.0.1:8000/docs)
    python run_project.py --dev           # Force Next.js dev mode with hot-reload instead of production start
"""

import argparse
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import time
import traceback
import urllib.request

PROJECT_ROOT = Path(__file__).resolve().parent
WEB_DIR = PROJECT_ROOT / "frontend" / "web"
sys.path.insert(0, str(PROJECT_ROOT))


def banner(msg: str) -> None:
    print("\n" + "█" * 72)
    print(f"  {msg}")
    print("█" * 72, flush=True)


# ── Offline Pipeline Stages ──────────────────────────────────────────────────
def stage_seed_db() -> None:
    from backend.evidence.schema import connect

    conn = connect()
    try:
        existing = conn.execute(
            "SELECT COUNT(*) AS c FROM quality_event WHERE tenant_id=? AND line_id=?",
            ("tenant_demo", "LINE-1"),
        ).fetchone()["c"]
        if existing and int(existing) > 0:
            print(f"[DB] Evidence Store ready ({int(existing)} rows existing for LINE-1)")
            return
        from backend.api.app import seed_demo_timeline
        res = seed_demo_timeline(conn, tenant_id="tenant_demo", line_id="LINE-1")
        print(f"[DB] Evidence Store ready: {res}")
    finally:
        conn.close()


def stage_cv_train() -> None:
    from Run import run_cv_train
    run_cv_train.run()


def stage_person1() -> None:
    from Run import run_person1_nlp
    run_person1_nlp.run()


def stage_person2() -> None:
    from Run import run_person2_nlp
    run_person2_nlp.run()


def stage_person3() -> None:
    from Run import run_person3_nlp
    run_person3_nlp.run()


def stage_benchmarks() -> None:
    from backend.eval.member3_benchmarks import run_all_member3_benchmarks
    report = run_all_member3_benchmarks(output_dir=PROJECT_ROOT / "outputs_m3")
    print(json.dumps(report, indent=2, ensure_ascii=False))
    print(f"Saved: {PROJECT_ROOT / 'outputs_m3' / 'member3_benchmark_report.json'}")


def stage_tests() -> None:
    cv_tests = ["tests/cv/test_preprocess_and_augment.py"]
    if (PROJECT_ROOT / "backend" / "cv" / "datasets").exists():
        cv_tests = ["tests/cv/"]
    else:
        print("[Note] Skipping tests/cv/test_datasets_and_splits.py & test_models_and_eval.py (backend/cv/datasets/ not present).")

    test_targets = [
        "tests/sama/",
        *cv_tests,
        "tests/test_member2.py",
        "tests/test_person1_nlp.py",
        "tests/test_person2_nlp.py",
        "tests/test_person3_nlp.py",
        "tests/test_sequence_engine.py",
    ]
    existing = [t for t in test_targets if (PROJECT_ROOT / t).exists()]
    cmd = [sys.executable, "-m", "pytest", *existing, "-v"]
    rc = subprocess.call(cmd, cwd=PROJECT_ROOT)
    if rc != 0:
        raise RuntimeError(f"pytest exited with code {rc}")


STAGES = {
    "seed": ("STAGE 0: MEMBER 2 DB — Seed SQLite Evidence Store (LINE-1)", stage_seed_db),
    "cv": ("STAGE 0B: MEMBER 1 CV — Train PatchCore + EfficientNet-B0", stage_cv_train),
    "p1": ("STAGE 1: NLP P1 — Data hygiene, split, TF-IDF, tokenizer, SVM & NB", stage_person1),
    "p2": ("STAGE 2: NLP P2 — Simple RNN, Bi-LSTM, Bi-GRU + learning curves", stage_person2),
    "p3": ("STAGE 3: NLP P3 — 5-model evaluation, comparison, error analysis", stage_person3),
    "bench": ("STAGE 4: MEMBER 3 BENCHMARKS — NLP, 50+ RAG questions, 50 agent scenarios", stage_benchmarks),
    "test": ("STAGE 5: FULL TEST SUITE — Member 1 (CV) + Member 2 (TS/DB) + Member 3 (NLP/RAG/Agent)", stage_tests),
}


def wait_for_health(url: str, timeout_s: float = 30.0) -> bool:
    opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))
    deadline = time.time() + timeout_s
    while time.time() < deadline:
        try:
            with opener.open(url, timeout=2) as resp:
                if resp.status == 200:
                    return True
        except Exception:
            time.sleep(0.5)
    return False


def _find_npm() -> str:
    npm_bin = shutil.which("npm")
    if not npm_bin:
        raise FileNotFoundError("npm not found on PATH. Please install Node.js 18+ to run the Next.js frontend.")
    return npm_bin


def launch_full_stack(api_only: bool = False, dev_mode: bool = False) -> int:
    stage_seed_db()
    banner("Starting Unified FastAPI Backend -> http://127.0.0.1:8000 (Docs: /docs)")
    env = os.environ.copy()
    env["FM_API"] = "http://127.0.0.1:8000"
    env["NO_PROXY"] = "127.0.0.1,localhost"
    env["no_proxy"] = "127.0.0.1,localhost"
    if sys.platform == "win32" and (WEB_DIR / "win-readlink-fix.cjs").exists():
        existing_opts = env.get("NODE_OPTIONS", "").strip()
        shim = "--require ./win-readlink-fix.cjs"
        if shim not in existing_opts:
            env["NODE_OPTIONS"] = f"{existing_opts} {shim}".strip()

    api_proc = subprocess.Popen(
        [sys.executable, "-m", "uvicorn", "backend.api.app:app", "--host", "127.0.0.1", "--port", "8000"],
        cwd=PROJECT_ROOT,
        env=env,
    )

    try:
        if not wait_for_health("http://127.0.0.1:8000/v1/health"):
            print("[ERROR] FastAPI backend did not respond on http://127.0.0.1:8000/v1/health")
            return 1
        print("[OK] Unified FastAPI Backend is LIVE at http://127.0.0.1:8000")

        if api_only:
            print("Press Ctrl+C to stop the FastAPI server...")
            api_proc.wait()
            return api_proc.returncode or 0

        npm_bin = _find_npm()
        if not (WEB_DIR / "node_modules").exists():
            banner("Installing Next.js dependencies (first run only)...")
            rc = subprocess.call([npm_bin, "install"], cwd=WEB_DIR, env=env)
            if rc != 0:
                return rc

        has_build = (WEB_DIR / ".next" / "BUILD_ID").exists()
        next_cmd = "dev" if (dev_mode or not has_build) else "start"

        banner(f"Starting Next.js Unified UI ({next_cmd}) -> http://localhost:3000")
        print("Open your browser at: http://localhost:3000")
        print("All Screens (Overview + A-G) are connected to FastAPI on :8000.")
        print("Press Ctrl+C to stop both Frontend and Backend.")
        ui_rc = subprocess.call([npm_bin, "run", next_cmd], cwd=WEB_DIR, env=env)
        return ui_rc
    except KeyboardInterrupt:
        print("\nShutting down FactoryMind v2...")
        return 0
    finally:
        if api_proc.poll() is None:
            api_proc.terminate()
            try:
                api_proc.wait(timeout=5)
            except subprocess.TimeoutExpired:
                api_proc.kill()


def main() -> int:
    ap = argparse.ArgumentParser(description="Run the whole integrated FactoryMind v2 project.")
    ap.add_argument("--all", action="store_true", help="Run all pipelines/benchmarks, then launch Backend + Next.js.")
    ap.add_argument("--pipeline", action="store_true", help="Run offline pipelines & benchmarks only.")
    ap.add_argument("--skip-dl", action="store_true", help="Skip deep-learning retraining (stage p2).")
    ap.add_argument("--test", action="store_true", help="Run full pytest suite across Members 1, 2, and 3.")
    ap.add_argument("--api-only", action="store_true", help="Launch only the Unified FastAPI server.")
    ap.add_argument("--dev", action="store_true", help="Run Next.js in dev mode with hot-reload.")
    ap.add_argument("--only", choices=list(STAGES), help="Run one specific stage.")
    args = ap.parse_args()

    if args.only:
        order = [args.only]
    elif args.test and not (args.all or args.pipeline):
        order = ["seed", "test"]
    elif args.all or args.pipeline:
        order = ["seed", "cv", "p1", "p2", "p3", "bench"] + (["test"] if args.test else [])
        if args.skip_dl:
            order.remove("p2")
    else:
        return launch_full_stack(api_only=args.api_only, dev_mode=args.dev)

    banner("FACTORYMIND V2 — INTEGRATED PIPELINE RUN")
    results = []
    t_all = time.perf_counter()
    for key in order:
        title, fn = STAGES[key]
        banner(title)
        t0 = time.perf_counter()
        try:
            fn()
            results.append((title, "OK", time.perf_counter() - t0))
        except Exception as exc:
            traceback.print_exc()
            results.append((title, f"FAILED: {exc}", time.perf_counter() - t0))

    banner(f"SUMMARY ({time.perf_counter() - t_all:.1f}s)")
    for title, status, secs in results:
        print(f"  [{status if status == 'OK' else 'FAIL'}] {title}  ({secs:.1f}s)")
        if status != "OK":
            print(f"         {status}")

    if any(s != "OK" for _, s, _ in results):
        return 1

    if args.all:
        return launch_full_stack(api_only=False, dev_mode=args.dev)
    return 0


if __name__ == "__main__":
    sys.exit(main())
