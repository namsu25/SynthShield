"""One entry point.

python run.py              build everything if needed, then start the API and dashboard
python run.py pipeline     generate data, train, evaluate (about a minute)
python run.py robustness   repeat the experiment on six fresh worlds
python run.py external     test on the outside Nigerian dataset (download it first; see README)
python run.py api | dashboard | test
"""
import subprocess
import sys

from synthshield.config import DATA_DIR, MODEL_DIR, REPORT_DIR, ROOT

API = [sys.executable, "-m", "uvicorn", "synthshield.api:app", "--port", "8000"]
DASH = [sys.executable, "-m", "streamlit", "run", "dashboard/app.py", "--server.port", "8501", "--server.headless", "true"]


def pipeline():
    from synthshield.pipeline import run_pipeline
    r = run_pipeline()
    print(f"\n{'':28}{'PR-AUC':>8}{'Recall':>8}{'Precision':>11}{'FPR':>8}   (light-check threshold)")
    for k, name in (("rules", "Single-account rules"), ("tabular", "ML without graph"), ("graph", "SynthShield (ML + graph)")):
        m = r["models"][k]
        s = m["step_up"]
        print(f"{name:28}{m['pr_auc']:8.3f}{s['recall']:8.1%}{s['precision']:11.1%}{s['fpr']:8.2%}")


def serve():
    needed = [MODEL_DIR / "model.joblib", REPORT_DIR / "metrics.json", DATA_DIR / "dashboard_links.parquet"]
    if not all(p.exists() for p in needed):
        pipeline()
    print("\nDashboard: http://localhost:8501\nAPI docs:  http://localhost:8000/docs\nPress Ctrl+C to stop.\n", flush=True)
    procs = [subprocess.Popen(c, cwd=ROOT) for c in (API, DASH)]
    try:
        for p in procs:
            p.wait()
    except KeyboardInterrupt:
        pass
    finally:
        for p in procs:
            p.terminate()


def main():
    cmd = sys.argv[1] if len(sys.argv) > 1 else "serve"
    if cmd == "serve":
        serve()
    elif cmd == "pipeline":
        pipeline()
    elif cmd == "robustness":
        from synthshield.pipeline import run_robustness
        for k, v in run_robustness()["summary"].items():
            print(k, {m: f"{x['mean']:.3f} ± {x['sd']:.3f}" for m, x in v.items()})
    elif cmd == "external":
        from synthshield.external import run_external
        r = run_external()
        for part in ("mule_wallets", "transactions"):
            print(part, {k: round(v["pr_auc"], 3) for k, v in r[part]["models"].items()})
    elif cmd in ("api", "dashboard"):
        sys.exit(subprocess.call(API if cmd == "api" else DASH, cwd=ROOT))
    elif cmd == "test":
        sys.exit(subprocess.call([sys.executable, "-m", "pytest", "-q"], cwd=ROOT))
    else:
        sys.exit(__doc__)


if __name__ == "__main__":
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")
    main()
