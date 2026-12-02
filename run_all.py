#!/usr/bin/env python3
"""
run_all.py - run every analysis in the paper, in dependency order, into a fresh dated output directory.

Run from the directory holding .env, with the Python environment from requirements.txt.
A full run takes about 2.5 hours with 84 workers: start it under tmux/screen, or with nohup.

    python3 run_all.py --dry-run                    # print the plan; run nothing
    python3 run_all.py --quick                      # 1 CV repeat instead of 20, into results_quick_<date>/
    python3 run_all.py                              # as in the paper (bypass-adjusted), into results_<date>/
    python3 run_all.py --unadjusted                 # without bypass adjustment, into results_unadjusted_<date>/
    python3 run_all.py --root results_2026-12-01 --resume --from models
    python3 run_all.py --root results_2026-12-01 --resume --only decision_curves,aki_severity

--from, --only and --skip take step or stage names (see --dry-run). The run stops at the first failing
step; fix it and resume with --resume --from <step>. Each step writes <root>/logs/<nn>_<step>.log,
and <root>/manifest.json records the git commit, timings, package versions, settings and the
modification dates and sizes of the input files (no patient data).
"""
import argparse
import datetime as dt
import json
import os
import platform
import subprocess
import sys

REPO = os.path.dirname(os.path.abspath(__file__))
SCRIPTS = os.path.join(REPO, "scripts")
PY = sys.executable

try:
    from dotenv import load_dotenv
    load_dotenv()
except ImportError:
    pass

ENV_VARS = ["WORKINGDIR", "CLINICALDIR", "OLINKDIR", "METABOPREP_OLINK", "NGHDIR", "METABOLONDIR", "DATADIR"]
INPUTS = [  # (env var or None for the working directory, relative path): recorded in manifest.json
    ("WORKINGDIR", "outcomes_predictors.csv"),
    ("WORKINGDIR", "outcomes_predictors_230.csv"),
    ("WORKINGDIR", "metabolon_data.tsv"),
    ("WORKINGDIR", "metabolon_features.tsv"),
    ("OLINKDIR", "olink_sample_key.csv"),
    ("METABOPREP_OLINK", "qc/data.tsv"),
    ("METABOPREP_OLINK", "qc/features.tsv"),
    ("NGHDIR", "data.tsv"),
    ("NGHDIR", "nightingale_sample_key.csv"),
    ("NGHDIR", "features.tsv"),
    ("CLINICALDIR", "creatinine.csv"),
    ("CLINICALDIR", "omacs_database.xlsx"),
    ("CLINICALDIR", "risk_score_variables.xlsx"),
]
PACKAGES = ["pandas", "numpy", "sklearn", "scipy", "statsmodels", "shap", "seaborn", "matplotlib", "adjustText"]
# OMACS database with the bypass variables (read by the bypass analyses and Table 1)
CPB_DATA_FILE = os.path.abspath(os.path.join(os.environ.get("CLINICALDIR", "."), "omacs_database.xlsx"))


def steps(root, outcomes_file):
    """(stage, step, command) in dependency order. Stages match the folders in scripts/."""
    def py(script, *args):
        return [PY, os.path.join(SCRIPTS, script)] + list(args)

    def r(script):
        return ["Rscript", os.path.join(SCRIPTS, script)]

    return [
        # 01 risk scores -> risk_scores/
        ("scores", "cleveland_score", py("01_scores/cleveland_score.py")),
        ("scores", "poaf_score", py("01_scores/poaf_score.py")),
        # 02 cohort description -> participant_flow/, table_one/
        ("cohort", "participant_flow", py("02_cohort/participant_flow.py")),
        ("cohort", "table_one", r("02_cohort/table_one.R")),
        ("cohort", "table_one_detailed", r("02_cohort/table_one_detailed.R")),
        # 03 response to surgery, and case-control differences in it -> surgery_response_<platform>/
        ("surgery_response", "response_prot", py("03_surgery_response/response_prot.py")),
        ("surgery_response", "response_metabolon", py("03_surgery_response/response_metabolon.py")),
        ("surgery_response", "response_nightingale", py("03_surgery_response/response_nightingale.py")),
        ("surgery_response", "pathway_enrichment", py("03_surgery_response/pathway_enrichment.py")),
        ("surgery_response", "volcano_combined", py("03_surgery_response/volcano_combined.py")),
        # 04 prediction models, 20 x 3-fold cross-validation (the long part) -> models_<platform>/
        ("models", "models_prot", py("04_models/models_prot.py")),
        ("models", "models_metabolon", py("04_models/models_metabolon.py")),
        ("models", "models_nightingale", py("04_models/models_nightingale.py")),
        ("models", "models_multi_metabolon", py("04_models/models_multi_metabolon.py")),
        ("models", "models_multi_nightingale", py("04_models/models_multi_nightingale.py")),
        # 05 model evaluation (reads models_<platform>/; post hoc steps use HEADLINE_MODELS) -> final_models/, shap_importance/
        ("evaluation", "compare_prot", py("05_evaluation/compare_prot.py")),
        ("evaluation", "compare_metabolon", py("05_evaluation/compare_metabolon.py")),
        ("evaluation", "compare_nightingale", py("05_evaluation/compare_nightingale.py")),
        ("evaluation", "compare_multi_metabolon", py("05_evaluation/compare_multi_metabolon.py")),
        ("evaluation", "compare_multi_nightingale", py("05_evaluation/compare_multi_nightingale.py")),
        ("evaluation", "forest_prot", py("05_evaluation/forest_prot.py")),
        ("evaluation", "benchmark_cleveland", py("05_evaluation/benchmark_risk_scores.py", "--score", "cleveland")),
        ("evaluation", "benchmark_poaf", py("05_evaluation/benchmark_risk_scores.py", "--score", "poaf")),
        ("evaluation", "roc_curves", py("05_evaluation/roc_curves.py")),
        ("evaluation", "decision_curves", py("05_evaluation/decision_curves.py")),
        ("evaluation", "selection_consistency", py("05_evaluation/selection_consistency.py")),
        ("evaluation", "shap_importance", py("05_evaluation/shap_importance.py")),
        ("evaluation", "calibration", py("05_evaluation/calibration.py", "--outcome", "kidneyinj", "--headline",
                                         "--invert_recalibration")),
        ("evaluation", "aki_severity", py("05_evaluation/aki_severity.py")),
        ("evaluation", "final_model", py("05_evaluation/final_model.py")),
        ("evaluation", "protein_patterns", py("05_evaluation/protein_patterns.py")),
        ("evaluation", "af_nominal_table", py("05_evaluation/af_nominal_table.py")),
        # 06 sensitivity analyses -> bypass_adjustment/, supp_table_bypass_sensitivity_*.csv, bypass_descriptives/, creatinine_leakage/
        ("sensitivity", "bypass_adjustment_aki", py("06_sensitivity/bypass_adjustment.py", "--outcome", "kidneyinj")),
        ("sensitivity", "bypass_table", py("06_sensitivity/bypass_table.py")),
        ("sensitivity", "bypass_adjustment_af", py("06_sensitivity/bypass_adjustment.py", "--outcome", "af2")),
        ("sensitivity", "bypass_descriptives", py("06_sensitivity/bypass_descriptives.py", "--file", CPB_DATA_FILE, "--ids-file",
                                                  os.path.join(root, "bypass_adjustment", "kidneyinj", "analysis_sample.csv"),
                                                  "--out", os.path.join(root, "bypass_descriptives"))),
        ("sensitivity", "creatinine_leakage", py("06_sensitivity/creatinine_leakage.py")),
    ]


def now():
    return dt.datetime.now().isoformat(timespec="seconds")


def git_info():
    def git(*args):
        try:
            return subprocess.check_output(["git", "-C", REPO] + list(args), universal_newlines=True).strip()
        except (OSError, subprocess.CalledProcessError):
            return None
    dirty = git("status", "--porcelain", "--untracked-files=no")
    return {"commit": git("rev-parse", "HEAD"), "branch": git("rev-parse", "--abbrev-ref", "HEAD"),
            "uncommitted_changes": dirty.splitlines() if dirty else []}


def versions():
    out = {"python": platform.python_version(), "executable": PY, "platform": platform.platform()}
    for mod in PACKAGES:
        try:
            m = __import__(mod)
            out[mod] = getattr(m, "__version__", "installed")
        except ImportError:
            out[mod] = "NOT INSTALLED"
    try:
        out["R"] = subprocess.check_output(["Rscript", "--version"], stderr=subprocess.STDOUT,
                                           universal_newlines=True).strip()
    except OSError:
        out["R"] = "Rscript not found"
    return out


def input_files():
    rows = []
    for var, rel in INPUTS:
        path = os.path.join(os.environ.get(var) or ".", rel) if var else rel
        row = {"var": var or "cwd", "path": path, "exists": os.path.exists(path)}
        if row["exists"]:
            st = os.stat(path)
            row.update(size_bytes=st.st_size, modified=dt.datetime.fromtimestamp(st.st_mtime).isoformat(timespec="seconds"))
        rows.append(row)
    return rows


def select(plan, start, only, skip):
    names = {s for s, _, _ in plan} | {n for _, n, _ in plan}
    for arg in [start] + (only or []) + (skip or []):
        if arg and arg not in names:
            sys.exit(f"unknown step or stage: {arg} (see --dry-run)")
    if start:
        first = next(i for i, (s, n, _) in enumerate(plan) if start in (s, n))
        plan = plan[first:]
    if only:
        plan = [p for p in plan if p[0] in only or p[1] in only]
    if skip:
        plan = [p for p in plan if p[0] not in skip and p[1] not in skip]
    return plan


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--root", help="output directory (default: results_<date>; results_quick_<date> with --quick; results_unadjusted_<date> with --unadjusted)")
    ap.add_argument("--resume", action="store_true", help="allow an existing --root (continue a run)")
    ap.add_argument("--from", dest="start", help="start at this step or stage")
    ap.add_argument("--only", help="comma-separated steps or stages to run")
    ap.add_argument("--skip", help="comma-separated steps or stages to leave out")
    ap.add_argument("--quick", action="store_true", help="1 CV repeat instead of 20 (OMACS_DRY_RUN=1), to check a run end to end")
    ap.add_argument("--unadjusted", action="store_true",
                    help="don't adjust models and case-control tests for bypass (OMACS_CPB_ADJUST=0; the paper is adjusted)")
    ap.add_argument("--dry-run", action="store_true", help="print the plan and exit")
    ap.add_argument("--jobs", type=int, default=60, help="parallel CV workers per model script (N_JOBS; default 60)")
    ap.add_argument("--outcomes-file", default=os.path.join(os.environ.get("WORKINGDIR", "."), "outcomes_predictors_230.csv"),
                    help="cohort file (OUTCOMES_FILE; default: the 230-patient file in WORKINGDIR)")
    a = ap.parse_args()

    today = dt.date.today().isoformat()
    cpb = not a.unadjusted
    root = os.path.abspath(a.root or ("results_quick_" if a.quick else "results_") + ("" if cpb else "unadjusted_") + today)
    mode = ("quick" if a.quick else "full") + ("+cpb" if cpb else "")
    plan = select(steps(root, a.outcomes_file), a.start,
                  a.only.split(",") if a.only else None, a.skip.split(",") if a.skip else None)
    env = dict(os.environ, OUTPUT_ROOT=root, OUTCOMES_FILE=a.outcomes_file, N_JOBS=str(a.jobs),
               OMACS_DRY_RUN="1" if a.quick else "0", OMACS_CPB_ADJUST="1" if cpb else "0",
               CPB_FILE=CPB_DATA_FILE, MPLBACKEND="Agg", PYTHONUNBUFFERED="1",
               PYTHONPATH=os.pathsep.join(p for p in [REPO, os.environ.get("PYTHONPATH")] if p))  # for omacs_data_loader

    print(f"output root : {root}{'  (quick: 1 CV repeat)' if a.quick else ''}")
    print(f"mode        : {mode}{'  (adjusted for bypass)' if cpb else '  (not adjusted for bypass)'}")
    print(f"cohort file : {a.outcomes_file}")
    print(f"interpreter : {PY}; N_JOBS={a.jobs}")
    for i, (stage, name, cmd) in enumerate(plan, 1):
        print(f"  {i:2d}. [{stage:16s}] {name:26s} {' '.join(cmd[1:]).replace(SCRIPTS + os.sep, '')}")
    if a.dry_run:
        return
    if not os.path.isfile(a.outcomes_file):
        sys.exit(f"cohort file not found: {a.outcomes_file}")
    if os.path.exists(root) and not a.resume:
        sys.exit(f"{root} already exists; pass --resume to continue it, or choose another --root")
    os.makedirs(os.path.join(root, "logs"), exist_ok=True)

    manifest_path = os.path.join(root, "manifest.json")
    manifest = {"runs": []}
    if os.path.exists(manifest_path):
        with open(manifest_path) as f:
            manifest = json.load(f)
        earlier = manifest["runs"][0]["mode"] if manifest["runs"] else None
        if earlier and earlier != mode:
            sys.exit(f"{root} holds a '{earlier}' run; resume it with the same options "
                     f"(--quick: {'quick' in earlier}; --unadjusted: {'cpb' not in earlier})")
    run = {"started": now(), "mode": mode, "argv": sys.argv[1:], "cwd": os.getcwd(),
           "git": git_info(), "versions": versions(),
           "settings": {k: env.get(k) for k in ENV_VARS + ["OUTPUT_ROOT", "OUTCOMES_FILE", "N_JOBS", "OMACS_DRY_RUN",
                                                            "OMACS_CPB_ADJUST", "CPB_FILE"]},
           "inputs": input_files(), "steps": []}
    manifest["runs"].append(run)
    if run["git"]["uncommitted_changes"]:
        print(f"WARNING: uncommitted changes in tracked files: {run['git']['uncommitted_changes']}")

    def save():
        with open(manifest_path, "w") as f:
            json.dump(manifest, f, indent=2)

    all_names = [n for _, n, _ in steps(root, a.outcomes_file)]
    status = 0
    for stage, name, cmd in plan:
        log_path = os.path.join(root, "logs", f"{all_names.index(name) + 1:02d}_{name}.log")
        step = {"stage": stage, "step": name, "command": cmd, "log": log_path, "start": now()}
        run["steps"].append(step)
        save()
        print(f"[{step['start']}] {name} ...", flush=True)
        t0 = dt.datetime.now()
        with open(log_path, "a") as log:
            log.write(f"\n===== {step['start']}  {' '.join(cmd)}\n")
            log.flush()
            step["returncode"] = subprocess.call(cmd, stdout=log, stderr=subprocess.STDOUT, env=env)
        step["end"] = now()
        step["seconds"] = round((dt.datetime.now() - t0).total_seconds())
        save()
        print(f"    {'ok' if step['returncode'] == 0 else 'FAILED (exit %d)' % step['returncode']} "
              f"in {step['seconds']}s  log: {os.path.relpath(log_path)}", flush=True)
        if step["returncode"] != 0:
            print(f"Stopped. Fix the problem, then: python3 run_all.py --root {root} --resume --from {name}")
            status = 1
            break
    run["finished"] = now()
    save()
    sys.exit(status)


if __name__ == "__main__":
    main()
