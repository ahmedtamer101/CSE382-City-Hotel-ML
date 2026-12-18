"""CLI routes for verified evidence, fitted prediction and explicit legacy workflows."""

from argparse import SUPPRESS
import json
from pathlib import Path
import subprocess
import sys


ROOT = Path(__file__).resolve().parents[2]
TASKS = ("regression", "classification", "clustering")
SUPERVISED = TASKS[:2]


def run_module(module, arguments):
    return subprocess.run([sys.executable, "-B", "-m", module, *map(str, arguments)],
                          cwd=ROOT, check=False).returncode


def show_table(title, data):
    print(f"\n{title}\n{data.to_string(index=False)}")


def analyze_command(args):
    from .results import STRUCTURAL_TABLES, historical_eda, load_csv, structural_read

    if args.data is not None or args.out is not None:
        if args.out is None:
            raise ValueError("Provide --out with a new directory for structural EDA.")
        return run_module("src.data.eda", ["--data", (args.data or ROOT / "data/H2.csv").resolve(),
                                         "--out", args.out.resolve()])
    print("City Hotel H2 | 79,330 bookings | 31 source variables")
    for name, title in STRUCTURAL_TABLES.items():
        show_table(title, load_csv(structural_read(name)))
    show_table("Historical full-H2 aggregate quality, including duplicates",
               historical_eda("quality_checks.csv"))
    return 0


def prepare_command(args):
    if not args.task or args.manifest is None or args.output_dir is None:
        raise ValueError("Preprocessing now uses an attested development manifest. "
                         "Supply --task, --manifest and --output-dir.")
    if args.config or args.raw:
        raise ValueError("Use the attested development manifest for the corrected preprocessing workflow.")
    return run_module("src.preprocessing.run", ["--task", args.task, "--manifest", args.manifest.resolve(),
                                                "--output-dir", args.output_dir.resolve()])


def historical_output(task, directory):
    from .results import load_csv, load_json

    print(f"Historical {task} results from {directory}")
    names = ["comparison.csv", "tuning_results.json", "threshold.json"]
    if task == "clustering":
        names += ["baseline_metrics.json", "evaluation_metrics.json", "cluster_profiles.csv",
                  "baseline_cluster_sizes.csv"]
    found = False
    for name in names:
        path = directory / task / name
        if path.is_file():
            data = path.read_bytes()
            if path.suffix == ".csv":
                show_table(name, load_csv(data))
            else:
                print(f"\n{name}\n{json.dumps(load_json(data), indent=2)}")
            found = True
    if not found:
        print(f"No recognized historical files for {task}.")
    return found


def supervised_results(task, *, tuning=False, family="all"):
    from .inference import MODEL_NAMES, selected_entry
    from .results import (HOLDOUT_UNAVAILABLE, SUPERVISED_FILES, final_comparison, final_publication,
                          representation_manifest, publication, supervised_search)

    evidence = publication(task)
    files = SUPERVISED_FILES[task]
    print(f"\nCorrected {task} development results")
    if tuning:
        searches = supervised_search(task, evidence)
        if family != "all":
            if family not in searches:
                raise ValueError(f"Unknown search family {family!r}. Choose from: {', '.join(searches)}.")
            searches = {family: searches[family]}
        print(json.dumps(searches, indent=2))
        for title, name in (("Search candidates", "search"), ("Fit and search durations (seconds)", "timing")):
            table = evidence.table(files[name])
            show_table(title, table if family == "all" else table.loc[table["family"].eq(family)])
    else:
        manifest = representation_manifest()
        entry = selected_entry(task, manifest)
        criterion = manifest["development_recommendations"][task]["criterion"]
        print(f"Selected model: {MODEL_NAMES[task]} | original representation | grouped CV {criterion.upper()}")
        print(json.dumps(entry["parameters"], indent=2))
        show_table("Grouped development cross-validation", evidence.table(files["cv"]))
        show_table("Development validation", evidence.table(files["validation"]))
        for name in files["figures"]:
            print(f"Saved diagnostic: {evidence.directory / name}")
        final = final_publication()
        if final is None:
            print(HOLDOUT_UNAVAILABLE)
        else:
            partitions, holdout = final_comparison(task, final)
            show_table("Grouped CV, development validation and final holdout", partitions)
            show_table("Final supervised holdout metrics", holdout)


def clustering_results(algorithm=None):
    from .results import publication

    evidence = publication("clustering")
    matched = evidence.table("matched-algorithm-comparison.csv")
    matched_view = matched if algorithm is None else matched.loc[matched["family"].eq(algorithm)]
    cols = ["group", "role", "fit_rows", "evaluation_rows", "k", "silhouette", "davies_bouldin"]
    print("\nRetrospective clustering on the fitted 45-feature representation.")
    print("Ward has fitted sample memberships and no native prediction for unseen bookings.")
    if not matched_view.empty:
        show_table("Matched 3,000-booking comparison", matched_view[cols])
    groups = set(matched_view["group"])
    if algorithm in (None, "kmeans"):
        full = evidence.table("full-kmeans-comparison.csv")
        show_table("Full-H2 K-Means (silhouette on sample, full-H2 DBI in the final column)",
                   full[[*cols, "full_h2_davies_bouldin"]])
        groups.add("full-kmeans")
    for name in ("optimization-candidates.csv", "durations.csv", "cluster-sizes.csv", "cluster-profiles.csv"):
        table = evidence.table(name)
        show_table(name, table.loc[table["group"].isin(groups)])
    for name in evidence.figures("figures/"):
        if name.count("/") == 1:
            print(f"Saved clustering figure: {evidence.directory / name}")


def compare_command(args):
    from .results import publication

    tasks = TASKS if args.task == "all" else (args.task,)
    if args.outputs:
        found = [historical_output(task, args.outputs) for task in tasks]
        return 0 if any(found) else 1
    failures = 0
    for task in tasks:
        try:
            if task == "clustering":
                clustering_results()
            else:
                supervised_results(task)
                if args.command == "compare":
                    supervised_results(task, tuning=True)
        except (OSError, ValueError) as exc:
            print(exc, file=sys.stderr)
            failures += 1
    if args.task == "all":
        try:
            evidence = publication("reduction")
            for name in ("grouped-cv-comparison.csv", "validation-comparison.csv", "dimensions.csv",
                         "pca-explained-variance.csv", "computational-cost.csv"):
                show_table(f"PCA and LDA · {name}", evidence.table(name))
            for name in evidence.figures():
                print(f"Saved reduction figure: {evidence.directory / name}")
        except (OSError, ValueError) as exc:
            print(exc, file=sys.stderr)
            failures += 1
    return int(failures > 0)


def cluster_command(args):
    if args.run_baseline:
        if args.algorithm not in (None, "kmeans") or args.output_dir is None or args.view or args.outputs:
            raise ValueError("Use --run-baseline --algorithm kmeans --output-dir with a new directory.")
        return run_module("src.clustering.experiment",
                          ["--dataset", (args.dataset or ROOT / "data/H2.csv").resolve(),
                           "--output-dir", args.output_dir.resolve()])
    if args.dataset is not None or args.output_dir is not None:
        raise ValueError("Dataset and output overrides require an explicit --run-baseline.")
    if args.outputs:
        return 0 if historical_output("clustering", args.outputs) else 1
    if args.algorithm == "dbscan":
        raise ValueError("No verified DBSCAN run is available. Choose kmeans, agglomerative or gmm.")
    clustering_results(args.algorithm)
    return 0


def training_command(args):
    if not args.task:
        print("Training without a task is not implemented yet. No machine-learning work was run.")
        return 2
    if args.command == "tune":
        supervised_results(args.task, tuning=True, family=args.model)
        return 0
    module = "src.regression.experiment" if args.task == "regression" else "src.classification.experiment"
    print(f"Controlled training entry point: python -m {module} --help")
    print("Use the archived guide to reproduce the original verified run.")
    return 0


def predict_command(args):
    from .inference import load_selected, score_booking, validate_booking
    from .results import load_json

    if args.booking is None:
        raise ValueError("Provide --booking with a JSON file containing one confirmation-v1 booking.")
    booking = load_json(args.booking.read_bytes())
    validate_booking(booking)
    result = score_booking(args.task, load_selected(args.task), booking)
    print(json.dumps(result))
    return 0


def preflight_command(args):
    from src.dimensionality_reduction.models import RAW_EXAMPLES

    from .inference import load_selected, score_booking
    from .results import (HISTORICAL_EDA, HOLDOUT_STATUS, HOLDOUT_UNAVAILABLE, STRUCTURAL_FIGURES,
                          STRUCTURAL_TABLES, corrected_baselines, final_publication, historical_eda,
                          structural_read)

    checks = []
    for task in (*TASKS, "reduction"):
        checks.append((f"{task.capitalize()} aggregate evidence", check_publication, (task,)))
    checks.append(("Corrected baseline evidence", corrected_baselines, ()))
    for name in (*STRUCTURAL_TABLES, *STRUCTURAL_FIGURES):
        checks.append((f"Structural EDA {name}", structural_read, (name,)))
    for name in ("quality_checks.csv", *(f"cancel_by_{field}.csv" for field in HISTORICAL_EDA)):
        checks.append((f"Historical EDA {name}", historical_eda, (name,)))
    failures = 0
    for label, check, arguments in checks:
        try:
            check(*arguments)
            print(f"OK | {label}")
        except (OSError, ValueError) as exc:
            print(f"ERROR | {label} | {exc}", file=sys.stderr)
            failures += 1
    for task in SUPERVISED:
        try:
            model = load_selected(task)
            result = score_booking(task, model, RAW_EXAMPLES[0])
            print(f"OK | {task.capitalize()} trusted pipeline and synthetic prediction | {json.dumps(result)}")
        except (OSError, ValueError) as exc:
            print(f"ERROR | {task.capitalize()} prediction | {exc}", file=sys.stderr)
            failures += 1
    try:
        final = final_publication()
        if final is not None:
            for name in final.files:
                final.read(name)
        print(HOLDOUT_STATUS if final is not None else HOLDOUT_UNAVAILABLE)
    except (OSError, ValueError) as exc:
        print(f"ERROR | Final holdout aggregate evidence | {exc}", file=sys.stderr)
        failures += 1
    print("Application preflight passed." if not failures else f"Application preflight failed ({failures} checks).")
    return int(failures > 0)


def check_publication(task):
    from .results import publication

    evidence = publication(task)
    for name in evidence.files:
        evidence.read(name)


def register_commands(subparsers):
    analyze = subparsers.add_parser("analyze", help="View saved EDA or explicitly generate structural EDA.")
    analyze.add_argument("--data", type=Path)
    analyze.add_argument("--out", type=Path)
    analyze.set_defaults(handler=analyze_command)

    prepare = subparsers.add_parser("prepare", help="Run controlled development preprocessing.")
    prepare.add_argument("--task", choices=SUPERVISED)
    prepare.add_argument("--manifest", type=Path)
    prepare.add_argument("--output-dir", type=Path)
    prepare.add_argument("--config", type=Path, help=SUPPRESS)
    prepare.add_argument("--raw", type=Path, help=SUPPRESS)
    prepare.set_defaults(handler=prepare_command)

    compare = subparsers.add_parser("compare", help="Display saved model and tuning comparisons.")
    compare.add_argument("--task", choices=(*TASKS, "all"), default="all")
    compare.add_argument("--outputs", type=Path, help="Explicit legacy aggregate output directory.")
    compare.set_defaults(handler=compare_command)

    evaluate = subparsers.add_parser("evaluate", help="Display saved supervised or clustering evaluation.")
    evaluate.add_argument("--task", choices=TASKS, required=True)
    evaluate.add_argument("--outputs", type=Path, help="Explicit legacy aggregate output directory.")
    evaluate.set_defaults(handler=compare_command)

    cluster = subparsers.add_parser("cluster", help="View saved retrospective clustering results.")
    cluster.add_argument("--algorithm", choices=("kmeans", "agglomerative", "gmm", "dbscan"))
    cluster.add_argument("--view", action="store_true", help="View saved analysis (default).")
    cluster.add_argument("--outputs", type=Path, help="Explicit legacy aggregate output directory.")
    cluster.add_argument("--run-baseline", action="store_true", help="Explicitly rerun historical K-Means.")
    cluster.add_argument("--dataset", type=Path)
    cluster.add_argument("--output-dir", type=Path)
    cluster.set_defaults(handler=cluster_command)

    for name, help_text in (("train", "Show the controlled training entry point."),
                            ("tune", "Inspect saved hyperparameter search results.")):
        command = subparsers.add_parser(name, help=help_text)
        command.add_argument("--task", choices=SUPERVISED)
        command.add_argument("--model", default="all", help="Model family, or all families.")
        command.set_defaults(handler=training_command)

    predict = subparsers.add_parser("predict", help="Score a booking using a verified fitted pipeline.")
    predict.add_argument("--task", choices=SUPERVISED, required=True)
    predict.add_argument("--booking", type=Path, help="JSON file with one raw booking.")
    predict.set_defaults(handler=predict_command)

    preflight = subparsers.add_parser("preflight", help="Check saved evidence, artifacts and synthetic inference.")
    preflight.set_defaults(handler=preflight_command)
