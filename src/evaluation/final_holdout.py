"""Run the frozen final holdout protocol in the approved restricted workspace."""

import argparse
from contextlib import contextmanager
import csv
from datetime import datetime, timezone
import json
import os
from pathlib import Path
import shutil
from subprocess import CalledProcessError
import sys

import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits

from src.preprocessing.development import fingerprints
from src.preprocessing.io import file_sha256, publish_run
from src.preprocessing.pipelines import confirmation_inputs

from . import final_evidence as evidence
from . import final_protocol as protocol
from .final_protocol import require


MEMBERSHIP = "GroupId"


def write_json(path, payload):
    with path.open("x", encoding="utf-8", newline="\n") as stream:
        json.dump(payload, stream, indent=2, allow_nan=False)
        stream.write("\n")


def sequence_digest(values):
    return protocol.digest(json.dumps(list(values), separators=(",", ":")).encode("utf-8"))


def projected_archive(attestation, task, columns, *, target=None):
    require(target is None or target == protocol.TASKS[task], "Requested target differs from the approved task.")
    path = Path(attestation["holdout_path"])
    fields = [*columns, MEMBERSHIP]
    if target is not None:
        fields.append(target)
    try:
        protocol.archive_stat(path, attestation)
        with path.open(encoding="utf-8-sig", newline="") as stream:
            header = next(csv.reader(stream), [])
            require(len(header) == len(set(header)) and "" not in header and set(fields) <= set(header),
                    "Archive fields are incomplete or ambiguous.")
            stream.seek(0)
            types = {"Agent": "string", MEMBERSHIP: "string"}
            if target == "ADR":
                types[target] = "string"
            data = pd.read_csv(stream, usecols=fields, dtype=types)
        protocol.archive_stat(path, attestation)
        rows = attestation["holdout_rows"]
        require(data.index.equals(pd.RangeIndex(rows)) and data[MEMBERSHIP].notna().all(),
                "Archive membership or physical row order differs.")
        groups = data[MEMBERSHIP].to_numpy(dtype=str)
        require(sequence_digest(f"{i}:{group}" for i, group in enumerate(groups))
                == attestation["holdout_roster_sha256"], "Ordered roster checksum differs.")
        # Reuse exactly the same canonical fingerprint and sequence format as predictor-only isolation.
        require(sequence_digest(fingerprints(data, task)) == attestation["projection_sha256"],
                "Ordered predictor projection checksum differs.")
        frame = confirmation_inputs(data, task)
        actual = evidence.validate_actual(task, data[target], rows) if target is not None else None
    except (ValueError, TypeError, OverflowError, OSError, UnicodeError, csv.Error):
        raise ValueError(f"{task.capitalize()} archive projection or attestation failed. Contact Mohamed.") from None
    return frame, groups, actual


def authorized_inputs(scope, manifest):
    # Both predictor projections must pass before either target is requested.
    for task, attestation in scope["archive_attestations"].items():
        projected_archive(attestation, task, manifest["tasks"][task]["columns"])
    return {task: projected_archive(attestation, task, manifest["tasks"][task]["columns"],
                                    target=protocol.TASKS[task])
            for task, attestation in scope["archive_attestations"].items()}


@contextmanager
def exclusive_run(run):
    """Hold an OS lock for the entire operation. Windows releases it on process exit."""
    with (run / "operation.lock").open("a+b") as stream:
        if os.name == "nt":
            import msvcrt

            stream.seek(0)
            try:
                msvcrt.locking(stream.fileno(), msvcrt.LK_NBLCK, 1)
            except OSError:
                raise ValueError("Another operation already holds the restricted run lock.") from None
            try:
                yield
            finally:
                stream.seek(0)
                msvcrt.locking(stream.fileno(), msvcrt.LK_UNLCK, 1)
        else:
            import fcntl

            try:
                fcntl.flock(stream, fcntl.LOCK_EX | fcntl.LOCK_NB)
            except BlockingIOError:
                raise ValueError("Another operation already holds the restricted run lock.") from None
            yield


def request_scope(local, manifest, folder, operator, recipients):
    record = protocol.scope_record(local, manifest, operator, recipients)
    with publish_run(folder) as staged:
        write_json(staged / "authorization-scope.json", record)
    return file_sha256(folder / "authorization-scope.json")


def initialize(run, binding):
    with publish_run(run) as staged:
        write_json(staged / "initialized.json", binding)
        for name in ("attempts", "cohorts", "predictions"):
            (staged / name).mkdir()


def confirm_initialized(run, binding):
    require((run / "initialized.json").is_file(), "Initialize the authorized run first.")
    require(protocol.read_json(run / "initialized.json") == binding,
            "The initialized authorization records or protocol have changed.")


def register_attempt(run, binding, recovery):
    attempts = sorted((run / "attempts").glob("attempt-*.json"))
    if attempts:
        require(recovery is not None and recovery.is_file(),
                "Before retrying, obtain Mohamed's written recovery record for the preceding attempt.")
        last = attempts[-1]
        record = protocol.read_json(recovery)
        require(record.get("custodian") == "Mohamed" and record.get("statement") == protocol.RECOVERY_STATEMENT
                and record.get("scope_sha256") == binding["scope_sha256"]
                and record.get("failed_attempt_sha256") == file_sha256(last)
                and all(isinstance(record.get(k), str) and record[k].strip()
                        for k in ("failure", "written_record_ref")),
                "The recovery authorization does not match the preceding attempt and frozen scope.")
    else:
        require(recovery is None, "No prior scoring attempt is recorded.")
    attempt = run / "attempts" / f"attempt-{len(attempts) + 1:04}.json"
    write_json(attempt, {"utc": datetime.now(timezone.utc).isoformat(), **binding,
                         "recovery_sha256": file_sha256(recovery) if recovery else None})


def save_checkpoint(folder, filename, **fields):
    with publish_run(folder) as staged:
        path = staged / filename
        np.savez(path, **fields, allow_pickle=False)
        write_json(staged / "checksum.json", {filename: file_sha256(path)})


def load_checkpoint(folder, filename):
    path = folder / filename
    checksum = protocol.read_json(folder / "checksum.json")[filename]
    protocol.require_hash(path, checksum, filename)
    with np.load(path, allow_pickle=False) as payload:
        return dict(payload), checksum


def save_cohorts(run, inputs):
    for task, (frame, groups, actual) in inputs.items():
        folder = run / "cohorts" / task
        fields = {"row_ordinal": frame.index.to_numpy(), "group_id": groups, "actual": actual}
        if folder.exists():
            previous, _ = load_checkpoint(folder, "roster-target.npz")
            require(set(fields) == set(previous) and all(np.array_equal(v, previous[k]) for k, v in fields.items()),
                    "The protected target or roster changed after an earlier attempt.")
        else:
            save_checkpoint(folder, "roster-target.npz", **fields)


def score_missing(local, run, manifest, inputs):
    for name, record in manifest["artifacts"].items():
        task = record["task"]
        folder = run / "predictions" / name
        frame, _, _ = inputs[task]
        if folder.exists():
            # A checked, committed prediction is reused after an interruption.
            load_checkpoint(folder, "scores.npz")
            continue
        model = protocol.load_pipeline(local, record, manifest["tasks"][task]["columns"])
        with threadpool_limits(limits=manifest["native_threads"]):
            scores = evidence.score_pipeline(task, model, frame)
        save_checkpoint(folder, "scores.npz", row_ordinal=frame.index.to_numpy(), score=scores,
                        decision=evidence.private_decisions(task, scores), artifact_sha256=np.str_(record["sha256"]))


def completed_predictions(run, manifest, scope):
    cohorts, cohort_hashes = {}, {}
    for task, attestation in scope["archive_attestations"].items():
        cohort, checksum = load_checkpoint(run / "cohorts" / task, "roster-target.npz")
        count = attestation["holdout_rows"]
        groups = cohort["group_id"]
        require(set(cohort) == {"row_ordinal", "group_id", "actual"}
                and np.array_equal(cohort["row_ordinal"], np.arange(count)) and groups.shape == (count,)
                and sequence_digest(f"{i}:{group}" for i, group in enumerate(groups))
                == attestation["holdout_roster_sha256"], "The saved cohort does not match its attested roster.")
        cohorts[task] = evidence.validate_actual(task, cohort["actual"], count)
        cohort_hashes[task] = checksum

    predictions, prediction_hashes, results = {}, {}, {}
    for name, record in manifest["artifacts"].items():
        entry, checksum = load_checkpoint(run / "predictions" / name, "scores.npz")
        task = record["task"]
        actual = cohorts[task]
        require(set(entry) == {"row_ordinal", "score", "decision", "artifact_sha256"}
                and np.array_equal(entry["row_ordinal"], np.arange(len(actual)))
                and entry["artifact_sha256"].item() == record["sha256"],
                "Saved prediction alignment or pipeline identity differs.")
        scores = evidence.validate_scores(task, entry["score"], len(actual))
        require(np.array_equal(entry["decision"], evidence.private_decisions(task, scores)),
                "Saved cancellation decisions differ from the frozen threshold.")
        predictions[name] = (actual, scores)
        prediction_hashes[name] = checksum
        results[name] = evidence.evaluate(task, actual, scores)
    return predictions, results, {"cohort_sha256": cohort_hashes, "prediction_sha256": prediction_hashes}


def finish(run, manifest, scope):
    predictions, results, private = completed_predictions(run, manifest, scope)
    with publish_run(run / "completed") as staged:
        aggregate = staged / "aggregate"
        aggregate.mkdir()
        for name, text in evidence.aggregate_tables(manifest, results).items():
            (aggregate / name).write_text(text, encoding="utf-8", newline="\n")
        for name, (actual, scores) in predictions.items():
            evidence.write_diagnostic(aggregate / f"{name}.png", manifest["artifacts"][name],
                                      actual, scores, results[name], manifest["figures"])
        aggregate_hashes = {f.name: file_sha256(f) for f in sorted(aggregate.iterdir())}
        write_json(staged / "integrity.json", private | {"aggregate_sha256": aggregate_hashes})


def verify_completed(run, manifest, scope):
    completed = run / "completed"
    aggregate = completed / "aggregate"
    saved = protocol.read_json(completed / "integrity.json")
    _, results, private = completed_predictions(run, manifest, scope)
    require(saved["cohort_sha256"] == private["cohort_sha256"]
            and saved["prediction_sha256"] == private["prediction_sha256"],
            "Completed private checkpoint hashes differ.")
    tables = evidence.aggregate_tables(manifest, results)
    expected = {*tables, *(f"{name}.png" for name in manifest["artifacts"])}
    require(set(saved["aggregate_sha256"]) == expected and {path.name for path in aggregate.iterdir()} == expected,
            "The completed aggregate inventory differs.")
    for name, checksum in saved["aggregate_sha256"].items():
        protocol.require_hash(aggregate / name, checksum, name)
    for name, text in tables.items():
        require((aggregate / name).read_bytes() == text.encode("utf-8"),
                "Recomputed comparison table differs from the saved aggregate.")
    return aggregate, saved["aggregate_sha256"]


def score(local, run, manifest, scope, binding, recovery):
    require(not (run / "completed").exists(), "Final scoring already completed. Use verify or publish.")
    register_attempt(run, binding, recovery)
    if any(not (run / "predictions" / name).is_dir() for name in manifest["artifacts"]):
        inputs = authorized_inputs(scope, manifest)
        save_cohorts(run, inputs)
        score_missing(local, run, manifest, inputs)
    finish(run, manifest, scope)


def publish(run, manifest, scope):
    aggregate, checksums = verify_completed(run, manifest, scope)
    destination = Path(scope["release_destination"])
    expected = protocol.REPORTS / "aggregate-final-holdout"
    require(destination == expected.absolute() and not destination.is_symlink()
            and protocol.REPORTS.resolve() == protocol.REPORTS.absolute(),
            "The approved release directory must be the external Phase 7 reporting directory.")
    with publish_run(destination) as staged:
        for name, checksum in checksums.items():
            shutil.copyfile(aggregate / name, staged / name)
            protocol.require_hash(staged / name, checksum, name)
        write_json(staged / "verification.json", {"run_id": manifest["schema"], "status": "verified",
                                                  "aggregate_sha256": checksums})


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="action", required=True)
    for name in ("preflight", "authorize", "initialize", "verify", "publish"):
        sub.add_parser(name)
    request = sub.add_parser("request")
    request.add_argument("--operator", required=True)
    request.add_argument("--recipients", required=True)
    scoring = sub.add_parser("score")
    scoring.add_argument("--recovery-record", type=Path)
    args = parser.parse_args(argv)

    try:
        manifest = protocol.load_protocol()
        local = Path(os.environ["LOCALAPPDATA"]).resolve()
        workspace = protocol.isolation_root(local) / protocol.RUN_ID
        folder, run = workspace / "authorization", workspace / "run"
        require(workspace.resolve() == workspace and folder.resolve() == folder and run.resolve() == run,
                "The restricted workspace must use its original local directory.")
        if args.action == "preflight":
            protocol.check_inventory(local, manifest)
            protocol.archive_attestations(local, manifest, check_metadata=True)
            print(f"Phase 7 preflight passed ({len(manifest['artifacts'])} fitted pipelines, "
                  f"{len(manifest['reporting'])} reporting identities).")
            print(f"Frozen manifest SHA-256 {manifest['manifest_sha256']}")
            return 0
        if args.action == "request":
            protocol.check_inventory(local, manifest)
            print(f"Restricted approval scope created. SHA-256 {request_scope(local, manifest, folder, args.operator, args.recipients)}")
            return 0
        scope, binding = protocol.approved_scope(local, manifest, folder)
        if args.action == "authorize":
            print("Phase 7 authorization records match the frozen scope and operator account.")
            return 0
        if args.action == "initialize":
            protocol.check_inventory(local, manifest)
            protocol.archive_attestations(local, manifest, check_metadata=True)
            initialize(run, binding)
            print("Phase 7 restricted run initialized.")
            return 0
        confirm_initialized(run, binding)
        with exclusive_run(run):
            if args.action == "score":
                require(args.recovery_record is None or args.recovery_record.resolve().parent == folder,
                        "Keep Mohamed's recovery record in the restricted authorization folder.")
                protocol.check_inventory(local, manifest)
                score(local, run, manifest, scope, binding, args.recovery_record)
                print("Phase 7 frozen scoring completed in the restricted workspace.")
            elif args.action == "verify":
                verify_completed(run, manifest, scope)
                print("Phase 7 verification passed for aligned predictions, metrics and aggregate checksums.")
            else:
                publish(run, manifest, scope)
                print("Phase 7 verified aggregate results published to the approved local reporting directory.")
        return 0
    except FileExistsError:
        print("Phase 7 stopped. The requested directory already exists.", file=sys.stderr)
    except (ValueError, KeyError, TypeError, OSError, RuntimeError, ImportError, CalledProcessError) as error:
        # Detailed parser failures or filenames can contain private paths or values.
        message = str(error) if type(error) is ValueError else "Check the restricted stage and contact Mohamed."
        print(f"Phase 7 stopped. {message}", file=sys.stderr)
    return 1


if __name__ == "__main__":
    raise SystemExit(main())
