"""Command-line entry point for the City Hotel ML project."""

from __future__ import annotations

import argparse
from collections.abc import Sequence
from pathlib import Path

__version__ = "0.2.0"

PROJECT_ROOT = Path(__file__).resolve().parent

PLANNED_COMMANDS = (
    "train",
    "tune",
    "evaluate",
    "cluster",
    "predict",
)


def _analyze_command(args: argparse.Namespace) -> int:
    """Analyze the H2 dataset using the existing EDA module."""
    import pandas as pd

    from src.data.eda import validate_schema, audit, plots

    data_path = args.data
    output_path = args.out

    if not data_path.is_file():
        print(f"Error: Dataset not found: {data_path}")
        return 1

    try:
        df = pd.read_csv(
            data_path,
            keep_default_na=False,
            na_values=[""],
            low_memory=False,
        )

        validate_schema(df)

        if len(df) != 79330:
            raise ValueError(
                f"Unexpected row count: {len(df)}; expected 79330"
            )

        df["Children"] = pd.to_numeric(
            df["Children"],
            errors="coerce",
        )

        audit(df, output_path)
        plots(df, output_path)

        print("\n" + "=" * 65)
        print("CITY HOTEL - DATASET ANALYSIS")
        print("=" * 65)

        print(f"\nDataset: {data_path}")
        print(f"Number of bookings: {len(df):,}")
        print(f"Number of variables: {df.shape[1]}")
        print(f"Dataset shape: {df.shape}")
        print(f"Identical rows after first: {df.duplicated().sum():,}")

        print("\n--- Column Data Types ---")
        print(df.dtypes.to_string())

        print("\n--- Missing Values ---")
        print(df.isna().sum().to_string())

        print("\n--- Numerical Summary Statistics ---")
        print(df.describe().round(3).to_string())

        tables = {
            "column_profile.csv": "Column Profile",
            "quality_checks.csv": "Data Quality Checks",
            "text_missing.csv": "Text-Based Missing Values",
            "iqr_screening.csv": "IQR Outlier Screening",
            "cancel_by_ArrivalDateMonth.csv": "Cancellation by Month",
            "cancel_by_CustomerType.csv": "Cancellation by Customer Type",
            "cancel_by_DepositType.csv": "Cancellation by Deposit Type",
            "cancel_by_MarketSegment.csv": "Cancellation by Market Segment",
            "pearson_correlations.csv": "Pearson Correlations",
        }

        for filename, title in tables.items():
            path = output_path / filename

            if path.is_file():
                print(f"\n--- {title} ---")
                print(pd.read_csv(path).to_string(index=False))

        print("\n--- Generated EDA Figures ---")

        for figure in sorted(output_path.glob("*.png")):
            print(figure.resolve())

        print("\n" + "=" * 65)
        print("Analysis completed successfully.")
        print(f"EDA outputs: {output_path.resolve()}")
        print("=" * 65)

        return 0

    except (OSError, ValueError) as exc:
        print(f"Analysis failed: {exc}")
        return 1


def _pending_command(args: argparse.Namespace) -> int:
    """Report workflows awaiting integration."""
    print(
        f"The '{args.command}' command is not implemented yet; "
        "no machine-learning work was run."
    )
    return 2


def build_parser() -> argparse.ArgumentParser:
    """Build the project command-line parser."""
    parser = argparse.ArgumentParser(
        description="City Hotel booking-demand ML application."
    )

    parser.add_argument(
        "--version",
        action="version",
        version=f"%(prog)s {__version__}",
    )

    subparsers = parser.add_subparsers(
        dest="command",
        metavar="COMMAND",
    )

    analyze_parser = subparsers.add_parser(
        "analyze",
        help="Inspect the dataset and generate EDA results.",
    )

    analyze_parser.add_argument(
        "--data",
        type=Path,
        default=PROJECT_ROOT / "data" / "H2.csv",
        help="Path to the H2 dataset.",
    )

    analyze_parser.add_argument(
        "--out",
        type=Path,
        default=PROJECT_ROOT / "outputs" / "eda",
        help="Directory for EDA results.",
    )

    analyze_parser.set_defaults(handler=_analyze_command)

    for command in PLANNED_COMMANDS:
        subparser = subparsers.add_parser(
            command,
            help="Awaiting model integration.",
        )
        subparser.set_defaults(handler=_pending_command)

    return parser


def main(argv: Sequence[str] | None = None) -> int:
    """Parse arguments and execute the selected workflow."""
    parser = build_parser()
    args = parser.parse_args(argv)

    if not hasattr(args, "handler"):
        parser.print_help()
        return 0

    return args.handler(args)


if __name__ == "__main__":
    raise SystemExit(main())
