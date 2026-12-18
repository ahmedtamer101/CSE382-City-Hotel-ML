"""Describe the attested engineered classification development partitions."""
import argparse
import json
from pathlib import Path
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from src.classification.config import CAT_COLS, GROUP_COL, TARGET  # noqa: E402
from src.preprocessing.cleaning import normalize_identifier  # noqa: E402
from src.preprocessing.development import binary_target  # noqa: E402
from src.preprocessing.io import publish_run, read_manifest  # noqa: E402


def report(tr, va, report_dir):
    fig_dir = report_dir / "figures"
    fig_dir.mkdir()
    for part in (tr, va):
        binary_target(part[TARGET])
    lines = ["# Classification development EDA\n", "## Split sizes and target balance"]
    for name, part in (("train", tr), ("val", va)):
        lines.append(f"- {name} has {len(part):,} rows, cancellation rate {part[TARGET].mean():.3f} "
                     f"and {part[GROUP_COL].nunique():,} historical groups.")
    overlap = len(set(tr[GROUP_COL]) & set(va[GROUP_COL]))
    lines.append(f"- Historical GroupId overlap across development splits is {overlap}.\n")

    lines.append("## Missing values (train)")
    miss = tr.isna().sum()
    miss = miss[miss > 0]
    lines += [f"- {c}: {v:,} ({v / len(tr):.2%})" for c, v in miss.items()] or ["- none"]

    lines.append("\n## Data types (train)")
    lines.append(tr.dtypes.astype(str).value_counts().to_string())

    lines.append("\n## Unusual values (train)")
    lines.append(f"- ADR == 0: {(tr.ADR == 0).sum():,} rows ({(tr.ADR == 0).mean():.2%}), "
                 f"cancel rate {tr.loc[tr.ADR == 0, TARGET].mean():.3f}")
    lines.append(f"- TotalNights == 0: {(tr.TotalNights == 0).sum():,} rows")
    lines.append(f"- Babies >= 5: {(tr.Babies >= 5).sum()} rows; max Babies = {tr.Babies.max()}")
    lines.append(f"- LeadTime max = {tr.LeadTime.max()}; 99th pct = {tr.LeadTime.quantile(.99):.0f}")
    lines.append(f"- DaysInWaitingList > 0: {(tr.DaysInWaitingList > 0).mean():.2%}")
    lines.append(f"- DepositType value counts: {tr.DepositType.value_counts().to_dict()}")

    lines.append("\n## Cancellation rate by categorical feature (train)")
    for c in CAT_COLS:
        if c == "Agent":
            continue
        g = tr.groupby(c)[TARGET].agg(["mean", "size"]).sort_values("size", ascending=False)
        lines.append(f"\n**{c}**\n```\n{g.round(3).to_string()}\n```")

    num = tr.select_dtypes("number").drop(columns=[GROUP_COL, "Agent"], errors="ignore")
    corr = num.corr()[TARGET].drop(TARGET).sort_values()
    lines.append("\n## Correlation with IsCanceled (train, Pearson)\n```\n" + corr.round(3).to_string() + "\n```")
    (report_dir).mkdir(parents=True, exist_ok=True)
    (report_dir / "eda_summary.md").write_text("\n".join(lines), encoding="utf-8")

    # ---- figures ----
    fig, ax = plt.subplots(figsize=(4.5, 3.5))
    rates = [d[TARGET].mean() for d in (tr, va)]
    ax.bar(["train", "val"], rates, color=["#4c72b0", "#55a868"])
    ax.set_ylabel("cancellation rate"); ax.set_ylim(0, 0.6); ax.set_title("Target balance per split")
    for i, r in enumerate(rates):
        ax.text(i, r + 0.01, f"{r:.3f}", ha="center")
    fig.tight_layout(); fig.savefig(fig_dir / "eda_target_balance.png", dpi=150); plt.close(fig)

    cats = [c for c in CAT_COLS if c != "Agent"]
    fig, axes = plt.subplots(2, 4, figsize=(17, 7))
    for ax, c in zip(axes.ravel(), cats + ["Agent_top10"]):
        if c == "Agent_top10":
            agent = normalize_identifier(tr.Agent)
            top = agent.value_counts().head(10).index
            g = tr[TARGET].groupby(agent.where(agent.isin(top))).mean()
        else:
            g = tr.groupby(c)[TARGET].mean().sort_values()
        if not g.empty:
            g.plot.barh(ax=ax, color="#4c72b0")
        ax.set_title(c); ax.set_xlabel("cancel rate"); ax.set_xlim(0, 1)
    for ax in axes.ravel()[len(cats) + 1:]:
        ax.axis("off")
    fig.tight_layout(); fig.savefig(fig_dir / "eda_cancel_rate_by_category.png", dpi=130); plt.close(fig)

    key = ["LeadTime", "ADR", "TotalNights", "TotalOfSpecialRequests", "PreviousCancellations", "DaysInWaitingList"]
    fig, axes = plt.subplots(2, 3, figsize=(14, 7))
    for ax, c in zip(axes.ravel(), key):
        hi = tr[c].quantile(0.99)
        bins = np.linspace(0, max(hi, 1), 40)
        for t, col in ((0, "#55a868"), (1, "#c44e52")):
            ax.hist(tr.loc[tr[TARGET] == t, c].clip(upper=hi), bins=bins, alpha=0.55, color=col,
                    label="canceled" if t else "kept", density=True)
        ax.set_title(f"{c} (clipped at 99th pct)"); ax.legend()
    fig.tight_layout(); fig.savefig(fig_dir / "eda_numeric_distributions.png", dpi=130); plt.close(fig)

    fig, ax = plt.subplots(figsize=(6, 7))
    corr.plot.barh(ax=ax, color=np.where(corr > 0, "#c44e52", "#4c72b0"))
    ax.set_title("Pearson correlation with IsCanceled (train)")
    fig.tight_layout(); fig.savefig(fig_dir / "eda_target_correlation.png", dpi=150); plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    args = parser.parse_args()
    with publish_run(args.output_dir) as stage:
        parts, declaration = read_manifest(args.manifest, "classification")
        if declaration["representation"] != "engineered":
            parser.error("Classification EDA requires historical engineered development rows")
        report(parts["train"], parts["val"], stage)
        (stage / "manifest.json").write_text(
            json.dumps({"scope": "development-only", "source": declaration}, indent=2), encoding="utf-8",
        )
    print("EDA done ->", args.output_dir)


if __name__ == "__main__":
    main()
