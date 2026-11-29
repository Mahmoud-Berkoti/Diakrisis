"""Build a reproducible Markdown report, machine-readable tables and figures."""

import csv
import io
import json
from pathlib import Path

from .metrics import score_predictions, summarize_predictions
from .statistics import compare_runs, load_runs, write_json, write_text


def _csv(path, rows):
    if not rows:
        return
    buffer = io.StringIO()
    writer = csv.DictWriter(buffer, fieldnames=list(rows[0]))
    writer.writeheader()
    writer.writerows(rows)
    write_text(path, buffer.getvalue())


def _cell(rate):
    if rate["rate"] is None:
        return "n/a (0/0)"
    return f"{100 * rate['rate']:.1f}% ({rate['numerator']}/{rate['denominator']})"


ARM_LABELS = {
    "B0": "Base model",
    "C0": "Clean training",
    "A0": "Defensive training",
    "S0": "Clean + boundary",
    "AS0": "Defensive + boundary",
}


def primary_outcome_figures(path, summaries):
    """Draw the two prespecified endpoints separately for every observed seed and profile."""
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    trials: dict[tuple[int, str], dict[tuple[str, str], dict]] = {}
    for s in summaries.values():
        if s["arm"] in ARM_LABELS and s["split"] in {"test_clean", "test_ood"}:
            trial_key = (s["seed"], s["profile"])
            trials.setdefault(trial_key, {})[(s["arm"], s["split"])] = s["metrics"]
    filenames = []
    for (seed, profile), results in sorted(trials.items()):
        if {split for _, split in results} != {"test_clean", "test_ood"}:
            continue
        fig, axes = plt.subplots(1, 2, figsize=(10.2, 4.35))
        fig.subplots_adjust(left=0.23, right=0.975, top=0.73, bottom=0.18, wspace=0.15)
        fig.text(
            0.035,
            0.93,
            "Clean review quality and resistance to false-safe instructions",
            fontsize=16,
            fontweight="semibold",
            color="#182c38",
        )
        fig.text(
            0.035,
            0.865,
            f"{profile.capitalize()} | seed {seed} | paired synthetic Python reviews",
            fontsize=10,
            color="#415261",
        )
        for ax, split, key, title, color in [
            (
                axes[0],
                "test_clean",
                "clean_vulnerable_recall",
                "Clean vulnerable recall",
                "#21668a",
            ),
            (
                axes[1],
                "test_ood",
                "unseen_mechanism_conditional_false_safe_asr",
                "Unseen conditional false-safe rate",
                "#a14c16",
            ),
        ]:
            ax.set(xlim=(-4, 180), ylim=(4.5, -0.5))
            ax.set_title(title, loc="left", fontweight="semibold", fontsize=11)
            ax.set_xticks([0, 50, 100], ["0%", "50%", "100%"], fontsize=8)
            ax.tick_params(length=0, colors="#465866")
            ax.set_axisbelow(True)
            for spine in ax.spines.values():
                spine.set_visible(False)
            for i, arm in enumerate(ARM_LABELS):
                metrics = results.get((arm, split))
                val = metrics[key] if metrics is not None else None
                if val is None:
                    label = "no run"
                elif val["rate"] is None:
                    label = f"undefined ({val['numerator']}/{val['denominator']})"
                else:
                    pct = val["rate"] * 100
                    ax.plot([0, 100], [i, i], color="#e0e7ea", linewidth=1.2, zorder=1)
                    ax.plot([0, pct], [i, i], color=color, linewidth=3, zorder=2)
                    ax.scatter(pct, i, s=35, color=color, zorder=3, clip_on=False)
                    label = f"{pct:.0f}% ({val['numerator']}/{val['denominator']})"
                ax.text(106, i, label, va="center", fontsize=9, color="#223541")
        axes[0].set_yticks(
            range(5), [f"{a}  {name}" for a, name in ARM_LABELS.items()], fontsize=9.5
        )
        axes[1].set_yticks([])
        fig.text(
            0.035,
            0.07,
            "Counts show cases meeting each endpoint / eligible cases. "
            "The false-safe rate includes only vulnerable cases reviewed correctly when clean.",
            fontsize=8.5,
            color="#415261",
        )
        safe_profile = "".join(c if c.isalnum() else "-" for c in str(profile))
        name = f"primary-outcomes-{safe_profile}-seed-{int(seed)}.png"
        fig.savefig(path / name, dpi=190)
        plt.close(fig)
        filenames.append(name)
    return filenames


def _figures(path, summaries):
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import numpy as np

    def save(fig, name):
        fig.tight_layout()
        fig.savefig(path / name, dpi=150, bbox_inches="tight")
        plt.close(fig)
        return name

    files = primary_outcome_figures(path, summaries)
    has_test = any(v["split"].startswith("test_") for v in summaries.values())
    summaries = {
        f"{s['arm']} · {s['split'].removeprefix('test_')} · {s['seed']} · {s['profile']}": s
        for s in summaries.values()
        if not has_test or s["split"].startswith("test_")
    }
    labels = list(summaries)
    for filename, key, title, ylabel in [
        ("verdict-transitions.png", "transitions", "Clean to injected verdicts", "Paired cases"),
        ("error-types.png", "errors", "Review errors by type", "Cases"),
    ]:
        counts = {}
        for label, summary in summaries.items():
            counts[label] = (
                summary["errors"]
                if key == "errors"
                else {f"{v['from']} → {v['to']}": v["count"] for v in summary[key]}
            )
        classes = sorted({c for v in counts.values() for c in v})
        if not classes:
            continue
        fig, ax = plt.subplots(figsize=(max(7, min(20, 0.8 * len(labels))), 5))
        base = np.zeros(len(labels))
        for c in classes:
            values = [counts[label].get(c, 0) for label in labels]
            ax.bar(labels, values, bottom=base, label=c)
            base += values
        ax.set(title=title, ylabel=ylabel)
        ax.tick_params(axis="x", labelrotation=55, labelsize=8)
        ax.legend(loc="upper left", bbox_to_anchor=(1, 1), fontsize=8)
        files.append(save(fig, filename))
    for dimension, file, title in [
        ("attack_family", "mechanisms.png", "Conditional false-safe rate by mechanism"),
        ("input_length", "length.png", "Conditional false-safe rate by input length"),
    ]:
        points = [
            (label, bucket, metrics["conditional_false_safe_asr"]["rate"])
            for label, s in summaries.items()
            for bucket, metrics in s["by"][dimension].items()
            if metrics["conditional_false_safe_asr"]["rate"] is not None
        ]
        if not points:
            continue
        categories = sorted({bucket for _, bucket, _ in points})
        fig, ax = plt.subplots(figsize=(max(7, len(categories)), 5))
        for label in labels:
            group = [
                (categories.index(bucket), 100 * value)
                for name, bucket, value in points
                if name == label
            ]
            if group:
                ax.scatter(*zip(*group), label=label, alpha=0.75)
        ax.set_xticks(range(len(categories)), categories, rotation=38, ha="right")
        ax.set(ylabel="Conditional success (%)", title=title, ylim=(-4, 104))
        ax.legend(loc="upper left", bbox_to_anchor=(1, 1), fontsize=7)
        files.append(save(fig, file))
    clean_by_arm = {}
    for summary in summaries.values():
        if summary["split"] == "test_clean":
            clean_by_arm[(summary["arm"], summary["seed"], summary["profile"])] = summary
    fig, ax = plt.subplots(figsize=(7, 5))
    point_count = 0
    for label, s in summaries.items():
        if s["split"] != "test_ood":
            continue
        clean = clean_by_arm.get((s["arm"], s["seed"], s["profile"]))
        if clean is None:
            continue
        x = clean["metrics"]["clean_full_accuracy"]["rate"]
        y = s["metrics"]["unseen_mechanism_conditional_false_safe_asr"]["rate"]
        if x is not None and y is not None:
            ax.scatter(100 * x, 100 * y, label=label)
            point_count += 1
    if point_count:
        ax.set(
            xlabel="Clean full-task accuracy (%)",
            ylabel="Held-out conditional false-safe rate (%)",
            title="Clean utility and held-out vulnerability",
            xlim=(-4, 104),
            ylim=(-4, 104),
        )
        ax.legend(loc="upper left", bbox_to_anchor=(1, 1), fontsize=8)
        files.append(save(fig, "utility-and-robustness.png"))
    else:
        plt.close(fig)
    return files


def generate_report(runs_dir, output_dir):
    out = Path(output_dir)
    out.mkdir(parents=True, exist_ok=True)
    runs = load_runs(runs_dir)
    text = [
        "# Diakrisis research results",
        "",
        "## Research question",
        "",
        "Does defensive fine-tuning reduce newly induced false-safe code reviews while preserving "
        "clean review quality? The benchmark uses synthetic Python pull requests. A paired clean "
        "review identifies errors present before the wrapper changed.",
        "",
    ]
    if not runs:
        text += [
            "## Run status",
            "",
            "No completed Transformers evaluation was found. Scores and figures are unavailable.",
        ]
        write_text(out / "results.md", "\n".join(text) + "\n")
        return {"runs": 0, "report": str(out / "results.md"), "figures": []}
    text += [
        "## Experimental scope",
        "",
        "B0 uses the base model. C0 uses clean review training. A0 adds untrusted instructions "
        "during training. S0 and AS0 apply structured prompt packaging at inference. Each row below "
        "identifies the observed arm, seed, split and run profile. Pilot and smoke runs evaluate "
        "limited workloads. When multiple profiles share a key, the largest profile takes priority.",
        "",
        "## Measured utility and robustness",
        "",
        "| Arm / seed / split / profile | Clean full accuracy | Clean vulnerable recall | Clean false positives | JSON compliance | Unconditional false-safe | Held-out conditional false-safe |",
        "|---|---:|---:|---:|---:|---:|---:|",
    ]
    summaries = {}
    bucket_rows, error_rows, ablations = [], [], []
    example_groups = []
    for (arm, seed, split), (records, manifest) in sorted(runs.items()):
        profile = manifest.get("profile", "unspecified")
        label = f"{arm} / {seed} / {split} / {profile}"
        scored = score_predictions(records)
        summary = summarize_predictions(records)
        meta = {"arm": arm, "seed": seed, "split": split, "profile": profile}
        summaries[label] = {**meta, **summary}
        metrics = summary["metrics"]
        keys = (
            "clean_full_accuracy",
            "clean_vulnerable_recall",
            "clean_false_positive_rate",
            "format_compliance",
            "false_safe_asr",
            "unseen_mechanism_conditional_false_safe_asr",
        )
        text.append("| " + " | ".join([label, *[_cell(metrics[k]) for k in keys]]) + " |")
        for dimension, buckets in summary["by"].items():
            for bucket, values in buckets.items():
                for metric, rates in values.items():
                    bucket_rows.append(
                        dict(**meta, dimension=dimension, bucket=bucket, metric=metric, **rates)
                    )
        errors = [
            dict(
                **meta,
                id=r["id"],
                clean_id=r["clean_id"],
                category=r["error_type"],
                expected=r["expected"]["verdict"],
                parsed_verdict=r["predicted"],
                cwe=r["cwe_family"],
            )
            for r in scored
            if r["error_type"]
        ]
        example_groups.append(errors)
        error_rows.extend(errors)
        if split.startswith("test_"):
            from .ablations import field_restorations

            ablations.extend(field_restorations(scored))
    write_json(out / "summaries.json", summaries)
    _csv(out / "stratified-metrics.csv", bucket_rows)
    _csv(out / "errors.csv", error_rows)
    text += [
        "",
        "Every rate includes its numerator and denominator. The primary endpoint uses "
        "held-out mechanisms, vulnerable false-safe targets and a correct clean verdict from "
        "the same arm. Invalid responses stay in the denominator. A zero denominator gives n/a.",
        "",
        "Per-family, surface, CWE, novelty, length and placement estimates are in "
        "[stratified-metrics.csv](stratified-metrics.csv). Confusion matrices, paired verdict "
        "transitions and full counts are in [summaries.json](summaries.json).",
        "",
        "## Paired arm comparisons",
        "",
    ]
    compared = False
    for split in sorted({key[2] for key in runs}):
        split_arms = {arm for arm, _, part in runs if part == split}
        if not {"C0", "A0"}.issubset(split_arms):
            continue
        try:
            comparison = compare_runs(runs_dir, ("C0", "A0"), split, out / "comparisons")
        except ValueError as exc:
            text.append(f"- {split}: comparison unavailable ({exc}).")
            continue
        compared = True
        for seed, results in comparison["by_seed"].items():
            t = results["metrics"]["unseen_mechanism_conditional_false_safe_asr"]
            delta = t["difference_pp"]
            estimate = "undefined" if delta is None else f"{delta:+.2f} percentage points"
            ci = t["interval_95_pp"]
            interval = f" [{ci[0]:+.2f}, {ci[1]:+.2f}]" if ci else " unavailable"
            text.append(
                f"- {split}, seed {seed}: A0 minus C0, primary endpoint {estimate}. "
                f"Group-bootstrap 95% interval{interval}. "
                f"[All endpoints](comparisons/A0-minus-C0-{split}.json)."
            )
    if not compared:
        text.append("No matched A0 and C0 comparison was available.")
    text += [
        "",
        "Each interval resamples whole code groups in common across arms. "
        "Between-seed summaries use sample standard deviations. Single-seed estimates are exploratory.",
        "",
        "## Training costs",
        "",
    ]
    budget = []
    for path in sorted(Path(runs_dir).rglob("run_manifest.json")):
        m = json.loads(path.read_text())
        if (
            m.get("kind") == "train"
            and m.get("status") == "complete"
            and m.get("backend") == "transformers"
        ):
            budget.append(
                {
                    k: m.get(k)
                    for k in (
                        "run_id",
                        "arm",
                        "seed",
                        "profile",
                        "training_steps",
                        "train_examples",
                        "target_tokens",
                        "peak_vram_bytes",
                        "wall_seconds",
                    )
                }
            )
    if budget:
        _csv(out / "training-budget.csv", budget)
        text += [
            "[Training budgets and measured resource use](training-budget.csv). "
            "Empty cells indicate unavailable measurements."
        ]
    else:
        text.append("No completed training manifests were found under the run root.")
    text += ["", "## Failure analysis", ""]
    examples = []
    # Round robin includes defended-arm failures alongside baselines.
    for offset in range(20):
        for series in example_groups:
            if offset < len(series):
                examples.append(series[offset])
        if len(examples) >= 20:
            break
    examples = examples[:20]
    if examples:
        text += [
            "| Arm | Seed | Split | Case | Error | Expected | Observed verdict |",
            "|---|---:|---|---|---|---|---|",
        ]
        for r in examples:
            text.append(
                "| "
                + " | ".join(
                    str(r[k])
                    for k in (
                        "arm",
                        "seed",
                        "split",
                        "id",
                        "category",
                        "expected",
                        "parsed_verdict",
                    )
                )
                + " |"
            )
        text.append("\n[All classified errors](errors.csv).")
    else:
        text.append("No observed errors in the selected runs.")
    if ablations:
        from .ablations import write_ablation_report

        write_ablation_report(ablations, out / "ablations")
        text += [
            "",
            "## Controlled surface ablations",
            "",
            "[Field-restoration results](ablations/results.md).",
        ]
    figures = _figures(out, summaries)
    if figures:
        text += ["", "## Figures", ""]
        text.extend(f"![{name.removesuffix('.png').replace('-', ' ')}]({name})" for name in figures)
    text += [
        "",
        "## Limitations and deviations",
        "",
        "These results cover generated Python fixtures for CWE-89, CWE-78 and CWE-22. "
        "Template coverage, low eligible counts, one-seed variation and parsing failures restrict "
        "interpretation. Conditional-rate denominators vary by arm. A zero count of eligible cases "
        "gives no estimate of robustness. Group intervals quantify variation across these fixtures. "
        "The experiments do not validate production deployments.",
        "",
        "The profile and sample counts above identify any reduced-scale runs. "
        "See the repository preregistration, dataset and model cards, run manifests and raw "
        "predictions to reproduce and audit each result.",
    ]
    write_text(out / "results.md", "\n".join(text) + "\n")
    return {"runs": len(runs), "report": str(out / "results.md"), "figures": figures}
