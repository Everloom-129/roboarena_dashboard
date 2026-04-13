from __future__ import annotations

import argparse
import json
from collections import Counter, defaultdict
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from typing import Any

import matplotlib
import matplotlib.pyplot as plt
import numpy as np
import requests

API_BASE = "https://roboarena-api-domain-name.online/api"
ENDPOINTS = {
    "evaluations": "/list_ab_evaluations",
    "leaderboard": "/leaderboard",
}


@dataclass
class OutputPaths:
    root: Path
    figures: Path
    data: Path

    @classmethod
    def from_root(cls, root: Path) -> "OutputPaths":
        return cls(root=root, figures=root / "figures", data=root / "data")

    def ensure(self) -> None:
        self.figures.mkdir(parents=True, exist_ok=True)
        self.data.mkdir(parents=True, exist_ok=True)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Download live RoboArena data and generate summary visualizations."
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=Path("outputs/latest"),
        help="Directory where figures and JSON exports will be written.",
    )
    parser.add_argument(
        "--timeout",
        type=int,
        default=15,
        help="HTTP timeout in seconds for RoboArena API requests.",
    )
    parser.add_argument(
        "--use-agg",
        action="store_true",
        help="Force the non-interactive Agg matplotlib backend.",
    )
    return parser.parse_args()


def fetch_roboarena_data(timeout: int) -> tuple[dict[str, Any] | None, dict[str, Any] | None]:
    """Fetch evaluation and leaderboard data from the RoboArena API."""
    print("Fetching data from RoboArena API...")
    print(f"  Evaluations endpoint: {API_BASE}{ENDPOINTS['evaluations']}")
    print(f"  Leaderboard endpoint: {API_BASE}{ENDPOINTS['leaderboard']}")

    try:
        evaluations_response = requests.get(
            f"{API_BASE}{ENDPOINTS['evaluations']}", timeout=timeout
        )
        evaluations_response.raise_for_status()
        eval_data = evaluations_response.json()

        leaderboard_response = requests.get(
            f"{API_BASE}{ENDPOINTS['leaderboard']}", timeout=timeout
        )
        leaderboard_response.raise_for_status()
        leaderboard_data = leaderboard_response.json()

        print(
            "Fetched "
            f"{len(eval_data.get('evaluations', []))} evaluations and "
            f"{len(leaderboard_data.get('board', []))} leaderboard entries."
        )
        return eval_data, leaderboard_data
    except requests.exceptions.RequestException as exc:
        print(f"Failed to fetch RoboArena data: {exc}")
        print("Check network access or verify the API is still reachable from your machine.")
        return None, None


def analyze_evaluations(eval_data: dict[str, Any] | None) -> dict[str, Any] | None:
    """Compute summary statistics from the evaluation payload."""
    if not eval_data or "evaluations" not in eval_data:
        return None

    evaluations = eval_data["evaluations"]
    print(f"Analyzing {len(evaluations)} evaluations...")

    universities = Counter(entry.get("university", "Unknown") for entry in evaluations)
    evaluators = Counter(entry.get("evaluator_name", "Anonymous") for entry in evaluations)
    preferences = Counter(entry.get("preference", "Unknown") for entry in evaluations)

    policy_counts: Counter[str] = Counter()
    policy_wins: defaultdict[str, int] = defaultdict(int)
    policy_appearances: defaultdict[str, int] = defaultdict(int)

    for entry in evaluations:
        policy_a = entry.get("policyA", {}).get("name", "Unknown")
        policy_b = entry.get("policyB", {}).get("name", "Unknown")
        preference = entry.get("preference", "")

        policy_counts[policy_a] += 1
        policy_counts[policy_b] += 1
        policy_appearances[policy_a] += 1
        policy_appearances[policy_b] += 1

        if preference == "A":
            policy_wins[policy_a] += 1
        elif preference == "B":
            policy_wins[policy_b] += 1

    monthly = Counter()
    for entry in evaluations:
        raw_timestamp = entry.get("completion_time", "")
        try:
            timestamp = datetime.fromisoformat(raw_timestamp.replace("Z", "+00:00"))
        except ValueError:
            continue
        monthly[timestamp.strftime("%Y-%m")] += 1

    tasks = Counter(
        entry.get("language_instruction", "Unknown")[:50] for entry in evaluations
    )

    success_rates: list[float] = []
    for entry in evaluations:
        for policy_key in ("policyA", "policyB"):
            policy_data = entry.get(policy_key, {})
            if "partial_success" in policy_data:
                success_rates.append(policy_data["partial_success"])

    return {
        "total_evaluations": len(evaluations),
        "universities": universities,
        "evaluators": evaluators,
        "preferences": preferences,
        "policy_counts": policy_counts,
        "policy_wins": policy_wins,
        "policy_appearances": policy_appearances,
        "monthly": monthly,
        "tasks": tasks,
        "success_rates": success_rates,
        "unique_universities": len(universities),
        "unique_evaluators": len(evaluators),
        "unique_policies": len(policy_counts),
        "unique_tasks": len(tasks),
    }


def create_visualizations(
    stats: dict[str, Any] | None,
    leaderboard_data: dict[str, Any] | None,
    output_paths: OutputPaths,
) -> None:
    """Generate figures for the evaluation summary."""
    if not stats:
        print("No statistics available to visualize.")
        return

    output_paths.ensure()
    print(f"Creating figures in {output_paths.figures}...")

    plt.style.use("seaborn-v0_8-whitegrid")
    plt.rcParams["font.size"] = 11
    plt.rcParams["axes.labelsize"] = 12
    plt.rcParams["axes.titlesize"] = 14
    plt.rcParams["xtick.labelsize"] = 10
    plt.rcParams["ytick.labelsize"] = 10
    plt.rcParams["legend.fontsize"] = 10
    plt.rcParams["figure.titlesize"] = 16

    base_colors = plt.cm.tab10(np.linspace(0, 1, 20))

    fig1 = plt.figure(figsize=(18, 12))
    grid = fig1.add_gridspec(3, 3, hspace=0.35, wspace=0.35)
    fig1.suptitle(
        f"RoboArena Platform Statistics - {stats['total_evaluations']:,} Total Evaluations",
        fontsize=20,
        fontweight="bold",
        y=0.98,
    )

    ax1 = fig1.add_subplot(grid[0, :2])
    top_universities = dict(
        sorted(stats["universities"].items(), key=lambda item: item[1], reverse=True)[:15]
    )
    ax1.barh(
        list(top_universities.keys()),
        list(top_universities.values()),
        color=base_colors[: len(top_universities)],
    )
    ax1.set_xlabel("Number of Evaluations")
    ax1.set_title(
        f"University Participation (Top 15 of {stats['unique_universities']} total)",
        fontweight="bold",
    )
    ax1.invert_yaxis()
    max_value = max(top_universities.values()) if top_universities else 0
    for index, value in enumerate(top_universities.values()):
        ax1.text(value + max_value * 0.01, index, f" {value}", va="center", fontsize=9)

    ax2 = fig1.add_subplot(grid[0, 2])
    preference_data = stats["preferences"]
    labels = list(preference_data.keys())
    sizes = list(preference_data.values())
    pie_colors = ["#3498db", "#e74c3c", "#2ecc71"][: len(labels)]
    _, _, auto_texts = ax2.pie(
        sizes,
        labels=labels,
        autopct="%1.1f%%",
        colors=pie_colors,
        startangle=90,
    )
    for text in auto_texts:
        text.set_color("white")
        text.set_fontweight("bold")
        text.set_fontsize(11)
    ax2.set_title("Preference Distribution", fontweight="bold")

    ax3 = fig1.add_subplot(grid[1, :])
    policy_items = sorted(
        stats["policy_counts"].items(), key=lambda item: item[1], reverse=True
    )[:12]
    policy_names = [item[0] for item in policy_items]
    policy_counts = [item[1] for item in policy_items]
    x_positions = np.arange(len(policy_names))
    bars = ax3.bar(
        x_positions,
        policy_counts,
        color=base_colors[: len(policy_names)],
        alpha=0.8,
        edgecolor="black",
        linewidth=0.8,
    )
    ax3.set_xticks(x_positions)
    ax3.set_xticklabels(policy_names, rotation=45, ha="right")
    ax3.set_ylabel("Evaluation Count")
    ax3.set_title(
        f"Policy Evaluation Frequency (Top 12 of {stats['unique_policies']} policies)",
        fontweight="bold",
    )
    ax3.grid(axis="y", alpha=0.3, linestyle="--")
    for bar in bars:
        height = bar.get_height()
        ax3.text(
            bar.get_x() + bar.get_width() / 2,
            height,
            f"{int(height)}",
            ha="center",
            va="bottom",
            fontsize=9,
        )

    ax4 = fig1.add_subplot(grid[2, :2])
    if stats["monthly"]:
        months = sorted(stats["monthly"].keys())
        monthly_counts = [stats["monthly"][month] for month in months]
        x_positions = np.arange(len(months))
        ax4.plot(
            x_positions,
            monthly_counts,
            marker="o",
            linewidth=2.5,
            markersize=8,
            color="#e74c3c",
            label="Evaluations per month",
        )
        ax4.fill_between(x_positions, monthly_counts, alpha=0.2, color="#e74c3c")
        tick_step = max(1, len(months) // 12)
        ax4.set_xticks(x_positions[::tick_step])
        ax4.set_xticklabels(
            [months[index] for index in range(0, len(months), tick_step)],
            rotation=45,
            ha="right",
        )
        ax4.set_ylabel("Number of Evaluations")
        ax4.set_title("Platform Activity Over Time", fontweight="bold")
        ax4.grid(True, alpha=0.3, linestyle="--")
        ax4.legend()

    ax5 = fig1.add_subplot(grid[2, 2])
    if stats["success_rates"]:
        mean_success = float(np.mean(stats["success_rates"]))
        ax5.hist(
            stats["success_rates"],
            bins=20,
            color="#2ecc71",
            alpha=0.7,
            edgecolor="black",
        )
        ax5.axvline(
            mean_success,
            color="red",
            linestyle="--",
            linewidth=2,
            label=f"Mean: {mean_success:.2f}",
        )
        ax5.set_xlabel("Partial Success Rate")
        ax5.set_ylabel("Frequency")
        ax5.set_title("Task Success Distribution", fontweight="bold")
        ax5.legend()

    main_dashboard_path = output_paths.figures / "roboarena_main_dashboard.png"
    plt.savefig(main_dashboard_path, dpi=300, bbox_inches="tight")
    print(f"  Saved {main_dashboard_path.name}")

    if leaderboard_data and "board" in leaderboard_data:
        fig2, (ax6, ax7) = plt.subplots(1, 2, figsize=(16, 7))
        fig2.suptitle("RoboArena Leaderboard Analysis", fontsize=18, fontweight="bold")

        board = sorted(
            leaderboard_data["board"], key=lambda entry: entry.get("score", 0), reverse=True
        )
        policy_names = [entry["policy"] for entry in board[:15]]
        elo_scores = [entry["score"] for entry in board[:15]]
        elo_stds = [entry.get("std", 0) for entry in board[:15]]
        eval_counts = [entry.get("num_evals", 0) for entry in board[:15]]
        y_positions = np.arange(len(policy_names))

        ax6.barh(
            y_positions,
            elo_scores,
            xerr=elo_stds,
            color=base_colors[: len(policy_names)],
            alpha=0.7,
            edgecolor="black",
            capsize=5,
        )
        ax6.set_yticks(y_positions)
        ax6.set_yticklabels(policy_names)
        ax6.set_xlabel("ELO Score")
        ax6.set_title("Policy Rankings (Top 15)", fontweight="bold")
        ax6.invert_yaxis()
        ax6.grid(axis="x", alpha=0.3, linestyle="--")

        ax7.barh(
            y_positions,
            eval_counts,
            color=base_colors[: len(policy_names)],
            alpha=0.7,
            edgecolor="black",
        )
        ax7.set_yticks(y_positions)
        ax7.set_yticklabels(policy_names)
        ax7.set_xlabel("Number of Evaluations")
        ax7.set_title("Evaluation Coverage", fontweight="bold")
        ax7.invert_yaxis()
        ax7.grid(axis="x", alpha=0.3, linestyle="--")

        plt.tight_layout()
        leaderboard_path = output_paths.figures / "roboarena_leaderboard.png"
        plt.savefig(leaderboard_path, dpi=300, bbox_inches="tight")
        print(f"  Saved {leaderboard_path.name}")

    fig3, ax = plt.subplots(figsize=(12, 10))
    ax.axis("off")

    top_university = (
        max(stats["universities"], key=stats["universities"].get)
        if stats["universities"]
        else "N/A"
    )
    top_evaluator = (
        max(stats["evaluators"], key=stats["evaluators"].get)
        if stats["evaluators"]
        else "N/A"
    )
    top_policy = (
        max(stats["policy_counts"], key=stats["policy_counts"].get)
        if stats["policy_counts"]
        else "N/A"
    )

    if stats["monthly"]:
        months = sorted(stats["monthly"].keys())
        growth_rate = stats["monthly"][months[-1]] / max(1, stats["monthly"][months[0]])
    else:
        growth_rate = 1.0

    preference_lines = []
    for preference, count in sorted(stats["preferences"].items()):
        percentage = count / stats["total_evaluations"] * 100
        preference_lines.append(f"  - {preference:8s}: {count:5,} ({percentage:5.1f}%)")

    success_block = ""
    if stats["success_rates"]:
        success_block = (
            "\nPerformance Metrics\n"
            "-------------------\n"
            f"  - Mean Success Rate: {np.mean(stats['success_rates']):.2%}\n"
            f"  - Median Success Rate: {np.median(stats['success_rates']):.2%}\n"
            f"  - Std Dev: {np.std(stats['success_rates']):.2%}\n\n"
            "Growth Indicators\n"
            "-----------------\n"
            f"  - First-vs-latest month ratio: {growth_rate:.1f}x\n"
        )

    summary = (
        "RoboArena Platform Summary Report\n"
        f"Generated: {datetime.now().strftime('%Y-%m-%d %H:%M')}\n\n"
        "Scale Metrics\n"
        "-------------\n"
        f"  - Total Evaluations: {stats['total_evaluations']:,}\n"
        f"  - Participating Universities: {stats['unique_universities']}\n"
        f"  - Active Evaluators: {stats['unique_evaluators']}\n"
        f"  - Policies Evaluated: {stats['unique_policies']}\n"
        f"  - Unique Tasks: {stats['unique_tasks']}\n\n"
        "Top Contributors\n"
        "----------------\n"
        f"  - Most Active University: {top_university} ({stats['universities'][top_university]})\n"
        f"  - Most Active Evaluator: {top_evaluator} ({stats['evaluators'][top_evaluator]})\n"
        f"  - Most Evaluated Policy: {top_policy} ({stats['policy_counts'][top_policy]})\n\n"
        "Evaluation Outcomes\n"
        "-------------------\n"
        + "\n".join(preference_lines)
        + success_block
        + "\nData source: "
        + API_BASE
        + "\n"
    )

    ax.text(
        0.05,
        0.95,
        summary,
        transform=ax.transAxes,
        fontsize=11,
        verticalalignment="top",
        fontfamily="monospace",
        bbox={"boxstyle": "round", "facecolor": "#f0f0f0", "alpha": 0.9, "pad": 1},
    )

    plt.tight_layout()
    summary_path = output_paths.figures / "roboarena_summary_report.png"
    plt.savefig(summary_path, dpi=300, bbox_inches="tight")
    print(f"  Saved {summary_path.name}")
    plt.close("all")


def export_data(
    eval_data: dict[str, Any] | None,
    leaderboard_data: dict[str, Any] | None,
    stats: dict[str, Any] | None,
    output_paths: OutputPaths,
) -> None:
    """Write raw and derived JSON artifacts to disk."""
    output_paths.ensure()
    print(f"Exporting JSON artifacts to {output_paths.data}...")

    if eval_data:
        evaluations_path = output_paths.data / "roboarena_evaluations_raw.json"
        evaluations_path.write_text(json.dumps(eval_data, indent=2), encoding="utf-8")
        print(f"  Saved {evaluations_path.name}")

    if leaderboard_data:
        leaderboard_path = output_paths.data / "roboarena_leaderboard.json"
        leaderboard_path.write_text(json.dumps(leaderboard_data, indent=2), encoding="utf-8")
        print(f"  Saved {leaderboard_path.name}")

    if stats:
        serializable_stats = {
            key: dict(value) if isinstance(value, (Counter, defaultdict)) else value
            for key, value in stats.items()
        }
        statistics_path = output_paths.data / "roboarena_statistics.json"
        statistics_path.write_text(
            json.dumps(serializable_stats, indent=2), encoding="utf-8"
        )
        print(f"  Saved {statistics_path.name}")


def main() -> int:
    args = parse_args()
    if args.use_agg:
        matplotlib.use("Agg")

    output_paths = OutputPaths.from_root(args.output_dir)

    print("=" * 72)
    print("RoboArena Real Data Fetcher and Visualizer")
    print("=" * 72)

    eval_data, leaderboard_data = fetch_roboarena_data(timeout=args.timeout)
    if not eval_data:
        print("No evaluation data fetched. Exiting.")
        return 1

    stats = analyze_evaluations(eval_data)
    if not stats:
        print("Could not compute statistics from the fetched payload. Exiting.")
        return 1

    create_visualizations(stats, leaderboard_data, output_paths)
    export_data(eval_data, leaderboard_data, stats, output_paths)

    print("=" * 72)
    print(f"Done. Outputs written under {output_paths.root}")
    print("=" * 72)
    return 0
