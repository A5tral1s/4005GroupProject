"""
sim_assesment.py
Replication, confidence-interval, CSV, and verification code.

Run:
    python sim_assesment.py --replications 10
    python sim_assesment.py --tests-only
"""

import argparse
import csv
import math
import statistics
from typing import Dict, List, Optional, Tuple

from Airport_Operations import AirportSimulation, Config, Passenger, ResourcePool


# Four principal KPIs: waiting time, service outcome, utilization, and finance.
KPI_COLUMNS = [
    "mean_checkin_wait_min",
    "provincial_missed_pct",
    "checkin_utilization_pct",
    "profit",
]


def run_one_replication(
    seed: int, config: Optional[Config] = None, trace: bool = False
) -> Dict[str, float]:
    """Run one independent seven-day simulation using the supplied seed."""
    simulation = AirportSimulation(config=config, seed=seed, trace=trace)
    return simulation.run()


def run_replications(
    number: int, base_seed: int = 1000,
    config: Optional[Config] = None
) -> List[Dict[str, float]]:
    """Run replications with distinct, reproducible seeds."""
    if number < 1:
        raise ValueError("Number of replications must be at least 1.")
    return [
        run_one_replication(base_seed + i, config)
        for i in range(number)
    ]


def confidence_interval(
    values: List[float], confidence: float = 0.95
) -> Tuple[float, float, float, float, float]:
    """
    Return mean, sample standard deviation, half-width, lower limit,
    and upper limit for a two-sided Student-t confidence interval.

    The table below contains t critical values for 95% confidence.
    For larger degrees of freedom, the normal limit 1.96 is used.
    """
    if not 0 < confidence < 1:
        raise ValueError("confidence must be between 0 and 1.")
    n = len(values)
    if n == 0:
        return 0.0, 0.0, 0.0, 0.0, 0.0

    mean = statistics.mean(values)
    if n == 1:
        return mean, 0.0, float("nan"), float("nan"), float("nan")

    sd = statistics.stdev(values)
    if confidence != 0.95:
        # Avoid silently using 95% critical values for another confidence level.
        raise NotImplementedError("This function currently supports 95% CIs only.")

    t_critical_95 = {
        1: 12.706, 2: 4.303, 3: 3.182, 4: 2.776, 5: 2.571,
        6: 2.447, 7: 2.365, 8: 2.306, 9: 2.262, 10: 2.228,
        11: 2.201, 12: 2.179, 13: 2.160, 14: 2.145, 15: 2.131,
        16: 2.120, 17: 2.110, 18: 2.101, 19: 2.093, 20: 2.086,
        21: 2.080, 22: 2.074, 23: 2.069, 24: 2.064, 25: 2.060,
        26: 2.056, 27: 2.052, 28: 2.048, 29: 2.045, 30: 2.042,
    }
    df = n - 1
    t_critical = t_critical_95.get(df, 1.96)
    half_width = t_critical * sd / math.sqrt(n)
    return mean, sd, half_width, mean - half_width, mean + half_width


def summarize_replications(
    rows: List[Dict[str, float]]
) -> List[Dict[str, float]]:
    summaries = []
    for kpi in KPI_COLUMNS:
        values = [float(row[kpi]) for row in rows]
        mean, sd, half, lower, upper = confidence_interval(values)
        summaries.append({
            "KPI": kpi,
            "n": len(values),
            "mean": mean,
            "standard_deviation": sd,
            "CI_half_width": half,
            "CI_lower": lower,
            "CI_upper": upper,
        })
    return summaries


def write_csv(filename: str, rows: List[Dict[str, object]]) -> None:
    if not rows:
        return
    with open(filename, "w", newline="", encoding="utf-8") as output_file:
        writer = csv.DictWriter(output_file, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)


def print_summary(summaries: List[Dict[str, float]]) -> None:
    print("\n95% confidence intervals for principal KPIs")
    print("-" * 100)
    print(
        f"{'KPI':34s} {'Mean':>13s} {'SD':>13s} "
        f"{'Half-width':>13s} {'95% CI':>24s}"
    )
    print("-" * 100)
    for row in summaries:
        if math.isnan(row["CI_half_width"]):
            ci = "not available (n=1)"
            half = "N/A"
        else:
            ci = f"[{row['CI_lower']:.3f}, {row['CI_upper']:.3f}]"
            half = f"{row['CI_half_width']:.3f}"
        print(
            f"{row['KPI']:34s} {row['mean']:13.3f} "
            f"{row['standard_deviation']:13.3f} {half:>13s} {ci:>24s}"
        )


# ---------------- Verification and model-credibility tests ----------------

def test_zero_arrivals() -> None:
    config = Config(commuter_arrival_rate_per_hour=0.0)
    config.provincial_business_occupancy = 0.0
    config.provincial_coach_occupancy = 0.0
    result = run_one_replication(12345, config)
    assert result["passengers_total"] == 0
    assert result["mean_checkin_wait_min"] == 0.0
    assert result["mean_security_wait_min"] == 0.0
    assert result["checkin_utilization_pct"] == 0.0
    assert result["security_utilization_pct"] == 0.0
    print("PASS: zero-arrival test")


def test_deterministic_fifo_queue() -> None:
    """A one-server FIFO queue should serve the first queued passenger next."""
    pool = ResourcePool("test", 1)
    p1 = Passenger(1, "commuter", "coach", 0.0, 200.0)
    p2 = Passenger(2, "commuter", "coach", 0.0, 200.0)

    pool.available_servers -= 1  # p1 is using the only server.
    pool.enqueue(p2, 0.0)
    pool.available_servers += 1  # p1 finishes at minute 5.
    next_passenger = pool.dequeue(5.0)

    assert next_passenger is p2
    assert pool.available_servers == 1
    assert pool.queue_stats.maximum == 1
    print("PASS: deterministic FIFO queue test")


def test_passenger_conservation_and_resource_limits() -> None:
    simulation = AirportSimulation(seed=24680)
    result = simulation.run()

    assert result["passengers_total"] == (
        result["commuter_passengers"] + result["provincial_passengers"]
    )
    for pool in (
        simulation.business_checkin, simulation.coach_checkin,
        simulation.business_security, simulation.coach_security
    ):
        assert 0 <= pool.available_servers <= pool.server_count
        assert pool.queue_stats.maximum >= 0
    assert result["checkin_utilization_pct"] >= 0.0
    assert result["security_utilization_pct"] >= 0.0
    print("PASS: passenger conservation and resource-state checks")


def test_more_checkin_staff_face_validity() -> None:
    baseline = Config()
    extra_staff = Config(coach_checkin_servers=5)
    baseline_result = run_one_replication(777, baseline)
    extra_result = run_one_replication(777, extra_staff)

    print("Face-validity check (same seed, one diagnostic run):")
    print(
        "  Coach check-in servers: "
        f"{baseline.coach_checkin_servers} -> {extra_staff.coach_checkin_servers}"
    )
    print(
        "  Mean check-in wait: "
        f"{baseline_result['mean_checkin_wait_min']:.3f} -> "
        f"{extra_result['mean_checkin_wait_min']:.3f} minutes"
    )
    if extra_result["mean_checkin_wait_min"] <= baseline_result["mean_checkin_wait_min"]:
        print("PASS: additional coach check-in capacity did not increase wait.")
    else:
        print("NOTE: investigate; a single stochastic replication can vary.")


def test_high_capacity_limiting_case() -> None:
    config = Config(
        business_checkin_servers=100,
        coach_checkin_servers=100,
        business_security_servers=100,
        coach_security_servers=100,
    )
    result = run_one_replication(888, config)
    print("High-capacity limiting-case check:")
    print(f"  Mean check-in wait: {result['mean_checkin_wait_min']:.4f} minutes")
    print(f"  Mean security wait: {result['mean_security_wait_min']:.4f} minutes")
    assert result["mean_checkin_wait_min"] < 0.1
    assert result["mean_security_wait_min"] < 0.1
    print("PASS: high-capacity waiting-time test")


def run_all_tests() -> None:
    print("\nRunning verification and model-credibility tests")
    print("=" * 60)
    test_zero_arrivals()
    test_deterministic_fifo_queue()
    test_passenger_conservation_and_resource_limits()
    test_more_checkin_staff_face_validity()
    test_high_capacity_limiting_case()
    print("=" * 60)
    print("All verification tests completed.")


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Seven-day regional airport discrete-event simulation"
    )
    parser.add_argument(
        "--replications", type=int, default=10,
        help="number of pilot replications (minimum 10 for the project pilot)"
    )
    parser.add_argument(
        "--base-seed", type=int, default=1000,
        help="first replication seed; each replication uses base_seed + index"
    )
    parser.add_argument(
        "--tests-only", action="store_true",
        help="run verification tests only"
    )
    args = parser.parse_args()

    if args.tests_only:
        run_all_tests()
        return

    if args.replications < 10:
        parser.error("Use at least 10 replications for the required pilot study.")

    config = Config()
    print("SYSC 4005 Regional Airport Simulation")
    print(f"Simulation horizon: {config.horizon_days} days")
    print(f"Replications: {args.replications}")
    print(
        f"Seeds: {args.base_seed} to "
        f"{args.base_seed + args.replications - 1}"
    )

    replication_rows = run_replications(
        args.replications, base_seed=args.base_seed, config=config
    )
    summaries = summarize_replications(replication_rows)

    write_csv("pilot_replication_results.csv", replication_rows)
    write_csv("summary_statistics.csv", summaries)
    print_summary(summaries)

    print("\nSaved: pilot_replication_results.csv")
    print("Saved: summary_statistics.csv")
    print("\nTo run verification tests:")
    print("  python sim_assesment.py --tests-only")


if __name__ == "__main__":
    main()
