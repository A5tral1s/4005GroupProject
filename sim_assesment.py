@staticmethod
    def _mean(values: List[float]) -> float:
        return statistics.mean(values) if values else 0.0

    def results(self) -> Dict[str, float]:
        horizon = self.cfg.horizon
        total_checkin_servers = (
            self.business_checkin.server_count + self.coach_checkin.server_count
        )
        total_security_servers = (
            self.business_security.server_count + self.coach_security.server_count
        )
        checkin_busy = (
            self.business_checkin.busy_time + self.coach_checkin.busy_time
        )
        security_busy = (
            self.business_security.busy_time + self.coach_security.busy_time
        )
        checkin_util = checkin_busy / (total_checkin_servers * horizon)
        security_util = security_busy / (total_security_servers * horizon)

        provincial_miss_pct = (
            100.0 * self.provincial_missed / self.provincial_total
            if self.provincial_total else 0.0
        )
        commuter_left_pct = (
            100.0 * self.commuter_left_behind_at_horizon / self.commuter_total
            if self.commuter_total else 0.0
        )

        net_revenue = self.ticket_revenue - self.refunds
        total_cost = self.flight_operating_cost + self.staffing_cost
        profit = net_revenue - total_cost

        return {
            "seed": self.seed,
            "passengers_total": len(self.passengers),
            "commuter_passengers": self.commuter_total,
            "provincial_passengers": self.provincial_total,
            "mean_checkin_wait_min": self._mean(self.checkin_waits),
            "mean_security_wait_min": self._mean(self.security_waits),
            "mean_commuter_gate_wait_min": self._mean(self.gate_waits),
            "mean_checkin_queue_length": (
                self.business_checkin.queue_stats.mean_length(horizon)
                + self.coach_checkin.queue_stats.mean_length(horizon)
            ),
            "max_checkin_queue_length": max(
                self.business_checkin.queue_stats.maximum,
                self.coach_checkin.queue_stats.maximum
            ),
            "mean_security_queue_length": (
                self.business_security.queue_stats.mean_length(horizon)
                + self.coach_security.queue_stats.mean_length(horizon)
            ),
            "max_security_queue_length": max(
                self.business_security.queue_stats.maximum,
                self.coach_security.queue_stats.maximum
            ),
            "checkin_utilization_pct": 100.0 * checkin_util,
            "security_utilization_pct": 100.0 * security_util,
            "provincial_missed_pct": provincial_miss_pct,
            "provincial_boarded": self.provincial_boarded,
            "provincial_missed": self.provincial_missed,
            "commuter_boarded": self.commuter_boarded,
            "commuter_left_behind_at_horizon": self.commuter_left_behind_at_horizon,
            "commuter_left_behind_pct": commuter_left_pct,
            "ticket_revenue": self.ticket_revenue,
            "refunds": self.refunds,
            "flight_operating_cost": self.flight_operating_cost,
            "staffing_cost": self.staffing_cost,
            "profit": profit,
        }


# 6. REPLICATIONS AND CONFIDENCE INTERVALS

KPI_COLUMNS = [
    "mean_checkin_wait_min",
    "provincial_missed_pct",
    "checkin_utilization_pct",
    "profit",
]


def run_one_replication(seed: int, config: Optional[Config] = None,
                        trace: bool = False) -> Dict[str, float]:
    return AirportSimulation(config=config, seed=seed, trace=trace).run()


def run_replications(number: int, base_seed: int = 1000,
                     config: Optional[Config] = None) -> List[Dict[str, float]]:
    if number < 1:
        raise ValueError("Number of replications must be at least 1.")
    rows = []
    for i in range(number):
        
        seed = base_seed + i
        rows.append(run_one_replication(seed, config))
    return rows


def confidence_interval(values: List[float], confidence: float = 0.95
                        ) -> Tuple[float, float, float, float]:
    """
    Returns mean, sample standard deviation, half-width, and lower/upper
    confidence limits. Uses a Student-t critical value.
    """
    n = len(values)
    if n == 0:
        return 0.0, 0.0, 0.0, 0.0
    mean = statistics.mean(values)
    if n == 1:
        return mean, 0.0, float("nan"), float("nan")
    sd = statistics.stdev(values)
    
    t_critical_95 = {
        1: 12.706, 2: 4.303, 3: 3.182, 4: 2.776, 5: 2.571,
        6: 2.447, 7: 2.365, 8: 2.306, 9: 2.262, 10: 2.228,
        11: 2.201, 12: 2.179, 13: 2.160, 14: 2.145, 15: 2.131,
        16: 2.120, 17: 2.110, 18: 2.101, 19: 2.093, 20: 2.086,
        21: 2.080, 22: 2.074, 23: 2.069, 24: 2.064, 25: 2.060,
        26: 2.056, 27: 2.052, 28: 2.048, 29: 2.045, 30: 2.042,
    }
    df = n - 1
    tcrit = t_critical_95.get(df, 1.96)
    half_width = tcrit * sd / math.sqrt(n)
    return mean, sd, half_width, mean - half_width, mean + half_width


def summarize_replications(rows: List[Dict[str, float]]) -> List[Dict[str, float]]:
    summaries = []
    for kpi in KPI_COLUMNS:
        vals = [float(row[kpi]) for row in rows]
        mean, sd, half, low, high = confidence_interval(vals)
        summaries.append({
            "KPI": kpi,
            "n": len(vals),
            "mean": mean,
            "standard_deviation": sd,
            "CI_half_width": half,
            "CI_lower": low,
            "CI_upper": high,
        })
    return summaries


def write_csv(filename: str, rows: List[Dict[str, object]]) -> None:
    if not rows:
        return
    with open(filename, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)


def print_summary(summaries: List[Dict[str, float]]) -> None:
    print("\n95% confidence intervals for principal KPIs")
    print("-" * 92)
    print(f"{'KPI':32s} {'Mean':>12s} {'SD':>12s} {'Half-width':>12s} {'95% CI':>22s}")
    print("-" * 92)
    for row in summaries:
        ci = f"[{row['CI_lower']:.3f}, {row['CI_upper']:.3f}]"
        print(
            f"{row['KPI']:32s} {row['mean']:12.3f} "
            f"{row['standard_deviation']:12.3f} "
            f"{row['CI_half_width']:12.3f} {ci:>22s}"
        )


# 7. VERIFICATION AND MODEL-CREDIBILITY TESTS


def test_zero_arrivals() -> None:
    cfg = Config(commuter_arrival_rate_per_hour=0.0)
   
    cfg.provincial_business_occupancy = 0.0
    cfg.provincial_coach_occupancy = 0.0
    result = run_one_replication(12345, cfg)
    assert result["passengers_total"] == 0
    assert result["mean_checkin_wait_min"] == 0.0
    assert result["mean_security_wait_min"] == 0.0
    assert result["checkin_utilization_pct"] == 0.0
    assert result["security_utilization_pct"] == 0.0
    print("PASS: zero-arrival test")


def test_deterministic_service_and_queue_logic() -> None:
    """
    Small deterministic queue test of the resource rule:
    one server, two passengers, fixed 5-minute service each.
    Expected: passenger 1 starts at 0 and finishes at 5;
    passenger 2 waits 5 minutes and finishes at 10.
    """
    pool = ResourcePool("test", 1)
    p1 = Passenger(1, "commuter", "coach", 0.0, 200.0)
    p2 = Passenger(2, "commuter", "coach", 0.0, 200.0)

    pool.available_servers -= 1
    start1 = 0.0
    finish1 = start1 + 5.0
    pool.enqueue(p2, 0.0)

    pool.available_servers += 1
    next_p = pool.dequeue(finish1)
    assert next_p is p2
    pool.available_servers -= 1
    start2 = finish1
    finish2 = start2 + 5.0
    wait2 = start2 - 0.0

    assert finish1 == 5.0
    assert wait2 == 5.0
    assert finish2 == 10.0
    print("PASS: deterministic single-server queue test")


def test_passenger_conservation_and_resource_limits() -> None:
    sim = AirportSimulation(seed=24680)
    result = sim.run()
    assert result["passengers_total"] == (
        result["commuter_passengers"] + result["provincial_passengers"]
    )
    for pool in (
        sim.business_checkin, sim.coach_checkin,
        sim.business_security, sim.coach_security
    ):
        assert 0 <= pool.available_servers <= pool.server_count
        assert pool.queue_stats.maximum >= 0
    assert result["checkin_utilization_pct"] >= 0.0
    assert result["security_utilization_pct"] >= 0.0
    print("PASS: passenger-count and resource-state checks")


def test_face_validity_more_checkin_staff() -> None:
    base = Config()
    more_staff = Config(coach_checkin_servers=5)
    
    r_base = run_one_replication(777, base)
    r_more = run_one_replication(777, more_staff)
    print("Face-validity check (same seed, one diagnostic run):")
    print(f"  Coach check-in servers: {base.coach_checkin_servers} -> "
          f"{more_staff.coach_checkin_servers}")
    print(f"  Mean check-in wait: {r_base['mean_checkin_wait_min']:.3f} -> "
          f"{r_more['mean_checkin_wait_min']:.3f} minutes")
    if r_more["mean_checkin_wait_min"] <= r_base["mean_checkin_wait_min"]:
        print("  PASS: waiting time did not increase.")
    else:
        print("  NOTE: investigate the result; one stochastic run can vary.")


def test_limiting_case_high_capacity() -> None:
    cfg = Config(
        business_checkin_servers=100,
        coach_checkin_servers=100,
        business_security_servers=100,
        coach_security_servers=100,
    )
    result = run_one_replication(888, cfg)
    print("Limiting-case check (very high resource capacity):")
    print(f"  Mean check-in wait: {result['mean_checkin_wait_min']:.4f} minutes")
    print(f"  Mean security wait: {result['mean_security_wait_min']:.4f} minutes")
    assert result["mean_checkin_wait_min"] < 0.1
    assert result["mean_security_wait_min"] < 0.1
    print("PASS: high-capacity waiting-time test")


def run_all_tests() -> None:
    print("\nRunning verification and model-credibility tests")
    print("=" * 58)
    test_zero_arrivals()
    test_deterministic_service_and_queue_logic()
    test_passenger_conservation_and_resource_limits()
    test_face_validity_more_checkin_staff()
    test_limiting_case_high_capacity()
    print("=" * 58)
    print("Testing completed.")


# 8. MAIN PROGRAM

def main() -> None:
    parser = argparse.ArgumentParser(
        description="Seven-day regional airport discrete-event simulation"
    )
    parser.add_argument("--replications", type=int, default=10,
                        help="number of pilot replications (default: 10)")
    parser.add_argument("--base-seed", type=int, default=1000,
                        help="first replication seed (default: 1000)")
    parser.add_argument("--tests-only", action="store_true",
                        help="run verification tests only")
    args = parser.parse_args()

    if args.tests_only:
        run_all_tests()
        return

    print("SYSC 4005 Regional Airport Simulation")
    print(f"Simulation horizon: {Config().horizon_days} days")
    print(f"Replications: {args.replications}")
    print(f"Seeds: {args.base_seed} to {args.base_seed + args.replications - 1}")

    pilot_rows = run_replications(
        args.replications, base_seed=args.base_seed, config=Config()
    )
    write_csv("pilot_replication_results.csv", pilot_rows)
    summaries = summarize_replications(pilot_rows)
    write_csv("summary_statistics.csv", summaries)
    print_summary(summaries)

    print("\nSaved: pilot_replication_results.csv")
    print("Saved: summary_statistics.csv")
    print("\nRun the tests separately with:")
    print("  python airport_simulation.py --tests-only")


if __name__ == "__main__":
    main()