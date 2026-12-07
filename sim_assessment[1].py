"""Your simulation assessment: replications, KPIs, CIs, and verification."""
import argparse
import csv
import math
import statistics
from airport_operations import AirportSimulation, Config, ResourcePool, Passenger

KPI_COLUMNS = ["mean_checkin_wait_min", "provincial_missed_pct",
               "checkin_utilization_pct", "profit"]

def run_one_replication(seed, config=None, trace=False):
    return AirportSimulation(config=config, seed=seed, trace=trace).run()

def run_replications(number, base_seed=1000, config=None):
    if number < 2:
        raise ValueError("Use at least 2 replications for confidence intervals.")
    return [run_one_replication(base_seed+i, config) for i in range(number)]

def confidence_interval(values):
    n = len(values)
    if n < 2:
        raise ValueError("At least two replications are required.")
    mean = statistics.mean(values)
    sd = statistics.stdev(values)
    t_table = {1:12.706,2:4.303,3:3.182,4:2.776,5:2.571,6:2.447,
               7:2.365,8:2.306,9:2.262,10:2.228,11:2.201,12:2.179,
               13:2.160,14:2.145,15:2.131,16:2.120,17:2.110,18:2.101,
               19:2.093,20:2.086,21:2.080,22:2.074,23:2.069,24:2.064,
               25:2.060,26:2.056,27:2.052,28:2.048,29:2.045,30:2.042}
    tcrit = t_table.get(n-1, 1.96)  # normal approximation for df > 30
    half = tcrit * sd / math.sqrt(n)
    return mean, sd, half, mean-half, mean+half

def summarize_replications(rows):
    result = []
    for kpi in KPI_COLUMNS:
        vals = [float(row[kpi]) for row in rows]
        mean, sd, half, low, high = confidence_interval(vals)
        result.append({"KPI": kpi, "n": len(vals), "mean": mean,
                       "standard_deviation": sd, "CI_half_width": half,
                       "CI_lower": low, "CI_upper": high})
    return result

def write_csv(filename, rows):
    if rows:
        with open(filename, "w", newline="", encoding="utf-8") as f:
            writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
            writer.writeheader()
            writer.writerows(rows)

def test_zero_arrivals():
    cfg = Config(commuter_arrival_rate_per_hour=0,
                 provincial_business_occupancy=0,
                 provincial_coach_occupancy=0)
    r = run_one_replication(12345, cfg)
    assert r["passengers_total"] == 0
    assert r["checkin_utilization_pct"] == 0
    assert r["security_utilization_pct"] == 0
    print("PASS: zero-arrival test")

def test_fifo_queue():
    pool = ResourcePool("test", 1)
    p1 = Passenger(1, "commuter", "coach", 0, 200)
    p2 = Passenger(2, "commuter", "coach", 0, 200)
    pool.enqueue(p1, 0)
    pool.enqueue(p2, 0)
    assert pool.dequeue(5) is p1
    assert pool.dequeue(10) is p2
    print("PASS: FIFO queue test")

def test_conservation_and_resources():
    sim = AirportSimulation(seed=24680)
    r = sim.run()
    assert r["passengers_total"] == r["commuter_passengers"] + r["provincial_passengers"]
    for pool in (sim.business_checkin, sim.coach_checkin, sim.business_security, sim.coach_security):
        assert 0 <= pool.available_servers <= pool.server_count
    assert 0 <= r["checkin_utilization_pct"] <= 100
    assert 0 <= r["security_utilization_pct"] <= 100
    print("PASS: passenger conservation/resource test")

def test_high_capacity():
    cfg = Config(business_checkin_servers=100, coach_checkin_servers=100,
                 business_security_servers=100, coach_security_servers=100)
    r = run_one_replication(888, cfg)
    assert r["mean_checkin_wait_min"] < 0.1
    assert r["mean_security_wait_min"] < 0.1
    print("PASS: high-capacity limiting-case test")

def run_all_tests():
    test_zero_arrivals()
    test_fifo_queue()
    test_conservation_and_resources()
    test_high_capacity()
    print("All verification tests passed.")

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--replications", type=int, default=10)
    parser.add_argument("--base-seed", type=int, default=1000)
    parser.add_argument("--tests-only", action="store_true")
    args = parser.parse_args()
    if args.tests_only:
        run_all_tests()
        return
    rows = run_replications(args.replications, args.base_seed, Config())
    summaries = summarize_replications(rows)
    write_csv("replication_results.csv", rows)
    write_csv("summary_statistics.csv", summaries)
    for row in summaries:
        print(f"{row['KPI']}: mean={row['mean']:.3f}, SD={row['standard_deviation']:.3f}, "
              f"95% CI=[{row['CI_lower']:.3f}, {row['CI_upper']:.3f}]")
    print("Saved replication_results.csv and summary_statistics.csv")

if __name__ == "__main__":
    main()
