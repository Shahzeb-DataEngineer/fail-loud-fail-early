"""
run_benchmark_retail.py — run the fault-injection benchmark on the
Online Retail dataset only.

Reuses run_benchmark.main() unchanged; the only difference is the
DATASETS override. Seeds come from run_benchmark.seed_for with
cfg["name"] == "online_retail", so they are deterministic and disjoint
from the taxi/citibike runs.

Output: ../results/results_online_retail.csv (same columns as
results_nyc_taxi.csv), log lines appended to ../results/benchmark_log.txt.
"""
import run_benchmark
from common import ONLINERETAIL

if __name__ == "__main__":
    run_benchmark.DATASETS = [ONLINERETAIL]
    run_benchmark.main()
