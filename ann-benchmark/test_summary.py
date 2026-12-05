from evaluation.runner import run_experiment
from benchmark import print_target_recall_summary

# Small artificial result set to verify selection logic.
results = [
    {
        "algorithm": "hnsw",
        "recall_at_k": 0.65,
        "qps": 19000,
        "total_memory_mb": 12.5,
        "training_time_seconds": 0,
        "construction_time_seconds": 4,
        "total_build_time_seconds": 4,
        "parameters": "{'efSearch': 64}",
    },
    {
        "algorithm": "hnsw",
        "recall_at_k": 0.81,
        "qps": 9400,
        "total_memory_mb": 12.5,
        "training_time_seconds": 0,
        "construction_time_seconds": 4,
        "total_build_time_seconds": 4,
        "parameters": "{'efSearch': 128}",
    },
    {
        "algorithm": "hnsw",
        "recall_at_k": 0.92,
        "qps": 4500,
        "total_memory_mb": 12.5,
        "training_time_seconds": 0,
        "construction_time_seconds": 4,
        "total_build_time_seconds": 4,
        "parameters": "{'efSearch': 256}",
    },
    {
        "algorithm": "hnsw",
        "recall_at_k": 0.97,
        "qps": 2000,
        "total_memory_mb": 12.5,
        "training_time_seconds": 0,
        "construction_time_seconds": 4,
        "total_build_time_seconds": 4,
        "parameters": "{'efSearch': 512}",
    },
]

print_target_recall_summary(
    results,
    target_recall=0.90,
)