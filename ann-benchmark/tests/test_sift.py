from pathlib import Path
from datasets.sift import (
    load_sift1m,
    load_sift_ground_truth,
)

DATA_DIR = Path("data/sift1m")

print("\nSIFT1M DATASET TEST")
print("=" * 50)

# Test both database sizes.
for n in [100_000, 1_000_000]:
    print(f"\nTesting n={n:,}")
    xb, xq = load_sift1m(
        data_dir=DATA_DIR,
        n=n,
        nq=10_000,
    )
    print("Database shape:", xb.shape)
    print("Query shape:", xq.shape)
    assert xb.shape == (n, 128)
    assert xq.shape == (10_000, 128)
    assert xb.dtype == "float32"
    assert xq.dtype == "float32"
    assert xb.flags["C_CONTIGUOUS"]
    assert xq.flags["C_CONTIGUOUS"]
    print("PASSED")

# Test official ground truth.
gt = load_sift_ground_truth(
    data_dir=DATA_DIR,
    nq=10_000,
    k=10,
)

print("\nOfficial ground truth:", gt.shape)

assert gt.shape == (10_000, 10)

print("\nSIFT1M DATASET TEST PASSED")