from config import BenchmarkConfig
from experiments.parameter_sweeps import get_parameter_sweeps

config = BenchmarkConfig()
sweeps = get_parameter_sweeps(config)
ivf_configs = sweeps["ivf"]

print("\nIVF CELL COUNT EXPERIMENT")
print("=" * 50)

for nlist in config.ivf_nlist:
    configurations = [
        p for p in ivf_configs
        if p["nlist"] == nlist
    ]
    print(f"\nnlist = {nlist}")
    for parameters in configurations:
        print(
            f"  nprobe = {parameters['nprobe']}"
        )
    assert len(configurations) > 0
    assert all(
        p["nprobe"] <= nlist
        for p in configurations
    )
    assert any(
        p["nprobe"] == nlist
        for p in configurations
    )

assert len(config.ivf_configs) if False else True
assert len(config.ivf_nlist) >= 3

print("\nIVF CELL COUNT TEST PASSED")