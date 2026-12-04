def get_parameter_sweeps(config):
    """Return all parameter configurations for each algorithm."""
    sweeps = {
        "exact": [
            {}
        ],
        "lsh": [
            {"n_bits": bits}
            for bits in config.lsh_bits
        ],
        "ivf": [
            {
                "nlist": config.nlist,
                "nprobe": nprobe,
            }
            for nprobe in config.ivf_nprobe
        ],
        "ivf_pq": [
            {
                "nlist": config.nlist,
                "M": config.pq_M,
                "nbits": config.pq_nbits,
                "nprobe": nprobe,
            }
            for nprobe in config.pq_nprobe
        ],
        "ivf_pq_rerank": [
            {
                "nlist": config.nlist,
                "M": config.pq_M,
                "nbits": config.pq_nbits,
                "nprobe": nprobe,
                "rerank_candidates": candidates,
            }
            for nprobe in config.rerank_nprobe
            for candidates in config.rerank_candidates
        ],
        "hnsw": [
            {
                "M": config.hnsw_M,
                "efConstruction": config.hnsw_efConstruction,
                "efSearch": ef_search,
            }
            for ef_search in config.hnsw_efSearch
        ],
    }
    return sweeps