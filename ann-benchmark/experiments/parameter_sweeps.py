def get_parameter_sweeps(config):
    """Return all parameter configurations for each algorithm."""
    # Support both the new multi-nlist configuration
    # and older configurations that only define config.nlist.
    nlist_values = getattr(
        config,
        "ivf_nlist",
        [config.nlist],
    )
    sweeps = {
        "exact": [
            {}
        ],
        "lsh": [
            {"n_bits": bits}
            for bits in config.lsh_bits
        ],
        # Compare three IVF cell counts.
        "ivf": [
            {
                "nlist": nlist,
                "nprobe": nprobe,
            }
            for nlist in nlist_values
            for nprobe in config.ivf_nprobe
            if nprobe <= nlist
        ],
        # Keep PQ at the default cell count for now.
        "ivf_pq": [
            {
                "nlist": config.nlist,
                "M": config.pq_M,
                "nbits": config.pq_nbits,
                "nprobe": nprobe,
            }
            for nprobe in config.pq_nprobe
            if nprobe <= config.nlist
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
            if nprobe <= config.nlist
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