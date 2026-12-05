
def get_parameter_sweeps(config):
    """
    Return parameter configurations for the selected algorithms.

    Each algorithm receives its own parameter sweep.
    Only methods selected in config.methods are returned.
    """

    # ==================================================
    # Selected algorithms
    # ==================================================

    available_methods = [
        "exact",
        "lsh",
        "ivf",
        "ivf_pq",
        "ivf_pq_rerank",
        "hnsw",
    ]

    selected_methods = getattr(
        config,
        "methods",
        available_methods,
    )

    unknown_methods = (
        set(selected_methods) - set(available_methods)
    )

    if unknown_methods:
        raise ValueError(
            f"Unknown methods: {sorted(unknown_methods)}. "
            f"Available methods: {available_methods}"
        )

    # Preserve the standard algorithm order.
    selected_methods = [
        method
        for method in available_methods
        if method in selected_methods
    ]

    if not selected_methods:
        raise ValueError(
            "At least one algorithm must be selected."
        )

    # ==================================================
    # IVF cell counts
    # ==================================================

    nlist_values = getattr(
        config,
        "ivf_nlist",
        [config.nlist],
    )

    sweeps = {}

    # ==================================================
    # Exact brute-force search
    # ==================================================

    if "exact" in selected_methods:

        sweeps["exact"] = [
            {}
        ]

    # ==================================================
    # LSH
    # ==================================================

    if "lsh" in selected_methods:

        sweeps["lsh"] = [
            {
                "n_bits": bits,
            }
            for bits in config.lsh_bits
        ]

    # ==================================================
    # IVF
    # ==================================================

    if "ivf" in selected_methods:

        sweeps["ivf"] = [
            {
                "nlist": nlist,
                "nprobe": nprobe,
            }
            for nlist in nlist_values
            for nprobe in config.ivf_nprobe
            if nprobe <= nlist
        ]

    # ==================================================
    # IVF-PQ
    # ==================================================

    if "ivf_pq" in selected_methods:

        sweeps["ivf_pq"] = [
            {
                "nlist": config.nlist,
                "M": config.pq_M,
                "nbits": config.pq_nbits,
                "nprobe": nprobe,
            }
            for nprobe in config.pq_nprobe
            if nprobe <= config.nlist
        ]

    # ==================================================
    # IVF-PQ with exact reranking
    # ==================================================

    if "ivf_pq_rerank" in selected_methods:

        sweeps["ivf_pq_rerank"] = [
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
        ]

    # ==================================================
    # HNSW
    # ==================================================

    if "hnsw" in selected_methods:

        sweeps["hnsw"] = [
            {
                "M": config.hnsw_M,
                "efConstruction": config.hnsw_efConstruction,
                "efSearch": ef_search,
            }
            for ef_search in config.hnsw_efSearch
        ]

    # ==================================================
    # Validate generated sweeps
    # ==================================================

    for algorithm, configurations in sweeps.items():

        if not configurations:
            raise ValueError(
                f"No valid parameter configurations generated "
                f"for {algorithm}. Check your parameter settings."
            )

    return sweeps
