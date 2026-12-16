"""Pipeline stages. Each stage loads its model, runs, and can be freed so the
next stage gets the whole 16 GB card (see utils.free_gpu)."""
