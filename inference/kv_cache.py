class KVCache:
    """Simple per-layer key/value cache for generation experiments."""

    def __init__(self, n_layer: int):
        self.layers = [(None, None) for _ in range(n_layer)]

    def __getitem__(self, idx):
        return self.layers[idx]

    def __setitem__(self, idx, value):
        self.layers[idx] = value

    def past_length(self):
        k, _ = self.layers[0]
        return 0 if k is None else k.size(-2)

    def reset(self):
        self.layers = [(None, None) for _ in self.layers]

