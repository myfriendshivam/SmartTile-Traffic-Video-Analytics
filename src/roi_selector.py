class ROISelector:
    """Select the K tiles with the highest motion scores."""
    def __init__(self, top_k=6):
        if top_k < 1:
            raise ValueError("top_k must be >= 1")
        self.top_k = top_k

    def select(self, tiles, scores):
        if not tiles:
            raise ValueError("tiles cannot be empty")
        ids = [int(t["tile_id"]) for t in tiles]
        missing = [i for i in ids if i not in scores]
        if missing:
            raise ValueError(f"Missing motion scores for tile IDs: {missing}")
        ranked = sorted(ids, key=lambda i: (-float(scores[i]), i))
        selected_ids = set(ranked[:min(self.top_k, len(tiles))])
        selected = [t for t in tiles if int(t["tile_id"]) in selected_ids]
        rejected = [t for t in tiles if int(t["tile_id"]) not in selected_ids]
        return selected, rejected, ranked

    @staticmethod
    def select_all(tiles):
        """Select every tile on the first frame (no temporal reference yet)."""
        return list(tiles), [], [int(t["tile_id"]) for t in tiles]
