"""Static launch geometry, including for graph capture."""
def splits(rows, top):
    if rows < 1 or not 1 <= top <= 2048:
        raise ValueError("invalid tiled attention shape")
    # At most 64 partitions per row, roughly 256 programs at small M.
    # No partial buffer for a full prefill chunk.
    count = 1
    while count < 64 and rows*count < 256 and count*64 <= top:
        count *= 2
    return count
