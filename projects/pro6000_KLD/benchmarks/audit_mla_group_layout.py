"""Check MLA grouped scratch producer and consumer indices without a GPU."""
import json

HEADS = 32
RANK = 512
TILE_COUNTS = (1, 33, 129, 192, 193, 257, 512, 513)


def producer_index(head, column, tile, tiles, group, second_row_pair_stride=4):
    start_head = head // 16 * 16
    chunk = column // 16 * 16
    base = (start_head * (RANK // group) + chunk // group) * tiles * group
    base += tile * group + chunk % group
    row_stride = tiles * RANK
    lane_row = head % 8
    half = (head % 16) // 8
    return base + lane_row*row_stride + half*second_row_pair_stride*row_stride*2 + column%16


def consumer_index(head, column, tile, tiles, group):
    pair = (head * RANK + column) // 2
    pairs_per_group = group // 2
    pair_index = (pair // pairs_per_group * tiles + tile) * pairs_per_group
    return 2 * (pair_index + pair % pairs_per_group) + column % 2


def audit(group, tiles):
    # Exhaustive head/column mapping on representative tiles. The coefficients
    # of the tile index in the producer and consumer are both the group width.
    selected_tiles = sorted({0, tiles // 2, tiles - 1})
    elements = tiles * HEADS * RANK
    for tile in selected_tiles:
        addresses = set()
        for head in range(HEADS):
            for column in range(RANK):
                address = producer_index(head, column, tile, tiles, group)
                expected = consumer_index(head, column, tile, tiles, group)
                if address != expected or address in addresses or not 0 <= address < elements:
                    raise ValueError((group, tiles, tile, head, column, address, expected))
                addresses.add(address)
    return dict(group=group, tiles=tiles, allocation_elements=elements,
                tiles_checked=selected_tiles, addresses_checked=len(selected_tiles)*HEADS*RANK)


if __name__ == "__main__":
    # A pointer offset expressed in scalar rather than paired elements must fail.
    assert producer_index(8, 0, 0, 257, 64, 2) != consumer_index(8, 0, 0, 257, 64)
    print(json.dumps([audit(group, tiles) for group in (64, 128) for tiles in TILE_COUNTS], indent=2))
