"""Exact task geometry codec for received task announcements.

An 8x8 tile uses uint16 row/column origins and a uint64 occupancy mask (12 bytes).
Hex is only the JSON-safe object representation; budgets count decoded bytes.
The existing 24-byte task metadata allowance is retained separately.
"""
import operator
import struct

_TILE = struct.Struct('!HHQ')
TASK_METADATA_BYTES = 32


def encode_task_cells(cells):
    tiles = {}
    for cell in cells:
        row, col = (operator.index(x) for x in cell)
        if not (0 <= row <= 65535 and 0 <= col <= 65535):
            raise ValueError('task coordinates exceed uint16')
        origin = (row // 8 * 8, col // 8 * 8)
        tiles[origin] = tiles.get(origin, 0) | (1 << ((row % 8) * 8 + col % 8))
    return b''.join(_TILE.pack(r, c, tiles[r, c]) for r, c in sorted(tiles)).hex()


def decode_task_cells(payload_hex):
    payload = bytes.fromhex(payload_hex)
    if len(payload) % _TILE.size:
        raise ValueError('truncated task geometry')
    cells, origins = set(), set()
    for row, col, mask in _TILE.iter_unpack(payload):
        if row % 8 or col % 8 or not mask or (row, col) in origins:
            raise ValueError('noncanonical task tile')
        origins.add((row, col))
        for index in range(64):
            if mask & (1 << index):
                cells.add((row + index // 8, col + index % 8))
    return tuple(sorted(cells))


def pack_task_deltas(tasks, byte_budget):
    selected, used = [], 0
    for task in tasks:
        geometry = getattr(task, 'cell_bitmap_hex', '')
        decode_task_cells(geometry)
        size = TASK_METADATA_BYTES + len(bytes.fromhex(geometry))
        if used + size <= byte_budget:
            selected.append(task)
            used += size
    return tuple(selected), used


def partition_task_tiles(cells):
    tiles = {}
    for row, col in set(cells):
        if not (0 <= row <= 65535 and 0 <= col <= 65535):
            raise ValueError('task coordinates exceed uint16')
        tiles.setdefault((row // 8, col // 8), []).append((row, col))
    return tuple(tuple(sorted(tiles[key])) for key in sorted(tiles))


def partition_task_strips(
    cells,
    resolution_m,
    minimum_swath_m,
    byte_budget,
    angle_deg=0,
    *,
    maximum_cells=None,
    connectivity_cells=None,
):
    """Pack elongated swath-width work units without changing the bitmap codec.

    The short dimension divides an 8-cell bitmap tile, so each work unit spans
    at most the number of encoded tiles that fits a single long payload.
    """
    import math
    if resolution_m <= 0 or minimum_swath_m <= 0:
        raise ValueError('task strip dimensions must be positive')
    if maximum_cells is not None and int(maximum_cells) < 1:
        raise ValueError('maximum task cells must be positive')
    tile_budget = (int(byte_budget) - TASK_METADATA_BYTES) // _TILE.size
    if tile_budget < 1:
        raise ValueError('task metadata and one tile must fit the payload')
    unique_cells = set(cells)
    if not unique_cells:
        return ()
    max_cells = max(1, int(math.floor(minimum_swath_m / resolution_m)))
    short_side = max(size for size in (1,2,4,8) if size <= max_cells)
    vertical = abs(math.sin(math.radians(angle_deg))) > abs(math.cos(math.radians(angle_deg)))
    along_tiles = {
        (row // 8 if vertical else col // 8)
        for row, col in unique_cells
    }
    along_tile_extent = max(along_tiles) - min(along_tiles) + 1
    long_tile_span = min(tile_budget, along_tile_extent)
    cross_tile_span = min(2, max(1, tile_budget // long_tile_span))
    long_side = 8 * long_tile_span
    packed_short_side = max(short_side, 8 * cross_tile_span)
    row_span, col_span = (
        (long_side, packed_short_side)
        if vertical
        else (packed_short_side, long_side)
    )
    groups = {}
    for row,col in unique_cells:
        if not (0 <= row <= 65535 and 0 <= col <= 65535):
            raise ValueError('task coordinates exceed uint16')
        groups.setdefault((row//row_span,col//col_span),[]).append((row,col))
    connectivity = (
        None
        if connectivity_cells is None
        else {tuple(cell) for cell in connectivity_cells}
    )
    blocks = []
    for key in sorted(groups):
        group = tuple(sorted(groups[key]))
        connected_groups = (group,)
        if connectivity is not None:
            row_tile, col_tile = key
            tile_cells = {
                (row, col)
                for row in range(row_tile * row_span, (row_tile + 1) * row_span)
                for col in range(col_tile * col_span, (col_tile + 1) * col_span)
                if (row, col) in connectivity
            }
            unassigned = set(group)
            connected_groups = []
            while unassigned:
                seed = min(unassigned)
                reachable = {seed}
                frontier = [seed]
                while frontier:
                    row, col = frontier.pop()
                    for neighbor in (
                        (row - 1, col),
                        (row, col - 1),
                        (row, col + 1),
                        (row + 1, col),
                    ):
                        if neighbor in tile_cells and neighbor not in reachable:
                            reachable.add(neighbor)
                            frontier.append(neighbor)
                task_component = tuple(sorted(unassigned.intersection(reachable)))
                unassigned.difference_update(task_component)
                connected_groups.append(task_component)
            connected_groups = tuple(connected_groups)

        for connected_group in connected_groups:
            if maximum_cells is None or len(connected_group) <= maximum_cells:
                blocks.append(connected_group)
                continue
            # Cut across the sweep axis, preserving complete adjacent lanes as
            # long as the execution-unit bound permits. A breadth-first cut
            # grows a diamond from the lexicographic seed and leaves jagged
            # fragments that require extra turns during fault takeover.
            along_axis = 0 if vertical else 1
            slices = {}
            for cell in connected_group:
                slices.setdefault(cell[along_axis], []).append(cell)

            def append_connected(candidate_cells):
                unassigned = set(candidate_cells)
                while unassigned:
                    seed = min(unassigned)
                    unassigned.remove(seed)
                    component = [seed]
                    frontier = [seed]
                    while frontier:
                        row, column = frontier.pop()
                        for neighbor in (
                            (row - 1, column),
                            (row, column - 1),
                            (row, column + 1),
                            (row + 1, column),
                        ):
                            if neighbor in unassigned:
                                unassigned.remove(neighbor)
                                frontier.append(neighbor)
                                component.append(neighbor)
                    if len(component) <= maximum_cells:
                        blocks.append(tuple(sorted(component)))
                        continue
                    # This occurs only when maximum_cells is narrower than a
                    # complete cross-track slice. Keep the fallback connected
                    # and bounded; ordinary takeover strips use the path above.
                    remaining = set(component)
                    while remaining:
                        part_seed = min(remaining)
                        remaining.remove(part_seed)
                        part = [part_seed]
                        part_frontier = [part_seed]
                        while part_frontier and len(part) < maximum_cells:
                            row, column = part_frontier.pop(0)
                            for neighbor in (
                                (row - 1, column),
                                (row, column - 1),
                                (row, column + 1),
                                (row + 1, column),
                            ):
                                if neighbor in remaining:
                                    remaining.remove(neighbor)
                                    part_frontier.append(neighbor)
                                    part.append(neighbor)
                                    if len(part) >= maximum_cells:
                                        break
                        blocks.append(tuple(sorted(part)))

            pending = []
            for coordinate in sorted(slices):
                cross_track_slice = sorted(slices[coordinate])
                if pending and len(pending) + len(cross_track_slice) > maximum_cells:
                    append_connected(pending)
                    pending = []
                if len(cross_track_slice) > maximum_cells:
                    append_connected(cross_track_slice)
                else:
                    pending.extend(cross_track_slice)
            if pending:
                append_connected(pending)
    return tuple(blocks)
