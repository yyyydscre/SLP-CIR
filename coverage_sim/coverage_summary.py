"""Threshold coverage summaries: 8x8 tiles, uint16 origins and uint64 bitmap.

Each tile occupies exactly 12 bytes. Confidence threshold and summary time are
shared mission/page metadata; a set bit certifies coverage at that threshold.
"""
import struct
from .distributed_models import CoverageDelta

_TILE = struct.Struct('!HHQ')

def encode_coverage_summary(deltas, byte_budget, threshold):
    tiles={}
    for item in deltas:
        if item.confidence < threshold:
            continue
        row,col=item.cell
        if not (0 <= row <= 65535 and 0 <= col <= 65535):
            raise ValueError('coverage tile coordinates exceed uint16')
        origin=(row//8*8,col//8*8)
        tiles[origin]=tiles.get(origin,0)|(1<<((row%8)*8+col%8))
    count=max(0,int(byte_budget)//_TILE.size)
    return b''.join(_TILE.pack(row,col,tiles[row,col]) for row,col in sorted(tiles)[:count])

def decode_coverage_summary(payload, threshold, sampled_at_s):
    if len(payload)%_TILE.size:
        raise ValueError('truncated coverage bitmap')
    decoded=[]
    for row,col,mask in _TILE.iter_unpack(payload):
        for index in range(64):
            if mask & (1<<index):
                decoded.append(CoverageDelta((row+index//8,col+index%8),threshold,1.,sampled_at_s))
    return tuple(decoded)

def coverage_summary_deltas(pending, byte_budget, threshold, sampled_at_s):
    return decode_coverage_summary(encode_coverage_summary(pending.values(),byte_budget,threshold),threshold,sampled_at_s)
