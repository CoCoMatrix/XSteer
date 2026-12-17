"""GR1 absolute joint-position targets in Zero-WAM's existing 30-channel head."""
import numpy as np

# Keep both 7-wide arm slots and each 6-finger hand together. The three waist
# channels use unoccupied coordinates. Slot 29 carries no GR1 target.
GROUPS = (
    ("left_hand",  tuple(range(7, 13)),  tuple(range(0, 6))),
    ("right_hand", tuple(range(29, 35)), tuple(range(7, 13))),
    ("left_arm",   tuple(range(0, 7)),   tuple(range(14, 21))),
    ("right_arm",  tuple(range(22, 29)), tuple(range(21, 28))),
    ("waist",      (41, 42, 43),         (6, 13, 28)),
)
RAW = [i for _, raw, _ in GROUPS for i in raw]
SLOTS = [i for _, _, slots in GROUPS for i in slots]
FIXED = sorted(set(range(44))-set(RAW))

def extract(raw):
    raw=np.asarray(raw, dtype=np.float32)
    if raw.ndim != 2 or raw.shape[1] != 44 or not np.isfinite(raw).all():
        raise ValueError("Expected finite GR1 action[time,44]")
    if np.any(raw[:, FIXED] != 0):
        raise ValueError("This episode moves a neck or leg joint outside the tabletop control space")
    return raw[:, RAW]

def time_window(targets, start, end, low, high):
    """Slot t>0 supervises the four controls leading from observation t-1 to t."""
    raw=targets[4*start:4*(end-1)]
    if raw.shape != (4*(end-start-1),len(RAW)):
        raise ValueError("Action/video alignment failed")
    norm=np.clip(2*(raw-low)/(high-low+1.e-6)-1, -2, 2)
    out=np.zeros(((end-start)*4,30),np.float32)
    valid=np.zeros(out.shape,dtype=bool)
    out[4:,SLOTS]=norm
    valid[4:,SLOTS]=True
    return out,valid

def decode(predicted, low, high):
    predicted=np.asarray(predicted)
    out=np.zeros((*predicted.shape[:-1],44),np.float32)
    out[...,RAW]=(predicted[...,SLOTS]+1)*(high-low+1.e-6)/2+low
    return out
