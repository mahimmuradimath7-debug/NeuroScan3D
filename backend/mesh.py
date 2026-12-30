import numpy as np
from skimage import measure


def build_mesh(vol, level, spacing, max_size=96):
    """Extract an isosurface triangle mesh from a downsampled 3D volume."""
    if vol.size == 0:
        return None
    step = max(1, int(np.ceil(max(vol.shape) / max_size)))
    small = np.pad(vol[::step, ::step, ::step].astype(np.float32), 1)
    if not small.min() < level < small.max():
        return None
    v, f, _, _ = measure.marching_cubes(small, level, spacing=tuple(s * step for s in spacing))
    return {"v": np.round(v, 1).tolist(), "f": f.tolist()}
