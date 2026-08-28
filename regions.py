"""Fixed AU regions as grid masks over the aligned face, plus a uniform-grid ablation.

All faces are aligned to one canonical template (eyes at 35%/65% width, 38% height), so a
single fixed set of regions applies to every sample. Boxes are given as fractions
(x0, y0, x1, y1) of the aligned face and rasterised onto the flow grid. Each region is
anchored to FACS Action Units that drive micro-expressions.
"""
import numpy as np

# name: (x0, y0, x1, y1) in [0,1] face-fraction, with the FACS AU it anchors.
AU_REGIONS = {
    "inner_brow_L":  (0.36, 0.24, 0.50, 0.34),  # AU1/4 inner brow, glabella
    "inner_brow_R":  (0.50, 0.24, 0.64, 0.34),  # AU1/4
    "outer_brow_L":  (0.22, 0.24, 0.36, 0.34),  # AU2 outer brow
    "outer_brow_R":  (0.64, 0.24, 0.78, 0.34),  # AU2
    "eye_L":         (0.24, 0.34, 0.44, 0.48),  # AU6/7 orbital
    "eye_R":         (0.56, 0.34, 0.76, 0.48),  # AU6/7
    "nose":          (0.42, 0.44, 0.58, 0.62),  # AU9 nose wrinkler
    "upper_lip":     (0.38, 0.62, 0.62, 0.72),  # AU10 upper lip raiser
    "mouth_corner_L":(0.28, 0.64, 0.42, 0.80),  # AU12/14/15 lip corner
    "mouth_corner_R":(0.58, 0.64, 0.72, 0.80),  # AU12/14/15
    "chin":          (0.40, 0.80, 0.60, 0.92),  # AU17 chin raiser
}


def _rasterise(boxes, size):
    # Boolean masks (n_regions, size, size) from face-fraction boxes.
    masks = np.zeros((len(boxes), size, size), dtype=bool)
    for i, (x0, y0, x1, y1) in enumerate(boxes):
        a, b = int(round(x0 * size)), int(round(x1 * size))
        c, d = int(round(y0 * size)), int(round(y1 * size))
        masks[i, c:d, a:b] = True
    return masks


def au_masks(size):
    # 11 fixed FACS AU-region masks.
    return _rasterise(list(AU_REGIONS.values()), size)


def uniform_masks(size, grid=3):
    # Ablation: grid x grid uniform tiling (no anatomical prior).
    boxes = []
    for r in range(grid):
        for c in range(grid):
            boxes.append((c / grid, r / grid, (c + 1) / grid, (r + 1) / grid))
    return _rasterise(boxes, size)


def get_masks(kind, size):
    return au_masks(size) if kind == "au" else uniform_masks(size)


if __name__ == "__main__":
    from config import CFG
    au = au_masks(CFG.flow_size)
    uni = uniform_masks(CFG.flow_size)
    print(f"AU regions: {au.shape}, coverage per region (px):",
          [int(m.sum()) for m in au])
    print(f"any uncovered pixels: {int((~au.any(0)).sum())}/{CFG.flow_size**2}")
    print(f"uniform grid: {uni.shape}, all pixels covered: {bool(uni.any(0).all())}")
