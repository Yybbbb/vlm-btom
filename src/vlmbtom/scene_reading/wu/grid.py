"""Locate grid boundaries and measure cell interiors and walls."""

import numpy as np
from PIL import Image

# Search limits and tolerances from the Wu contrast-line detector, in pixels except
# for the fractional allowances which scale with the estimated grid pitch.
MIN_LATTICE_INTERVALS = 2
MAX_INTERVALS = 12
MIN_BOUNDARY_LINES = 2
MIN_GRID_LINES = 3
MIN_PITCH = 15
MIN_PEAK_RADIUS = 3
RELATIVE_PEAK_RADIUS = 0.05
# Exclude 7.5% of the cell pitch at each edge when sampling its interior.
EDGE_FRACTION = 0.075
# Wall measurement excludes intersections within 10% of each end.
END_TRIM = 0.1
# Estimate background over a 25-pixel window and accept peaks four robust
# standard deviations above it, with a minimum normalized contrast of 1%.
SMOOTHING_KERNEL_SIZE = 3
CONTRAST_DECIMALS = 12
BACKGROUND_RADIUS = 12
NOISE_MULTIPLIER = 4
CONTRAST_FLOOR = 0.01
NORMAL_MAD_SCALE = 1.4826
# The detector extends a fitted lattice at half its initial peak threshold.
EXTENSION_FRACTION = 0.5
# Keep an exterior interval when at least half the perpendicular lines cross it.
REQUIRED_CROSSINGS = 0.5
MIN_TRIM_MARGIN = 2


def _radius(spacing):
    """Return allowed peak displacement in pixels for cell spacing."""
    return max(MIN_PEAK_RADIUS, RELATIVE_PEAK_RADIUS * spacing)


def _runs(peaks, heights, origin, spacing):
    """Yield contiguous runs of indices into peaks, selecting maximum heights at slots
    of the lattice defined by origin and spacing.
    """
    slots = np.rint((peaks - origin) / spacing).astype(int)
    hits = np.flatnonzero(abs(peaks - origin - slots * spacing) <= _radius(spacing))
    strongest = {}
    for index in hits:
        slot = slots[index]
        if slot not in strongest or heights[index] > heights[strongest[slot]]:
            strongest[slot] = index
    members = np.array(list(strongest.values()))
    yield from np.split(members, np.flatnonzero(np.diff(slots[members]) > 1) + 1)


def _lattices(peaks):
    """Yield candidate origins and spacings from pairs of peaks and possible interval counts."""
    for index, origin in enumerate(peaks):
        for end in peaks[index + 1 :]:
            for intervals in range(MIN_LATTICE_INTERVALS, MAX_INTERVALS + 1):
                spacing = (end - origin) / intervals
                if spacing < MIN_PITCH:
                    break
                yield origin, spacing


def _sequence(peaks, heights):
    """Return the longest evenly spaced sequence of peaks and its pitch, breaking ties by heights."""
    best = (0, 0)
    lines = []
    pitch = None
    for origin, spacing in _lattices(peaks):
        for run in _runs(peaks, heights, origin, spacing):
            rank = (len(run), heights[run].sum())
            if rank > best:
                best = rank
                lines = peaks[run].tolist()
                pitch = spacing
    return lines, pitch


def _geometry(lines):
    """Return integer column and row lines, an edge sampling width and a corner trim."""
    spacing = np.median(np.concatenate([np.diff(axis) for axis in lines]))
    columns, rows = (np.rint(axis).astype(int) for axis in lines)
    return columns, rows, max(1, round(EDGE_FRACTION * spacing)), max(1, round(END_TRIM * spacing))


def _darkness(image):
    """Return normalized mean RGB darkness for image."""
    return 1 - np.asarray(image).mean(axis=2) / 255


def edge_scores(image, lines):
    """Return mean darkness along interior boundaries in image delimited by lines."""
    columns, rows, edge_width, trim = _geometry(lines)
    dark = _darkness(image)
    scores = {}
    for row, (top, bottom) in enumerate(zip(rows, rows[1:])):
        for column, (left, right) in enumerate(zip(columns, columns[1:])):
            if column + 2 < len(columns):
                start = right - edge_width // 2
                strip = dark[top + trim : bottom - trim, start : start + edge_width]
                scores[((column, row), (column + 1, row))] = float(strip.mean())
            if row + 2 < len(rows):
                start = bottom - edge_width // 2
                strip = dark[start : start + edge_width, left + trim : right - trim]
                scores[((column, row), (column, row + 1))] = float(strip.mean())
    return scores


def patches(images, lines):
    """Return normalized RGB cell interiors of images in row-major order for lines,
    or None when the rounded boundaries leave no interior.
    """
    columns, rows, edge_width, _ = _geometry(lines)
    size = (np.diff(columns).min() - 2 * edge_width, np.diff(rows).min() - 2 * edge_width)
    if min(size) <= 0:
        return None
    bounds = [
        (left + edge_width, top + edge_width, right - edge_width, bottom - edge_width)
        for top, bottom in zip(rows, rows[1:])
        for left, right in zip(columns, columns[1:])
    ]
    samples = []
    for image in images:
        samples.append(
            [np.asarray(image.crop(box).resize(size, Image.Resampling.BILINEAR)) for box in bounds]
        )
    return np.asarray(samples, dtype=np.float32) / 255


def _local_contrast(profile):
    """Return background-subtracted profile and its noise-adjusted detection threshold."""
    padded = np.pad(profile, SMOOTHING_KERNEL_SIZE // 2, mode="edge")
    kernel = np.ones(SMOOTHING_KERNEL_SIZE) / SMOOTHING_KERNEL_SIZE
    smooth = np.convolve(padded, kernel, mode="valid")
    baseline = [
        np.median(smooth[max(0, index - BACKGROUND_RADIUS) : index + BACKGROUND_RADIUS + 1])
        for index in range(len(smooth))
    ]
    contrast = np.round(smooth - baseline, CONTRAST_DECIMALS)
    noise = NORMAL_MAD_SCALE * np.median(abs(contrast - np.median(contrast)))
    return contrast, max(CONTRAST_FLOOR, NOISE_MULTIPLIER * noise)


def _extend(lines, spacing, contrast, threshold, direction):
    """Extend lines in direction at spacing while contrast exceeds half threshold. Return None."""
    while True:
        predicted = (lines[0] if direction == -1 else lines[-1]) + direction * spacing
        if not 0 <= predicted <= len(contrast) - 1:
            return
        left = max(0, int(np.ceil(predicted - _radius(spacing))))
        right = min(len(contrast), int(np.floor(predicted + _radius(spacing))) + 1)
        peak = left + int(np.argmax(contrast[left:right]))
        if contrast[peak] < threshold * EXTENSION_FRACTION:
            return
        lines.insert(0 if direction == -1 else len(lines), peak)


def contrast_profile(profile):
    """Return grid lines fitted to local contrast peaks in a one-dimensional darkness profile."""
    contrast, threshold = _local_contrast(profile)
    starts = np.r_[0, np.flatnonzero(np.diff(contrast)) + 1]
    ends = np.r_[starts[1:] - 1, len(contrast) - 1]
    heights = contrast[starts]
    peaks = (
        (heights > np.r_[-np.inf, heights[:-1]])
        & (heights > np.r_[heights[1:], -np.inf])
        & (heights >= threshold)
    )
    lines, spacing = _sequence((starts[peaks] + ends[peaks]) / 2, heights[peaks])
    if lines:
        for direction in (-1, 1):
            _extend(lines, spacing, contrast, threshold, direction)
    return lines


def contrast_lines(image):
    """Return column and row lines inferred from darkness in image."""
    dark = _darkness(image)
    columns = contrast_profile(dark.mean(axis=0))
    rows = []
    if len(columns) >= MIN_BOUNDARY_LINES:
        crop = dark[:, int(np.ceil(columns[0])) : int(np.floor(columns[-1])) + 1]
        rows = contrast_profile(crop.mean(axis=1))
    return columns, rows


def _trim_side(darkness, lines, crossing_lines, last, spacing):
    """Trim lines in place from the last or first end, using darkness within each spacing
    interval to test for support from crossing_lines. Return None.
    """
    margin = max(MIN_TRIM_MARGIN, END_TRIM * spacing)
    radius = _radius(spacing)
    while len(lines) >= MIN_GRID_LINES and crossing_lines:
        start, end = lines[-2:] if last else lines[:2]
        left = int(np.ceil(start + margin))
        right = int(np.floor(end - margin))
        hits = 0
        if left <= right:
            contrast, threshold = _local_contrast(darkness[:, left : right + 1].mean(axis=1))
            for line in crossing_lines:
                low = max(0, int(np.ceil(line - radius)))
                high = min(len(contrast), int(np.floor(line + radius)) + 1)
                hits += int(contrast[low:high].max() >= threshold)
        if hits >= REQUIRED_CROSSINGS * len(crossing_lines):
            break
        lines.pop(-1 if last else 0)


def trimmed_lines(image):
    """Return column and row boundaries of image after trimming unsupported outer intervals."""
    columns, rows = contrast_lines(image)
    if columns and rows:
        spacing = np.median(np.r_[np.diff(columns), np.diff(rows)])
        darkness = _darkness(image)
        for field, axis, crossings in ((darkness, columns, rows), (darkness.T, rows, columns)):
            for last in (True, False):
                _trim_side(field, axis, crossings, last, spacing)
    return columns, rows


def lines_grid(lines):
    """Return grid dimensions implied by lines, or None for fewer than two cells on either axis."""
    columns, rows = lines
    if min(len(columns), len(rows)) < MIN_GRID_LINES:
        return None
    return {"width": len(columns) - 1, "height": len(rows) - 1}
