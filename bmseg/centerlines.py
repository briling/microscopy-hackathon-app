"""Conservative skeleton graph pruning and bounded physical-coordinate smoothing."""

from dataclasses import dataclass

import numpy as np
from scipy.ndimage import gaussian_filter1d
from skimage.morphology import skeletonize


@dataclass(frozen=True)
class CenterlineParameters:
    terminal_spur_max_length_nm: float = 0.0
    centerline_smoothing_scale_nm: float = 0.0
    centerline_max_displacement_nm: float = 0.0


def skeleton_graph(skeleton):
    """8-connected graph without diagonal shortcuts beside orthogonal edges."""
    graph = {tuple(p): set() for p in np.argwhere(skeleton)}
    for (y, x), neighbors in graph.items():
        for dy, dx in ((0, 1), (1, 0), (1, 1), (1, -1)):
            q = (y + dy, x + dx)
            if q not in graph:
                continue
            if dy and dx and ((y + dy, x) in graph or (y, x + dx) in graph):
                continue
            neighbors.add(q)
            graph[q].add((y, x))
    return graph


def graph_paths(graph):
    """Partition edges into ordered branches and closed loops, counting each once."""
    visited = set()
    paths = []
    starts = sorted(p for p in graph if len(graph[p]) != 2)
    # Degree-two nodes also seed any loops not visited from a branch endpoint.
    for start in starts + sorted(p for p in graph if len(graph[p]) == 2):
        for neighbor in sorted(graph[start]):
            edge = frozenset((start, neighbor))
            if edge in visited:
                continue
            visited.add(edge)
            path = [start, neighbor]
            previous, current = start, neighbor
            while len(graph[current]) == 2 and current != start:
                following = next(p for p in graph[current] if p != previous)
                edge = frozenset((current, following))
                if edge in visited:
                    break
                visited.add(edge)
                path.append(following)
                previous, current = current, following
            paths.append(np.asarray(path))
    return paths


def smooth_path(physical, scale_nm, max_displacement_nm, step_nm):
    """Uniform-arc Gaussian smoothing; fixed open ends and periodic closed loops.

    Return coordinates at the original graph nodes, keeping shared junctions
    identical. The bound is measured relative to the original path, not pixels.
    """
    if len(physical) < 3 or scale_nm <= 0 or max_displacement_nm <= 0:
        return physical.copy()
    arc = np.r_[0.0, np.cumsum(np.linalg.norm(np.diff(physical, axis=0), axis=1))]
    count = max(3, int(np.ceil(arc[-1] / step_nm)) + 1)
    uniform = np.linspace(0, arc[-1], count)
    points = np.column_stack([np.interp(uniform, arc, physical[:, j]) for j in (0, 1)])
    closed = np.array_equal(physical[0], physical[-1])
    # Do not let a large smoothing setting collapse a small closed loop.
    if closed:
        scale_nm = min(scale_nm, arc[-1] / (2 * np.pi))
    if closed:
        smoothed = gaussian_filter1d(
            points[:-1], scale_nm / (uniform[1] - uniform[0]), axis=0, mode="wrap"
        )
        smoothed = np.vstack([smoothed, smoothed[0]])
    else:
        smoothed = gaussian_filter1d(
            points, scale_nm / (uniform[1] - uniform[0]), axis=0, mode="nearest"
        )
        # Pin endpoints without introducing an abrupt final-segment correction.
        t = (uniform / arc[-1])[:, None]
        smoothed -= (1 - t) * (smoothed[0] - points[0]) + t * (
            smoothed[-1] - points[-1]
        )
    displacement = smoothed - points
    largest = np.linalg.norm(displacement, axis=1).max()
    if largest > max_displacement_nm:
        displacement *= max_displacement_nm / largest
    result = (
        np.column_stack([np.interp(arc, uniform, displacement[:, j]) for j in (0, 1)])
        + physical
    )
    if not closed:
        result[[0, -1]] = physical[[0, -1]]
    return result


@dataclass
class Centerlines:
    original: np.ndarray
    skeleton: np.ndarray
    graph: dict
    paths: list
    physical_paths: list
    coordinates: dict


def prepare_centerlines(
    mask,
    *,
    pixel_width_nm,
    pixel_height_nm,
    parameters=None,
    boundary_margin_nm=0.0,
):
    """Prune terminal spurs only; never join gaps or remove isolated fragments.

    Pruning is one simultaneous pass on the original graph, not recursive
    endpoint erosion. Endpoints near the frame are protected. A final branch
    at every junction is retained so pruning cannot erase a complete component.
    """
    parameters = parameters or CenterlineParameters()
    original = skeletonize(np.array(mask, dtype=bool, copy=True))
    skeleton = original.copy()
    graph = skeleton_graph(skeleton)
    sizes = np.array([pixel_height_nm, pixel_width_nm])
    candidates = []
    for path in graph_paths(graph):
        if len(graph[tuple(path[-1])]) == 1:
            path = path[::-1]
        endpoint, junction = tuple(path[0]), tuple(path[-1])
        if len(graph[endpoint]) != 1 or len(graph[junction]) <= 2:
            continue
        edge_distance = np.min(
            np.r_[path[0] * sizes, (np.array(skeleton.shape) - 1 - path[0]) * sizes]
        )
        length = np.linalg.norm(np.diff(path * sizes, axis=0), axis=1).sum()
        if (
            edge_distance > boundary_margin_nm
            and length <= parameters.terminal_spur_max_length_nm
        ):
            candidates.append((length, path))
    removed = set()
    for _, path in sorted(candidates, key=lambda item: item[0]):
        junction = tuple(path[-1])
        if len(graph[junction] - removed) <= 1:
            continue
        removed.update(map(tuple, path[:-1]))
    if removed:
        skeleton[tuple(np.array(sorted(removed)).T)] = False
    graph = skeleton_graph(skeleton)
    paths = graph_paths(graph)
    coordinates = {p: np.array(p) * sizes for p in graph}
    physical_paths = []
    for path in paths:
        physical = smooth_path(
            path * sizes,
            parameters.centerline_smoothing_scale_nm,
            parameters.centerline_max_displacement_nm,
            sizes.min(),
        )
        # Only isolated loops may move their repeated start node. Junctions stay fixed.
        if np.array_equal(path[0], path[-1]) and len(graph[tuple(path[0])]) != 2:
            physical[0] = physical[-1] = path[0] * sizes
        physical = np.clip(physical, 0, (np.array(skeleton.shape) - 1) * sizes)
        for p, position in zip(path, physical, strict=True):
            coordinates[tuple(p)] = position
        physical_paths.append(physical)
    return Centerlines(original, skeleton, graph, paths, physical_paths, coordinates)
