############################################################################
# Copyright ESIEE Paris (2018)                                             #
#                                                                          #
# Contributor(s) :                                                         #
#   - Giovanni Chierchia                                                   #
#   - Benjamin Perret                                                      #
#                                                                          #
# Distributed under the terms of the CECILL-B License.                     #
#                                                                          #
# The full license is in the file LICENSE, distributed with this software. #
############################################################################

"""Helpers of the tree plots of plot_tree.py: functions shared by all the trees, then the
functions specific to the dendrograms (SciPy) and to the clusters of the partition trees."""

import colorsys
import json
from pathlib import Path

import numpy as np
import higra as hg
from .utils import (_check_booleans, _format_extra_info, _get_colorblind_colors,
                    _get_extra_info)

try:
    import plotly.graph_objects as go
except:
    pass

# ---------------------------------------------------------------------------
# Tree helpers
# ---------------------------------------------------------------------------


def _get_targets(value, name, targets=("internal", "leaves"), if_true=(True, False)):
    """Get whether an option applies to each of the two ``targets``, from the parameter
    ``name`` whose value is a boolean or one of the two targets or ``"all"``.

    ``True`` applies the option to the targets selected by ``if_true``. For example, labels
    are displayed on the internal nodes only for ``show_node_labels=True``, and hovering
    highlights both the region and the subtree for ``highlight=True``.
    """
    if isinstance(value, (bool, np.bool_)):
        return bool(value) and if_true[0], bool(value) and if_true[1]

    valid_targets = (*targets, "all")
    if not isinstance(value, str) or value not in valid_targets:
        raise ValueError(f"{name} must be a boolean or one of {valid_targets}, got {value!r}")

    return value in (targets[0], "all"), value in (targets[1], "all")


def _get_altitudes(tree, altitudes):
    """Get the node altitudes as a float array, the topological height by default."""
    if altitudes is None:
        altitudes = hg.attribute_topological_height(tree)

    altitudes = np.asarray(altitudes, dtype=float).reshape(-1)
    if len(altitudes) != tree.num_vertices():
        raise ValueError(f"Expected {tree.num_vertices()} altitudes, got {len(altitudes)}")
    if not np.all(np.isfinite(altitudes)):
        raise ValueError("altitudes must contain only finite values")
    return altitudes


def _get_node_extra_info(tree, altitudes, extra_info):
    """Get the requested per-node values, as a dictionary mapping a display name to an array."""
    num_nodes = tree.num_vertices()
    criteria = {
        "altitude": lambda: altitudes,
        "num_descendants": lambda: hg.accumulate_and_add_sequential(
            tree,
            np.ones(num_nodes, dtype=np.int64),
            np.ones(tree.num_leaves(), dtype=np.int64),
            hg.Accumulators.sum,
        ) - 1,
        "area": lambda: hg.attribute_area(tree),
        "depth": lambda: hg.attribute_depth(tree),
        "height": lambda: hg.attribute_height(tree, altitudes),
        "dynamics": lambda: hg.attribute_dynamics(tree, altitudes),
    }
    return _get_extra_info(extra_info, criteria, num_nodes)


def _get_hover_texts(node_ids, altitudes, num_leaves, extra_infos, num_collapsed_leaves=None):
    """Get the hover text of the given nodes: identifier, altitude and extra information.

    The altitude of the internal nodes is written once, in the extra information if it
    contains it. ``num_collapsed_leaves`` gives, for each node, the number of leaves of the
    subtree it represents when it is drawn collapsed in a truncated dendrogram, and 0
    otherwise.
    """
    show_altitude = "Altitude" not in extra_infos
    texts = []
    for k, node_id in enumerate(node_ids):
        if node_id < num_leaves:
            lines = [f"Leaf {node_id}"]
        else:
            lines = [f"Node {node_id}"]
            if show_altitude:
                lines.append(f"Altitude: {altitudes[node_id]:.4g}")
            if num_collapsed_leaves is not None and num_collapsed_leaves[k] > 0:
                lines.append(f"Collapsed subtree of {num_collapsed_leaves[k]} leaves")
        if extra_infos:
            lines.append(_format_extra_info(node_id, extra_infos))
        texts.append("<br>".join(lines))
    return np.asarray(texts, dtype=object)


def _check_tree_category(tree, category):
    """Check that ``tree`` belongs to the given :class:`higra.TreeCategory`."""
    if tree.category() != category:
        raise ValueError(f"tree must be a {category.name}, got a {tree.category().name}")


def _get_component_nodes(tree):
    """Get the nodes drawn for a component tree: its internal nodes (the components; the
    leaves of a component tree are the pixels).

    Returns the identifiers of these nodes, in increasing order, and a boolean array telling
    which of them are drawn as leaves, i.e. have no internal node among their children.
    """
    num_leaves, num_nodes = tree.num_leaves(), tree.num_vertices()
    node_ids = np.arange(num_leaves, num_nodes)
    has_internal_child = np.zeros(num_nodes, dtype=bool)
    has_internal_child[tree.parents()[node_ids[:-1]]] = True  # every internal node but the root
    return node_ids, ~has_internal_child[node_ids]


def _get_vertical_layout(tree, altitudes, node_ids, vertical_axis):
    """Get the vertical coordinate of every node of ``tree`` and the graduations of the
    vertical axis, computed on the nodes ``node_ids``.

    With ``vertical_axis="altitude"``, the coordinate is the altitude. With ``"depth"``,
    the root is at the top and each level of depth one unit lower; the axis is graduated
    with the depths. With ``"auto"``, the altitude is used if it varies in the same direction
    along all the branches (max-tree, min-tree), and the depth otherwise (tree of shapes):
    branches going both up and down would cross each other. Returns a dictionary with the coordinates (``coord``), the graduations
    (``tick_values``, ``tick_texts``) and the title of the axis (``title``).
    """
    valid_axes = ("auto", "altitude", "depth")
    if vertical_axis not in valid_axes:
        raise ValueError(f"vertical_axis must be one of {valid_axes}, got {vertical_axis!r}")
    if vertical_axis == "auto":
        drawn = np.asarray(node_ids)[:-1]  # every drawn node but the root
        shift = np.asarray(altitudes)[tree.parents()[drawn]] - np.asarray(altitudes)[drawn]
        vertical_axis = "altitude" if np.all(shift >= 0) or np.all(shift <= 0) else "depth"

    if vertical_axis == "altitude":
        ticks = _get_altitude_ticks(altitudes[node_ids])
        return dict(coord=np.asarray(altitudes, dtype=float), tick_values=ticks,
                    tick_texts=[f"{value:.4g}" for value in ticks], title="Altitude")

    depths = hg.attribute_depth(tree).astype(float)
    max_depth = depths[node_ids].max()
    ticks = _get_altitude_ticks(depths[node_ids])
    ticks = ticks[np.isclose(ticks, np.round(ticks))]  # integer depths only
    if len(ticks) == 0:
        ticks = np.unique(depths[node_ids])
    return dict(coord=max_depth - depths, tick_values=max_depth - ticks,
                tick_texts=[f"{value:g}" for value in ticks], title="Depth")

# ---------------------------------------------------------------------------
# 2D helpers: extra information labels
# ---------------------------------------------------------------------------


_EXTRA_INFO_LABEL_OFFSET = 25  # vertical offset of the labels above their node, in pixels


def _add_extra_info_labels(fig, nodes, show_info, marker_sizes, extra_infos, label_size,
                           with_names, colorblind=False):
    """Add a label with the extra information of the drawn nodes where ``show_info`` is
    ``True``, above the node and on its side of its parent's subtree; the lines contain
    the names of the information only if ``with_names`` is ``True``; otherwise, each line
    is written in the color of its information in the legend."""
    colors = None if with_names else _get_extra_info_colors(extra_infos, colorblind)
    annotations = []
    for node_id, x, y, color, on_left, size, show in zip(
            nodes["id"], nodes["x"], nodes["y"], nodes["color"], nodes["on_left"],
            marker_sizes, show_info):
        if not show:
            continue
        annotations.append(dict(
            x=x,
            y=y,
            xref="x",
            yref="y",
            text=_format_extra_info(node_id, extra_infos, with_names, colors),
            showarrow=True,
            arrowhead=0,
            arrowcolor=color,
            # Annotations are drawn above traces: stop the arrow at the edge of the
            # node marker so that it seems to go behind it.
            standoff=size / 2 + 1,
            ax=-25 if on_left else 25,
            ay=-_EXTRA_INFO_LABEL_OFFSET,
            xanchor="right" if on_left else "left",
            yanchor="bottom",
            align="left",
            font=dict(size=label_size, color="black"),
            bgcolor="white",
            bordercolor=color,
            borderwidth=1,
            borderpad=4,
        ))
    fig.update_layout(annotations=annotations)


_EXTRA_INFO_LEGEND_GAP = 20  # space between the plot area and the legend, in pixels
# Colors of the extra information lines when their names are in the legend: dark enough
# to be read on white
_EXTRA_INFO_COLORS = ("#1f77b4", "#d62728", "#2ca02c", "#9467bd", "#ff7f0e", "#8c564b",
                      "#e377c2", "#17becf", "#7f7f7f", "#bcbd22")


def _get_extra_info_colors(extra_infos, colorblind=False):
    """Get the color of each extra information line, cycling through the palette (the color
    blind palette if ``colorblind`` is ``True``)."""
    if colorblind:
        return _get_colorblind_colors(len(extra_infos))
    return [_EXTRA_INFO_COLORS[i % len(_EXTRA_INFO_COLORS)] for i in range(len(extra_infos))]


def _add_extra_info_legend(fig, extra_infos, label_size, colorblind=False):
    """Add a legend on the right of the figure giving the name of each line of the extra
    information labels, in the same order and with the same color."""
    square_size = round(1.4 * label_size)
    lines = [f"<span style='color:{color};font-size:{square_size}px'>■</span> {name}"
             for name, color in zip(extra_infos, _get_extra_info_colors(extra_infos,
                                                                        colorblind))]
    fig.add_annotation(
        x=1,
        y=1,
        xref="paper",
        yref="paper",
        xshift=_EXTRA_INFO_LEGEND_GAP,
        xanchor="left",
        yanchor="top",
        text="<br>".join(lines),
        showarrow=False,
        align="left",
        font=dict(size=label_size, color="black"),
        bgcolor="white",
        bordercolor="#888888",
        borderwidth=1,
        borderpad=4,
    )


def _get_extra_info_margins(extra_infos, label_size, has_labels, has_legend):
    """Get the margins in pixels to add at the top of the figure for the extra information
    labels (``has_labels``), and on its right for their legend (``has_legend``)."""
    top = right = 0
    if has_labels:
        top = _EXTRA_INFO_LABEL_OFFSET + 1.3 * label_size * len(extra_infos) + 10
    if has_legend:
        num_characters = max(len(str(name)) for name in extra_infos) + 2  # "■ " before name
        right = _EXTRA_INFO_LEGEND_GAP + 0.65 * label_size * num_characters + 10
    return top, right


# ---------------------------------------------------------------------------
# 2D helpers: tree layout
# ---------------------------------------------------------------------------

def _get_tree_layout_2d(tree, node_ids, is_leaf, vertical):
    """Get the 2D position of the nodes ``node_ids`` of ``tree`` (in increasing order, the
    root included), for a tree of any arity.

    The nodes of ``node_ids`` drawn as leaves (``is_leaf``) are spaced regularly along the x
    axis in the order of a depth-first traversal from the root, and every other node is
    centered above (or below) its first and last children. ``vertical`` gives the y
    coordinate of every node of ``tree``.

    Returns a dictionary of arrays with one entry per node, with the same keys as the nodes
    of a SciPy dendrogram (``id``, ``x``, ``y``, ``color``, ``on_left``, ``is_leaf``,
    ``num_collapsed_leaves``), so that the extra information labels work on both.
    """
    num_nodes = tree.num_vertices()
    parents = tree.parents()
    drawn = np.zeros(num_nodes, dtype=bool)
    drawn[node_ids] = True
    leaf = np.zeros(num_nodes, dtype=bool)
    leaf[node_ids] = is_leaf

    # Order of the leaves: depth-first traversal from the root, children in tree order
    x = np.full(num_nodes, np.nan)
    rank = 0
    stack = [tree.root()]
    while stack:
        node = stack.pop()
        if leaf[node]:
            x[node] = 5 + 10 * rank  # same spacing as the SciPy dendrograms
            rank += 1
            continue
        children = [child for child in tree.children(node) if drawn[child]]
        stack.extend(reversed(children))

    # Other nodes: middle of their first and last children (children have lower indices)
    child_min = np.full(num_nodes, np.inf)
    child_max = np.full(num_nodes, -np.inf)
    for node in node_ids:
        if not leaf[node]:
            x[node] = (child_min[node] + child_max[node]) / 2
        if node != tree.root():
            parent = parents[node]
            child_min[parent] = min(child_min[parent], x[node])
            child_max[parent] = max(child_max[parent], x[node])

    node_x = x[node_ids]
    on_left = node_x < x[parents[node_ids]]
    return dict(
        id=np.asarray(node_ids, dtype=np.int64),
        x=node_x,
        y=np.asarray(vertical, dtype=float)[node_ids],
        color=np.full(len(node_ids), "black", dtype=object),
        on_left=on_left,
        is_leaf=np.asarray(is_leaf, dtype=bool),
        num_collapsed_leaves=np.zeros(len(node_ids), dtype=np.int64),
    )


def _add_tree_branches_2d(fig, tree, nodes, line_width, color="black"):
    """Add the branch of every node of ``nodes`` (see :func:`_get_tree_layout_2d`) except
    the root, as a single trace: a vertical segment from the node to the height of its
    parent, then a horizontal segment to the parent."""
    index = {node_id: i for i, node_id in enumerate(nodes["id"])}
    parents = tree.parents()
    xs, ys = [], []
    for i, node_id in enumerate(nodes["id"]):
        if node_id == tree.root():
            continue
        p = index[parents[node_id]]
        xs.extend([nodes["x"][i], nodes["x"][i], nodes["x"][p], None])
        ys.extend([nodes["y"][i], nodes["y"][p], nodes["y"][p], None])

    fig.add_trace(
        go.Scatter(
            x=xs,
            y=ys,
            mode="lines",
            line=dict(color=color, width=line_width),
            hoverinfo="none",
            showlegend=False,
            name="Branches",
        )
    )

# ---------------------------------------------------------------------------
# 3D helpers
# ---------------------------------------------------------------------------


_LEAF_COLOR_3D = "#444444"
_HIGHLIGHT_COLOR_3D = "#e6007e"
# Highlight color of the color blind mode: the color that stays the most distinguishable
# from the cut colors, white, black and gray with the common color vision deficiencies
_COLORBLIND_HIGHLIGHT_COLOR_3D = "#a51e00"
# Background planes: light gray, half transparent. Plotly blends the transparent colors of
# the 3D background planes in its own way (a light gray with alpha 0.6 is drawn white): a
# nearly transparent black gives the light gray
_PLANE_COLOR_3D = "rgba(0, 0, 0, 0.03)"
_FLOOR_COLOR_3D = "rgb(247, 247, 247)"  # same color as the walls, opaque
_GRID_COLOR_3D = "#c8c8c8"  # altitude lines, visible on the light planes
# Approximate size, in pixels, of the largest dimension of the scene in the default view.
# Used to convert the radius of the node markers (in pixels) to scene units.
_SCENE_SIZE_PX = 450


def _get_leaf_layout_3d(image, num_leaves):
    """Get the (x, y) position of the leaves, their RGB color if ``image`` is given (``None``
    otherwise), and the width of the grid of leaves.

    The leaves are the pixels of ``image`` or, without image, are placed on a near-square
    grid.
    """
    if image is None:
        width = int(np.ceil(np.sqrt(num_leaves)))
        height = int(np.ceil(num_leaves / width))
        pixel_colors = None
    else:
        image = np.asarray(image)
        if image.ndim not in (2, 3) or (image.ndim == 3 and image.shape[2] not in (3, 4)):
            raise ValueError(
                "image must have shape (height, width), (height, width, 3), "
                "or (height, width, 4)")
        height, width = image.shape[:2]
        if height * width != num_leaves:
            raise ValueError(
                f"The image contains {height * width} pixels, but the tree has {num_leaves} "
                "leaves. The leaves must be the pixels of the image.")
        pixel_colors = _get_pixel_colors(image)

    leaf_ids = np.arange(num_leaves)
    leaf_xy = np.stack([leaf_ids % width, height - 1 - leaf_ids // width], axis=1)
    return leaf_xy.astype(float), pixel_colors, width


def _get_pixel_colors(image):
    """Get the colors of the pixels of an image as an (N, 3) uint8 RGB array. A grayscale
    image is stretched to the full [0, 255] range."""
    if image.ndim == 2:
        gray = image.astype(float).ravel()
        span = gray.max() - gray.min()
        gray = (gray - gray.min()) / span if span > 0 else np.zeros_like(gray)
        return np.repeat(np.round(gray * 255).astype(np.uint8)[:, None], 3, axis=1)

    rgb = image[..., :3].astype(float)
    if np.issubdtype(image.dtype, np.integer):
        rgb = rgb / np.iinfo(image.dtype).max
    return np.round(np.clip(rgb, 0.0, 1.0) * 255).astype(np.uint8).reshape(-1, 3)


def _get_node_xy_3d(tree, leaf_xy, node_placement):
    """Get the (x, y) position of every node of a 3D tree.

    The leaves keep their position ``leaf_xy``. The internal nodes are placed at the
    centroid of their descendant leaves (``"centroid"``) or at the mean of the positions of
    their children (``"midpoint"``).
    """
    valid_placements = ("centroid", "midpoint")
    if node_placement not in valid_placements:
        raise ValueError(
            f"node_placement must be one of {valid_placements}, got {node_placement!r}")

    if node_placement == "centroid":
        areas = hg.accumulate_sequential(tree, np.ones(tree.num_leaves()), hg.Accumulators.sum)
        return hg.accumulate_sequential(tree, leaf_xy, hg.Accumulators.sum) / areas[:, None]

    # Mean of the children computed as (1 / number of children) * (sum of the children).
    # Accumulators.mean is not used: its result is wrong once the children of the tree
    # have been computed (its internal counter is not reset between nodes).
    num_children = tree.num_children(np.arange(tree.num_vertices())).astype(float)
    inverse_num_children = 1.0 / np.maximum(num_children, 1.0)
    return hg.accumulate_and_multiply_sequential(
        tree,
        np.repeat(inverse_num_children[:, None], 2, axis=1),
        leaf_xy,
        hg.Accumulators.sum,
    )


def _get_node_positions_3d(tree, leaf_xy, altitudes, z_scale, node_placement):
    """Get the (x, y, z) position of every node of a 3D tree.

    The nodes are placed in the (x, y) plane by :func:`_get_node_xy_3d`, at the height
    given by ``altitudes`` (or any vertical coordinate, see :func:`_get_vertical_layout`)
    times ``z_scale``; the leaves are one unit below the lowest internal node.
    """
    num_leaves = tree.num_leaves()
    positions = np.zeros((tree.num_vertices(), 3), dtype=float)
    positions[:, :2] = _get_node_xy_3d(tree, leaf_xy, node_placement)
    positions[:, 2] = altitudes * z_scale
    positions[:num_leaves, 2] = positions[num_leaves:, 2].min() - 1.0
    return positions


def _get_altitude_ticks(altitudes, max_ticks=8):
    """Get round altitude values spanning ``altitudes``, at most ``max_ticks`` of them."""
    low, high = float(np.min(altitudes)), float(np.max(altitudes))
    if high <= low:
        return np.asarray([low])
    raw_step = (high - low) / max_ticks
    magnitude = 10 ** np.floor(np.log10(raw_step))
    step = next(factor * magnitude for factor in (1, 2, 2.5, 5, 10)
                if factor * magnitude >= raw_step)
    ticks = np.arange(np.ceil(low / step) * step, high + step * 1e-9, step)
    return np.round(ticks, 10)


def _get_node_colors_3d(leaves, show_labels):
    """Get the fill and outline colors of the node markers, without clusters: white when the
    marker displays a label, dark gray for the other leaves and white for the other
    internal nodes."""
    fill_colors = np.where(leaves & ~show_labels, _LEAF_COLOR_3D, "white").astype(object)
    line_colors = np.where(leaves, _LEAF_COLOR_3D, "black").astype(object)
    return fill_colors, line_colors


def _get_marker_radii_3d(positions, marker_sizes):
    """Get the radius in scene units of markers of the given diameters (in pixels), in the
    default view."""
    extent = np.max(np.ptp(positions, axis=0) + [1, 1, 0])
    return marker_sizes / 2 * extent / _SCENE_SIZE_PX


def _get_branch_paths_3d(tree, positions, marker_sizes, straight=False):
    """Get the branch of every node except the root, as an array of shape (n - 1, 3, 3):
    start, elbow and end points of a vertical segment to the height of the parent (up, or
    down when the parent is lower) followed by a horizontal segment to the parent. If
    ``straight`` is ``True``, the branch is a straight segment from the node to its parent
    (its middle point taking the place of the elbow).

    The branches start and end at the edge of the node markers rather than at their center:
    the markers are flat disks facing the camera, and a branch reaching their center would
    be drawn in front of them when it comes towards the camera. Branches shorter than the
    space between two markers are replaced by NaN.
    """
    children = np.arange(tree.num_vertices() - 1)  # every node except the root
    parents = tree.parents()[children]
    child_xyz = positions[children]
    parent_xyz = positions[parents]

    gaps = _get_marker_radii_3d(positions, marker_sizes)
    if straight:
        segment = parent_xyz - child_xyz
        length = np.linalg.norm(segment, axis=1)
        unit = segment / np.maximum(length, 1e-12)[:, None]
        start = child_xyz + unit * gaps[children][:, None]
        end = parent_xyz - unit * gaps[parents][:, None]
        paths = np.stack([start, (start + end) / 2, end], axis=1)
        paths[length <= gaps[children] + gaps[parents]] = np.nan
        return paths

    start_length = gaps[children]
    vertical_shift = parent_xyz[:, 2] - child_xyz[:, 2]
    vertical_length = np.abs(vertical_shift)
    vertical_direction = np.where(vertical_shift < 0, -1.0, 1.0)
    horizontal = parent_xyz[:, :2] - child_xyz[:, :2]
    horizontal_length = np.linalg.norm(horizontal, axis=1)
    end_length = vertical_length + horizontal_length - gaps[parents]
    direction = horizontal / np.maximum(horizontal_length, 1e-12)[:, None]

    def point_at(length):
        """Point at a given length along the branch, measured from the child."""
        vertical_part = np.minimum(length, vertical_length)
        horizontal_part = np.maximum(length - vertical_length, 0)
        xyz = child_xyz.copy()
        xyz[:, :2] += direction * horizontal_part[:, None]
        xyz[:, 2] += vertical_direction * vertical_part
        return xyz

    elbow_length = np.clip(vertical_length, start_length, end_length)
    paths = np.stack([point_at(start_length), point_at(elbow_length), point_at(end_length)],
                     axis=1)
    paths[end_length <= start_length] = np.nan
    return paths


def _add_plane_3d(fig, leaf_positions, plane_z, pixel_colors=None):
    """Add the plane under the leaves at height ``plane_z``, visible from above and from
    below: the image, as one colored square per pixel centered on the leaves, if
    ``pixel_colors`` is given; otherwise a light floor covering the grid of leaves."""
    if pixel_colors is None:
        (x_min, y_min) = leaf_positions[:, :2].min(axis=0) - 0.5
        (x_max, y_max) = leaf_positions[:, :2].max(axis=0) + 0.5
        fig.add_trace(
            go.Mesh3d(
                x=[x_min, x_max, x_max, x_min],
                y=[y_min, y_min, y_max, y_max],
                z=[plane_z] * 4,
                i=[0, 0],
                j=[1, 2],
                k=[2, 3],
                color=_FLOOR_COLOR_3D,
                flatshading=True,
                lighting=dict(ambient=1, diffuse=0, specular=0, fresnel=0),
                hoverinfo="none",
                showlegend=False,
                name="Floor",
            )
        )
        return

    corners = np.array([[-.5, -.5], [.5, -.5], [.5, .5], [-.5, .5]])
    vertices = (leaf_positions[:, None, :2] + corners[None]).reshape(-1, 2)
    first = 4 * np.arange(len(leaf_positions))[:, None]
    triangles = np.concatenate([first + [0, 1, 2], first + [0, 2, 3]], axis=0)
    fig.add_trace(
        go.Mesh3d(
            x=vertices[:, 0],
            y=vertices[:, 1],
            z=np.full(len(vertices), plane_z),
            i=triangles[:, 0],
            j=triangles[:, 1],
            k=triangles[:, 2],
            facecolor=np.concatenate([pixel_colors, pixel_colors], axis=0),
            flatshading=True,
            hoverinfo="none",
            showlegend=False,
            name="Image",
        )
    )


def _add_branches_3d(fig, branch_paths, line_width, color="rgba(60, 60, 60, 0.8)",
                     name="Branches"):
    """Add the branches computed by :func:`_get_branch_paths_3d` as a single trace."""
    gap = np.full((len(branch_paths), 1, 3), np.nan)  # interrupts the line between branches
    path = np.concatenate([branch_paths, gap], axis=1).reshape(-1, 3)

    fig.add_trace(
        go.Scatter3d(
            x=path[:, 0],
            y=path[:, 1],
            z=path[:, 2],
            mode="lines",
            line=dict(color=color, width=line_width),
            hoverinfo="none",
            showlegend=False,
            name=name,
        )
    )


def _update_layout_3d(fig, *, title, tick_values, tick_texts, show_walls,
                      axis_title="Altitude"):
    """Set the title and the scene of a 3D tree figure: image axes, vertical axis graduated
    at the heights ``tick_values`` (in scene units) with the labels ``tick_texts``, and
    background walls if ``show_walls`` is ``True``."""
    # The walls are the background planes perpendicular to the x and y axes. The background
    # plane perpendicular to the z axis is not used as floor: Plotly draws it on the side
    # opposite to the camera, above the tree when it is seen from below.
    wall = dict(showgrid=False, zeroline=False, showbackground=show_walls,
                backgroundcolor=_PLANE_COLOR_3D)
    fig.update_layout(
        title=title,
        scene=dict(
            xaxis=dict(title="Image X", **wall),
            yaxis=dict(title="Image Y", **wall),
            zaxis=dict(title=axis_title, visible=show_walls, zeroline=False, showgrid=True,
                       gridcolor=_GRID_COLOR_3D, showbackground=False,
                       tickvals=tick_values, ticktext=tick_texts),
            aspectmode="data",
            camera=dict(eye=dict(x=1.5, y=1.5, z=1.2)),
        ),
        margin=dict(l=0, r=0, t=50 if title else 0, b=0),
    )


_HIGHLIGHT_SCRIPT_FILE_3D = Path(__file__).with_name("plot_tree_highlight.js")


def _add_highlight_3d(fig, tree, grid_width, image_z, line_width, branch_paths, node_traces,
                      *, highlight_region, highlight_subtree, colorblind=False):
    """Add the (initially empty) traces that highlight the hovered node, and return the
    JavaScript code that fills them when a node is hovered.

    ``branch_paths`` are the branches computed by :func:`_get_branch_paths_3d` (NaN for
    the branches that are not drawn), and ``node_traces`` lists, for each trace of nodes of
    ``fig``, its index, the identifiers of its nodes and their fill colors.
    """
    color = _COLORBLIND_HIGHLIGHT_COLOR_3D if colorblind else _HIGHLIGHT_COLOR_3D
    num_leaves = tree.num_leaves()
    data = dict(
        parents=tree.parents().tolist(),
        numLeaves=num_leaves,
        width=int(grid_width),
        imageZ=float(image_z) + 0.02,  # between the image and the leaves
        color=color,
        nodeTraces=[dict(trace=trace, ids=ids.tolist(),
                         # a single color when all the nodes of the trace have the same
                         colors=colors[0] if np.all(colors == colors[0]) else list(colors))
                    for trace, ids, colors in node_traces],
        regionTrace=-1,
        subtreeTrace=-1,
        branches=None,
    )

    for name, enabled in (("Highlighted region", highlight_region),
                          ("Highlighted subtree", highlight_subtree)):
        if not enabled:
            continue
        data["regionTrace" if name == "Highlighted region" else "subtreeTrace"] = len(fig.data)
        fig.add_trace(
            go.Scatter3d(
                x=[np.nan], y=[np.nan], z=[np.nan],  # created empty, it would be drawn in white
                mode="lines",
                line=dict(color=color, width=line_width + 2),
                hoverinfo="none",
                showlegend=False,
                name=name,
            )
        )

    if highlight_subtree:
        path = np.round(branch_paths, 6).reshape(-1)
        data["branches"] = [None if np.isnan(value) else float(value) for value in path]

    # The comments at the head of the file mention the placeholders: they are left out
    script = _HIGHLIGHT_SCRIPT_FILE_3D.read_text(encoding="utf-8")
    script = script[script.index("(function"):].replace("__DATA__", json.dumps(data))
    fig.update_layout(meta=dict(highlight_script=script))
    return script


# ---------------------------------------------------------------------------
# 2D helpers: partition tree dendrogram (SciPy)
# ---------------------------------------------------------------------------

def _order_linkage_matrix(linkage_matrix, child_ordering):
    """Order linkage children according to the selected left-to-right criterion."""
    valid_criteria = ("default", "smallest_label", "largest_label", "smallest_subtree",
                      "largest_subtree", "smallest_altitude", "largest_altitude")
    if child_ordering not in valid_criteria:
        raise ValueError(f"child_ordering must be one of {valid_criteria}, got {child_ordering!r}")
    if child_ordering == "default":
        return linkage_matrix

    num_leaves = linkage_matrix.shape[0] + 1
    min_leaf = np.zeros(2 * num_leaves - 1, dtype=np.int64)
    max_leaf = np.zeros(2 * num_leaves - 1, dtype=np.int64)
    min_leaf[:num_leaves] = np.arange(num_leaves)
    max_leaf[:num_leaves] = np.arange(num_leaves)
    subtree_size = np.ones(2 * num_leaves - 1, dtype=np.int64)
    subtree_altitude = np.zeros(2 * num_leaves - 1, dtype=linkage_matrix.dtype)
    ordered_linkage = linkage_matrix.copy()

    for i, row in enumerate(ordered_linkage):
        left, right = int(row[0]), int(row[1])
        if child_ordering == "smallest_label":
            left_key, right_key = min_leaf[left], min_leaf[right]
        elif child_ordering == "largest_label":
            left_key, right_key = -max_leaf[left], -max_leaf[right]
        elif child_ordering in ("smallest_subtree", "largest_subtree"):
            left_key = (subtree_size[left], min_leaf[left])
            right_key = (subtree_size[right], min_leaf[right])
            if child_ordering == "largest_subtree":
                left_key, right_key = (-left_key[0], left_key[1]), (-right_key[0], right_key[1])
        else:
            left_key = (subtree_altitude[left], min_leaf[left])
            right_key = (subtree_altitude[right], min_leaf[right])
            if child_ordering == "largest_altitude":
                left_key = (-left_key[0], left_key[1])
                right_key = (-right_key[0], right_key[1])
        if right_key < left_key:
            row[0], row[1] = right, left
            left, right = right, left

        node_id = num_leaves + i
        min_leaf[node_id] = min(min_leaf[left], min_leaf[right])
        max_leaf[node_id] = max(max_leaf[left], max_leaf[right])
        subtree_size[node_id] = subtree_size[left] + subtree_size[right]
        subtree_altitude[node_id] = row[2]

    return ordered_linkage


def _get_color_threshold(linkage_matrix, n_clusters):
    """Get the dendrogram altitude threshold for the requested cluster count."""
    if n_clusters > 1:
        sorted_altitudes = np.sort(linkage_matrix[:, 2])
        idx = min(n_clusters - 1, len(sorted_altitudes))
        return sorted_altitudes[-idx]
    return 0


def _get_cluster_color_map(dendrogram_data, colorblind=False):
    """Map SciPy cluster color codes to Plotly colors (of the color blind palette if
    ``colorblind`` is ``True``)."""
    unique_clusters = sorted(
        {color for color in dendrogram_data["color_list"] if color != "k"},
        key=lambda color: int(color[1:]))
    n_colors = len(unique_clusters)
    if colorblind:
        colors = _get_colorblind_colors(n_colors)
    else:
        colors = [f"hsl({int(i * 360 / n_colors)}, 70%, 50%)" for i in range(n_colors)]
    color_map = dict(zip(unique_clusters, colors))
    color_map["k"] = "black"
    return color_map


def _get_dendrogram_nodes(linkage_matrix, dendrogram_data, color_map):
    """Get the nodes drawn in a dendrogram, as a dictionary of arrays with one entry per node.

    The drawn nodes are the leaves of the dendrogram (the leaves of the tree or, when it is
    truncated, the collapsed subtrees), then the internal nodes above the truncation, i.e.
    whose two children are drawn. Each node gets its position, the color of its branch, its
    side relative to its sibling and its number of collapsed leaves (0 if not collapsed).
    """
    num_leaves = len(linkage_matrix) + 1

    def point_key(x, y):
        return round(float(x), 6), round(float(y), 6)

    # A segment of SciPy is drawn as [left foot, left top, right top, right foot]: its top
    # center is the node and its feet are the children.
    node_color = {}
    foot_color = {}
    for x, y, color_key in zip(dendrogram_data["icoord"], dendrogram_data["dcoord"],
                               dendrogram_data["color_list"]):
        color = color_map.get(color_key, "black")
        node_color[point_key((x[1] + x[2]) / 2, y[1])] = color
        foot_color[point_key(x[0], y[0])] = color
        foot_color[point_key(x[3], y[3])] = color

    node_x = {leaf: 5 + 10 * rank for rank, leaf in enumerate(dendrogram_data["leaves"])}
    node_ids = list(dendrogram_data["leaves"])
    ys = [0.0] * len(node_ids)
    colors = [foot_color.get(point_key(node_x[leaf], 0), "black") for leaf in node_ids]
    num_collapsed_leaves = [0 if leaf < num_leaves else int(linkage_matrix[leaf - num_leaves, 3])
                            for leaf in node_ids]

    for i, (left, right, altitude, _) in enumerate(linkage_matrix):
        left, right = int(left), int(right)
        if left not in node_x or right not in node_x:
            continue
        node_id = num_leaves + i
        node_x[node_id] = (node_x[left] + node_x[right]) / 2
        node_ids.append(node_id)
        ys.append(altitude)
        colors.append(node_color.get(point_key(node_x[node_id], altitude), "black"))
        num_collapsed_leaves.append(0)

    on_left = np.zeros(2 * num_leaves - 1, dtype=bool)
    on_left[linkage_matrix[:, 0].astype(int)] = True
    node_ids = np.asarray(node_ids, dtype=np.int64)
    is_leaf = np.zeros(len(node_ids), dtype=bool)
    is_leaf[:len(dendrogram_data["leaves"])] = True
    return dict(
        id=node_ids,
        x=np.asarray([node_x[node_id] for node_id in node_ids], dtype=float),
        y=np.asarray(ys, dtype=float),
        color=np.asarray(colors, dtype=object),
        on_left=on_left[node_ids],
        is_leaf=is_leaf,
        num_collapsed_leaves=np.asarray(num_collapsed_leaves, dtype=np.int64),
    )


def _get_altitude_layout(altitudes, num_leaves):
    """Get the internal altitude bounds and y-axis padding."""
    internal_altitudes = altitudes[num_leaves:]
    internal_min_alt = float(np.min(internal_altitudes))
    internal_max_alt = float(np.max(internal_altitudes))
    altitude_span = internal_max_alt - internal_min_alt
    pad = altitude_span * 0.1 if altitude_span > 0 else 1.0
    return internal_min_alt, internal_max_alt, pad


def _add_dendrogram_branches(fig, dendrogram_data, color_map, line_width):
    """Add the dendrogram segments computed by SciPy, as one trace per color."""
    paths = {}
    for x, y, color_key in zip(dendrogram_data["icoord"], dendrogram_data["dcoord"],
                               dendrogram_data["color_list"]):
        xs, ys = paths.setdefault(color_map.get(color_key, "black"), ([], []))
        xs.extend([*x, None])
        ys.extend([*y, None])

    for color, (xs, ys) in paths.items():
        fig.add_trace(
            go.Scatter(
                x=xs,
                y=ys,
                mode="lines",
                line=dict(color=color, width=line_width),
                hoverinfo="none",
                showlegend=False,
            )
        )


# ---------------------------------------------------------------------------
# 3D helpers: partition tree clusters
# ---------------------------------------------------------------------------

def _get_clusters_3d(tree, altitudes, n_clusters, collapse_clusters):
    """Cut ``tree`` horizontally into ``n_clusters`` clusters, or the closest possible
    number when several merges have the same altitude.

    Returns ``None`` if ``n_clusters`` is lower than 2, otherwise a dictionary with the
    roots of the clusters (sorted), the cluster of every node (-1 above the cut) and a mask
    of the nodes above the cut (the cluster roots are not above the cut).
    """
    if (isinstance(n_clusters, (bool, np.bool_))
            or not isinstance(n_clusters, (int, np.integer)) or n_clusters < 0):
        raise ValueError(f"n_clusters must be a non-negative integer, got {n_clusters!r}")
    _check_booleans(collapse_clusters=collapse_clusters)
    if n_clusters < 2:
        if collapse_clusters:
            raise ValueError("collapse_clusters=True requires n_clusters > 1")
        return None

    num_leaves = tree.num_leaves()
    cut = hg.HorizontalCutExplorer(tree, altitudes).horizontal_cut_from_num_regions(
        min(int(n_clusters), num_leaves))
    roots = np.sort(cut.nodes())
    node_clusters = np.full(tree.num_vertices(), -1)
    node_clusters[roots] = np.arange(len(roots))
    node_clusters = hg.propagate_sequential(tree, node_clusters, node_clusters < 0)
    above_cut = node_clusters < 0
    return dict(roots=roots, node_clusters=node_clusters, above_cut=above_cut)


# Colors of the branches below and above the cut, in the normal and color blind modes
_CUT_COLORS_3D = {False: ("#1f77b4", "#ff7f0e"), True: ("#0072B2", "#E69F00")}


def _get_cluster_colors_3d(clusters, pixel_colors, colorblind=False):
    """Get the RGB color of each cluster as a (k, 3) uint8 array: the mean color of its
    pixels, or distinct colors without image (of the color blind palette if ``colorblind``
    is ``True``)."""
    num_clusters = len(clusters["roots"])
    if pixel_colors is None and colorblind:
        return np.asarray([[int(color[i:i + 2], 16) for i in (1, 3, 5)]
                           for color in _get_colorblind_colors(num_clusters)], dtype=np.uint8)
    if pixel_colors is None:
        hues = (np.arange(num_clusters) * 0.618034) % 1.0
        return np.asarray([np.round(np.asarray(colorsys.hsv_to_rgb(hue, 0.75, 0.9)) * 255)
                           for hue in hues], dtype=np.uint8)
    leaf_clusters = clusters["node_clusters"][:len(pixel_colors)]
    sums = np.zeros((num_clusters, 3))
    np.add.at(sums, leaf_clusters, pixel_colors.astype(float))
    counts = np.bincount(leaf_clusters, minlength=num_clusters)[:, None]
    return np.round(sums / counts).astype(np.uint8)


def _get_cluster_marker_sizes(clusters, num_leaves, node_size, collapse_clusters):
    """Get the diameter of the markers of the cluster roots: larger than the other nodes
    and, when the clusters are collapsed, growing with the area of the cluster."""
    if not collapse_clusters:
        return np.full(len(clusters["roots"]), 1.6 * node_size)
    areas = np.bincount(clusters["node_clusters"][:num_leaves],
                        minlength=len(clusters["roots"]))
    return node_size * (1 + 1.5 * np.sqrt(areas / num_leaves))


def _get_collapsed_node_xy_3d(tree, node_xy, leaf_xy, clusters, node_placement):
    """Get the (x, y) position of the nodes when the clusters are collapsed, from their
    positions ``node_xy`` in the whole tree.

    Each cluster node is placed on the pixel of its region closest to the centroid of the
    region: the centroid itself can be outside a non-convex region (for example in the
    hollow of a U-shaped region), above another cluster, while this pixel is always in the
    region. The nodes above the cut are then placed with ``node_placement`` from the
    positions of their children, the cluster nodes being the leaves; for ``"centroid"``, the
    children are weighted by their area (number of pixels).
    """
    node_xy = node_xy.copy()

    # Cluster nodes: sort the leaves by cluster then by distance to the centroid of their
    # cluster; the first leaf of each cluster is the closest to its centroid
    num_clusters = len(clusters["roots"])
    leaf_clusters = clusters["node_clusters"][:len(leaf_xy)]
    counts = np.bincount(leaf_clusters, minlength=num_clusters)
    centroids = np.stack([np.bincount(leaf_clusters, leaf_xy[:, axis], num_clusters)
                          for axis in range(2)], axis=1) / counts[:, None]
    distances = np.sum((leaf_xy - centroids[leaf_clusters]) ** 2, axis=1)
    order = np.lexsort((distances, leaf_clusters))
    first = np.searchsorted(leaf_clusters[order], np.arange(num_clusters))
    node_xy[clusters["roots"]] = leaf_xy[order[first]]

    # Nodes above the cut
    areas = hg.attribute_area(tree)
    # Increasing indices: the children of a node are placed before it
    for node in np.flatnonzero(clusters["above_cut"]):
        children = np.asarray(tree.children(node))
        weights = areas[children] if node_placement == "centroid" else np.ones(len(children))
        node_xy[node] = weights @ node_xy[children] / np.sum(weights)
    return node_xy


def _get_css_color(rgb):
    """Get the CSS string of an RGB color."""
    return f"rgb({int(rgb[0])}, {int(rgb[1])}, {int(rgb[2])})"


def _add_region_contours_3d(fig, leaf_clusters, width, image_z):
    """Add the contours of the clusters on the image: a black segment between every two
    neighbor pixels of different clusters."""
    labels = leaf_clusters.reshape(-1, width)
    height = labels.shape[0]
    rows, columns = np.nonzero(labels[:, :-1] != labels[:, 1:])
    x, y = columns + 0.5, height - 1 - rows
    vertical = np.stack([np.stack([x, y - 0.5], axis=1), np.stack([x, y + 0.5], axis=1)],
                        axis=1)
    rows, columns = np.nonzero(labels[:-1, :] != labels[1:, :])
    x, y = columns, height - 1.5 - rows
    horizontal = np.stack([np.stack([x - 0.5, y], axis=1), np.stack([x + 0.5, y], axis=1)],
                          axis=1)
    segments = np.concatenate([vertical, horizontal]).astype(float)
    if len(segments) == 0:
        return
    path = np.concatenate([segments, np.full((len(segments), 1, 2), np.nan)], axis=1)
    path = path.reshape(-1, 2)

    fig.add_trace(
        go.Scatter3d(
            x=path[:, 0],
            y=path[:, 1],
            z=np.full(len(path), image_z + 0.01),
            mode="lines",
            line=dict(color="black", width=2),
            hoverinfo="none",
            showlegend=False,
            name="Cluster contours",
        )
    )
