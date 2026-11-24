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

import higra as hg
import numpy as np
from .utils import (_add_nodes, _check_booleans, _check_positive_numbers,
                    _format_extra_info, _get_colorblind_colors, _get_extra_info,
                    _get_marker_sizes, higra_graph_to_networkx)

try:
    import plotly.graph_objects as go
    __plotly_available = True
except:
    __plotly_available = False

try:
    import networkx as nx
    __networkx_available = True
except:
    __networkx_available = False


def plot_graph(graph, *, vertex_positions=None, title=None, show_fig=True,
               show_vertex_labels=True, vertex_labels=None, extra_info=None, line_width=1.0,
               node_size=20.0, label_size=10.0, edge_weights=None, show_edge_weights=False,
               show_connected_components=False, vertex_classes=None, seed=None,
               colorblind=False):
    """Plot a graph interactively using Plotly.

    Let :math:`G = (V, E)` be the input graph, with :math:`|V| = n` vertices and
    :math:`|E| = m` edges. Each vertex :math:`v \\in V` is drawn at a position

    .. math::

        p(v) = (p_0(v), p_1(v)) \\in \\mathbb{R}^2

    given by ``vertex_positions``. If ``vertex_positions`` is not provided, the
    positions are computed with the Fruchterman-Reingold force-directed
    algorithm of :func:`networkx.spring_layout`, made reproducible by ``seed``:
    each connected component is laid out separately, then the components are
    packed in rows, from the largest to the smallest, so that they stay close to
    each other.

    Each vertex is drawn as a marker containing its label (its index, or its
    value in ``vertex_labels``); the marker is enlarged when needed to contain
    the label. Each edge :math:`e = (u, v) \\in E` is drawn as a segment. When
    ``edge_weights`` :math:`W` are given, the width of each edge grows linearly
    with its weight, from ``line_width`` :math:`l` for the smallest weight to
    :math:`3l` for the largest one:

    .. math::

        w(e) = l \\left(1 + 2 \\cdot \\frac{W(e) - \\min(W)}{\\max(W) - \\min(W)}\\right)

    The widths are rounded to a quarter of a pixel.

    The vertices can be colored by class: each class receives a distinct color,
    used for its vertices and for the edges joining two of its vertices; the
    edges joining two classes stay black. The classes are given by
    ``vertex_classes`` (for instance the regions of a segmentation or the
    clusters of a clustering), or are the connected components of the graph
    when ``show_connected_components`` is enabled.

    Hovering a vertex shows its index, its label, its class and the values
    requested with ``extra_info``. Hovering the middle of an edge shows its index, its
    extremities and its weight.

    Complexity

    The runtime complexity is :math:`\\mathcal{O}(n^2)` per layout iteration
    when ``vertex_positions`` is ``None``, plus :math:`\\mathcal{O}(n + m)` for
    the drawing and, if requested, the connected components. With supplied
    positions, the runtime complexity is :math:`\\mathcal{O}(n + m)`.

    Example
    =======

    The examples use a random graph with 10 vertices, and a 3x3 grid graph whose
    vertices are placed on the grid:

    .. code-block:: python

        graph = hg.random_undirected_graph_erdos_renyi(
            num_vertices=10, mean_degree=0.9, allow_non_connected=True, seed=11)

        grid = hg.get_4_adjacency_graph((3, 3))
        grid_positions = [[0, 0], [1, 0], [2, 0], [0, -1], [1, -1], [2, -1],
                          [0, -2], [1, -2], [2, -2]]

    1. Use all the default parameters, with a reproducible layout, and display
       the figure:

    .. code-block:: python

        fig_default = plot_graph(graph, seed=11)

    .. display_graph::

        GRAPH_RANDOM
        num_vertices = 10
        mean_degree = 0.9
        seed = 11

    2. Display custom vertex labels (the markers grow with the labels), show the
       degree of the hovered vertex, and add a title:

    .. code-block:: python

        fig_labels = plot_graph(
            graph, vertex_labels=[1, 2, 4, 8, 16, 32, 64, 128, 256, 512],
            extra_info="degree", title="Powers of two", seed=11,
            show_fig=False)

    .. display_graph::

        GRAPH_RANDOM
        num_vertices = 10
        mean_degree = 0.9
        seed = 11
        vertex_labels = [1, 2, 4, 8, 16, 32, 64, 128, 256, 512]
        extra_info = "degree"
        title = "Powers of two"

    3. Draw the edges with a width depending on their weight, and display the
       weights:

    .. code-block:: python

        fig_weights = plot_graph(
            graph, edge_weights=[1, 100, 0, 27, 2, 0, 28, 16],
            show_edge_weights=True, seed=11, show_fig=False)

    .. display_graph::

        GRAPH_RANDOM
        num_vertices = 10
        mean_degree = 0.9
        seed = 11
        edge_weights = [1, 100, 0, 27, 2, 0, 28, 16]
        show_edge_weights = True

    4. Color the connected components, hide the vertex labels, and show the
       degree and the component of the hovered vertex:

    .. code-block:: python

        fig_components = plot_graph(
            graph, show_connected_components=True, show_vertex_labels=False,
            extra_info=["degree", "component"], seed=11, show_fig=False)

    .. display_graph::

        GRAPH_RANDOM
        num_vertices = 10
        mean_degree = 0.9
        seed = 11
        show_connected_components = True
        show_vertex_labels = False
        extra_info = ["degree", "component"]

    5. Place the vertices of a grid graph, use weighted edges without
       displaying the weights, show custom values when hovering the vertices,
       and use a larger drawing:

    .. code-block:: python

        fig_grid = plot_graph(
            grid, vertex_positions=grid_positions,
            edge_weights=[0, 6, 2, 6, 0, 0, 5, 4, 5, 3, 0, 1],
            show_edge_weights=False, show_connected_components=False,
            extra_info={"value": [10, 14, 30, 12, 45, 36, 22, 52, 70]},
            line_width=3, node_size=30, label_size=14, show_fig=False)

    .. display_graph::

        GRAPH_4_ADJACENCY
        shape = (3, 3)
        vertex_positions = [[0, 0], [1, 0], [2, 0], [0, -1], [1, -1], [2, -1], [0, -2], [1, -2], [2, -2]]
        edge_weights = [0, 6, 2, 6, 0, 0, 5, 4, 5, 3, 0, 1]
        show_edge_weights = False
        show_connected_components = False
        extra_info = {"value": [10, 14, 30, 12, 45, 36, 22, 52, 70]}
        line_width = 3
        node_size = 30
        label_size = 14

    6. Combine the connected components, the edge weights and the vertex labels
       with a thinner drawing:

    .. code-block:: python

        fig_thin = plot_graph(
            graph, show_connected_components=True, show_vertex_labels=True,
            edge_weights=[1, 100, 0, 27, 2, 0, 28, 16],
            show_edge_weights=True, line_width=0.5, node_size=8,
            label_size=6, seed=11, show_fig=False)

    .. display_graph::

        GRAPH_RANDOM
        num_vertices = 10
        mean_degree = 0.9
        seed = 11
        show_connected_components = True
        show_vertex_labels = True
        edge_weights = [1, 100, 0, 27, 2, 0, 28, 16]
        show_edge_weights = True
        line_width = 0.5
        node_size = 8
        label_size = 6

    7. Color the vertices of the grid graph by class, for instance the regions
       of a segmentation of the 3x3 image, with colors suited to color blind
       readers:

    .. code-block:: python

        fig_classes = plot_graph(
            grid, vertex_positions=grid_positions,
            vertex_classes=[0, 0, 1, 0, 2, 1, 2, 2, 1], colorblind=True,
            show_fig=False)

    .. display_graph::

        GRAPH_4_ADJACENCY
        shape = (3, 3)
        vertex_positions = [[0, 0], [1, 0], [2, 0], [0, -1], [1, -1], [2, -1], [0, -2], [1, -2], [2, -2]]
        vertex_classes = [0, 0, 1, 0, 2, 1, 2, 2, 1]
        colorblind = True

    :param graph: Input graph (Concept :class:`~higra.CptGraph`).
    :param vertex_positions: Optional array of shape ``(n, 2)`` giving the
        coordinates of each vertex. If ``None``, the positions are computed
        with :func:`networkx.spring_layout`.
    :param title: Figure title. The default, ``None``, displays no title.
    :param show_fig: If ``True``, display the figure interactively. If
        ``False``, return it without displaying it. The default is ``True``.
    :param show_vertex_labels: If ``True``, write the label of each vertex
        inside its marker. The default is ``True``.
    :param vertex_labels: Optional array of ``n`` labels displayed instead of
        the vertex indices. The default, ``None``, displays the indices.
    :param extra_info: Information displayed when hovering a vertex. Either a
        name or a list of names among ``"degree"`` (number of edges incident to
        the vertex) and ``"component"`` (label of its connected component), or
        a dictionary mapping a label to an array with one value per vertex. The
        default, ``None``, displays no information.
    :param line_width: Positive width of the edges, in pixels. With
        ``edge_weights``, it is the width of the edges of smallest weight. The
        default is ``1``.
    :param node_size: Positive diameter of the vertex markers, in pixels. A
        marker displaying a label is enlarged when needed to contain it. The
        default is ``20``.
    :param label_size: Positive font size of the vertex labels and of the edge
        weights. The default is ``10``.
    :param edge_weights: Optional array of ``m`` finite numerical weights, one
        per edge, used to set the edge widths. The default, ``None``, draws
        all the edges with the same width.
    :param show_edge_weights: If ``True``, write the weight of each edge next
        to its middle. Requires ``edge_weights``. The default is ``False``.
    :param show_connected_components: If ``True``, color the vertices by
        connected component (see above). Cannot be combined with
        ``vertex_classes``. The default is ``False``.
    :param vertex_classes: Optional array of ``n`` class labels (numbers or
        strings), one per vertex, used to color the vertices by class (see
        above). The default, ``None``, does not color the vertices.
    :param seed: Optional random seed of :func:`networkx.spring_layout`, used
        when ``vertex_positions`` is ``None``.
    :param colorblind: If ``True``, color the classes (``vertex_classes`` or
        ``show_connected_components``) with a palette whose colors stay
        distinguishable with the common color vision deficiencies (the muted
        palette of Paul Tol). The default is ``False``.
    :return: A :class:`plotly.graph_objects.Figure` representing the graph.
    """
    assert __plotly_available, "The plot graph function requires plotly"

    # Validation and per-vertex / per-edge values
    _check_positive_numbers(line_width=line_width, node_size=node_size, label_size=label_size)
    _check_booleans(colorblind=colorblind)
    num_vertices = graph.num_vertices()
    sources, targets = graph.edge_list()
    labels = _get_vertex_labels(vertex_labels, num_vertices)
    edge_weights = _get_edge_weights(edge_weights, len(sources), show_edge_weights)
    extra_infos = _get_vertex_extra_info(graph, extra_info)

    # Layout
    vertex_positions = _get_vertex_positions(graph, vertex_positions, seed)
    classes = _get_vertex_classes(graph, vertex_classes, show_connected_components)
    vertex_colors, edge_colors = _get_class_colors(classes, sources, targets, colorblind)
    edge_widths = _get_edge_widths(edge_weights, len(sources), line_width)
    hover_texts = _get_vertex_hover_texts(num_vertices, vertex_labels is not None, labels,
                                          classes, extra_infos)
    marker_sizes = _get_marker_sizes(labels, show_vertex_labels, node_size, label_size)

    # Drawing
    fig = go.Figure()
    _add_edges(fig, vertex_positions, sources, targets, edge_widths, edge_colors)
    _add_edge_middles(fig, vertex_positions, sources, targets, edge_weights,
                      show_edge_weights, label_size, max(4 * line_width, 10))
    _add_nodes(fig, vertex_positions, labels, hover_texts, marker_sizes,
               show_labels=show_vertex_labels, fill_color=vertex_colors, line_color="black",
               label_size=label_size, name="Vertices")

    fig.update_layout(
        title=title,
        xaxis=dict(visible=False, scaleanchor="y", scaleratio=1),
        yaxis=dict(visible=False),
        plot_bgcolor="white",
        margin=dict(l=10, r=10, t=60 if title else 10, b=10),
    )

    if show_fig:
        fig.show()
    return fig


# ---------------------------------------------------------------------------
# Graph plot helpers
# ---------------------------------------------------------------------------

def _get_vertex_labels(vertex_labels, num_vertices):
    """Get the label displayed in each vertex: its value in ``vertex_labels``, or its index."""
    if vertex_labels is None:
        return np.arange(num_vertices)
    vertex_labels = np.asarray(vertex_labels)
    if vertex_labels.ndim != 1 or len(vertex_labels) != num_vertices:
        raise ValueError(
            f"vertex_labels must contain one label per vertex ({num_vertices}), "
            f"got shape {vertex_labels.shape}")
    return vertex_labels


def _get_edge_weights(edge_weights, num_edges, show_edge_weights):
    """Get the edge weights as a float array, or ``None`` if no weight is given."""
    if edge_weights is None:
        if show_edge_weights:
            raise ValueError("show_edge_weights=True requires edge_weights")
        return None
    edge_weights = np.asarray(edge_weights)
    if edge_weights.ndim != 1 or len(edge_weights) != num_edges:
        raise ValueError(
            f"edge_weights must contain one weight per edge ({num_edges}), "
            f"got shape {edge_weights.shape}")
    if not np.issubdtype(edge_weights.dtype, np.number) or not np.all(np.isfinite(edge_weights)):
        raise ValueError("edge_weights must contain only finite numbers")
    return edge_weights.astype(float)


def _get_vertex_extra_info(graph, extra_info):
    """Get the requested per-vertex values, as a dictionary mapping a display name to an
    array."""
    num_vertices = graph.num_vertices()
    criteria = {
        "degree": lambda: graph.degree(np.arange(num_vertices)),
        "component": lambda: hg.connected_components_labeling(graph),
    }
    return _get_extra_info(extra_info, criteria, num_vertices)


_COMPONENT_GAP = 1.0  # space between two packed connected components (in edge lengths)


def _get_vertex_positions(graph, vertex_positions=None, seed=None):
    """Get the (x, y) position of each vertex, as a float array of shape (n, 2).

    If ``vertex_positions`` is given, it is checked and returned as such. Otherwise, each
    connected component is laid out separately with the networkx spring layout, then the
    components are packed in rows, from the largest to the smallest.

    The spring layout of a whole graph pushes its connected components far away from
    each other, since nothing attracts them; packing keeps them close. Each component is
    scaled so that its median edge length is 1, and rotated so that its longest
    direction is horizontal."""
    num_vertices = graph.num_vertices()
    if vertex_positions is not None:
        vertex_positions = np.asarray(vertex_positions, dtype=float)
        if vertex_positions.shape != (num_vertices, 2):
            raise ValueError(
                f"vertex_positions must have shape ({num_vertices}, 2), "
                f"got {vertex_positions.shape}")
        if not np.all(np.isfinite(vertex_positions)):
            raise ValueError("vertex_positions must contain only finite values")
        return vertex_positions

    assert __networkx_available, "The automatic layout of plot_graph requires networkx"
    nx_graph = higra_graph_to_networkx(graph)
    num_vertices = graph.num_vertices()
    components = hg.connected_components_labeling(graph)
    component_vertices = [np.flatnonzero(components == c) for c in np.unique(components)]
    component_vertices.sort(key=len, reverse=True)

    layouts = []
    for vertices in component_vertices:
        if len(vertices) == 1:
            layouts.append(np.zeros((1, 2)))
            continue
        subgraph = nx_graph.subgraph(vertices.tolist())
        sub_positions = nx.spring_layout(subgraph, seed=seed)
        layout = np.array([sub_positions[vertex] for vertex in vertices], dtype=float)
        # Median edge length of 1
        index = {vertex: i for i, vertex in enumerate(vertices)}
        edges = np.array([(index[u], index[v]) for u, v in subgraph.edges()])
        edge_lengths = np.linalg.norm(layout[edges[:, 0]] - layout[edges[:, 1]], axis=1)
        layout = (layout - layout.mean(axis=0)) / max(np.median(edge_lengths), 1e-12)
        # Longest direction (first principal axis) along x
        _, _, axes = np.linalg.svd(layout, full_matrices=False)
        layout = layout @ axes.T
        layouts.append(layout - (layout.min(axis=0) + layout.max(axis=0)) / 2)

    # Packing in rows: a row is closed when it is wider than the square root of the
    # total area of the components
    sizes = [np.ptp(layout, axis=0) + _COMPONENT_GAP for layout in layouts]
    max_row_width = max(np.sqrt(sum(width * height for width, height in sizes)),
                        max(width for width, _ in sizes))
    positions = np.zeros((num_vertices, 2))
    x = y = row_height = 0.0
    for vertices, layout, (width, height) in zip(component_vertices, layouts, sizes):
        if x > 0 and x + width > max_row_width + 1e-9:
            x, y, row_height = 0.0, y - row_height, 0.0
        positions[vertices] = layout + (x + width / 2, y - height / 2)
        x += width
        row_height = max(row_height, height)
    return positions


def _get_vertex_classes(graph, vertex_classes, show_connected_components):
    """Get the class of each vertex: ``vertex_classes``, the connected components if
    ``show_connected_components`` is ``True``, or ``None`` if the vertices are not
    colored."""
    if show_connected_components:
        if vertex_classes is not None:
            raise ValueError(
                "vertex_classes and show_connected_components=True cannot be combined: "
                "both define the colors of the vertices")
        return hg.connected_components_labeling(graph)
    if vertex_classes is None:
        return None
    vertex_classes = np.asarray(vertex_classes)
    if vertex_classes.ndim != 1 or len(vertex_classes) != graph.num_vertices():
        raise ValueError(
            f"vertex_classes must contain one class per vertex ({graph.num_vertices()}), "
            f"got shape {vertex_classes.shape}")
    return vertex_classes


def _get_class_colors(classes, sources, targets, colorblind=False):
    """Get the fill color of each vertex and the color of each edge: one color per class
    for the vertices and for the edges inside a class, black for the edges between two
    classes. Without classes, the vertices are white and the edges black. The classes take
    the colors of the color blind palette if ``colorblind`` is ``True``."""
    edge_colors = np.full(len(sources), "black", dtype=object)
    if classes is None:
        return "white", edge_colors

    unique_classes, class_index = np.unique(classes, return_inverse=True)
    num_classes = len(unique_classes)
    if colorblind:
        palette = np.asarray(_get_colorblind_colors(num_classes), dtype=object)
    else:
        palette = np.asarray(
            [f"hsl({int(i * 360 / num_classes)}, 70%, 60%)" for i in range(num_classes)],
            dtype=object)
    vertex_colors = palette[class_index]
    inside = class_index[sources] == class_index[targets]
    edge_colors[inside] = vertex_colors[sources[inside]]
    return vertex_colors, edge_colors


def _get_edge_widths(edge_weights, num_edges, line_width):
    """Get the width of each edge: ``line_width``, or from ``line_width`` to
    ``3 * line_width`` linearly with the weights, rounded to a quarter of a pixel."""
    if edge_weights is None or num_edges == 0 or np.ptp(edge_weights) == 0:
        return np.full(num_edges, float(line_width))
    widths = np.interp(edge_weights, (edge_weights.min(), edge_weights.max()),
                       (line_width, 3 * line_width))
    return np.round(widths * 4) / 4


def _get_vertex_hover_texts(num_vertices, has_labels, labels, classes, extra_infos):
    """Get the hover text of each vertex: index, label, class and extra information."""
    texts = []
    for vertex in range(num_vertices):
        lines = [f"Vertex {vertex}"]
        if has_labels:
            lines.append(f"Label: {labels[vertex]}")
        if classes is not None:
            lines.append(f"Class: {classes[vertex]}")
        if extra_infos:
            lines.append(_format_extra_info(vertex, extra_infos))
        texts.append("<br>".join(lines))
    return texts


def _add_edges(fig, vertex_positions, sources, targets, edge_widths, edge_colors):
    """Add the edges as segments, with one trace per pair of color and width."""
    paths = {}
    for source, target, width, color in zip(sources, targets, edge_widths, edge_colors):
        xs, ys = paths.setdefault((color, width), ([], []))
        xs.extend([vertex_positions[source, 0], vertex_positions[target, 0], None])
        ys.extend([vertex_positions[source, 1], vertex_positions[target, 1], None])

    for (color, width), (xs, ys) in paths.items():
        fig.add_trace(
            go.Scatter(
                x=xs,
                y=ys,
                mode="lines",
                line=dict(color=color, width=width),
                hoverinfo="none",
                showlegend=False,
                name="Edges",
            )
        )


def _add_edge_middles(fig, vertex_positions, sources, targets, edge_weights,
                      show_edge_weights, label_size, hover_size):
    """Add an invisible marker at the middle of each edge, showing the edge when hovered,
    and the edge weights next to it when ``show_edge_weights`` is ``True``."""
    if len(sources) == 0:
        return
    middles = (vertex_positions[sources] + vertex_positions[targets]) / 2
    hover_texts = [f"Edge {edge} ({source}, {target})" for edge, (source, target)
                   in enumerate(zip(sources, targets))]
    if edge_weights is not None:
        hover_texts = [f"{text}<br>Weight: {weight:.4g}"
                       for text, weight in zip(hover_texts, edge_weights)]

    trace_options = dict(
        x=middles[:, 0],
        y=middles[:, 1],
        mode="markers",
        marker=dict(size=hover_size, opacity=0),
        hovertext=hover_texts,
        hovertemplate="%{hovertext}<extra></extra>",
        showlegend=False,
        name="Edge middles",
    )
    if show_edge_weights:
        # Weight on the left of the near-vertical edges, above the other edges
        delta = vertex_positions[targets] - vertex_positions[sources]
        angles = np.degrees(np.arctan2(delta[:, 1], delta[:, 0])) % 180
        trace_options.update(
            mode="markers+text",
            text=[f"{weight:.4g}" for weight in edge_weights],
            textposition=np.where((45 <= angles) & (angles <= 135), "middle left",
                                  "top center").tolist(),
            textfont=dict(size=label_size, color="black"),
        )
    fig.add_trace(go.Scatter(**trace_options))
