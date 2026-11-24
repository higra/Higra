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

import numbers

import numpy as np

try:
    import networkx as nx
    __networkx_available = True
except ImportError:
    __networkx_available = False

try:
    import plotly.graph_objects as go
except ImportError:
    pass

COLORS = np.array(['#377eb8', '#ff7f00', '#4daf4a', '#a65628', '#f781bf', '#984ea3', '#999999', '#e41a1c', '#dede00'])
MARKERS = np.array(['o', '^', 's', 'X'])


def higra_graph_to_networkx(graph):
    """
    Compute and return the Networkx translation of the Higra.UndirectedGraph

    :param graph: (type: Higra.UndirectedGraph) the original graph
    :return: (type: networkx.Graph) the translated graph
    """
    assert __networkx_available, "Converting a graph to networkx requires networkx"
    sources, targets = graph.edge_list()

    nxGraph = nx.Graph()
    nxGraph.add_nodes_from(range(graph.num_vertices()))
    nxGraph.add_edges_from(zip(sources, targets))

    return nxGraph


# ---------------------------------------------------------------------------
# Helpers shared by the graph and tree plots
# ---------------------------------------------------------------------------

# Muted palette of Paul Tol, whose colors stay distinguishable with normal vision and with
# the common color vision deficiencies (protanopia, deuteranopia, tritanopia). The order
# keeps the first colors, used when there are few classes or clusters, as distinct as
# possible from each other and from white.
_COLORBLIND_PALETTE = ("#332288", "#999933", "#CC6677", "#88CCEE", "#117733", "#44AA99",
                       "#DDCC77", "#882255", "#AA4499")


def _get_colorblind_colors(num_colors):
    """Get ``num_colors`` colors of the color blind palette, cycling through it."""
    return [_COLORBLIND_PALETTE[i % len(_COLORBLIND_PALETTE)] for i in range(num_colors)]


def _check_positive_numbers(**values):
    """Raise a ValueError if one of the given values is not a positive finite number."""
    for name, value in values.items():
        if (not isinstance(value, numbers.Real) or isinstance(value, (bool, np.bool_))
                or not np.isfinite(value) or value <= 0):
            raise ValueError(f"{name} must be a positive finite number, got {value!r}")


def _check_booleans(**values):
    """Raise a ValueError if one of the given values is not a boolean."""
    for name, value in values.items():
        if not isinstance(value, (bool, np.bool_)):
            raise ValueError(f"{name} must be True or False, got {value!r}")


def _get_extra_info(extra_info, criteria, num_elements):
    """Get the requested per-element values, as a dictionary mapping a display name to an
    array with one value per element (vertex or node).

    ``extra_info`` is ``None``, a name or a list of names among the keys of ``criteria``
    (a dictionary mapping a name to a function computing its values), or a dictionary
    mapping a display name to an array of values.
    """
    element_info = {}

    if extra_info is None:
        return element_info

    if isinstance(extra_info, (str, list, tuple, np.ndarray)):
        if isinstance(extra_info, str):
            extra_info = [extra_info]
        for info in extra_info:
            if info not in criteria:
                raise ValueError(
                    f"extra_info criteria must be one of {tuple(criteria)}, got {info!r}")
            element_info[info.capitalize()] = np.asarray(criteria[info]())

    elif isinstance(extra_info, dict):
        for info, values in extra_info.items():
            values = np.asarray(values)
            if values.ndim == 0 or values.shape[0] != num_elements:
                raise ValueError(
                    f"extra_info dictionary values must be arrays of length {num_elements}, "
                    f"got shape {values.shape} for key {info!r}")
            element_info[str(info)] = values

    else:
        raise ValueError(
            "extra_info must be a name, a list of names or a dictionary of arrays, "
            f"got {type(extra_info).__name__}")

    return element_info


def _format_extra_info(index, extra_infos, with_names=True, colors=None):
    """Format the extra information of an element as a multi-line Plotly text, one line per
    information: ``name: value``, or only the value if ``with_names`` is ``False``. If
    ``colors`` is given, the i-th line is written in ``colors[i]``."""
    lines = []
    for i, (name, values) in enumerate(extra_infos.items()):
        value = values[index]
        if np.issubdtype(np.asarray(value).dtype, np.number):
            value = f"{value:.4g}"
        line = f"{name}: {value}" if with_names else str(value)
        if colors is not None:
            line = f"<span style='color:{colors[i]}'>{line}</span>"
        lines.append(line)
    return "<br>".join(lines)


def _get_marker_sizes(labels, show_labels, node_size, label_size):
    """Get the diameter of the markers: ``node_size``, enlarged to contain the label where it
    is displayed (``show_labels`` is a boolean or a boolean array)."""
    num_characters = np.asarray([len(str(label)) for label in labels], dtype=float)
    label_fit = label_size * (0.6 * num_characters + 0.8)
    return np.where(show_labels, np.maximum(node_size, label_fit), float(node_size))


def _add_nodes(fig, positions, labels, hover_texts, marker_sizes, *, show_labels,
               fill_color, line_color, label_size, name, colorscale=None, colorbar_title=None,
               text_color="black"):
    """Add the given nodes (or vertices) as a single trace, in 2D or 3D depending on
    ``positions``. The labels are written inside the markers where ``show_labels`` (a
    boolean, or a boolean per node) is ``True``.

    If ``colorscale`` is given, ``fill_color`` holds one number per node, mapped to a color
    by this Plotly color scale, with a color bar titled ``colorbar_title``. ``text_color`` is
    the color of the labels, one for all the nodes or one per node."""
    show_labels = np.broadcast_to(np.asarray(show_labels, dtype=bool), (len(labels),))
    marker = dict(size=marker_sizes, color=np.asarray(fill_color).tolist(), opacity=1,
                  line=dict(width=1.5, color=np.asarray(line_color).tolist()))
    if colorscale is not None:
        marker.update(colorscale=colorscale, showscale=True,
                      colorbar=dict(title=dict(text=colorbar_title)))
    texts = [str(label) if show else "" for label, show in zip(labels, show_labels)]
    trace_type = go.Scatter if positions.shape[1] == 2 else go.Scatter3d
    fig.add_trace(
        trace_type(
            **dict(zip("xyz", positions.T)),
            mode="markers+text" if np.any(show_labels) else "markers",
            marker=marker,
            text=texts if np.any(show_labels) else None,
            textposition="middle center",
            textfont=dict(size=label_size, color=np.asarray(text_color).tolist()),
            hovertext=list(hover_texts),
            hovertemplate="%{hovertext}<extra></extra>",
            showlegend=False,
            name=name,
        )
    )
