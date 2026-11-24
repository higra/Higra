"""Sphinx directive displaying an interactive Plotly figure of a predefined graph, or of a
hierarchy computed on it.

The first line of the directive names what is displayed: a predefined graph
(``GRAPH_DEFAULT``, ``GRAPH_4_ADJACENCY``, ``GRAPH_8_ADJACENCY`` or ``GRAPH_RANDOM``),
drawn with :func:`higra.plot_graph`, or a hierarchy (``TREE_PARTITION`` or
``TREE_PARTITION_3D``), drawn with :func:`higra.plot_partition_tree` or
:func:`higra.plot_partition_tree_3d`. Each following line ``name = value`` sets a
parameter; values are Python expressions, evaluated with ``np``, ``hg`` and the variables
listed below (a value that is not a valid expression is taken as a string). The
parameters are:

- for a hierarchy, ``graph``: the name of the predefined graph on which it is computed;
- the parameters of the predefined graph (see ``GRAPH_PARAMETERS``);
- ``vertex_weights`` and ``weight_function`` (a :class:`higra.WeightFunction` name,
  ``L1`` by default): the edge weights are computed with :func:`higra.weight_graph`.
  For an adjacency graph, ``vertex_weights`` can be an image, whose shape gives the
  shape of the graph;
- ``edge_weights``: edge weights given directly;
- for a hierarchy, ``hierarchy``: the name of a function
  ``hg.<hierarchy>(graph, edge_weights)`` computing it from the weighted graph and
  returning a tree and its altitudes (``bpt_canonical`` by default);
- ``height``: height of the figure (``"400px"`` by default);
- any other parameter is passed to the plot function.

Variables available in the values: ``graph``, ``sources`` and ``targets`` (its edges),
``vertex_weights``, ``edge_weights``, and for a tree ``tree`` and ``altitudes``.

Graph example::

    .. display_graph::

        GRAPH_DEFAULT
        num_vertices = 4
        edges = [(0, 1), (1, 2), (2, 3), (3, 0)]
        edge_weights = [1, 2, 3, 4]
        show_edge_weights = True

Tree example::

    .. display_graph::

        TREE_PARTITION_3D
        graph = GRAPH_4_ADJACENCY
        vertex_weights = [[10, 14, 30], [12, 45, 36], [22, 52, 70]]
        image = vertex_weights
        altitudes = altitudes
"""
import ast

import numpy as np
import higra as hg
import plotly.io as pio
from docutils import nodes
from docutils.parsers.rst import Directive


def _default_graph(**kw):
    """Graph with ``num_vertices`` vertices and the edges of the list ``edges`` of
    (source, target) pairs."""
    graph = hg.UndirectedGraph(kw.get("num_vertices", 0))
    edges = np.asarray(kw.get("edges", []), dtype=np.int64).reshape(-1, 2)
    if len(edges) > 0:
        graph.add_edges(edges[:, 0], edges[:, 1])
    return graph


PREDEFINED_GRAPHS = {
    "GRAPH_DEFAULT": _default_graph,
    "GRAPH_4_ADJACENCY": lambda **kw: hg.get_4_adjacency_graph(
        kw.get("shape", (3, 3))
    ),
    "GRAPH_8_ADJACENCY": lambda **kw: hg.get_8_adjacency_graph(
        kw.get("shape", (3, 3))
    ),
    "GRAPH_RANDOM": lambda **kw: hg.random_undirected_graph_erdos_renyi(
        num_vertices=kw.get("num_vertices", 10),
        mean_degree=kw.get("mean_degree", 0.9),
        allow_non_connected=kw.get("allow_non_connected", True),
        seed=kw.get("seed", 11),
    ),
}

GRAPH_PARAMETERS = {"num_vertices", "mean_degree", "allow_non_connected", "shape", "edges",
                    "seed"}
WEIGHT_PARAMETERS = {"vertex_weights", "weight_function", "edge_weights"}
RESERVED_PARAMETERS = {"graph", "hierarchy", "height"}

TREE_PLOTS = {
    "TREE_PARTITION": hg.plot_partition_tree,
    "TREE_PARTITION_3D": hg.plot_partition_tree_3d,
}


def _error(message):
    return [nodes.error("", nodes.paragraph(text=f"[display_graph] {message}"))]


def _evaluate(source, namespace):
    """Evaluate a parameter value: a Python expression using ``np``, ``hg`` and
    ``namespace``, or a string when it is not a valid expression."""
    try:
        return ast.literal_eval(source)
    except (ValueError, SyntaxError):
        pass
    try:
        return eval(source, {"np": np, "hg": hg}, dict(namespace))
    except Exception:
        return source


def _get_weight_function(value):
    """Get a :class:`higra.WeightFunction` from its name, or as is."""
    if isinstance(value, str):
        if not hasattr(hg.WeightFunction, value):
            raise ValueError(f"Unknown weight_function '{value}'")
        return getattr(hg.WeightFunction, value)
    return value


def plot_from_parameters(key, parameters):
    """Build the graph, its weights and, for a hierarchy, the hierarchy, then plot them.
    ``key`` is the first line of the directive and ``parameters`` maps a parameter name to
    the source of its value. Returns the figure and its height."""
    is_tree = key in TREE_PLOTS
    if is_tree:
        if "graph" not in parameters:
            raise ValueError(f"{key} requires a graph, for example "
                             "'graph = GRAPH_4_ADJACENCY'")
        graph_key = parameters["graph"]
        plot_function = TREE_PLOTS[key]
    else:
        graph_key = key
        plot_function = hg.plot_graph
    if graph_key not in PREDEFINED_GRAPHS:
        raise ValueError(f"Unknown graph '{graph_key}'")
    namespace = {}

    # Vertex weights first: an image gives the shape of an adjacency graph
    if "vertex_weights" in parameters:
        namespace["vertex_weights"] = np.asarray(
            _evaluate(parameters["vertex_weights"], namespace))

    # Graph
    graph_kwargs = {name: _evaluate(source, namespace) for name, source in parameters.items()
                    if name in GRAPH_PARAMETERS}
    if ("vertex_weights" in namespace and "shape" not in graph_kwargs
            and graph_key in ("GRAPH_4_ADJACENCY", "GRAPH_8_ADJACENCY")):
        graph_kwargs["shape"] = namespace["vertex_weights"].shape[:2]
    graph = PREDEFINED_GRAPHS[graph_key](**graph_kwargs)
    namespace["graph"] = graph
    namespace["sources"], namespace["targets"] = graph.edge_list()

    # Edge weights: given, or computed from the vertex weights
    edge_weights = None
    if "edge_weights" in parameters:
        edge_weights = _evaluate(parameters["edge_weights"], namespace)
    elif "vertex_weights" in namespace:
        weight_function = _get_weight_function(
            _evaluate(parameters.get("weight_function", "L1"), namespace))
        vertex_weights = namespace["vertex_weights"].reshape(graph.num_vertices(), -1)
        edge_weights = hg.weight_graph(graph, vertex_weights.astype(float), weight_function)
    namespace["edge_weights"] = edge_weights

    # Hierarchy
    if is_tree:
        if edge_weights is None:
            raise ValueError("A tree requires edge_weights or vertex_weights")
        hierarchy = parameters.get("hierarchy", "bpt_canonical")
        if not callable(getattr(hg, hierarchy, None)):
            raise ValueError(f"Unknown hierarchy '{hierarchy}'")
        namespace["tree"], namespace["altitudes"] = getattr(hg, hierarchy)(
            graph, np.asarray(edge_weights, dtype=float))

    # Plot
    plot_kwargs = {"show_fig": False}
    if not is_tree:
        if "seed" in graph_kwargs:  # same seed for the random graph and its layout
            plot_kwargs["seed"] = graph_kwargs["seed"]
        if edge_weights is not None:
            plot_kwargs["edge_weights"] = edge_weights
    for name, source in parameters.items():
        if name not in GRAPH_PARAMETERS | WEIGHT_PARAMETERS | RESERVED_PARAMETERS:
            plot_kwargs[name] = _evaluate(source, namespace)
    fig = plot_function(namespace["tree"] if is_tree else graph, **plot_kwargs)
    return fig, _evaluate(parameters.get("height", "'400px'"), namespace)


class PlotGraphDirective(Directive):
    has_content = True

    def run(self):
        lines = [line.strip() for line in self.content if line.strip()]
        if not lines:
            return _error("Error : no graph or tree specified.")

        parameters = {}
        for line in lines[1:]:
            if "=" not in line:
                continue
            key, value = line.split("=", 1)
            parameters[key.strip()] = value.strip()

        if lines[0] not in PREDEFINED_GRAPHS and lines[0] not in TREE_PLOTS:
            return _error(f"Unknown graph or tree '{lines[0]}'.")
        try:
            fig, height = plot_from_parameters(lines[0], parameters)
            meta = fig.layout.meta
            post_script = meta.get("highlight_script") if isinstance(meta, dict) else None
            # plotly.js is loaded once per page, with its first figure: each load replaces
            # the global Plotly object, and a figure updated by another copy of plotly.js
            # than the one that created it (as the hover highlight of the 3D trees does)
            # stops responding after the first update.
            document = self.state.document
            load_plotly = not getattr(document, "display_graph_plotly_loaded", False)
            document.display_graph_plotly_loaded = True
            html_div = pio.to_html(
                fig,
                full_html=False,
                include_plotlyjs="cdn" if load_plotly else False,
                default_height=height,
                post_script=post_script,
            )
            return [nodes.raw("", html_div, format="html")]
        except Exception as e:
            return _error(f"Error during generation : {e}")


def setup(app):
    app.add_directive("display_graph", PlotGraphDirective)

    return {
        "version": "0.3",
        "parallel_read_safe": True,
        "parallel_write_safe": True,
    }
