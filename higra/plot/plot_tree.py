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

import warnings

import numpy as np
import higra as hg
from .utils import (_add_nodes, _check_booleans, _check_positive_numbers,
                    _get_marker_sizes)
from .tree_utils import (_CUT_COLORS_3D, _add_branches_3d, _add_dendrogram_branches,
                         _add_extra_info_labels, _add_extra_info_legend, _add_highlight_3d,
                         _add_plane_3d, _add_region_contours_3d, _get_altitude_layout,
                         _get_altitude_ticks, _get_altitudes, _get_branch_paths_3d,
                         _get_cluster_color_map, _get_cluster_colors_3d,
                         _get_cluster_marker_sizes, _get_clusters_3d,
                         _get_collapsed_node_xy_3d, _get_color_threshold, _get_css_color,
                         _get_dendrogram_nodes, _get_extra_info_margins, _get_hover_texts,
                         _get_leaf_layout_3d, _get_marker_radii_3d, _get_node_colors_3d,
                         _get_node_extra_info, _get_node_positions_3d, _get_targets,
                         _order_linkage_matrix, _update_layout_3d)

try:
    from scipy.cluster.hierarchy import dendrogram
    __scipy_available = True
except:
    __scipy_available = False

try:
    import plotly.graph_objects as go
    __plotly_available = True
except:
    __plotly_available = False


def plot_partition_tree(tree, *, altitudes=None, title=None, show_fig=True,
                        show_node_labels="all", extra_info=None, show_extra_info="all",
                        show_extra_info_names=True, line_width=2.0, node_size=20.0,
                        label_size=10.0, n_clusters=0, lastp=30, child_ordering="default",
                        colorblind=False):
    """Plot a hierarchy as an interactive dendrogram using Plotly.

    Let :math:`T=(V,E)` be a rooted tree with :math:`n` leaves. Internal node
    altitudes :math:`h(v)` are given by ``altitudes`` or computed as the
    topological height:

    .. math::

        h(v) = \\begin{cases}
            0, & v \\in L \\\\
            1 + \\max_{u \\in C(v)} h(u), & v \\in I
        \\end{cases}

    Here :math:`C(v)` denotes the children of :math:`v`. The resulting
    altitudes build a SciPy linkage matrix with one row per internal node:

    .. math::

        (u_1, u_2, h(v), |L(v)|)

    where :math:`L(v)` is the set of descendant leaves. ``child_ordering``
    determines the row's left and right children. For each child :math:`u`,
    let :math:`a(u)=\\min L(u)`, :math:`b(u)=\\max L(u)`, and
    :math:`s(u)=|L(u)|`. The criteria compare:

    - ``"default"``: input order.
    - ``"smallest_label"`` / ``"largest_label"``: :math:`a(u)` ascending /
      :math:`b(u)` descending.
    - ``"smallest_subtree"`` / ``"largest_subtree"``: :math:`s(u)` ascending /
      descending.
    - ``"smallest_altitude"`` / ``"largest_altitude"``: :math:`h(u)` ascending /
      descending.

    Ties use the smallest descendant leaf label. Ordering changes only the
    layout. SciPy assigns horizontal coordinates to leaves in dendrogram order;
    each internal node is placed midway between its children:

    .. math::

        x(v)=\\frac{x(u_1)+x(u_2)}{2}, \\qquad y(v)=h(v)

    SciPy computes the branch segments. ``lastp`` limits the displayed merges;
    ``n_clusters`` selects their color threshold. Hovering a node shows its
    identifier, its altitude and the values requested with ``extra_info``. The
    Plotly figure is returned and optionally displayed.

    Complexity

    Let :math:`n` be the number of nodes in ``tree``. Converting the altitudes,
    building and ordering the linkage matrix, and placing the nodes take
    :math:`\\mathcal{O}(n)`; selecting the color threshold takes
    :math:`\\mathcal{O}(n\\log(n))` when ``n_clusters > 1``.

    Example
    =======

    The examples use three binary partition trees: one built on a 3x3
    grayscale image, one on a 6x6 grayscale image, and one on an arbitrary
    graph whose vertices are points of the plane:

    .. code-block:: python

        image = np.asarray(((10, 14, 30), (12, 45, 36), (22, 52, 70)))
        graph = hg.get_4_adjacency_graph(image.shape)
        tree, altitudes = hg.bpt_canonical(
            graph, hg.weight_graph(graph, image, hg.WeightFunction.L1))

        yy, xx = np.mgrid[0:6, 0:6]
        big_image = 20 * xx + 10 * yy + \\
            np.random.default_rng(2).normal(0, 8, (6, 6))
        big_graph = hg.get_4_adjacency_graph(big_image.shape)
        big_tree, big_altitudes = hg.bpt_canonical(
            big_graph,
            hg.weight_graph(big_graph, big_image, hg.WeightFunction.L1))

        points = np.asarray(((0, 0), (2.1, 1.4), (0.9, 3.2), (3.9, 2.4),
                             (3.2, 0.8), (6.0, 4.5), (2.2, 6.3)))
        point_graph = hg.UndirectedGraph(7)
        point_graph.add_edges((0, 1, 1, 2, 3, 3, 4, 5),
                              (1, 2, 4, 6, 4, 5, 5, 6))
        sources, targets = point_graph.edge_list()
        point_tree, point_altitudes = hg.bpt_canonical(
            point_graph,
            np.linalg.norm(points[sources] - points[targets], axis=1))

    1. Use all the default parameters (topological heights, input order of
       the children, the last 30 merges, all identifiers) and display the
       figure:

    .. code-block:: python

        fig_default = plot_partition_tree(tree)

    .. display_graph::

        TREE_PARTITION
        graph = GRAPH_4_ADJACENCY
        vertex_weights = [[10, 14, 30], [12, 45, 36], [22, 52, 70]]

    2. Order the children by smallest leaf label, color three clusters, and
       display the altitude next to the internal nodes only:

    .. code-block:: python

        fig_clusters = plot_partition_tree(
            tree, altitudes=altitudes, child_ordering="smallest_label",
            n_clusters=3, show_node_labels="all", extra_info="altitude",
            show_extra_info="internal", show_extra_info_names=True,
            show_fig=False)

    .. display_graph::

        TREE_PARTITION
        graph = GRAPH_4_ADJACENCY
        vertex_weights = [[10, 14, 30], [12, 45, 36], [22, 52, 70]]
        altitudes = altitudes
        child_ordering = "smallest_label"
        n_clusters = 3
        show_node_labels = "all"
        extra_info = "altitude"
        show_extra_info = "internal"
        show_extra_info_names = True

    3. Order the children by largest leaf label, keep the last 4 merges (the
       collapsed subtrees are drawn as leaves) and display all the named
       criteria next to all the nodes:

    .. code-block:: python

        fig_truncated = plot_partition_tree(
            tree, altitudes=altitudes, child_ordering="largest_label",
            lastp=4, extra_info=["altitude", "num_descendants", "area",
                                 "depth", "height", "dynamics"],
            show_extra_info="all", show_fig=False)

    .. display_graph::

        TREE_PARTITION
        graph = GRAPH_4_ADJACENCY
        vertex_weights = [[10, 14, 30], [12, 45, 36], [22, 52, 70]]
        altitudes = altitudes
        child_ordering = "largest_label"
        lastp = 4
        extra_info = ["altitude", "num_descendants", "area", "depth", "height", "dynamics"]
        show_extra_info = "all"

    4. Display the complete dendrogram of a larger tree with four clusters,
       ordered by subtree size, with identifiers and information on the
       internal nodes only; for readability, the labels only contain the
       values, in colors, and their names are in a legend; the colors are
       suited to color blind readers:

    .. code-block:: python

        fig_complete = plot_partition_tree(
            big_tree, altitudes=big_altitudes,
            child_ordering="smallest_subtree", lastp=None, n_clusters=4,
            show_node_labels="internal", extra_info=["altitude", "area"],
            show_extra_info=True, show_extra_info_names=False, colorblind=True,
            show_fig=False)

    .. display_graph::

        TREE_PARTITION
        graph = GRAPH_4_ADJACENCY
        vertex_weights = 20 * np.mgrid[0:6, 0:6][1] + 10 * np.mgrid[0:6, 0:6][0] + np.random.default_rng(2).normal(0, 8, (6, 6))
        altitudes = altitudes
        child_ordering = "smallest_subtree"
        lastp = None
        n_clusters = 4
        show_node_labels = "internal"
        extra_info = ["altitude", "area"]
        show_extra_info = True
        show_extra_info_names = False
        colorblind = True

    5. Display custom values instead of the identifiers, with a larger
       drawing:

    .. code-block:: python

        fig_custom_values = plot_partition_tree(
            tree, altitudes=altitudes, child_ordering="largest_subtree",
            show_node_labels=False,
            extra_info={"test": [0, 0, 0, 0, 0, 0, 0, 0, 0,
                                 1, 1, 2, 3, 5, 8, 13, 21]},
            line_width=6, node_size=28, label_size=14, show_fig=False)

    .. display_graph::

        TREE_PARTITION
        graph = GRAPH_4_ADJACENCY
        vertex_weights = [[10, 14, 30], [12, 45, 36], [22, 52, 70]]
        altitudes = altitudes
        child_ordering = "largest_subtree"
        show_node_labels = False
        extra_info = {"test": [0, 0, 0, 0, 0, 0, 0, 0, 0, 1, 1, 2, 3, 5, 8, 13, 21]}
        line_width = 6
        node_size = 28
        label_size = 14


    6. Order the children by lowest altitude and display a custom score next
       to the leaves only:

    .. code-block:: python

        fig_leaf_info = plot_partition_tree(
            tree, altitudes=altitudes, child_ordering="smallest_altitude",
            show_node_labels="leaves", n_clusters=2,
            extra_info={"score": np.linspace(0, 1, tree.num_vertices())},
            show_extra_info="leaves", show_fig=False)

    .. display_graph::

        TREE_PARTITION
        graph = GRAPH_4_ADJACENCY
        vertex_weights = [[10, 14, 30], [12, 45, 36], [22, 52, 70]]
        altitudes = altitudes
        child_ordering = "smallest_altitude"
        show_node_labels = "leaves"
        n_clusters = 2
        extra_info = {"score": np.linspace(0, 1, tree.num_vertices())}
        show_extra_info = "leaves"


    7. Order the children by highest altitude, show the extra information
       only when hovering the nodes, use a thinner drawing and add a title:

    .. code-block:: python

        fig_hover_info = plot_partition_tree(
            point_tree, altitudes=point_altitudes,
            child_ordering="largest_altitude", show_node_labels=True,
            extra_info=["altitude", "area"], show_extra_info=False,
            line_width=1, node_size=4, label_size=8,
            title="Partition tree of a point graph", show_fig=False)

    .. display_graph::

        TREE_PARTITION
        graph = GRAPH_DEFAULT
        num_vertices = 7
        edges = [(0, 1), (1, 2), (1, 4), (2, 6), (3, 4), (3, 5), (4, 5), (5, 6)]
        vertex_weights = [(0, 0), (2.1, 1.4), (0.9, 3.2), (3.9, 2.4), (3.2, 0.8), (6.0, 4.5), (2.2, 6.3)]
        weight_function = L2
        altitudes = altitudes
        child_ordering = "largest_altitude"
        show_node_labels = True
        extra_info = ["altitude", "area"]
        show_extra_info = False
        line_width = 1
        node_size = 4
        label_size = 8
        title = "Partition tree of a point graph"

    :param tree: Input hierarchy to plot.
    :param altitudes: Optional array of altitudes, with one value per tree node.
        If ``None``, integer topological heights are computed with
        :func:`~higra.attribute_topological_height`; leaves have altitude zero.
    :param title: Figure title. The default, ``None``, displays no title.
    :param show_fig: If ``True``, display the figure interactively. If
        ``False``, return it without displaying it. The default is ``True``.
    :param show_node_labels: Nodes whose identifier is displayed inside their
        marker: ``"internal"`` (or ``True``) for the internal nodes,
        ``"leaves"`` for the leaves, ``"all"`` for both, and ``False`` for
        none. The default is ``"all"``.
    :param extra_info: Information displayed when hovering a node and in a
        label next to the nodes selected by ``show_extra_info``. Either a name
        or a list of names among ``"altitude"``, ``"num_descendants"`` (number
        of nodes strictly below the node), ``"area"`` (number of leaves below
        the node), ``"depth"``, ``"height"`` and ``"dynamics"``, or a
        dictionary mapping a label to an array with one value per node of
        ``tree``. The default, ``None``, displays no information.
    :param show_extra_info: Nodes with an ``extra_info`` label next to them:
        ``"internal"`` (or ``True``) for the internal nodes, ``"leaves"`` for
        the leaves, ``"all"`` for both, and ``False`` for none. Hovering a node
        always shows its information. The default is ``"all"``.
    :param show_extra_info_names: If ``True``, each line of an ``extra_info``
        label is ``name: value``. If ``False``, the labels only contain the
        values, which makes them smaller: each line is written in a color, and
        a legend on the right of the figure gives the name corresponding to
        each color. Hovering a node always shows the names. The default is
        ``True``.
    :param line_width: Positive width of the branches, in pixels. The default
        is ``2``.
    :param node_size: Positive diameter of the node markers, in pixels. A
        marker displaying an identifier is enlarged when needed to contain it.
        The default is ``20``.
    :param label_size: Positive font size of the node identifiers and of the
        ``extra_info`` labels. The default is ``10``.
    :param n_clusters: Number of clusters to color in the dendrogram. Values
        greater than one select a cut for that many clusters; the default,
        ``0``, disables cluster coloring.
    :param lastp: Number of last merges to display using SciPy's ``lastp``
        truncation mode. The subtrees below these merges are collapsed and
        drawn as leaves labeled with the identifier of their root node. Set to
        ``None`` to display the complete dendrogram. The default is ``30``.
    :param child_ordering: Criterion for ordering the two children at every
        merge. One of ``"default"``, ``"smallest_label"``, ``"largest_label"``,
        ``"smallest_subtree"``, ``"largest_subtree"``,
        ``"smallest_altitude"``, or ``"largest_altitude"``. See the child
        ordering definitions above. The default is ``"default"``.
    :param colorblind: If ``True``, color the clusters and the lines of the
        ``extra_info`` labels with a palette whose colors stay distinguishable
        with the common color vision deficiencies (the muted palette of Paul
        Tol). The default is ``False``.
    :return: A :class:`plotly.graph_objects.Figure` representing the dendrogram.
    """
    assert __scipy_available, "The plot tree function requires scipy"
    assert __plotly_available, "The plot tree function requires plotly"

    # Validation and per-node values, computed on the input tree
    _check_positive_numbers(line_width=line_width, node_size=node_size, label_size=label_size)
    show_internal_labels, show_leaf_labels = _get_targets(show_node_labels, "show_node_labels")
    show_internal_info, show_leaf_info = _get_targets(show_extra_info, "show_extra_info")
    _check_booleans(show_extra_info_names=show_extra_info_names, colorblind=colorblind)
    altitudes = _get_altitudes(tree, altitudes)
    extra_infos = _get_node_extra_info(tree, altitudes, extra_info)

    if np.max(tree.num_children()) > 2:
        tree, node_map = hg.tree_2_binary_tree(tree)
        altitudes = altitudes[node_map]
        extra_infos = {name: values[node_map] for name, values in extra_infos.items()}
    num_leaves = tree.num_leaves()

    # Dendrogram layout
    linkage_matrix = hg.binary_hierarchy_to_scipy_linkage_matrix(tree, altitudes)
    linkage_matrix = _order_linkage_matrix(linkage_matrix, child_ordering)
    truncation = {} if lastp is None else dict(truncate_mode="lastp", p=lastp)
    dendrogram_data = dendrogram(
        linkage_matrix, no_plot=True, above_threshold_color="k",
        color_threshold=_get_color_threshold(linkage_matrix, n_clusters), **truncation)
    color_map = _get_cluster_color_map(dendrogram_data, colorblind)
    nodes = _get_dendrogram_nodes(linkage_matrix, dendrogram_data, color_map)
    hover_texts = _get_hover_texts(nodes["id"], altitudes, num_leaves, extra_infos,
                                   nodes["num_collapsed_leaves"])
    show_labels = np.where(nodes["is_leaf"], show_leaf_labels, show_internal_labels)
    marker_sizes = _get_marker_sizes(nodes["id"], show_labels, node_size, label_size)

    # Drawing
    fig = go.Figure()
    _add_dendrogram_branches(fig, dendrogram_data, color_map, line_width)
    for name, mask, show in (("Leaves", nodes["is_leaf"], show_leaf_labels),
                             ("Internal nodes", ~nodes["is_leaf"], show_internal_labels)):
        _add_nodes(fig, np.stack([nodes["x"][mask], nodes["y"][mask]], axis=1),
                   nodes["id"][mask], hover_texts[mask], marker_sizes[mask],
                   show_labels=show, fill_color="white", line_color=nodes["color"][mask],
                   label_size=label_size, name=name)
    show_info = np.where(nodes["is_leaf"], show_leaf_info, show_internal_info)
    has_info_labels = bool(extra_infos) and np.any(show_info)
    has_info_legend = has_info_labels and not show_extra_info_names
    if has_info_labels:
        _add_extra_info_labels(fig, nodes, show_info, marker_sizes, extra_infos, label_size,
                               show_extra_info_names, colorblind)
    if has_info_legend:
        _add_extra_info_legend(fig, extra_infos, label_size, colorblind)

    min_altitude, max_altitude, pad = _get_altitude_layout(altitudes, num_leaves)
    yaxis = dict(title="Altitude", showgrid=False, zeroline=False,
                 range=[min(0, min_altitude) - pad, max_altitude + pad])
    if np.all(np.equal(altitudes, np.rint(altitudes))):
        yaxis.update(tickmode="linear", tick0=0, dtick=1)

    info_top, info_right = _get_extra_info_margins(extra_infos, label_size, has_info_labels,
                                                   has_info_legend)
    top_margin = (60 if title else 40) + info_top
    right_margin = 40 + info_right
    fig.update_layout(
        title=title,
        xaxis=dict(showticklabels=False, showgrid=False, zeroline=False),
        yaxis=yaxis,
        plot_bgcolor="white",
        margin=dict(l=40, r=right_margin, t=top_margin, b=40),
    )

    if show_fig:
        fig.show()
    return fig


def plot_partition_tree_3d(tree, *, altitudes=None, title=None, show_fig=True,
                           show_node_labels=False, extra_info=None, line_width=4.0,
                           node_size=7.0, label_size=10.0, n_clusters=0,
                           collapse_clusters=False, image=None, z_scale=1.0,
                           node_placement="centroid", highlight="all", show_walls=True,
                           colorblind=False):
    """Plot a partition tree above its corresponding image in 3D.

    Let :math:`T=(V,E)` be a rooted tree with :math:`N` leaves :math:`L` and
    internal nodes :math:`I`. Each node :math:`v` receives a position
    :math:`(x(v), y(v), z(v))`.

    **Leaves.** If ``image`` of shape :math:`H \\times W` is given, the leaves
    are its pixels (:math:`N=HW`, row-major order): leaf :math:`i` at row
    :math:`r_i` and column :math:`c_i` is placed at

    .. math::

        x(i)=c_i, \\qquad y(i)=H-1-r_i

    Without image, the leaves are placed automatically on a near-square grid
    with :math:`W=\\lceil\\sqrt{N}\\rceil` columns and
    :math:`H=\\lceil N/W\\rceil` rows, using the same formulas. This layout
    carries no information about the underlying graph: it only spreads the
    leaves so that the tree is readable.

    **Internal nodes.** The area of a node is the number of its descendant
    leaves, :math:`a(v)=|L(v)|`. The position of an internal node in the
    :math:`(x, y)` plane depends on ``node_placement``:

    - ``"centroid"`` (default): the node is placed at the area-weighted
      centroid of its children :math:`C(v)`, which is also the centroid of its
      descendant leaves:

      .. math::

          (x(v), y(v)) = \\frac{\\sum_{u \\in C(v)} a(u)\\,(x(u), y(u))}
                             {\\sum_{u \\in C(v)} a(u)}
                       = \\frac{1}{a(v)} \\sum_{i \\in L(v)} (x(i), y(i))

      A node is therefore drawn closer to its largest children.

    - ``"midpoint"``: the node is placed at the unweighted mean of the
      positions of its children, whatever their sizes:

      .. math::

          (x(v), y(v)) = \\frac{1}{|C(v)|} \\sum_{u \\in C(v)} (x(u), y(u))

      For a binary node, this is the middle of the segment joining its two
      children, as in a 2D dendrogram.

    **Altitudes.** The altitudes :math:`h(v)` are given by ``altitudes`` or
    computed as the topological height (:math:`h(i)=0` on leaves and
    :math:`h(v)=1+\\max_{u\\in C(v)}h(u)` otherwise). With :math:`s` =
    ``z_scale`` and :math:`h_{min}` the minimal altitude over the internal
    nodes:

    .. math::

        z(v) = s\\,h(v) \\;(v \\in I), \\qquad
        z(i) = s\\,h_{min} - 1 \\;(i \\in L)

    The leaves are therefore always one unit below the internal nodes of
    lowest altitude: altitude 0 is not drawn at the pixel level. Each node is
    linked to its parent by a vertical segment followed by a horizontal
    segment at the altitude of the parent. The vertical axis is graduated with
    the altitudes :math:`h`, with a horizontal line at each graduation
    (hidden with ``show_walls=False``).

    **Hovering.** Hovering a node shows its identifier, its altitude and the
    values requested with ``extra_info``. Depending on ``highlight``, it also
    highlights the contour of the region of the node in the image (the pixels
    of its descendant leaves), and the branches and markers of its subtree.
    The highlight is computed by JavaScript code run in the page displaying
    the figure: it is active in the figure displayed with ``show_fig=True``.
    To keep it when displaying or exporting the returned figure later, pass
    this code to Plotly, which stores it in ``fig.layout.meta``:

    .. code-block:: python

        script = fig.layout.meta["highlight_script"]
        fig.show(post_script=script)
        fig.write_html("tree.html", post_script=script)

    **Image.** If ``image`` is given, it is drawn as a textured rectangle
    (one colored square per pixel) at the leaf level, so that the
    :math:`(x, y)` axes show the image. This requires the leaves to be the
    pixels of the image, i.e. a tree computed on the pixel graph of this
    image. Without image, a light gray floor is drawn under the leaves.

    **Clusters.** If ``n_clusters`` :math:`k > 1`, the tree is cut
    horizontally into :math:`k` clusters (or the closest possible number, when
    several merges have the same altitude), as ``n_clusters`` does for
    :func:`plot_partition_tree`. With an image, the image is drawn as
    superpixels: each pixel takes the mean color of its cluster, and the
    clusters are separated by black contours. The nodes of each cluster
    (its root being drawn larger) take the color of its superpixel; without
    image, the clusters take distinct colors. The nodes above the cut stay
    white. Two colors show the cut: the branches below the cut, inside the
    clusters, are blue, and the branches above the cut, including the
    branches from the cluster roots to their parents, are orange.

    With ``collapse_clusters=True``, the nodes inside the clusters are not
    drawn: each cluster is represented by its root alone, drawn as a leaf
    lying on the image (or the floor), with a size growing with the area of
    the cluster. This leaf is placed on the pixel of the cluster closest to
    the centroid of the cluster, so that it always lies on its own
    superpixel, even for a non-convex cluster whose centroid is outside it.
    Only the branches above the cut remain; they are drawn in dark gray, as
    without clusters.
    The nodes above the cut are then placed from these leaves with
    ``node_placement``, the area of a child being its number of pixels for
    ``"centroid"``. The figure then has
    :math:`2k-1` nodes whatever the size of the image, which keeps large
    images readable.

    Complexity

    Let :math:`n=|V|` be the number of nodes of ``tree``. Computing the
    positions and the branches takes :math:`\\mathcal{O}(n)`, and building the
    image rectangle takes :math:`\\mathcal{O}(N)`. The overall runtime and
    memory complexity is :math:`\\mathcal{O}(n)` since :math:`N \\le n`,
    plus :math:`\\mathcal{O}(n\\log(n))` for the cut when
    ``n_clusters > 1``.

    Example
    =======

    The examples use binary partition trees built on a 3x3 grayscale image,
    a 6x6 grayscale image, a 3x4 color image made of four noisy regions, and
    an arbitrary graph whose vertices are points of the plane:

    .. code-block:: python

        image = np.asarray(((10, 14, 30), (12, 45, 36), (22, 52, 70)))
        graph = hg.get_4_adjacency_graph(image.shape)
        tree, altitudes = hg.bpt_canonical(
            graph, hg.weight_graph(graph, image, hg.WeightFunction.L1))

        yy, xx = np.mgrid[0:6, 0:6]
        big_image = 20 * xx + 10 * yy + \\
            np.random.default_rng(2).normal(0, 8, (6, 6))
        big_graph = hg.get_4_adjacency_graph(big_image.shape)
        big_tree, big_altitudes = hg.bpt_canonical(
            big_graph,
            hg.weight_graph(big_graph, big_image, hg.WeightFunction.L1))

        rng = np.random.default_rng(1)
        regions = np.asarray(((0, 0, 1, 1), (0, 2, 1, 3), (2, 2, 3, 3)))
        colors = np.asarray(((220, 40, 40), (40, 120, 220),
                             (40, 160, 60), (240, 200, 40)), dtype=float)
        rgb = np.clip(colors[regions] + rng.normal(0, 25, (3, 4, 3)),
                      0, 255).astype(np.uint8)
        rgb_graph = hg.get_4_adjacency_graph(rgb.shape[:2])
        rgb_tree, rgb_altitudes = hg.bpt_canonical(
            rgb_graph, hg.weight_graph(
                rgb_graph, rgb.reshape(-1, 3).astype(float),
                hg.WeightFunction.L2))

        points = np.asarray(((0, 0), (2.1, 1.4), (0.9, 3.2), (3.9, 2.4),
                             (3.2, 0.8), (6.0, 4.5), (2.2, 6.3)))
        point_graph = hg.UndirectedGraph(7)
        point_graph.add_edges((0, 1, 1, 2, 3, 3, 4, 5),
                              (1, 2, 4, 6, 4, 5, 5, 6))
        sources, targets = point_graph.edge_list()
        point_tree, point_altitudes = hg.bpt_canonical(
            point_graph,
            np.linalg.norm(points[sources] - points[targets], axis=1))

    1. Plot a tree above its image with all the default parameters
       (centroid placement, topological heights, no identifiers, hovering
       highlights the region and the subtree) and display the figure:

    .. code-block:: python

        fig_default = plot_partition_tree_3d(tree, image=image)

    .. display_graph::

        TREE_PARTITION_3D
        graph = GRAPH_4_ADJACENCY
        vertex_weights = [[10, 14, 30], [12, 45, 36], [22, 52, 70]]
        image = vertex_weights


    2. Place the nodes at the middle of their children, display all the
       identifiers, and show extra information when hovering the nodes:

    .. code-block:: python

        fig_midpoint = plot_partition_tree_3d(
            tree, image=image, altitudes=altitudes, z_scale=0.2,
            node_placement="midpoint", show_node_labels="all",
            extra_info=["altitude", "area", "num_descendants"],
            highlight=True, show_fig=False)

    .. display_graph::

        TREE_PARTITION_3D
        graph = GRAPH_4_ADJACENCY
        vertex_weights = [[10, 14, 30], [12, 45, 36], [22, 52, 70]]
        image = vertex_weights
        altitudes = altitudes
        z_scale = 0.2
        node_placement = "midpoint"
        show_node_labels = "all"
        extra_info = ["altitude", "area", "num_descendants"]
        highlight = True


    3. Plot a larger tree, with the identifiers of the internal nodes, and
       only highlight the image region of the hovered node:

    .. code-block:: python

        fig_region = plot_partition_tree_3d(
            big_tree, image=big_image, altitudes=big_altitudes, z_scale=0.1,
            node_placement="midpoint", show_node_labels=True,
            highlight="region", show_fig=False)

    .. display_graph::

        TREE_PARTITION_3D
        graph = GRAPH_4_ADJACENCY
        vertex_weights = 20 * np.mgrid[0:6, 0:6][1] + 10 * np.mgrid[0:6, 0:6][0] + np.random.default_rng(2).normal(0, 8, (6, 6))
        image = vertex_weights
        altitudes = altitudes
        z_scale = 0.1
        node_placement = "midpoint"
        show_node_labels = True
        highlight = "region"


    4. Plot a tree above a color image with explicit centroid placement,
       the identifiers of the leaves, the area of the hovered node, a larger
       drawing, and only highlight the subtree of the hovered node:

    .. code-block:: python

        fig_color = plot_partition_tree_3d(
            rgb_tree, image=rgb, altitudes=rgb_altitudes, z_scale=0.03,
            node_placement="centroid", show_node_labels="leaves",
            extra_info="area", highlight="subtree", line_width=8,
            node_size=12, label_size=12, show_fig=False)

    .. display_graph::

        TREE_PARTITION_3D
        graph = GRAPH_4_ADJACENCY
        vertex_weights = np.clip(np.asarray(((220, 40, 40), (40, 120, 220), (40, 160, 60), (240, 200, 40)), dtype=float)[np.asarray(((0, 0, 1, 1), (0, 2, 1, 3), (2, 2, 3, 3)))] + np.random.default_rng(1).normal(0, 25, (3, 4, 3)), 0, 255).astype(np.uint8)
        weight_function = L2
        image = vertex_weights
        altitudes = altitudes
        z_scale = 0.03
        node_placement = "centroid"
        show_node_labels = "leaves"
        extra_info = "area"
        highlight = "subtree"
        line_width = 8
        node_size = 12
        label_size = 12


    5. Plot a tree built on an arbitrary graph, without image, with three
       clusters in distinct colors, a thinner drawing, custom hover values,
       no highlight and a title:

    .. code-block:: python

        fig_graph = plot_partition_tree_3d(
            point_tree, altitudes=point_altitudes,
            show_node_labels="internal",
            extra_info={"index": np.arange(point_tree.num_vertices())},
            n_clusters=3, highlight=False, line_width=1, node_size=4,
            label_size=8, title="Partition tree of a point graph",
            show_fig=False)

    .. display_graph::

        TREE_PARTITION_3D
        graph = GRAPH_DEFAULT
        num_vertices = 7
        edges = [(0, 1), (1, 2), (1, 4), (2, 6), (3, 4), (3, 5), (4, 5), (5, 6)]
        vertex_weights = [(0, 0), (2.1, 1.4), (0.9, 3.2), (3.9, 2.4), (3.2, 0.8), (6.0, 4.5), (2.2, 6.3)]
        weight_function = L2
        altitudes = altitudes
        show_node_labels = "internal"
        extra_info = {"index": np.arange(tree.num_vertices())}
        n_clusters = 3
        highlight = False
        line_width = 1
        node_size = 4
        label_size = 8
        title = "Partition tree of a point graph"


    6. Cut a larger tree into four clusters, with colors suited to color
       blind readers: the image is drawn as superpixels, the nodes of each
       cluster take the mean color of its pixels, and the branches show the
       cut:

    .. code-block:: python

        fig_clusters = plot_partition_tree_3d(
            big_tree, image=big_image, altitudes=big_altitudes, z_scale=0.1,
            n_clusters=4, collapse_clusters=False, show_walls=True,
            colorblind=True, show_fig=False)

    .. display_graph::

        TREE_PARTITION_3D
        graph = GRAPH_4_ADJACENCY
        vertex_weights = 20 * np.mgrid[0:6, 0:6][1] + 10 * np.mgrid[0:6, 0:6][0] + np.random.default_rng(2).normal(0, 8, (6, 6))
        image = vertex_weights
        altitudes = altitudes
        z_scale = 0.1
        n_clusters = 4
        collapse_clusters = False
        show_walls = True
        colorblind = True


    7. Cut a tree into four clusters and draw each cluster as a single node,
       as for a large image, without the vertical background planes:

    .. code-block:: python

        fig_collapsed = plot_partition_tree_3d(
            rgb_tree, image=rgb, altitudes=rgb_altitudes, z_scale=0.03,
            n_clusters=4, collapse_clusters=True, show_walls=False,
            show_fig=False)

    .. display_graph::

        TREE_PARTITION_3D
        graph = GRAPH_4_ADJACENCY
        vertex_weights = np.clip(np.asarray(((220, 40, 40), (40, 120, 220), (40, 160, 60), (240, 200, 40)), dtype=float)[np.asarray(((0, 0, 1, 1), (0, 2, 1, 3), (2, 2, 3, 3)))] + np.random.default_rng(1).normal(0, 25, (3, 4, 3)), 0, 255).astype(np.uint8)
        weight_function = L2
        image = vertex_weights
        altitudes = altitudes
        z_scale = 0.03
        n_clusters = 4
        collapse_clusters = True
        show_walls = False

    :param tree: Input partition tree. If ``image`` is given, its leaves must
        be the pixels of the image in row-major order.
    :param altitudes: Optional array of altitudes, with one value per tree
        node. If ``None``, integer topological heights are computed with
        :func:`~higra.attribute_topological_height`; leaves have altitude zero.
    :param title: Figure title. The default, ``None``, displays no title.
    :param show_fig: If ``True``, display the figure interactively. If
        ``False``, return it without displaying it. The default is ``True``.
    :param show_node_labels: Nodes whose identifier is displayed inside their
        marker: ``"internal"`` (or ``True``) for the internal nodes,
        ``"leaves"`` for the leaves, ``"all"`` for both, and ``False`` for
        none. Displaying the leaf labels of a large image makes the figure
        slow and unreadable. The default is ``False``.
    :param extra_info: Information displayed when hovering a node. Either a
        name or a list of names among ``"altitude"``, ``"num_descendants"``
        (number of nodes strictly below the node), ``"area"`` (number of
        leaves below the node), ``"depth"``, ``"height"`` and ``"dynamics"``,
        or a dictionary mapping a label to an array with one value per node of
        ``tree``. The default, ``None``, displays no information.
    :param line_width: Positive width of the branches, in pixels. The default
        is ``4``.
    :param node_size: Positive diameter of the internal nodes, in pixels. The
        leaves are drawn at half this size. A marker displaying an identifier
        is enlarged when needed to contain it. The default is ``7``.
    :param label_size: Positive font size of the node identifiers. The
        default is ``10``.
    :param n_clusters: Number of clusters to color. Values greater than one
        cut the tree into that many clusters (see above); the default, ``0``,
        disables cluster coloring.
    :param collapse_clusters: If ``True``, each cluster is drawn as a single
        node (see above). Requires ``n_clusters > 1``. The default is
        ``False``.
    :param image: Optional grayscale image with shape ``(height, width)``, or
        color image with shape ``(height, width, 3)`` or
        ``(height, width, 4)``, from which the tree was computed. It defines
        the position of the leaves and is displayed under the tree. If
        ``None``, the leaves are placed on an automatic near-square grid and
        no image is displayed.
    :param z_scale: Positive finite factor applied to the node altitudes. Use
        a small value when altitudes are large compared to the image size.
        The default is ``1.0``.
    :param node_placement: Position of the internal nodes in the
        :math:`(x, y)` plane: ``"centroid"`` for the centroid of their
        descendant leaves, or ``"midpoint"`` for the mean of their children
        (see above). The default is ``"centroid"``.
    :param highlight: What hovering a node highlights: ``"region"`` for the
        contour of its region in the image (only when ``image`` is given),
        ``"subtree"`` for the branches and markers of its subtree, ``"all"``
        (or ``True``) for both, and ``False`` for nothing. The default is
        ``"all"``.
    :param show_walls: If ``True``, display the two light gray vertical
        background planes (perpendicular to the x and y axes) and the altitude
        axis, whose graduations are drawn as lines on these planes. If
        ``False``, hide both, which leaves only the tree above its image (or
        its floor). The default is ``True``.
    :param colorblind: If ``True``, use colors that stay distinguishable with
        the common color vision deficiencies for the clusters without image
        (the muted palette of Paul Tol), the branches below and above the cut (without
        ``collapse_clusters``), and the hover highlight (dark red instead of magenta). The default is
        ``False``.
    :return: A :class:`plotly.graph_objects.Figure` with the interactive 3D
        plot.
    """
    assert __plotly_available, "The 3D plot requires plotly"

    # Validation and per-node values
    _check_positive_numbers(line_width=line_width, node_size=node_size,
                            label_size=label_size, z_scale=z_scale)
    show_internal_labels, show_leaf_labels = _get_targets(show_node_labels, "show_node_labels")
    altitudes = _get_altitudes(tree, altitudes)
    extra_infos = _get_node_extra_info(tree, altitudes, extra_info)
    highlight_region, highlight_subtree = _get_targets(
        highlight, "highlight", ("region", "subtree"), if_true=(True, True))
    _check_booleans(show_walls=show_walls, colorblind=colorblind)
    clusters = _get_clusters_3d(tree, altitudes, n_clusters, collapse_clusters)
    num_leaves = tree.num_leaves()
    if show_leaf_labels and not collapse_clusters and num_leaves > 50:
        warnings.warn(
            f"Displaying the labels of {num_leaves} leaves makes the figure slow "
            "and unreadable.", stacklevel=2)

    # 3D layout
    leaf_xy, pixel_colors, grid_width = _get_leaf_layout_3d(image, num_leaves)
    positions = _get_node_positions_3d(tree, leaf_xy, altitudes, z_scale, node_placement)
    node_ids = np.arange(tree.num_vertices())
    leaves = node_ids < num_leaves
    show_labels = np.where(leaves, show_leaf_labels, show_internal_labels)
    hover_texts = _get_hover_texts(node_ids, altitudes, num_leaves, extra_infos)
    marker_sizes = np.where(
        leaves,
        _get_marker_sizes(node_ids, show_leaf_labels, node_size / 2, label_size),
        _get_marker_sizes(node_ids, show_internal_labels, node_size, label_size))
    fill_colors, line_colors = _get_node_colors_3d(leaves, show_labels)
    drawn = np.ones(len(node_ids), dtype=bool)
    is_cluster_root = np.zeros(len(node_ids), dtype=bool)
    if clusters is not None:
        cluster_colors = _get_cluster_colors_3d(clusters, pixel_colors, colorblind)
        cluster_css = np.asarray([_get_css_color(color) for color in cluster_colors],
                                 dtype=object)
        roots = clusters["roots"]
        is_cluster_root[roots] = True
        in_cluster = clusters["node_clusters"] >= 0
        hover_texts[in_cluster] = [
            f"{text}<br>Cluster: {cluster}" for text, cluster in
            zip(hover_texts[in_cluster], clusters["node_clusters"][in_cluster])]
        if collapse_clusters:
            drawn = clusters["above_cut"] | is_cluster_root
            positions[:, :2] = _get_collapsed_node_xy_3d(tree, positions[:, :2], leaf_xy,
                                                         clusters, node_placement)
        # The fill of the markers (or their outline, when they display a label) takes
        # the color of their cluster
        node_colors = cluster_css[clusters["node_clusters"][in_cluster]]
        fill_colors[in_cluster] = np.where(show_labels[in_cluster], "white", node_colors)
        line_colors[in_cluster] = np.where(show_labels[in_cluster], node_colors,
                                           line_colors[in_cluster])
        marker_sizes[roots] = np.maximum(
            marker_sizes[roots], _get_cluster_marker_sizes(
                clusters, num_leaves, node_size, collapse_clusters))
        if collapse_clusters:
            # Each cluster replaces its leaves: its node lies on the image, at the leaf
            # level raised by its radius (the markers are disks facing the camera, half
            # hidden by the image if centered on it)
            positions[roots, 2] = positions[0, 2] + _get_marker_radii_3d(
                positions, marker_sizes[roots])
            if pixel_colors is not None:
                # On its superpixel, of the same color, a node is only visible by its
                # outline: white on a dark superpixel, black on a light one
                dark = cluster_colors @ [0.299, 0.587, 0.114] < 128
                line_colors[roots] = np.where(show_labels[roots], line_colors[roots],
                                              np.where(dark, "white", "black"))
    branch_paths = _get_branch_paths_3d(tree, positions, marker_sizes)
    branch_paths[~drawn[:-1]] = np.nan  # branches of the nodes hidden in their cluster
    image_z = positions[0, 2] - 0.05  # just below the leaves, so as not to hide them
    tick_altitudes = _get_altitude_ticks(altitudes[num_leaves:])

    # Drawing
    fig = go.Figure()
    if pixel_colors is None:
        _add_plane_3d(fig, leaf_xy, image_z)
    elif clusters is None:
        _add_plane_3d(fig, positions[leaves], image_z, pixel_colors)
    else:
        leaf_clusters = clusters["node_clusters"][:num_leaves]
        _add_plane_3d(fig, positions[leaves], image_z, cluster_colors[leaf_clusters])
        _add_region_contours_3d(fig, leaf_clusters, grid_width, image_z)
    if clusters is None or collapse_clusters:
        # Collapsed clusters: only the branches above the cut are drawn, in the usual color
        _add_branches_3d(fig, branch_paths, line_width)
    else:
        # Two colors showing the cut: the branches inside the clusters, and the branches
        # above the cut, the branches of the cluster roots included
        below_color, above_color = _CUT_COLORS_3D[colorblind]
        below_cut = ~clusters["above_cut"][:-1] & ~is_cluster_root[:-1]
        _add_branches_3d(fig, np.where(below_cut[:, None, None], np.nan, branch_paths),
                         line_width, color=above_color, name="Branches above the cut")
        _add_branches_3d(fig, branch_paths[below_cut], line_width, color=below_color,
                         name="Branches below the cut")
    node_traces = []
    for name, mask in (("Leaves", leaves & drawn & ~is_cluster_root),
                       ("Internal nodes", ~leaves & drawn & ~is_cluster_root),
                       ("Clusters", is_cluster_root)):
        if not np.any(mask):
            continue
        node_traces.append((len(fig.data), node_ids[mask], fill_colors[mask]))
        _add_nodes(fig, positions[mask], node_ids[mask], hover_texts[mask],
                   marker_sizes[mask], show_labels=show_labels[mask],
                   fill_color=fill_colors[mask], line_color=line_colors[mask],
                   label_size=label_size, name=name)
    highlight_script = None
    if (highlight_region and pixel_colors is not None) or highlight_subtree:
        highlight_script = _add_highlight_3d(
            fig, tree, grid_width, image_z, line_width, branch_paths, node_traces,
            highlight_region=highlight_region and pixel_colors is not None,
            highlight_subtree=highlight_subtree, colorblind=colorblind)

    _update_layout_3d(fig, title=title, tick_values=tick_altitudes * z_scale,
                      tick_texts=[f"{value:.4g}" for value in tick_altitudes],
                      show_walls=show_walls)

    if show_fig:
        fig.show(post_script=highlight_script)
    return fig
