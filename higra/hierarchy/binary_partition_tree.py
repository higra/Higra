############################################################################
# Copyright ESIEE Paris (2018)                                             #
#                                                                          #
# Contributor(s) : Benjamin Perret                                         #
#                                                                          #
# Distributed under the terms of the CECILL-B License.                     #
#                                                                          #
# The full license is in the file LICENSE, distributed with this software. #
############################################################################

import higra as hg
import numpy as np


def binary_partition_tree_complete_linkage(graph, edge_weights):
    """
    Compute the binary partition tree of the given edge weighted graph with the complete linkage distance, also called
    maximum linkage distance.

    Given a graph :math:`G=(V, E)` with edge weights :math:`w`, the complete linkage distance :math:`d(X,Y)` between two
    adjacent clusters (sets of vertices) :math:`X` and :math:`Y` is the largest weight of the edges linking :math:`X`
    and :math:`Y`:

    .. math::

        d(X,Y) = \\max \\{w(\\{x,y\\}) \\mid x \\in X, y \\in Y, \\{x,y\\} \\in E \\}

    Starting from the partition of :math:`V` into singletons, the two adjacent clusters with the smallest distance are
    merged, and this is repeated until a single cluster remains. The tree represents these merges: its leaves are the
    vertices of :math:`G`, and each non-leaf node is the union of its two children, which are the two clusters merged
    at this step. The tree is thus binary, with :math:`|V|` leaves and :math:`|V| - 1` non-leaf nodes. The altitude of
    a leaf is 0 and the altitude of a non-leaf node is the distance between its two children. The altitude of a
    non-leaf node is greater than or equal to the altitudes of its non-leaf children: if the edge weights are
    non-negative, the altitudes are thus non-decreasing from the leaves to the root.

    When several pairs of clusters are at the smallest distance, the order in which they are merged is not specified.

    The graph must be connected, otherwise a ``RuntimeError`` is raised. It must not contain self-loops nor multiple
    edges between the same two vertices.

    :Complexity:

    The computation takes :math:`\\mathcal{O}((m + K)\\log(m))` time, where :math:`m` is the number of edges of the
    graph and :math:`K` is the sum, over all the merges, of the number of clusters adjacent to one of the two merged
    clusters. As :math:`K` and :math:`m` are smaller than :math:`n^2`, where :math:`n` is the number of vertices of the
    graph, the worst case time complexity is :math:`\\mathcal{O}(n^2\\log(n))`.

    :Example:

    Consider the following graph, whose edges are labelled with their weights:

    .. code-block:: text

             (0)
            /   \\
           4     9
          /       \\
        (1)-- 3 --(2)
         | \\       |
         7   11    8
         |     \\   |
        (3)-- 5 --(4)

    .. code-block:: python

        graph = hg.UndirectedGraph(5)
        graph.add_edges((0, 0, 1, 1, 1, 2, 3),
                        (1, 2, 2, 3, 4, 4, 4))
        edge_weights = np.asarray((4, 9, 3, 7, 11, 8, 5))
        tree, altitudes = hg.binary_partition_tree_complete_linkage(graph, edge_weights)
        tree.parents()
        # array([7, 5, 5, 6, 6, 7, 8, 8, 8])
        altitudes
        # array([ 0.,  0.,  0.,  0.,  0.,  3.,  5.,  9., 11.], dtype=float32)

    The vertices 1 and 2, linked by the edge of smallest weight, are merged first, at altitude 3 (node 5). The distances
    from :math:`\\{1, 2\\}` to :math:`\\{0\\}`, :math:`\\{3\\}` and :math:`\\{4\\}` are then :math:`\\max(4, 9) = 9`, 7
    and :math:`\\max(11, 8) = 11`: the smallest distance is the weight 5 of the edge between the vertices 3 and 4,
    which are merged next, at altitude 5 (node 6), then :math:`\\{0\\}` and :math:`\\{1, 2\\}`, at altitude 9 (node 7).
    The root merges :math:`\\{0, 1, 2\\}` and :math:`\\{3, 4\\}`, at altitude :math:`\\max(7, 11, 8) = 11`.

    :param graph: input graph (:class:`~higra.UndirectedGraph`), connected, without self-loops nor multiple edges
    :param edge_weights: edge weights of the input graph (1d array with one element per edge)
    :return: a tree (Concept :class:`~higra.CptHierarchy`, whose leaf graph is :attr:`graph`) and its node altitudes (a
        1d array with one element per node of the tree, of dtype ``float64`` if :attr:`edge_weights` has dtype
        ``float64``, and ``float32`` otherwise)
    """

    tree, altitudes = hg.cpp._binary_partition_tree_complete_linkage(graph, edge_weights)

    hg.CptHierarchy.link(tree, graph)

    return tree, altitudes


def binary_partition_tree_average_linkage(graph, edge_weights, edge_weight_weights=None):
    """
    Compute the binary partition tree of the given edge weighted graph with the average linkage distance.

    Given a graph :math:`G=(V, E)` with edge weights :math:`w` and positive weights :math:`w_2` associated to the edge
    weights, the average linkage distance :math:`d(X,Y)` between two adjacent clusters (sets of vertices) :math:`X` and
    :math:`Y` is the weighted mean of the weights of the edges linking :math:`X` and :math:`Y`:

    .. math::

        d(X,Y) = \\frac{1}{Z} \\sum_{x \\in X, y \\in Y, \\{x,y\\} \\in E} w(\\{x,y\\}) \\times w_2(\\{x,y\\})

    with :math:`Z = \\sum_{x \\in X, y \\in Y, \\{x,y\\} \\in E} w_2(\\{x,y\\})`. The weights :math:`w_2` are given by
    :attr:`edge_weight_weights`. By default, they are all equal to 1 and :math:`d(X,Y)` is the arithmetic mean of the
    weights of the edges linking :math:`X` and :math:`Y`.

    Starting from the partition of :math:`V` into singletons, the two adjacent clusters with the smallest distance are
    merged, and this is repeated until a single cluster remains. The tree represents these merges: its leaves are the
    vertices of :math:`G`, and each non-leaf node is the union of its two children, which are the two clusters merged
    at this step. The tree is thus binary, with :math:`|V|` leaves and :math:`|V| - 1` non-leaf nodes. The altitude of
    a leaf is 0 and the altitude of a non-leaf node is the distance between its two children. The altitude of a
    non-leaf node is greater than or equal to the altitudes of its non-leaf children, up to floating-point rounding
    errors: if the edge weights are non-negative, the altitudes are thus non-decreasing from the leaves to the root.

    When several pairs of clusters are at the smallest distance, the order in which they are merged is not specified.

    The graph must be connected, otherwise a ``RuntimeError`` is raised. It must not contain self-loops nor multiple
    edges between the same two vertices.

    :Complexity:

    The computation takes :math:`\\mathcal{O}((m + K)\\log(m))` time, where :math:`m` is the number of edges of the
    graph and :math:`K` is the sum, over all the merges, of the number of clusters adjacent to one of the two merged
    clusters. As :math:`K` and :math:`m` are smaller than :math:`n^2`, where :math:`n` is the number of vertices of the
    graph, the worst case time complexity is :math:`\\mathcal{O}(n^2\\log(n))`.

    :Example:

    Consider the following graph, whose edges are labelled with their weights:

    .. code-block:: text

             (0)
            /   \\
           4     9
          /       \\
        (1)-- 3 --(2)
         | \\       |
         7   11    8
         |     \\   |
        (3)-- 5 --(4)

    .. code-block:: python

        graph = hg.UndirectedGraph(5)
        graph.add_edges((0, 0, 1, 1, 1, 2, 3),
                        (1, 2, 2, 3, 4, 4, 4))
        edge_weights = np.asarray((4, 9, 3, 7, 11, 8, 5))
        tree, altitudes = hg.binary_partition_tree_average_linkage(graph, edge_weights)
        tree.parents()
        # array([7, 5, 5, 6, 6, 7, 8, 8, 8])
        altitudes
        # array([0.      , 0.      , 0.      , 0.      , 0.      , 3.      ,
        #        5.      , 6.5     , 8.666667], dtype=float32)

    The vertices 1 and 2, linked by the edge of smallest weight, are merged first, at altitude 3 (node 5). The distances
    from :math:`\\{1, 2\\}` to :math:`\\{0\\}`, :math:`\\{3\\}` and :math:`\\{4\\}` are then
    :math:`(4 + 9) / 2 = 6.5`, 7 and :math:`(11 + 8) / 2 = 9.5`: the smallest distance is the weight 5 of the edge
    between the vertices 3 and 4, which are merged next, at altitude 5 (node 6), then :math:`\\{0\\}` and
    :math:`\\{1, 2\\}`, at altitude 6.5 (node 7). The root merges :math:`\\{0, 1, 2\\}` and :math:`\\{3, 4\\}`, at
    altitude :math:`(7 + 11 + 8) / 3 \\approx 8.667`.

    With a weight of 3 for the edge :math:`\\{1, 3\\}`, the altitude of the root becomes
    :math:`(3 \\times 7 + 11 + 8) / 5 = 8`:

    .. code-block:: python

        edge_weight_weights = np.asarray((1, 1, 1, 3, 1, 1, 1))
        tree, altitudes = hg.binary_partition_tree_average_linkage(graph, edge_weights, edge_weight_weights)
        altitudes
        # array([0. , 0. , 0. , 0. , 0. , 3. , 5. , 6.5, 8. ], dtype=float32)

    :param graph: input graph (:class:`~higra.UndirectedGraph`), connected, without self-loops nor multiple edges
    :param edge_weights: edge weights of the input graph (1d array with one element per edge)
    :param edge_weight_weights: positive weights of the edge weights of the input graph (1d array with one element per
        edge, default to an array of ones)
    :return: a tree (Concept :class:`~higra.CptHierarchy`, whose leaf graph is :attr:`graph`) and its node altitudes (a
        1d array with one element per node of the tree, of dtype ``float64`` if :attr:`edge_weights` or
        :attr:`edge_weight_weights` has dtype ``float64``, and ``float32`` otherwise)
    """

    if edge_weight_weights is None:
        edge_weight_weights = np.ones_like(edge_weights)
    else:
        edge_weights, edge_weight_weights = hg.cast_to_common_type(edge_weights, edge_weight_weights)

    tree, altitudes = hg.cpp._binary_partition_tree_average_linkage(graph, edge_weights, edge_weight_weights)

    hg.CptHierarchy.link(tree, graph)

    return tree, altitudes


def binary_partition_tree_exponential_linkage(graph, edge_weights, alpha, edge_weight_weights=None):
    """
    Compute the binary partition tree of the given edge weighted graph with the exponential linkage distance.

    Given a graph :math:`G=(V, E)` with edge weights :math:`w`, positive weights :math:`w_2` associated to the edge
    weights and a real parameter :math:`\\alpha`, the exponential linkage distance :math:`d(X,Y)` between two adjacent
    clusters (sets of vertices) :math:`X` and :math:`Y` is

    .. math::

        d(X,Y) = \\frac{1}{Z} \\sum_{x \\in X, y \\in Y, \\{x,y\\} \\in E}
        w_2(\\{x,y\\}) \\times \\exp(\\alpha \\times w(\\{x,y\\})) \\times w(\\{x,y\\})

    with :math:`Z = \\sum_{x \\in X, y \\in Y, \\{x,y\\} \\in E} w_2(\\{x,y\\}) \\times \\exp(\\alpha \\times
    w(\\{x,y\\}))`. The weights :math:`w_2` are given by :attr:`edge_weight_weights`. By default, they are all equal to
    1.

    :math:`d(X,Y)` is a weighted mean of the weights of the edges linking :math:`X` and :math:`Y`, which gives more
    importance to the largest weights if :math:`\\alpha > 0`, and to the smallest weights if :math:`\\alpha < 0`. In
    particular:

    - if :math:`\\alpha = 0`, :math:`d` is the average linkage distance: the result is the one of
      :func:`~higra.binary_partition_tree_average_linkage`;
    - when :math:`\\alpha` tends to :math:`+\\infty`, :math:`d` tends to the complete linkage distance. If
      :math:`\\alpha = +\\infty`, the result is computed with :func:`~higra.binary_partition_tree_complete_linkage`;
      and
    - when :math:`\\alpha` tends to :math:`-\\infty`, :math:`d` tends to the single linkage distance. If
      :math:`\\alpha = -\\infty`, the result is computed with :func:`~higra.binary_partition_tree_single_linkage`.

    If :math:`\\alpha` is infinite, :attr:`edge_weight_weights` only determines the dtype of the altitudes (see the
    returned value).

    Starting from the partition of :math:`V` into singletons, the two adjacent clusters with the smallest distance are
    merged, and this is repeated until a single cluster remains. The tree represents these merges: its leaves are the
    vertices of :math:`G`, and each non-leaf node is the union of its two children, which are the two clusters merged
    at this step. The tree is thus binary, with :math:`|V|` leaves and :math:`|V| - 1` non-leaf nodes. The altitude of
    a leaf is 0 and the altitude of a non-leaf node is the distance between its two children. The altitude of a
    non-leaf node is greater than or equal to the altitudes of its non-leaf children, up to floating-point rounding
    errors: if the edge weights are non-negative, the altitudes are thus non-decreasing from the leaves to the root.

    When several pairs of clusters are at the smallest distance, the order in which they are merged is not specified.

    The graph must be connected, otherwise a ``RuntimeError`` is raised. It must not contain self-loops nor multiple
    edges between the same two vertices.

    .. warning::

        For a finite non-zero :math:`\\alpha`, :math:`\\alpha` and the values
        :math:`\\exp(\\alpha \\times w(\\{x,y\\}))` are computed with the dtype of the returned altitudes
        (``float32`` or ``float64``). If :math:`|\\alpha \\times w(\\{x,y\\})|` is too large, they overflow or underflow
        and the result is meaningless.

    :See:

         Nishant Yadav, Ari Kobren, Nicholas Monath, Andrew Mccallum.
         `Supervised Hierarchical Clustering with Exponential Linkage <http://proceedings.mlr.press/v97/yadav19a.html>`_
         Proceedings of the 36th International Conference on Machine Learning, PMLR 97:6973-6983, 2019.

    :Complexity:

    The computation takes :math:`\\mathcal{O}((m + K)\\log(m))` time, where :math:`m` is the number of edges of the
    graph and :math:`K` is the sum, over all the merges, of the number of clusters adjacent to one of the two merged
    clusters. As :math:`K` and :math:`m` are smaller than :math:`n^2`, where :math:`n` is the number of vertices of the
    graph, the worst case time complexity is :math:`\\mathcal{O}(n^2\\log(n))`. If :math:`\\alpha = -\\infty`, the
    computation takes :math:`\\mathcal{O}(m\\log(m))` time (see :func:`~higra.binary_partition_tree_single_linkage`).

    :Example:

    Consider the following graph, whose edges are labelled with their weights:

    .. code-block:: text

             (0)
            /   \\
           4     9
          /       \\
        (1)-- 3 --(2)
         | \\       |
         7   11    8
         |     \\   |
        (3)-- 5 --(4)

    .. code-block:: python

        graph = hg.UndirectedGraph(5)
        graph.add_edges((0, 0, 1, 1, 1, 2, 3),
                        (1, 2, 2, 3, 4, 4, 4))
        edge_weights = np.asarray((4., 9., 3., 7., 11., 8., 5.))
        tree, altitudes = hg.binary_partition_tree_exponential_linkage(graph, edge_weights, 1)
        tree.parents()
        # array([7, 5, 5, 6, 6, 7, 8, 8, 8])
        altitudes
        # array([ 0.        ,  0.        ,  0.        ,  0.        ,  0.        ,
        #         3.        ,  5.        ,  8.96653575, 10.79157083])

    The vertices 1 and 2, linked by the edge of smallest weight, are merged first, at altitude 3 (node 5). With
    :math:`\\alpha = 1`, the distance between :math:`\\{1, 2\\}` and :math:`\\{0\\}` is
    :math:`(4e^4 + 9e^9) / (e^4 + e^9) \\approx 8.967`, close to the largest weight 9: the vertices 3 and 4 are merged
    before (node 6), and the tree is the same as with the complete linkage distance.

    With :math:`\\alpha = -1`, the distance between :math:`\\{1, 2\\}` and :math:`\\{0\\}` is
    :math:`(4e^{-4} + 9e^{-9}) / (e^{-4} + e^{-9}) \\approx 4.033`, close to the smallest weight 4: the vertex 0 is
    merged with :math:`\\{1, 2\\}` before the vertices 3 and 4 are merged, and the tree is the same as with the single
    linkage distance:

    .. code-block:: python

        tree, altitudes = hg.binary_partition_tree_exponential_linkage(graph, edge_weights, -1)
        tree.parents()
        # array([6, 5, 5, 7, 7, 6, 8, 8, 8])
        altitudes
        # array([0.        , 0.        , 0.        , 0.        , 0.        ,
        #        3.        , 4.03346425, 5.        , 7.31823948])

    :param graph: input graph (:class:`~higra.UndirectedGraph`), connected, without self-loops nor multiple edges
    :param edge_weights: edge weights of the input graph (1d array with one element per edge)
    :param alpha: exponential parameter (real number, possibly infinite)
    :param edge_weight_weights: positive weights of the edge weights of the input graph (1d array with one element per
        edge, default to an array of ones)
    :return: a tree (Concept :class:`~higra.CptHierarchy`, whose leaf graph is :attr:`graph`) and its node altitudes (a
        1d array with one element per node of the tree, of dtype ``float64`` if :attr:`edge_weights` or
        :attr:`edge_weight_weights` has dtype ``float64``, and ``float32`` otherwise). If :math:`\\alpha = -\\infty`,
        the tree and its altitudes are the ones returned by :func:`~higra.binary_partition_tree_single_linkage` for
        :attr:`edge_weights` converted with :func:`~higra.cast_to_common_type` to the common type of
        :attr:`edge_weights` and :attr:`edge_weight_weights` (no conversion if :attr:`edge_weight_weights` is not
        given)
    """

    alpha = float(alpha)

    if edge_weight_weights is None:
        edge_weight_weights = np.ones_like(edge_weights)
    else:
        edge_weights, edge_weight_weights = hg.cast_to_common_type(edge_weights, edge_weight_weights)

    # special cases: improve efficiency and avoid numerical issues
    if alpha == 0:
        tree, altitudes = hg.binary_partition_tree_average_linkage(graph, edge_weights, edge_weight_weights)
    elif alpha == float('-inf'):
        tree, altitudes = hg.binary_partition_tree_single_linkage(graph, edge_weights)
    elif alpha == float('inf'):
        tree, altitudes = hg.binary_partition_tree_complete_linkage(graph, edge_weights)
    else:
        tree, altitudes = hg.cpp._binary_partition_tree_exponential_linkage(graph, edge_weights, alpha, edge_weight_weights)

    hg.CptHierarchy.link(tree, graph)

    return tree, altitudes


def binary_partition_tree_single_linkage(graph, edge_weights):
    """
    Compute the binary partition tree of the given edge weighted graph with the single linkage distance, also called
    minimum linkage distance.

    Given a graph :math:`G=(V, E)` with edge weights :math:`w`, the single linkage distance :math:`d(X,Y)` between two
    adjacent clusters (sets of vertices) :math:`X` and :math:`Y` is the smallest weight of the edges linking :math:`X`
    and :math:`Y`:

    .. math::

        d(X,Y) = \\min \\{w(\\{x,y\\}) \\mid x \\in X, y \\in Y, \\{x,y\\} \\in E \\}

    Starting from the partition of :math:`V` into singletons, the two adjacent clusters with the smallest distance are
    merged, and this is repeated until a single cluster remains. The tree represents these merges: its leaves are the
    vertices of :math:`G`, and each non-leaf node is the union of its two children, which are the two clusters merged
    at this step. The tree is thus binary, with :math:`|V|` leaves and :math:`|V| - 1` non-leaf nodes. The altitude of
    a leaf is 0 and the altitude of a non-leaf node is the distance between its two children. The altitude of a
    non-leaf node is greater than or equal to the altitudes of its non-leaf children: if the edge weights are
    non-negative, the altitudes are thus non-decreasing from the leaves to the root.

    This function is an alias for :func:`~higra.bpt_canonical` called with :attr:`graph` and :attr:`edge_weights`: the
    tree is the *canonical binary partition tree* of the graph, defined in the documentation of
    :func:`~higra.bpt_canonical`, which also details how ties are broken.

    The graph must be connected, otherwise a ``RuntimeError`` is raised.

    :Complexity:

    The computation takes :math:`\\mathcal{O}(m\\log(m))` time, where :math:`m` is the number of edges of the graph
    (see :func:`~higra.bpt_canonical`).

    :Example:

    Consider the following graph, whose edges are labelled with their weights:

    .. code-block:: text

             (0)
            /   \\
           4     9
          /       \\
        (1)-- 3 --(2)
         | \\       |
         7   11    8
         |     \\   |
        (3)-- 5 --(4)

    .. code-block:: python

        graph = hg.UndirectedGraph(5)
        graph.add_edges((0, 0, 1, 1, 1, 2, 3),
                        (1, 2, 2, 3, 4, 4, 4))
        edge_weights = np.asarray((4, 9, 3, 7, 11, 8, 5))
        tree, altitudes = hg.binary_partition_tree_single_linkage(graph, edge_weights)
        tree.parents()
        # array([6, 5, 5, 7, 7, 6, 8, 8, 8])
        altitudes
        # array([0, 0, 0, 0, 0, 3, 4, 5, 7])

    The vertices 1 and 2, linked by the edge of smallest weight, are merged first, at altitude 3 (node 5). The distance
    between :math:`\\{1, 2\\}` and :math:`\\{0\\}` is then :math:`\\min(4, 9) = 4`: the vertex 0 is merged with
    :math:`\\{1, 2\\}` at altitude 4 (node 6), then the vertices 3 and 4 are merged at altitude 5 (node 7). The root
    merges :math:`\\{0, 1, 2\\}` and :math:`\\{3, 4\\}`, at altitude :math:`\\min(7, 11, 8) = 7`.

    As with :func:`~higra.bpt_canonical`, the edge of the graph that led to the creation of each non-leaf node is given
    by the *mst_edge_map* of the tree: the node 6 was created by the edge 0, between the vertices 0 and 1.

    .. code-block:: python

        tree.mst_edge_map
        # array([2, 0, 6, 3])

    :param graph: input graph, connected (see :func:`~higra.bpt_canonical` for the accepted inputs)
    :param edge_weights: edge weights of the input graph
    :return: a tree (Concept :class:`~higra.CptBinaryHierarchy`) and its node altitudes, with the same dtype as
        :attr:`edge_weights`, as returned by :func:`~higra.bpt_canonical`
    """

    return hg.bpt_canonical(graph, edge_weights)


def binary_partition_tree_ward_linkage(graph, vertex_centroids, vertex_sizes=None, altitude_correction="max"):
    """
    Compute the binary partition tree of the given graph with the Ward linkage distance.

    Each vertex :math:`v` of the graph :math:`G=(V, E)` is associated to a centroid :math:`\\vec{v}` (a vector given by
    :attr:`vertex_centroids`) and to a positive size :math:`s(v)` (given by :attr:`vertex_sizes`, for example the
    number of elements represented by :math:`v`). The size :math:`|X|` of a cluster (set of vertices) :math:`X` is the
    sum of the sizes of its vertices, and its centroid :math:`\\vec{X}` is the mean of the centroids of its vertices
    weighted by their sizes:

    .. math::

        |X| = \\sum_{v \\in X} s(v) \\qquad \\textrm{and} \\qquad \\vec{X} = \\frac{1}{|X|} \\sum_{v \\in X} s(v)
        \\times \\vec{v}

    The Ward linkage distance :math:`d(X,Y)` between two adjacent clusters :math:`X` and :math:`Y` is

    .. math::

        d(X,Y) = \\frac{| X |\\times| Y |}{| X |+| Y |} \\| \\vec{X} - \\vec{Y} \\|^2

    where :math:`\\| \\cdot \\|` is the Euclidean norm.

    Starting from the partition of :math:`V` into singletons, the two adjacent clusters with the smallest distance are
    merged, and this is repeated until a single cluster remains. The tree represents these merges: its leaves are the
    vertices of :math:`G`, and each non-leaf node is the union of its two children, which are the two clusters merged
    at this step. The tree is thus binary, with :math:`|V|` leaves and :math:`|V| - 1` non-leaf nodes.

    When several pairs of clusters are at the smallest distance, the order in which they are merged is not specified.

    The distance between two merged clusters can be smaller than the distance between the children of one of them: the
    Ward distances of the nodes are not necessarily non-decreasing from the leaves to the root, unless the graph is
    complete (up to floating-point rounding errors). The altitudes of the tree are computed from these distances
    according to :attr:`altitude_correction`:

    - ``"none"``: the altitude of a leaf is 0 and the altitude of a non-leaf node is the Ward distance between its two
      children; these altitudes may decrease from a node to its parent;
    - ``"max"`` (default): the altitude of a node :math:`n` is the maximum of the Ward distances of the non-leaf nodes
      of the subtree rooted in :math:`n` (0 for a leaf); these altitudes are non-decreasing from the leaves to the
      root.

    The graph must be connected, otherwise a ``RuntimeError`` is raised. It must not contain self-loops nor multiple
    edges between the same two vertices.

    :Complexity:

    The computation takes :math:`\\mathcal{O}((m + K)(D + \\log(m)))` time, where :math:`m` is the number of edges of
    the graph, :math:`D` is the dimension of the centroids, and :math:`K` is the sum, over all the merges, of the
    number of clusters adjacent to one of the two merged clusters. As :math:`K` and :math:`m` are smaller than
    :math:`n^2`, where :math:`n` is the number of vertices of the graph, the worst case time complexity is
    :math:`\\mathcal{O}(n^2(D + \\log(n)))`.

    :Example:

    Consider the following path graph, whose vertices have the 1d centroids 0, 5 and 1 and the size 1:

    .. code-block:: text

        (0)-----(1)-----(2)
         0       5       1

    .. code-block:: python

        graph = hg.UndirectedGraph(3)
        graph.add_edges((0, 1), (1, 2))
        vertex_centroids = np.asarray(((0,), (5,), (1,)))
        tree, altitudes = hg.binary_partition_tree_ward_linkage(graph, vertex_centroids, altitude_correction="none")
        tree.parents()
        # array([4, 3, 3, 4, 4])
        altitudes
        # array([0., 0., 0., 8., 6.])

    The distance between the vertices 1 and 2 is :math:`\\frac{1}{2}(5 - 1)^2 = 8`, smaller than the distance
    :math:`\\frac{1}{2}(5 - 0)^2 = 12.5` between the vertices 0 and 1: the vertices 1 and 2 are merged first (node 3).
    The cluster :math:`\\{1, 2\\}` has the size 2 and the centroid 3. Its distance to the vertex 0 is
    :math:`\\frac{2}{3}(3 - 0)^2 = 6`, smaller than 8. With the default correction ``"max"``, the altitude of the root
    is 8:

    .. code-block:: python

        tree, altitudes = hg.binary_partition_tree_ward_linkage(graph, vertex_centroids)
        altitudes
        # array([0., 0., 0., 8., 8.])

    :param graph: input graph (:class:`~higra.UndirectedGraph`), connected, without self-loops nor multiple edges
    :param vertex_centroids: centroids of the graph vertices (2d NumPy array: one row per vertex, one column per
        dimension)
    :param vertex_sizes: positive sizes of the graph vertices (1d array with one element per vertex, default to an
        array of ones)
    :param altitude_correction: can be ``"none"`` or ``"max"`` (default), otherwise a ``RuntimeError`` is raised
    :return: a tree (Concept :class:`~higra.CptHierarchy`, whose leaf graph is :attr:`graph`) and its node altitudes (a
        1d array of dtype ``float64`` with one element per node of the tree)
    """

    if vertex_sizes is None:
        vertex_sizes = np.ones((graph.num_vertices(),), dtype=vertex_centroids.dtype)
    else:
        vertex_centroids, vertex_sizes = hg.cast_to_common_type(vertex_centroids, vertex_sizes)

    tree, altitudes = hg.cpp._binary_partition_tree_ward_linkage(graph, vertex_centroids, vertex_sizes, altitude_correction)

    hg.CptHierarchy.link(tree, graph)

    return tree, altitudes


def binary_partition_tree(graph, weight_function, edge_weights):
    """
    Compute the binary partition tree of the given edge weighted graph with a cluster distance defined by a user
    provided function.

    The algorithm works on a graph whose vertices are the current clusters, initially the vertices of the input graph,
    and whose edge weights are the distances between the clusters, initially the weights :attr:`edge_weights`. At each
    step:

    1. the algorithm finds the edge of smallest weight;
    2. the two vertices linked by this edge are merged: the new vertex is the parent of the two merged vertices in the
       tree, and its altitude is equal to the weight of this edge;
    3. for each vertex linked to one of the merged vertices, the one or two edges linking it to the merged vertices
       are replaced by a single edge linking it to the new vertex, whose weight is computed by the user provided
       function :attr:`weight_function`;
    4. this is repeated until a single vertex remains.

    The leaves of the tree are the vertices of the input graph and the altitude of a leaf is 0. The new vertices are
    numbered in creation order, starting from the number of vertices of the input graph: the index of a vertex is also
    the index of the corresponding node in the tree.

    The edge weights :attr:`edge_weights` and the function :attr:`weight_function` determine the shape of the
    hierarchy. Note that the altitudes of the constructed hierarchy are not necessarily non-decreasing from the leaves
    to the root; if needed, this can be enforced as a post processing with the function
    :func:`~higra.tree_monotonic_regression`.

    When several edges have the smallest weight, the order in which they are processed is not specified.

    The graph must be connected, otherwise a ``RuntimeError`` is raised. It must not contain self-loops nor multiple
    edges between the same two vertices.

    Classical linkage distances are already implemented, and run faster than a user defined function written in
    Python:

    - single/minimum linkage: :func:`~higra.binary_partition_tree_single_linkage`;
    - complete/maximum linkage: :func:`~higra.binary_partition_tree_complete_linkage`;
    - average linkage: :func:`~higra.binary_partition_tree_average_linkage`;
    - exponential linkage: :func:`~higra.binary_partition_tree_exponential_linkage`; and
    - Ward linkage: :func:`~higra.binary_partition_tree_ward_linkage`.

    :Weight function:

    The :attr:`weight_function` callback can be any callable object with the following signature:

    .. code-block:: python

        def weight_function(graph,              # the current state of the graph
                            fusion_edge_index,  # the edge between the two vertices being merged
                            new_region,         # the new vertex in the graph
                            merged_region1,     # the first vertex merged
                            merged_region2,     # the second vertex merged
                            new_neighbours):    # iterator on the edges to be weighted (see below)
            ...
            for n in new_neighbours:
                ...
                n.set_new_edge_weight(new_edge_value)  # define the weight of this edge

    It is called after each merge, except the last one, which leaves no vertex to link to the new vertex. When it is
    called, the new vertex has already been added to :attr:`graph`, without any edge, and the edges linking the merged
    vertices to their neighbours have not been replaced yet. Any exception raised by :attr:`weight_function` is
    propagated to the caller.

    Each element of the iterator ``new_neighbours`` represents an edge between the new vertex and another vertex of the
    graph. For each element, the following methods are available:

    - ``neighbour_vertex()``: the other vertex;
    - ``num_edges()``: 2 if both merged vertices were linked to ``neighbour_vertex()``, and 1 otherwise;
    - ``first_edge_index()``: the index of the edge linking one of the merged vertices to ``neighbour_vertex()``;
    - ``second_edge_index()``: the index of the edge linking the other merged vertex to ``neighbour_vertex()`` if
      ``num_edges() == 2``, and -1 otherwise;
    - ``set_new_edge_weight(value)``: set the weight of the new edge. **This method must be called for every element
      of** ``new_neighbours``, otherwise the weight of the new edge is undefined;
    - ``new_edge_index()``: the index of the new edge, which is equal to ``first_edge_index()``. The weighting function
      will probably have to store information about the new edge at this index.

    As the new edges reuse the indices of the replaced edges, the edge indices are always smaller than the number of
    edges of the input graph: arrays with one element per edge of the input graph are sufficient to store information
    about the edges.

    The iterator ``new_neighbours`` and its elements are only valid during the call to :attr:`weight_function`:
    they must not be stored or used after the function returns. To keep information about an edge, copy the
    values returned by its methods (for example ``n.neighbour_vertex()`` or ``n.new_edge_index()``) instead.

    The edge weights are stored with the dtype ``float64`` if :attr:`edge_weights` has dtype ``float64``, and with the
    dtype ``float32`` otherwise: the values given to ``set_new_edge_weight`` are converted to this dtype. The array
    :attr:`edge_weights` itself is only used to initialize the edge weights and is not modified by the algorithm: the
    weighting function can update it.

    :Example:

    The following example shows how to define a weighting function for the average linkage distance, assuming that:

    - ``edge_weights`` is an array containing the weight of each edge, and
    - ``edge_counts`` is an array containing the number of edges of the input graph between two clusters: initially 1
      for each edge, but this will increase when clusters are merged.

    When a merge happens, there are two possibilities. Consider that we have three clusters :math:`A`, :math:`B`, and
    :math:`C` and that we are merging :math:`A` and :math:`B` to obtain the new cluster :math:`D`.

    - If there is an edge of weight :math:`w_{AC}` and multiplicity :math:`c_{AC}` between :math:`A` and :math:`C` but
      there is no edge between :math:`B` and :math:`C`, then the new graph contains an edge between :math:`D` and
      :math:`C` such that :math:`w_{DC}=w_{AC}` and :math:`c_{DC}=c_{AC}`. (The situation is similar if the edge is
      between :math:`B` and :math:`C`.)
    - If there is an edge between :math:`A` and :math:`C` and an edge between :math:`B` and :math:`C`, then the new
      graph contains an edge between :math:`D` and :math:`C` such that
      :math:`w_{DC} = \\frac{w_{AC} \\times c_{AC} + w_{BC} \\times c_{BC}}{c_{AC} + c_{BC}}` and
      :math:`c_{DC}=c_{AC} + c_{BC}`.

    Consider the following graph, whose edges are labelled with their weights:

    .. code-block:: text

             (0)
            /   \\
           4     9
          /       \\
        (1)-- 3 --(2)
         | \\       |
         7   11    8
         |     \\   |
        (3)-- 5 --(4)

    .. code-block:: python

        graph = hg.UndirectedGraph(5)
        graph.add_edges((0, 0, 1, 1, 1, 2, 3),
                        (1, 2, 2, 3, 4, 4, 4))
        edge_weights = np.asarray((4., 9., 3., 7., 11., 8., 5.))
        edge_counts = np.ones(7)

        def weighting_function_average_linkage(graph, fusion_edge_index, new_region, merged_region1, merged_region2,
                                               new_neighbours):
            for n in new_neighbours:
                if n.num_edges() > 1:
                    new_count = edge_counts[n.first_edge_index()] + edge_counts[n.second_edge_index()]
                    new_weight = (edge_weights[n.first_edge_index()] * edge_counts[n.first_edge_index()]
                                  + edge_weights[n.second_edge_index()] * edge_counts[n.second_edge_index()]) \\
                                 / new_count
                else:
                    new_count = edge_counts[n.first_edge_index()]
                    new_weight = edge_weights[n.first_edge_index()]

                n.set_new_edge_weight(new_weight)
                edge_weights[n.new_edge_index()] = new_weight
                edge_counts[n.new_edge_index()] = new_count

        tree, altitudes = hg.binary_partition_tree(graph, weighting_function_average_linkage, edge_weights)
        tree.parents()
        # array([7, 5, 5, 6, 6, 7, 8, 8, 8])
        altitudes
        # array([0.        , 0.        , 0.        , 0.        , 0.        ,
        #        3.        , 5.        , 6.5       , 8.66666667])

    The result is the same as with :func:`~higra.binary_partition_tree_average_linkage`. The arrays ``edge_weights``
    and ``edge_counts`` are modified by the weighting function.

    :Complexity:

    Without the time spent in :attr:`weight_function`, the computation takes :math:`\\mathcal{O}((m + K)\\log(m))`
    time, where :math:`m` is the number of edges of the graph and :math:`K` is the sum, over all the merges, of the
    number of clusters adjacent to one of the two merged clusters, which is also the total number of elements given to
    :attr:`weight_function` in ``new_neighbours``. As :math:`K` and :math:`m` are smaller than :math:`n^2`, where
    :math:`n` is the number of vertices of the graph, the worst case time complexity is
    :math:`\\mathcal{O}(n^2\\log(n))`. The computation can be much faster on sparse graphs where the merged clusters
    have few neighbours.

    .. warning::

        This function uses a Python callback (the :attr:`weight_function`) that is called frequently by the algorithm:
        performances will be far from optimal. Please consider a C++ implementation if it is too slow (see this
        `helper project <https://github.com/higra/Higra-cppextension-cookiecutter>`_ ).

    :param graph: input graph (:class:`~higra.UndirectedGraph`), connected, without self-loops nor multiple edges
    :param weight_function: callable object computing the weights of the new edges (see detailed description above)
    :param edge_weights: initial edge weights of the input graph (1d array with one element per edge)
    :return: a tree (Concept :class:`~higra.CptHierarchy`, whose leaf graph is :attr:`graph`) and its node altitudes (a
        1d array with one element per node of the tree, of dtype ``float64`` if :attr:`edge_weights` has dtype
        ``float64``, and ``float32`` otherwise)
    """
    tree, altitudes = hg.cpp._binary_partition_tree(graph, edge_weights, weight_function)

    hg.CptHierarchy.link(tree, graph)

    return tree, altitudes
