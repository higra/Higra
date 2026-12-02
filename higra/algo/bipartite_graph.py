############################################################################
# Copyright ESIEE Paris (2023)                                             #
#                                                                          #
# Contributor(s) : Benjamin Perret                                         #
#                                                                          #
# Distributed under the terms of the CECILL-B License.                     #
#                                                                          #
# The full license is in the file LICENSE, distributed with this software. #
############################################################################

import warnings

import higra as hg
import numpy as np


def is_bipartite_graph(graph, return_coloring=True):
    """
    Test if a graph is bipartite and return a coloring if it is bipartite.

    A bipartite graph is a graph whose vertices can be divided into two disjoint and independent sets
    :math:`X` and :math:`Y` such that every edge connects a vertex in :math:`X` to one in :math:`Y`.

    If the graph is bipartite, the function returns the value ``True`` and an array of colors.
    For any vertex :math:`v`, :math:`color[v] == 0` if :math:`v` belongs to :math:`X` and
    :math:`color[v] == 1` if :math:`v` belongs to :math:`Y`.
    Note that the coloring is not unique, the algorithm returns any valid coloring.

    If the graph is not bipartite, the function returns the value ``False`` and an empty array.

    The input graph can either be:

       - an :class:`~higra.UndirectedGraph` or
       - a triplet of two arrays and an integer (sources, targets, num_vertices)
         defining all the edges of the graph and its number of vertices

    :Examples:

    Example with an undirected graph:

        >>> g = hg.UndirectedGraph(6)
        >>> g.add_edges([0, 0, 4, 2], [1, 4, 3, 3])
        >>> hg.is_bipartite_graph(g)
        (True, array([0, 1, 1, 0, 1, 0]))

    Example with a list of edges:

        >>> hg.is_bipartite_graph(([0, 0, 1, 1, 2, 1, 5], [3, 4, 3, 5, 5, 4, 4], 6))
        (False, array([]))

    :Complexity:

    If the graph is provided as an undirected graph, the algorithm is implemented using a depth first search.
    Its runtime complexity is :math:`O(|V| + |E|)` where :math:`|V|` is the number of vertices and :math:`|E|`
    the number of edges of the graph.

    If the graph is provided as a list of edges (sources, targets, num_vertices), the algorithm is implemented
    using a union find approach. Its runtime complexity is :math:`O(|E|\\times \\alpha(|V|))` time,
    where :math:`\\alpha` is the inverse of the single-valued Ackermann function.

    :param graph: an undirected graph or a triplet of two arrays and an integer (sources, targets, num_vertices)
    :param return_coloring: if True returns a pair (is_bipartite, coloring), otherwise returns only is_bipartite where
           is_bipartite is a boolean and coloring is a 1D array indicating the color of each vertex
    :return: (is_bipartite, coloring) or is_bipartite
    """
    if type(graph) is hg.UndirectedGraph:
        res, coloring = hg.cpp._is_bipartite_graph(graph)
    else:
        try:
            sources = graph[0]
            targets = graph[1]
            num_vertices = graph[2]
            res, coloring = hg.cpp._is_bipartite_graph(sources, targets, num_vertices)
        except Exception as e:
            raise TypeError("graph must be an undirected graph or a tuple (sources, targets, num_vertices)", e)

    if return_coloring:
        return res, coloring
    return res


def bipartite_graph_matching(graph, edge_weights):
    """
    Computes a maximum cardinality matching of minimum weight in a bipartite graph.

    A matching is a set of edges such that no two edges share a vertex. Among the matchings of the graph that contain
    the largest possible number of edges, this function returns one whose sum of edge weights is minimal.
    The two sides of the graph may have different sizes and the graph does not need to have a perfect matching:
    some vertices may remain unmatched.

    The input graph can either be:

       - an :class:`~higra.UndirectedGraph` or
       - a triplet of two arrays and an integer (sources, targets, num_vertices)
         defining all the edges of the graph and its number of vertices

    The input graph must be bipartite (see :func:`~higra.is_bipartite_graph`).

    Edge weights are integers of any sign, one per edge, given as an array of any integer dtype or as a list of
    Python integers of any magnitude. Floating point weights are truncated to ``int64`` and a ``RuntimeWarning`` is
    emitted; NaN, infinite weights, and weights outside the range of ``int64`` after truncation raise a
    ``ValueError``.

    Only the range of the weights matters, not their magnitude. It is limited by the size of the graph: a
    ``ValueError`` is raised when it is too large.
    Let :math:`|V|` be the number of vertices of the graph, and :math:`w_{min}` and :math:`w_{max}` the smallest and
    largest edge weights. The weights are always accepted if :math:`|V|(|V|(w_{max} - w_{min}) + 2) \\leq 2^{50}`,
    that is, roughly, if the range of the weights multiplied by the square of the number of vertices is below
    :math:`10^{15}`. For example, a graph with 20,000 vertices accepts any range of weights up to about
    :math:`2.8 \\times 10^6`. Graphs whose two sides have very different sizes accept larger ranges. Larger weights
    must be rescaled first.

    This function is implemented using the CSA library by Andrew V. Goldberg and Robert Kennedy, see
    `https://github.com/rick/CSA <https://github.com/rick/CSA>`_. It is based on a push-relabel method.

    :Examples:

    Example with an undirected graph:

        >>> g = hg.UndirectedGraph(7)
        >>> g.add_edges([5, 5, 1, 1, 4, 6], [2, 3, 2, 3, 0, 0])
        >>> weights = np.asarray([1, 2, 2, 5, 8, 5])
        >>> np.sort(hg.bipartite_graph_matching(g, weights))
        array([1, 2, 5])

    Example with a list of edges:

        >>> np.sort(hg.bipartite_graph_matching(([5, 5, 1, 1, 4, 6], [2, 3, 2, 3, 0, 0], 7), [1, 2, 2, 5, 8, 5]))
        array([1, 2, 5])

    :param graph: an undirected graph or a triplet of two arrays and an integer (sources, targets, num_vertices),
           must be bipartite
    :param edge_weights: an array or a list containing one weight per edge of the graph
    :return: the indices (``int64``) of the edges of the matching, in no particular order
    :raises ValueError: if the graph is not bipartite, if the number of weights differs from the number of edges,
            if a floating point weight is NaN, infinite or outside the range of ``int64``, or if the range of the
            weights is too large for the size of the graph
    :raises TypeError: if ``graph`` is neither an undirected graph nor a triplet (sources, targets, num_vertices)
    """

    check, coloring = is_bipartite_graph(graph)

    if type(graph) is hg.UndirectedGraph:
        sources, targets = graph.edge_list()
        num_vertices = graph.num_vertices()
        num_edges = graph.num_edges()
    else:
        try:
            sources = graph[0]
            targets = graph[1]
            num_vertices = graph[2]
            num_edges = len(sources)

            if len(targets) != num_edges:
                raise ValueError("sources and targets must have the same length")

        except Exception as e:
            raise TypeError("graph must be an undirected graph or a tuple (sources, targets, num_vertices)", e)

    edge_weights = _edge_weights_as_integers(edge_weights, num_edges)

    if not check:
        raise ValueError("graph must be bipartite")

    if num_edges == 0:
        return np.array([], dtype=np.int64)

    # Shifting all the weights by the same value changes the weight of every matching of a given cardinality by
    # the same amount. In the penalized problem (see _penalized_bipartite_matching), each matched edge gains
    # penalty - weight. The shifted weights are in [0, max - min] and penalty > k * (max - min), where k is an
    # upper bound on the cardinality of a matching: one more edge gains more than any weight saved on the at most
    # k other edges, so the best penalized matching is a maximum cardinality matching of minimum weight.
    # The extrema are taken on the original integer values, before any conversion.
    lowest_weight = int(edge_weights.min())
    weight_range = int(edge_weights.max()) - lowest_weight
    rhs_size = int(np.count_nonzero(coloring))
    lhs_size = int(num_vertices) - rhs_size
    penalty = min(lhs_size, rhs_size) * weight_range + 1

    # checked before the shift below: the shifted weights are in [0, weight_range] and fit in int64
    _check_matching_domain(num_vertices, penalty)

    if edge_weights.dtype == object:
        # Python integers: the subtraction is exact
        shifted_weights = (edge_weights - lowest_weight).astype(np.int64)
    elif np.issubdtype(edge_weights.dtype, np.unsignedinteger):
        # subtracting in the unsigned dtype is exact since every weight is at least lowest_weight
        shifted_weights = (edge_weights - edge_weights.dtype.type(lowest_weight)).astype(np.int64)
    else:
        shifted_weights = edge_weights.astype(np.int64) - lowest_weight

    return _penalized_bipartite_matching(sources, targets, num_vertices, coloring, shifted_weights, penalty)


def _edge_weights_as_integers(edge_weights, num_edges):
    """
    Convert the edge weights given to :func:`bipartite_graph_matching` to integers without changing their order.

    Integer arrays are returned unchanged. Sequences (or object arrays) containing only integers are returned as an
    object array of Python integers, so that values that do not fit in a NumPy integer dtype are kept exactly.
    Floating point weights are truncated to int64, with a RuntimeWarning.

    :param edge_weights: edge weights given by the user
    :param num_edges: number of edges of the graph
    :return: a 1d array of integers (NumPy integer dtype, or object dtype holding Python integers)
    """
    if not isinstance(edge_weights, np.ndarray) or edge_weights.dtype == object:
        values = np.asarray(edge_weights, dtype=object)
        if values.ndim == 1 and all(isinstance(v, (int, np.integer)) for v in values):
            if len(values) != num_edges:
                raise ValueError("edge_weights must be a 1d array with the same length as the number of edges of "
                                 "the graph")
            return np.array([int(v) for v in values], dtype=object)
        edge_weights = np.asarray(edge_weights)
        if edge_weights.dtype == object:
            edge_weights = edge_weights.astype(np.float64)

    if edge_weights.ndim != 1 or len(edge_weights) != num_edges:
        raise ValueError("edge_weights must be a 1d array with the same length as the number of edges of the graph")

    if np.issubdtype(edge_weights.dtype, np.integer):
        return edge_weights

    if np.issubdtype(edge_weights.dtype, np.floating):
        if not np.all(np.isfinite(edge_weights)):
            raise ValueError("edge_weights must not contain NaN or infinite values")
        if edge_weights.size == 0:
            return edge_weights.astype(np.int64)
        warnings.warn("bipartite_graph_matching: floating point edge weights are truncated to int64, "
                      "possible loss of precision", RuntimeWarning, stacklevel=3)
        truncated = np.trunc(edge_weights)
        if float(truncated.min()) < -2.0 ** 63 or float(truncated.max()) >= 2.0 ** 63:
            raise ValueError("floating point edge_weights must be in the range of int64 after truncation")
        return truncated.astype(np.int64)

    return hg.cast_to_dtype(edge_weights, np.int64)


def _check_matching_domain(num_vertices, penalty):
    """
    Raise a ValueError if a penalized matching problem with the given number of vertices and penalty is outside the
    range of costs supported by the solver.

    The solver uses floating point prices: with larger values, it may fail to terminate.

    :param num_vertices: number of vertices of the graph (before augmentation)
    :param penalty: penalty given to :func:`_penalized_bipartite_matching`, larger than or equal to the absolute
           value of any edge weight
    """
    if 2 * int(num_vertices) * int(penalty) > 2 ** 50:
        raise ValueError("The range of the edge weights is too large for the number of vertices of the graph.")


def _penalized_bipartite_matching(sources, targets, num_vertices, coloring, edge_weights, penalty):
    """
    Find a matching :math:`M` minimizing :math:`\\sum_{e \\in M} (w(e) - penalty)`: matching an edge is worth
    ``penalty`` minus its weight, and an edge whose weight is larger than ``penalty`` is never worth matching.

    Equivalently, it minimizes :math:`2 \\sum_{e \\in M} w(e) + penalty \\times U`, where :math:`U` is the number of
    unmatched vertices: in the augmented graph, each matched edge is used twice (original and mirror) and each
    unmatched vertex uses its dummy edge of weight ``penalty``. Leaving one vertex of each side unmatched thus costs
    as much as matching an edge of weight ``penalty``.

    :param sources: sources of the edges of the bipartite graph
    :param targets: targets of the edges of the bipartite graph
    :param num_vertices: number of vertices of the graph
    :param coloring: a valid coloring of the graph (see :func:`is_bipartite_graph`)
    :param edge_weights: edge weights (int64), with absolute values smaller than or equal to ``penalty``
    :param penalty: weight of the dummy edge of an unmatched vertex, an integer greater than or equal to 1
    :return: the indices of the edges in the matching (int64)
    """
    num_edges = len(sources)
    if num_edges == 0:
        return np.array([], dtype=np.int64)

    _check_matching_domain(num_vertices, penalty)

    # sizes of left and right sets
    rhs_size = np.count_nonzero(coloring)
    lhs_size = num_vertices - rhs_size

    # augmented graph sizes to ensure the existence of a perfect matching
    # each lhs (resp rhs) vertex is duplicated in the rhs (reps lhs) part
    # an edge of weight penalty is added between the two copies
    # each edge of the original graph is duplicated between the mirrored vertices with the same weight

    lhs_augmented_size = rhs_size + lhs_size
    rhs_augmented_size = rhs_size + lhs_size
    num_augmented_vertices = lhs_augmented_size + rhs_augmented_size
    augmented_edge_count = num_edges * 2 + rhs_size + lhs_size
    rhs_augmented_start_id = lhs_augmented_size

    # new vertex ids so that left vertices are first and right vertices are last
    new_vertex_ids = np.zeros(num_vertices, dtype=np.int64)
    new_vertex_ids[coloring == 0] = np.arange(lhs_size)
    # rhs vertices ids start at lhs_size + rhs_size to leave space for lhs vertices augmentation
    new_vertex_ids[coloring == 1] = np.arange(rhs_augmented_start_id, rhs_augmented_start_id + rhs_size)

    augmented_sources = np.zeros(augmented_edge_count, dtype=np.int64)
    augmented_targets = np.zeros(augmented_edge_count, dtype=np.int64)
    augmented_weights = np.zeros(augmented_edge_count, dtype=edge_weights.dtype)

    new_sources = new_vertex_ids[sources]
    new_targets = new_vertex_ids[targets]
    new_sources_ids = np.minimum(new_sources, new_targets)
    new_targets_ids = np.maximum(new_sources, new_targets)

    augmented_sources[:num_edges] = new_sources_ids
    augmented_targets[:num_edges] = new_targets_ids
    augmented_weights[:num_edges] = edge_weights

    # add edges from lhs vertices to rhs vertices with weight penalty
    augmented_sources[num_edges:num_edges + lhs_size] = np.arange(lhs_size)
    augmented_targets[num_edges:num_edges + lhs_size] = np.arange(rhs_augmented_start_id + rhs_size, rhs_augmented_start_id + rhs_size + lhs_size)
    augmented_weights[num_edges:num_edges + lhs_size] = penalty

    # add edges from rhs vertices to lhs vertices with weight penalty
    augmented_sources[num_edges + lhs_size:num_edges + lhs_size + rhs_size] = np.arange(lhs_size, lhs_size + rhs_size)
    augmented_targets[num_edges + lhs_size:num_edges + lhs_size + rhs_size] = np.arange(lhs_augmented_size, lhs_augmented_size + rhs_size)
    augmented_weights[num_edges + lhs_size:num_edges + lhs_size + rhs_size] = penalty

    # add duplicate of original edges between original lhs and rhs mirrors
    augmented_sources[num_edges + lhs_size + rhs_size:num_edges + lhs_size + rhs_size + num_edges] = new_targets_ids - lhs_augmented_size + lhs_size
    augmented_targets[num_edges + lhs_size + rhs_size:num_edges + lhs_size + rhs_size + num_edges] = new_sources_ids + lhs_augmented_size + rhs_size
    augmented_weights[num_edges + lhs_size + rhs_size:num_edges + lhs_size + rhs_size + num_edges] = edge_weights

    matched_edges = hg.cpp._bipartite_graph_matching(augmented_sources, augmented_targets, num_augmented_vertices, augmented_weights)

    matched_edges = matched_edges[matched_edges < num_edges]

    return matched_edges
