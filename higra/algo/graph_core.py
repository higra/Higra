############################################################################
# Copyright ESIEE Paris (2018)                                             #
#                                                                          #
# Contributor(s) :                                                         #
#   - Benjamin Perret                                                      #
#   - Giovanni Chierchia                                                   #
#                                                                          #
# Distributed under the terms of the CECILL-B License.                     #
#                                                                          #
# The full license is in the file LICENSE, distributed with this software. #
############################################################################

import higra as hg
import numpy as np
from ..hg_utils import _integral_labels


def labelisation_2_graph_cut(graph, vertex_labels):
    """
    Determines the graph cut that corresponds to a given labeling
    of the graph vertices.

    The result is a weighting of the graph edges where edges with
    a non zero weight are part of the cut.

    :param graph: input graph
    :param vertex_labels: integer labels of the graph vertices (a floating-point array is accepted if all its values
        are integers, a :class:`ValueError` is raised otherwise)
    :return: graph edge-weights representing the equivalent cut
    """
    vertex_labels = hg.linearize_vertex_weights(_integral_labels(vertex_labels, "vertex_labels"), graph)
    graph_cut = hg.cpp._labelisation_2_graph_cut(graph, vertex_labels)

    return graph_cut


def graph_cut_2_labelisation(graph, edge_weights):
    """
    Labelises graph vertices according to the given graph cut.

    Each edge having a non zero value in the given edge_weights
    are assumed to be part of the cut.

    :param graph: Input graph
    :param edge_weights: Weights on the edges of the graph
    :return: A labelisation of the graph vertices
    """
    vertex_labels = hg.cpp._graph_cut_2_labelisation(graph, edge_weights)

    vertex_labels = hg.delinearize_vertex_weights(vertex_labels, graph)

    return vertex_labels


def undirected_graph_2_adjacency_matrix(graph, edge_weights=None, non_edge_value=0, sparse=True):
    """
    Adjacency matrix corresponding to an undirected edge-weighted graph (the result is thus symmetric).

    As the given graph is not necessarily complete, non-existing edges will receive the value :attr:`non_edge_value` in
    the adjacency matrix.

    :param graph: Input graph
    :param edge_weights: Graph edge weights (default to ``np.ones(graph.num_edges())`` if ``None``)
    :param non_edge_value: Value used to represent edges that are not in the input graph (must be 0 if :attr:`sparse`
           is ``True``)
    :param sparse: if ``True`` the result will be a sparse matrix in the csr format (requires Scipy to be installed)
    :return: A 2d symmetric square matrix
    """
    if edge_weights is None:
        edge_weights = np.ones((graph.num_edges(),), np.float64)

    num_v = graph.num_vertices()
    sources, targets = graph.edge_list()

    if sparse:
        try:
            from scipy.sparse import csr_matrix
        except:
            raise RuntimeError("scipy required to create a sparse matrix.")

        if non_edge_value != 0:
            raise ValueError("'non_edge_value' must be equal to 0 is 'sparse' is True: Scipy sparse matrix dor not "
                             "support custom default value.")

        A = csr_matrix((edge_weights, (sources, targets)), shape=(num_v, num_v), dtype=edge_weights.dtype)
        A += A.T

    else:
        A = np.empty((num_v, num_v), dtype=edge_weights.dtype)
        A.fill(non_edge_value)
        A[sources, targets] = edge_weights
        A[targets, sources] = edge_weights

    return A


def adjacency_matrix_2_undirected_graph(adjacency_matrix, non_edge_value=0):
    """
    Undirected edge-weighted graph corresponding to an adjacency matrix.

    Adjacency matrix entries which are equal to :attr:`non_edge_value` are not considered to be part of the graph.

    :param adjacency_matrix: Input adjacency matrix (A 2d symmetric square matrix)
    :param non_edge_value: Value used to represent non existing edges in the adjacency matrix
    :return: a pair (UndirectedGraph, ndarray) representing the graph and its edge_weights (Concept :class:`~higra.CptEdgeWeightedGraph`)
    """
    if adjacency_matrix.ndim != 2 or adjacency_matrix.shape[0] != adjacency_matrix.shape[1]:
        raise ValueError("'adjacency_matrix' must be a 2d square matrix.")

    try:
        import scipy.sparse as sp
        scipy_available = True
    except:
        scipy_available = False

    if scipy_available and sp.issparse(adjacency_matrix):
        if non_edge_value != 0:
            raise ValueError("'non_edge_value' must be equal to 0 is 'adjacency_matrix' is a Scipy sparse matrix.")
        adjacency_matrix = sp.triu(adjacency_matrix)
        sources, targets, edge_weights = sp.find(adjacency_matrix)
    else:
        adjacency_matrix = adjacency_matrix.copy()
        adjacency_matrix[np.tri(*adjacency_matrix.shape, k=-1, dtype=np.bool_)] = non_edge_value
        if non_edge_value != 0:
            mask = adjacency_matrix != non_edge_value
        else:
            mask = adjacency_matrix
        sources, targets = np.nonzero(mask)
        edge_weights = adjacency_matrix[sources, targets]

    graph = hg.UndirectedGraph(adjacency_matrix.shape[0])
    graph.add_edges(sources, targets)

    return graph, edge_weights


def ultrametric_open(graph, edge_weights):
    """
    Subdominant ultrametric of the given edge weighted graph.

    The subdominant ultrametric relative to a given dissimilarity measure (here the graph edge weights)
    is defined as the largest ultrametric smaller than the given dissimilarity measure. The result is thus a
    saliency map: new edge weights such that any upper thresholding of the edge weights will produce graph cut.

    In the case of an edge weighted undirected graph, the value of the subdominant ultrametric :math:`u(e_{xy})` on the
    edge :math:`e_{xy}` is given by the min-max distance between :math:`x` and :math:`y`:

    .. math::

        u(e_{xy}) = min_{p \in P_{xy}} max_{e \in p} w(e)

    where :math:`P_{xy}` is the set of all paths between :math:`x` and :math:`y`.

    This function is a morphological opening: it is increasing, idempotent and anti-extensive (with respect to :attr:`edge_weights`).

    Complexity: :math:`\mathcal{O}(n*log(n))` with :math:`n` the number of edges in the graph.

    :Example:

    >>> graph = hg.get_4_adjacency_graph((3, 3))
    >>> edge_weights = np.asarray((2, 3, 9, 5, 10, 1, 5, 8, 2, 2, 4, 3))
    >>> hg.ultrametric_open(graph, edge_weights)
    array([2, 3, 9, 3, 9, 1, 4, 3, 2, 2, 4, 3])

    :param graph: Input graph
    :param edge_weights: Graph edge weights (disimilarity measure)
    :return: edge weights corresponding to the subdominant ultrametric
    """
    tree, altitudes = hg.bpt_canonical(graph, edge_weights)
    return hg.saliency(tree, altitudes)


def minimum_spanning_tree(graph, edge_weights):
    """
    Computes the minimum spanning tree of the given edge weighted graph with Kruskal's algorithm.

    If the input graph is not connected, the result is indeed a minimum spanning forest.

    Complexity: :math:`\mathcal{O}(n*log(n))` with :math:`n` the number of edges in the graph

    :param graph: Input graph
    :param edge_weights: Graph edge weights
    :return: a minimum spanning tree of the input edge weighted graph (Concept :class:`~higra.CptMinimumSpanningTree`)
    """
    mst, edge_map = hg.cpp._minimum_spanning_tree(graph, edge_weights)
    hg.CptMinimumSpanningTree.link(mst, mst_edge_map=edge_map, base_graph=graph)
    return mst


def make_graph_from_points(X, graph_type="knn+mst", symmetrization="max", **kwargs):
    """
    Creates a graph from vertex coordinates.

    The argument :attr:`graph_type` selects the graph creation methods. Possible values are:

        - ``"complete"``: creates the complete graph
        - ``"knn"``: creates a :math:`k`-nearest neighbor graph, the parameter :math:`k` can be controlled
          with the extra parameter 'n_neighbors' (default value 5).
          The resulting graph may have several connected components.
        - ``"knn+mst"`` (default): creates a :math:`k`-nearest neighbor graph and add the edges of an mst of the complete graph.
          This method ensures that the resulting graph is connected.
          The parameter :math:`k` can be controlled with the extra parameter 'n_neighbors' (default value 5).
        - ``"delaunay"``: creates a graph corresponding to the Delaunay triangulation of the points
          (only works in low dimensions).

    The weight of an edge :math:`\{x,y\}` is equal to the Euclidean distance between
    :math:`x` and :math:`y`: :math:`w(\{x,y\})=\|X[x, :] - X[y, :]\|`.

    :math:`K`-nearest neighbor based graphs are naturally directed, the argument :attr:`symmetrization` enables to chose a
    symmetrization strategy. Possible values are:

        - ``"min"``: an edge :math:`\{x,y\}` is created if there both arcs :math:`(x,y)` and :math:`(y,x)` exist.
          Its weight is given by the minimum weight of the two arcs.
        - ``"max"``: an edge :math:`\{x,y\}` is created if there is any of the two arcs :math:`(x,y)` and :math:`(y,x)` exists.
          Its weight is given by the weight of the existing arcs (if both arcs exists they necessarily have the same weight).

    This method is not suited for large set of points.

    :param X: A 2d array of vertex coordinates
    :param graph_type: ``"complete"``, ``"knn"``, ``"knn+mst"`` (default), or ``"delaunay"``
    :param symmetrization: `"min"`` or ``"max"``
    :param kwargs: extra args depends of chosen graph type
    :return: a graph and its edge weights
    """
    try:
        from scipy.spatial.distance import pdist, squareform, euclidean
        from sklearn.neighbors import kneighbors_graph
        from scipy.sparse.csgraph import minimum_spanning_tree
        from scipy.spatial import Delaunay
    except:
        raise RuntimeError("scipy and sklearn required.")

    n_neighbors = kwargs.get('n_neighbors', 5)
    mode = kwargs.get('mode', 'distance')

    def symmetrization_fun(A):
        if symmetrization == "min":
            return A.minimum(A.T)
        elif symmetrization == "max":
            return A.maximum(A.T)
        else:
            raise ValueError("Unknown symmetrization: " + str(symmetrization))

    if graph_type == "complete":
        d = pdist(X)
        A = squareform(d)
        g, edge_weights = hg.adjacency_matrix_2_undirected_graph(A)
    elif graph_type == "knn":
        A = kneighbors_graph(X, n_neighbors=n_neighbors, mode=mode)
        A = symmetrization_fun(A)
        g, edge_weights = hg.adjacency_matrix_2_undirected_graph(A)
    elif graph_type == "knn+mst":
        A = kneighbors_graph(X, n_neighbors=n_neighbors, mode=mode)
        A = symmetrization_fun(A)
        D = squareform(pdist(X))
        MST = minimum_spanning_tree(D)
        MST = MST + MST.T
        A = A.maximum(MST)
        g, edge_weights = hg.adjacency_matrix_2_undirected_graph(A)
    elif graph_type == "delaunay":
        g = hg.UndirectedGraph(X.shape[0])
        edge_weights = []

        # add QJ to ensure that coplanar point are not discarded
        tmp = Delaunay(X)
        nbp = X.shape[0]
        if tmp.coplanar.size != 0:
            print("Warning coplanar points detected!")
        indices, indptr = tmp.vertex_neighbor_vertices

        for k in range(nbp):
            neighbours = indptr[indices[k]:indices[k+1]]
            for n in neighbours:
                if n > k:
                    d = euclidean(X[k, :], X[n, :])
                    g.add_edge(k, n)
                    edge_weights.append(d)

        edge_weights = np.asarray(edge_weights, dtype=np.float64)
    elif graph_type == "mst":
        D = squareform(pdist(X))
        MST = minimum_spanning_tree(D).toarray()
        MST = MST + MST.T
        g, edge_weights = hg.adjacency_matrix_2_undirected_graph(MST)
    else:
        raise ValueError("Unknown graph_type: " + str(graph_type))

    return g, edge_weights


def subgraph(graph, edge_indices, spanning=True, return_vertex_map=False):
    """
    Extract a subgraph of the input graph. Let :math:`G=(V,E)` be the graph :attr:`graph` and let :math:`E^*`
    be a subset of :math:`E`. The subgraph of :math:`G` induced by :math:`E^*` is equal to:

    - :math:`(V, E^*)` is :attr:`spanning` is ``True``; and
    - :math:`(\\bigcup E^*, E^*)` otherwise (the set of vertices of the subgraph is equal to the set of vertices present at
      an extremity of an edge in :math:`E^*`).

    The array :attr:`edge_indices` contains the indices of the edges in the set :math:`E^*`. The edges in the subgraph
    are in the same order as the edges in the array :attr:`edge_indices`.

    If :attr:`spanning` is ``False``, the subgraph may contain less vertices than the input graph. In such case, the
    optional array result :math:`vertex\_map` (returned if :attr:`return_vertex_map` is ``True``) indicates for each
    vertex :math:`i` of the subgraph, its corresponding index in the input graph.

    :Example:

        >>> # linear graph with 6 vertices
        >>> graph = hg.UndirectedGraph(6)
        >>> graph.add_edges(np.arange(5), np.arange(1, 6))
        >>>
        >>> # select edges (4, 5), (0, 1), and (3, 4), note that vertex 2 is not in any edge
        >>> edge_indices = np.asarray((4, 0, 3))
        >>> subgraph, vertex_map = hg.subgraph(graph, edge_indices, spanning=False, return_vertex_map=True)
        >>>
        >>> subgraph.num_vertices()
        5
        >>> vertex_map
        [0 1 3 4 5]
        >>> subgraph.edge_list()
        ([3 0 2], [4 1 3])
        >>> vertex_map
        [0 1 3 4 5]

    :param graph: input graph.
    :param edge_indices: an array of edge indices of the input graph.
    :param spanning: if ``True``, the subgraph has the same vertex set as the input graph.
    :param return_vertex_map: if ``True``, also returns an array mapping each vertex of the current to its corresponding
           vertex in the input graph.
    :return: a subgraph and, if :attr:`return_vertex_map` is ``True``, a vertex map
    """
    if spanning:
        subgraph = hg.UndirectedGraph(graph.num_vertices())
        sources, targets = graph.edge_list()
        subgraph.add_edges(sources[edge_indices], targets[edge_indices])

        if return_vertex_map:
            vertex_map = np.arange(graph.num_vertices())
    else:
        sources, targets = graph.edge_list()
        sources = sources[edge_indices]
        targets = targets[edge_indices]
        all_vertices = np.concatenate((sources, targets))
        vertex_map, inverse = np.unique(all_vertices, return_inverse=True)

        sources = inverse[:edge_indices.size]
        targets = inverse[edge_indices.size:]

        subgraph = hg.UndirectedGraph(vertex_map.size)
        subgraph.add_edges(sources, targets)

    if return_vertex_map:
        return subgraph, vertex_map
    else:
        return subgraph


def vertex_induced_subgraph(graph, vertex_indices, return_edge_map=False):
    r"""
    Extract a subgraph of the input graph induced by a subset of vertices. 
    Let :math:`G=(V,E)` be the graph :attr:`graph` and let :math:`V^*` be a subset of :math:`V`. 
    The subgraph of :math:`G` induced by :math:`V^*` is equal to :math:`(V^*, E^*)` 
    where :math:`E^*` is the set of edges of :math:`G` whose both extremities belong to :math:`V^*`.

    The array :attr:`vertex_indices` contains the indices of the vertices in the set :math:`V^*`. 
    The subgraph contains exactly ``len(vertex_indices)`` vertices. 
    The vertices in the subgraph are indexed from 0 to ``len(vertex_indices) - 1`` following 
    the order of :attr:`vertex_indices`.

    The optional array result :math:`edge\_map` (returned if :attr:`return_edge_map` is ``True``) 
    indicates for each edge :math:`j` of the subgraph, its corresponding index in the input graph.

    :param graph: input graph
    :param vertex_indices: indices of vertices to keep (must be unique)
    :param return_edge_map: if True, returns the mapping of edges
    :return: subgraph or (subgraph, edge_map)
    """
    vertex_indices = np.asarray(vertex_indices, dtype=np.int64)
    num_v_sub = len(vertex_indices)

    if np.any(vertex_indices < 0) or np.any(vertex_indices >= graph.num_vertices()):
        raise ValueError("vertex_indices contains invalid vertex ids.")
    
    keep_mask = np.zeros(graph.num_vertices(), dtype=bool)
    keep_mask[vertex_indices] = True

    if np.sum(keep_mask) != num_v_sub:
        raise ValueError("vertex_indices must contain unique vertex ids.")

    sources, targets = graph.edge_list()
    valid_edges_mask = np.logical_and(keep_mask[sources], keep_mask[targets])
    edge_indices = np.where(valid_edges_mask)[0]

    sub = hg.UndirectedGraph(num_v_sub)

    old_to_new = np.empty(graph.num_vertices(), dtype=np.int64)
    old_to_new[vertex_indices] = np.arange(num_v_sub)

    new_sources = old_to_new[sources[edge_indices]]
    new_targets = old_to_new[targets[edge_indices]]
    sub.add_edges(new_sources, new_targets)

    if return_edge_map:
        return sub, edge_indices
    return sub


def line_graph(graph):
    """
    Compute the line graph of an undirected graph.

    The line graph :math:`LG` of an undirected graph :math:`G` is a graph such that:

    - each vertex of :math:`LG` represents an edge of :math:`G`: the :math:`i`-th vertex of :math:`LG` corresponds to
      the :math:`i`-th edge of :math:`G`; and
    - two vertices :math:`x` and :math:`y` of :math:`LG` are adjacent if their corresponding edges in :math:`G` share
      a common extremity. Formally, if  :math:`x` represents the edge :math:`\{i, j \}` and if :math:`y` represents
      the edge :math:`\{k, j \}`, then the edge :math:`\{x, y\}` belongs to :math:`LG` if
      :math:`\{i, j \} \\cap \{k, j \} \\neq \emptyset`.

    The line graph is also known as: the covering graph, the derivative, the edge-to-vertex dual,
    the conjugate, the representative graph, the edge graph, the interchange graph, the adjoint graph, or the
    derived graph.

    :param graph: input graph
    :return: the line graph of the input graph
    """

    return hg.cpp._line_graph(graph)

def connected_components_labeling(graph):
    """
    Computes the connected components of an undirected graph and returns a labeling of the vertices.

    It is a special use of the function :func:`graph_cut_2_labelisation` where the graph cut is the empty set (no edge in the cut). 

    The result is an array of size :math:`|V|` where :math:`V` is the vertex set of the input graph. The value at index
    :math:`i` is equal to the label of the connected component containing vertex :math:`i`. Labels are in the range
    :math:`[1, n]` where :math:`n` is the number of connected components in the graph.

    Complexity: :math:`\mathcal{O}(|V| + |E|)` with :math:`|V|` and :math:`|E|` respectively the number of vertices and
    edges in the input graph.

    :Example:

    >>> graph = hg.UndirectedGraph(6)
    >>> graph.add_edges((0, 1, 3), (1, 2, 4))
    >>> hg.connected_components_labeling(graph)
    array([1, 1, 1, 2, 2, 3])

    :param graph: input graph
    :return: an array of size :math:`|V|` containing the connected component labels of each vertex
    """
    return hg.cpp._connected_components_labeling(graph)

def random_undirected_graph_erdos_renyi(num_vertices, mean_degree, allow_non_connected=True, seed=None):
    """
    Creates a random undirected graph with a given number of vertices and a given mean number of edges per vertex. 
    The function uses the model of random graphs proposed by Erdős and Rényi. The resulting graph is a simple graph (no self-loops, no multiple edges).

    First, a graph is generated with :math:`n` vertices.
    Then, we compute the probability :math:`p` of having an edge between two vertices with:

    .. math::

        p = \frac{d_{mean}}{n-1}

    Afterwards, for each pair of vertices, an edge is created with probability :math:`p`.

    By default, the generated graph is not guaranteed to be connected. If :attr:`allow_non_connected` is ``False``, the function will add edges to ensure that the graph is connected.

    To do so, the function computes the connected components of the graph and linearly connects consecutive components 
    (by adding an edge between a randomly chosen vertex of component :math:`i-1` and component :math:`i`, for :math:`i \in [1, k-1]` where :math:`k` is the number of connected components).

    Complexity: :math:`\mathcal{O}(n^2)` with :math:`n` the number of vertices in the graph.
    
    :Example:

    >>> graph_non_connected = hg.random_undirected_graph_erdos_renyi(100, 1.8, True, seed=42)
    >>> hg.connected_components_labeling(graph_non_connected)
    array([ 1,  1,  2,  1,  1,  3,  1,  4,  1,  1,  3,  1,  5,  3,  1,  3,  6,
        1,  7,  1,  1,  1,  3,  1,  1,  1,  1,  4,  7,  3,  1,  1,  1,  4,
        8,  1,  1,  1,  1,  4,  1,  1,  1,  1,  1,  3,  9,  1,  1,  1, 10,
        1, 11, 12,  6,  1,  1, 13,  1,  1,  1, 14, 12,  1,  1,  1,  1,  1,
       13,  1,  1,  1,  1,  1,  1,  1,  1,  1,  1,  1,  1, 15,  3, 15,  1,
        7,  1,  1,  1,  1,  1,  4, 16,  1,  1,  1,  1,  1,  3,  1])
    >>> graph_connected = hg.random_undirected_graph_erdos_renyi(100, 1.8, False, seed=42)
    >>> hg.connected_components_labeling(graph_connected)
    array([1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1,
       1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1,
       1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1,
       1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1,
       1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1])

    :param num_vertices: number of vertices of the graph
    :param mean_degree: mean number of edges per vertex
    :param allow_non_connected: if False, the generated graph is guaranteed to be connected. Default is True.
    :param seed: seed for the random number generator (optional)
    :return: a random undirected graph
    """
    return hg.cpp._random_undirected_graph_erdos_renyi(num_vertices, mean_degree, allow_non_connected, seed)
