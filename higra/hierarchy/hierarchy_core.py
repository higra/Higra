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


def bpt_canonical(graph, edge_weights=None, sorted_edge_indices=None, return_altitudes=True, compute_mst=True):
    """
    Compute the *canonical binary partition tree*, also called *binary partition tree by altitude ordering* or
    *connectivity constrained single linkage clustering*, of the given edge weighted graph.

    :Definition:

    The following definition is adapted from:

        Cousty, Jean, Laurent Najman, Yukiko Kenmochi, and Silvio Guimarães.
        `"Hierarchical segmentations with graphs: quasi-flat zones, minimum spanning trees, and saliency maps."
        <https://hal.archives-ouvertes.fr/hal-01344727/document>`_
        Journal of Mathematical Imaging and Vision 60, no. 4 (2018): 479-502.

    Let :math:`G=(V,E)` be a connected undirected graph and let :math:`\\prec` be a total order on :math:`E`. Let
    :math:`e_1 \\prec e_2 \\prec \\cdots \\prec e_{|E|}` be the edges of :math:`G` sorted according to :math:`\\prec`.
    The *canonical binary partition hierarchy* of :math:`G` for :math:`\\prec` is the sequence of nested partitions
    :math:`P_0, \\ldots, P_{|E|}` of :math:`V` defined by:

    - :math:`P_0 = \\{\\{v\\} \\mid v \\in V\\}`: the finest partition is composed of every singleton of :math:`V`; and
    - for :math:`n \\geq 1`, with :math:`e_n = \\{x, y\\}` and :math:`P_{n-1}^x` and :math:`P_{n-1}^y` the regions of
      :math:`P_{n-1}` that contain :math:`x` and :math:`y` respectively:

      .. math::

          P_n = \\begin{cases}
              P_{n-1} & \\textrm{if } P_{n-1}^x = P_{n-1}^y\\\\
              \\left(P_{n-1} \\setminus \\{P_{n-1}^x, P_{n-1}^y\\}\\right) \\cup \\{P_{n-1}^x \\cup P_{n-1}^y\\}
              & \\textrm{otherwise}
          \\end{cases}

    At the step :math:`n`, if the two extremities of the :math:`n`-th smallest edge are in two different regions,
    these two regions are replaced by their union. Otherwise, the partition is unchanged.

    The *canonical binary partition tree* is the tree representing the merging steps of this sequence: its leaves are
    the vertices of :math:`G`, and each non-leaf node is the union of two regions, which are its two children. The
    tree is thus binary, with :math:`|V|` leaves and :math:`|V| - 1` non-leaf nodes. Each merging step, and thus each
    non-leaf node of the tree, is associated to the edge of the graph that led to this merge, called its *building
    edge*. The set of all the building edges is a minimum spanning tree of the graph for the given edge ordering
    :math:`\\prec`.

    The map that associates every non-leaf node of the tree to its building edge is called the *mst_edge_map*. It is
    an array of size :math:`tree.num\\_vertices() - tree.num\\_leaves()` such that, for any non-leaf node :math:`i` of
    the tree, :math:`mst\\_edge\\_map[i - tree.num\\_leaves()]` is the index of the building edge of :math:`i` in
    :math:`G`.

    If :attr:`graph` is itself a minimum spanning tree of a graph :math:`G'` (Concept
    :class:`~higra.CptMinimumSpanningTree`, for example the result of :func:`~higra.minimum_spanning_tree`), the tree
    is computed on this minimum spanning tree, but its leaf graph is :math:`G'` and the *mst_edge_map* gives the
    indices of the building edges in :math:`G'`.

    The ordering :math:`\\prec` is given either explicitly, by the array :attr:`sorted_edge_indices` of the indices of
    the edges sorted by increasing weight, or implicitly, by the edge weights :attr:`edge_weights`. In the latter
    case, :attr:`sorted_edge_indices` is equal to ``hg.arg_sort(edge_weights, stable=True)``: edges of equal weights
    are ordered by increasing index. If :attr:`edge_weights` is an array with more than 1 dimension, the edges are
    sorted in lexicographic order of their weight vectors. If both arrays are given, :attr:`sorted_edge_indices`
    defines the ordering and :attr:`edge_weights` the altitudes: :attr:`sorted_edge_indices` should then sort
    :attr:`edge_weights` by increasing weight.

    If requested, the altitudes of the nodes of the tree are computed as follows:

    - the altitude of a leaf is 0;
    - if :attr:`edge_weights` is provided, the altitude of a non-leaf node is the weight of its building edge (a
      vector if the edge weights are vectors); and
    - otherwise, the altitude of a non-leaf node is the rank of its building edge, that is its position (starting
      from 0) in :attr:`sorted_edge_indices`.

    The graph must be connected, otherwise an exception is raised.

    :Example:

    .. figure:: /fig/canonical_binary_partition_tree_example.svg
        :alt: Example of a binary partition tree by altitude ordering
        :align: center

        Given an edge weighted graph :math:`G`, the binary partition tree by altitude ordering :math:`T` (in blue) is
        associated to a minimum spanning tree :math:`S` of :math:`G` (whose edges are thick and gray). Each leaf node of
        the tree corresponds to a vertex of :math:`G` while each non-leaf node :math:`n_i` of :math:`T` corresponds to a
        building edge of :math:`G` which belongs to the minimum spanning tree :math:`S`. The association between the
        non-leaf nodes and the minimum spanning tree edges, called *mst_edge_map*, is depicted by green arrows.

    The above figure corresponds to the following code (note that vertex indices start at 0 in the code):

    .. code-block:: python

        graph = hg.UndirectedGraph(5)
        graph.add_edges((0, 0, 1, 1, 1, 2, 3),
                        (1, 2, 2, 3, 4, 4, 4))
        edge_weights = np.asarray((4, 6, 3, 7, 11, 8, 5))
        tree, altitudes = hg.bpt_canonical(graph, edge_weights)
        tree.parents()
        # array([6, 5, 5, 7, 7, 6, 8, 8, 8])
        altitudes
        # array([0, 0, 0, 0, 0, 3, 4, 5, 7])
        tree.mst_edge_map
        # array([2, 0, 6, 3])
        tree.mst.edge_list()
        # (array([1, 0, 3, 1]), array([2, 1, 4, 3]))

    The node 5 is the first merge, along the edge 2 of weight 3, between the vertices 1 and 2. The edge 1, between the
    vertices 0 and 2, is not a building edge: when it is processed, its extremities have already been merged in the
    node 6 by the edge 0.

    An object of type :class:`~higra.UndirectedGraph` is not necessary: the graph can also be given by the sources
    and the targets of its edges and its number of vertices. The tree then has no leaf graph and no minimum spanning
    tree graph (``tree.mst`` is ``None``):

    .. code-block:: python

        sources = np.asarray((0, 0, 1, 1, 1, 2, 3))
        targets = np.asarray((1, 2, 2, 3, 4, 4, 4))
        tree, altitudes = hg.bpt_canonical((sources, targets, 5), edge_weights)
        tree.parents()
        # array([6, 5, 5, 7, 7, 6, 8, 8, 8])
        tree.mst_edge_map
        # array([2, 0, 6, 3])

    With an ordering given by :attr:`sorted_edge_indices` only, the altitudes are the ranks of the building edges:

    .. code-block:: python

        tree, altitudes = hg.bpt_canonical(graph, sorted_edge_indices=np.argsort(edge_weights, kind='stable'))
        altitudes
        # array([0, 0, 0, 0, 0, 0, 1, 2, 4])

    :Complexity:

    The algorithm used is based on Kruskal's minimum spanning tree algorithm and is described in:

        Laurent Najman, Jean Cousty, Benjamin Perret.
        `Playing with Kruskal: Algorithms for Morphological Trees in Edge-Weighted Graphs
        <https://hal.archives-ouvertes.fr/file/index/docid/798621/filename/ismm2013-algo.pdf>`_.
        ISMM 2013: 135-146.

    If :attr:`sorted_edge_indices` is provided, the algorithm runs in quasi linear time
    :math:`\\mathcal{O}(m\\,\\alpha(n))`, where :math:`n` is the number of vertices and :math:`m` the number of edges of
    the graph, and :math:`\\alpha` is the inverse Ackermann function. Otherwise, the computation time is dominated by
    the sort of the edge weights, which takes :math:`\\mathcal{O}(m\\log(m))` time.

    :param graph: input graph, or triplet ``(sources, targets, num_vertices)`` made of two arrays of vertex indices and
        an integer, defining the edges of the graph and its number of vertices
    :param edge_weights: edge weights of the input graph (may be omitted if :attr:`sorted_edge_indices` is given)
    :param sorted_edge_indices: array of indices that sort the edges of the input graph by increasing weight (may be
        omitted if :attr:`edge_weights` is given)
    :param return_altitudes: if ``True`` (default), the altitudes of the tree nodes are also returned
    :param compute_mst: if ``True`` (default) and if :attr:`graph` is a graph object, an explicit undirected graph
        representing the minimum spanning tree associated to the hierarchy is computed, accessible through the
        :class:`~higra.CptBinaryHierarchy` Concept (e.g. with ``tree.mst``)
    :return: a tree (Concept :class:`~higra.CptBinaryHierarchy`, and, if :attr:`graph` is a graph object, Concept
        :class:`~higra.CptHierarchy` whose leaf graph is :attr:`graph`, or :math:`G'` if :attr:`graph` is a minimum
        spanning tree of a graph :math:`G'`) and, if :attr:`return_altitudes` is ``True``, its node altitudes (an array
        whose first dimension is the number of nodes of the tree, with the same dtype as :attr:`edge_weights`, or with
        the dtype of :attr:`sorted_edge_indices` if :attr:`edge_weights` is omitted)
    :raises ValueError: if both :attr:`edge_weights` and :attr:`sorted_edge_indices` are ``None``, or if
        :attr:`graph` is neither a graph object nor a triplet ``(sources, targets, num_vertices)``
    """

    if edge_weights is None and sorted_edge_indices is None:
        raise ValueError("edge_weights and sorted_edge_indices cannot be both equal to None.")

    if sorted_edge_indices is None:
        if edge_weights.ndim > 2:
            tmp_edge_weights = edge_weights.reshape((edge_weights.shape[0], -1))
        else:
            tmp_edge_weights = edge_weights
        sorted_edge_indices = hg.arg_sort(tmp_edge_weights, stable=True)

    input_is_graph_object = False

    if hg.has_method(graph, "edge_list") and hg.has_method(graph, "num_vertices"):
        input_is_graph_object = True
        sources, targets = graph.edge_list()
        num_vertices = graph.num_vertices()
    else:
        try:
            sources, targets, num_vertices = graph
        except Exception as e:
            raise ValueError("Invalid graph input.") from e

    parents, building_edge_map = hg.cpp._bpt_canonical(sources, targets, sorted_edge_indices, num_vertices)
    tree = hg.Tree(parents)

    if return_altitudes:
        if edge_weights is None:
            edge_weights = np.empty_like(sorted_edge_indices)
            edge_weights[sorted_edge_indices] = np.arange(sorted_edge_indices.size)

        if edge_weights.ndim == 1:
            altitudes = np.zeros((tree.num_vertices(),), dtype=edge_weights.dtype)
            altitudes[num_vertices:] = edge_weights[building_edge_map]
        else:
            shape = [tree.num_vertices()] + list(edge_weights.shape[1:])
            altitudes = np.zeros(shape, dtype=edge_weights.dtype)
            altitudes[num_vertices:, ...] = edge_weights[building_edge_map, ...]

    mst_edge_map = building_edge_map
    if input_is_graph_object:
        # Input-MST metadata indexes its immediate base graph.
        if hg.CptMinimumSpanningTree.validate(graph):
            input_mst = hg.CptMinimumSpanningTree.construct(graph)
            leaf_graph = input_mst["base_graph"]
            mst_edge_map = input_mst["mst_edge_map"][building_edge_map]
        else:
            leaf_graph = graph

        hg.CptHierarchy.link(tree, leaf_graph)

    if compute_mst and input_is_graph_object:
        mst = hg.subgraph(graph, building_edge_map)
        hg.CptMinimumSpanningTree.link(mst, leaf_graph, mst_edge_map)
    else:
        mst = None

    hg.CptBinaryHierarchy.link(tree, mst_edge_map, mst)

    if not return_altitudes:
        return tree
    else:
        return tree, altitudes


def quasi_flat_zone_hierarchy(graph, edge_weights):
    """
    Compute the quasi-flat zone hierarchy of the given edge weighted graph.

    For a threshold :math:`\\lambda`, a set of vertices :math:`X` is :math:`\\lambda`-connected if any two vertices
    :math:`x` and :math:`y` of :math:`X` are linked by a path in :math:`X` composed of edges whose weights are smaller
    than or equal to :math:`\\lambda`. The :math:`\\lambda`-connected components (the :math:`\\lambda`-connected sets
    of maximal extent) form a partition of the vertices of the graph, called the :math:`\\lambda`-partition.

    The quasi-flat zone hierarchy is the tree of the :math:`\\lambda`-connected components, for all the edge weights
    :math:`\\lambda`, ordered by inclusion. Each component appears only once, even if it is a :math:`\\lambda`-connected
    component for several thresholds: its altitude is the smallest of these thresholds.

    The resulting tree is made of:

    - the leaves, which are the vertices of the graph, with an altitude of 0; and
    - the non-leaf nodes, which are the :math:`\\lambda`-connected components that are not singletons. The altitudes
      are non-decreasing from the leaves to the root, and a non-leaf node never has the same altitude as its parent,
      except the root, which is its own parent.

    The quasi-flat zone hierarchy is the canonized version (see :func:`~higra.canonize_hierarchy`) of the canonical
    binary partition tree (see :func:`~higra.bpt_canonical`) of the same edge weighted graph.

    The graph must be an explicit connected graph (for example a :class:`~higra.UndirectedGraph` or a graph created by
    :func:`~higra.get_4_adjacency_graph`), otherwise an exception is raised. The edge weights must be scalars.

    :Complexity:

    The computation takes :math:`\\mathcal{O}(m\\log(m))` time, where :math:`m` is the number of edges of the graph
    (computation of the canonical binary partition tree, dominated by the sort of the edge weights).

    :Example:

    Consider the following 2 x 3 grid graph, whose edges are labelled with their weights:

    .. code-block:: text

        (0)-- 1 --(1)-- 2 --(2)
         |         |         |
         0         1         1
         |         |         |
        (3)-- 1 --(4)-- 2 --(5)

    .. code-block:: python

        graph = hg.get_4_adjacency_graph((2, 3))
        edge_weights = np.asarray((1, 0, 2, 1, 1, 1, 2))
        tree, altitudes = hg.quasi_flat_zone_hierarchy(graph, edge_weights)
        tree.parents()
        # array([6, 7, 8, 6, 7, 8, 7, 9, 9, 9])
        altitudes
        # array([0, 0, 0, 0, 0, 0, 0, 1, 1, 2])

    The resulting tree (altitudes on the left) is:

    .. code-block:: text

        2              +---------9---------+
                       |                   |
        1       +------7-------+        +--8--+
                |     |        |        |     |
        0       |     |     +--6--+     |     |
                |     |     |     |     |     |
                1     4     0     3     2     5

    The node 6 is the 0-connected component :math:`\\{0, 3\\}`. The nodes 7 and 8 are the two 1-connected components
    :math:`\\{0, 1, 3, 4\\}` and :math:`\\{2, 5\\}`, and the root is the whole graph, which is 2-connected.

    :param graph: input graph, explicit and connected
    :param edge_weights: edge weights of the input graph (1d array with one element per edge)
    :return: a tree (Concept :class:`~higra.CptHierarchy`, whose leaf graph is :attr:`graph`) and its node altitudes
        (a 1d array with one element per node of the tree)
    """

    tree, altitudes = hg.cpp._quasi_flat_zone_hierarchy(graph, edge_weights)

    hg.CptHierarchy.link(tree, graph)

    return tree, altitudes


def simplify_tree(tree, deleted_vertices, process_leaves=False):
    """
    Create a copy of the given tree in which the nodes :math:`i` such that :math:`deleted\\_vertices[i]` is ``True``
    are removed.

    When a node is removed, its children become children of its closest ancestor that is not removed. The root of
    the tree is never removed. The leaves are handled according to :attr:`process_leaves`:

    - if :attr:`process_leaves` is ``False`` (default), a leaf is never removed, whatever the value of
      :math:`deleted\\_vertices[i]`;
    - if :attr:`process_leaves` is ``True``, the leaves may also be removed. A node that is not removed but whose
      descendants are all removed then becomes a leaf of the new tree. As the leaves must have the smallest indices
      of a tree, the nodes are reordered: this is a more complex and slower operation.

    The returned ``node_map`` is an array that maps any node index :math:`i` of the new tree to the index of the
    corresponding node in the input tree. The new tree has the same category as the input tree.

    :Complexity:

    The computation takes :math:`\\mathcal{O}(N)` time, where :math:`N` is the number of nodes of the input tree.

    :Example:

    Consider the following tree:

    .. code-block:: text

                         +------8-------+
                         |              |
                   +-----7-----+        |
                   |           |        |
                +--5--+     +--6--+     |
                |     |     |     |     |
                0     1     2     3     4

    .. code-block:: python

        tree = hg.Tree((5, 5, 6, 6, 8, 7, 7, 8, 8))
        deleted_vertices = np.zeros(tree.num_vertices(), dtype=bool)
        deleted_vertices[[5, 7]] = True
        new_tree, node_map = hg.simplify_tree(tree, deleted_vertices)
        new_tree.parents()
        # array([6, 6, 5, 5, 6, 6, 6])
        node_map
        # array([0, 1, 2, 3, 4, 6, 8])

    The children of the removed nodes 5 and 7 become children of the root:

    .. code-block:: text

                +-----------6-----------+
                |     |        |        |
                |     |     +--5--+     |
                |     |     |     |     |
                0     1     2     3     4

    The node 5 of the new tree is the node 6 of the input tree (``node_map[5] = 6``), and the root of the new tree is
    the root of the input tree (``node_map[6] = 8``).

    Removing the leaves 0 and 1 requires :attr:`process_leaves` equal to ``True``: the node 5 of the input tree then
    becomes a leaf, and the nodes are reordered.

    .. code-block:: python

        deleted_vertices = np.zeros(tree.num_vertices(), dtype=bool)
        deleted_vertices[[0, 1]] = True
        new_tree, node_map = hg.simplify_tree(tree, deleted_vertices, process_leaves=True)
        new_tree.parents()
        # array([4, 4, 6, 5, 5, 6, 6])
        node_map
        # array([2, 3, 4, 5, 6, 7, 8])

    :param tree: input tree
    :param deleted_vertices: boolean value of each node of the input tree, ``True`` for the nodes to remove (1d array
        with one element per node of the tree)
    :param process_leaves: if ``True``, the leaves may also be removed (default is ``False``)
    :return: a tree and its node map (1d array with one element per node of the new tree). If the input tree has a
        leaf graph (Concept :class:`~higra.CptHierarchy`), the new tree is linked to the same leaf graph, which is only
        consistent if no leaf has been removed.
    :raises ValueError: if :attr:`deleted_vertices` is not a 1d array with one element per node of the tree
    """

    if len(deleted_vertices.shape) != 1 or deleted_vertices.shape[0] != tree.num_vertices():
        raise ValueError("Parameter 'deleted_vertices' must an array of shape [tree.num_vertices()].")

    res = hg.cpp._simplify_tree(tree, deleted_vertices, process_leaves)
    new_tree = res.tree()
    node_map = res.node_map()

    if hg.CptHierarchy.validate(tree):
        hg.CptHierarchy().link(new_tree, hg.CptHierarchy.get_leaf_graph(tree))

    return new_tree, node_map


@hg.argument_helper(hg.CptHierarchy)
def saliency(tree, altitudes, leaf_graph, handle_rag=True):
    """
    Compute the saliency map of the given hierarchy for its leaf graph.

    The saliency map of the hierarchy :math:`(T, alt)` for the leaf graph :math:`G = (V, E)` gives to each edge
    :math:`\\{i, j\\}` of :math:`G` the ultrametric distance between :math:`i` and :math:`j` in the hierarchy, that is
    the altitude of the lowest common ancestor of :math:`i` and :math:`j` in :math:`T` (see
    :func:`~higra.attribute_lca_map`):

    .. math::

        sm(\\{i, j\\}) = alt(lca_T(i, j))

    If the leaf graph is a region adjacency graph and :attr:`handle_rag` is ``True``, the saliency map is computed on
    the underlying graph of the region adjacency graph (see :func:`~higra.rag_back_project_edge_weights`): an edge
    linking two different regions receives the saliency of the edge of the region adjacency graph between these two
    regions, and an edge inside a region receives the value 0.

    :Complexity:

    The computation takes :math:`\\mathcal{O}(N\\log(N) + M)` time, where :math:`N` is the number of nodes of the tree
    and :math:`M` is the number of edges of the leaf graph (computation of the lowest common ancestors). For a region
    adjacency graph, add the cost of the back projection on the edges of the underlying graph.

    :Example:

    Consider the 2 x 3 grid graph and its quasi-flat zone hierarchy of the example of
    :func:`~higra.quasi_flat_zone_hierarchy`:

    .. code-block:: python

        graph = hg.get_4_adjacency_graph((2, 3))
        edge_weights = np.asarray((1, 0, 2, 1, 1, 1, 2))
        tree, altitudes = hg.quasi_flat_zone_hierarchy(graph, edge_weights)
        hg.saliency(tree, altitudes)
        # array([1, 0, 2, 1, 1, 1, 2])

    For the quasi-flat zone hierarchy, the saliency of an edge :math:`\\{i, j\\}` is the smallest threshold
    :math:`\\lambda` such that :math:`i` and :math:`j` are :math:`\\lambda`-connected. For example, the edge 2 between
    the vertices 1 and 2 has a saliency of 2: the vertices 1 and 2 are only merged in the root, of altitude 2.

    :param tree: input tree (Concept :class:`~higra.CptHierarchy`)
    :param altitudes: altitudes of the nodes of the tree (array whose first dimension is the number of nodes of the
        tree)
    :param leaf_graph: graph on the leaves of the input tree (deduced from :class:`~higra.CptHierarchy`)
    :param handle_rag: if ``True`` (default) and if the leaf graph is a region adjacency graph, the saliency map is
        computed on the underlying graph of the region adjacency graph
    :return: an array of edge weights whose first dimension is the number of edges of the leaf graph (or of the
        underlying graph of the region adjacency graph), with the same dtype as :attr:`altitudes`
    """
    lca_map = hg.attribute_lca_map(tree, leaf_graph=leaf_graph)

    sm = altitudes[lca_map]
    if hg.CptRegionAdjacencyGraph.validate(leaf_graph) and handle_rag:
        sm = hg.rag_back_project_edge_weights(leaf_graph, sm)

    return sm


def canonize_hierarchy(tree, altitudes, return_node_map=False):
    """
    Remove the consecutive nodes of the given hierarchy that have the same altitude.

    The new tree is composed of the leaves of the input tree, of its root, and of its non-leaf nodes :math:`n` such
    that :math:`alt(n) \\neq alt(parent(n))`. The children of a removed node become children of its closest ancestor
    that is kept (see :func:`~higra.simplify_tree`). In the resulting hierarchy, a non-leaf node never has the same
    altitude as its parent, except the root, which is its own parent.

    For example, applying this function to the canonical binary partition tree (see :func:`~higra.bpt_canonical`) of
    an edge weighted graph gives the quasi-flat zone hierarchy (see :func:`~higra.quasi_flat_zone_hierarchy`) of the
    same edge weighted graph.

    If :attr:`return_node_map` is ``True``, an extra array that maps any node index :math:`i` of the new tree to the
    index of the corresponding node in the input tree is returned.

    :Complexity:

    The computation takes :math:`\\mathcal{O}(N)` time, where :math:`N` is the number of nodes of the input tree.

    :Example:

    Consider the 2 x 3 grid graph of the example of :func:`~higra.quasi_flat_zone_hierarchy`:

    .. code-block:: python

        graph = hg.get_4_adjacency_graph((2, 3))
        edge_weights = np.asarray((1, 0, 2, 1, 1, 1, 2))
        tree, altitudes = hg.bpt_canonical(graph, edge_weights)
        altitudes
        # array([0, 0, 0, 0, 0, 0, 0, 1, 1, 1, 2])

        new_tree, new_altitudes, node_map = hg.canonize_hierarchy(tree, altitudes, return_node_map=True)
        new_tree.parents()
        # array([6, 7, 8, 6, 7, 8, 7, 9, 9, 9])
        new_altitudes
        # array([0, 0, 0, 0, 0, 0, 0, 1, 1, 2])
        node_map
        # array([ 0,  1,  2,  3,  4,  5,  6,  8,  9, 10])

    The node 7 of the binary partition tree, of altitude 1, has the same altitude as its parent, the node 8: it is
    removed. The result is the quasi-flat zone hierarchy of the graph.

    :param tree: input tree
    :param altitudes: altitudes of the nodes of the input tree (1d array with one element per node of the tree)
    :param return_node_map: if ``True``, also return the node map (default is ``False``)
    :return: a tree (Concept :class:`~higra.CptHierarchy` if the input tree satisfies this concept), its node
        altitudes and, if :attr:`return_node_map` is ``True``, its node map
    """
    tree, node_map = hg.simplify_tree(tree, altitudes == altitudes[tree.parents()])
    new_altitudes = altitudes[node_map]
    if return_node_map:
        return tree, new_altitudes, node_map
    else:
        return tree, new_altitudes


def tree_2_binary_tree(tree):
    """
    Transform the given tree into a binary tree.

    Each non-leaf node of the input tree must have at least 2 children, otherwise an ``AssertionError`` is raised.

    Whenever a non-leaf node :math:`n` with :math:`k > 2` children is found:

    - an extra node :math:`m` is created;
    - the first 2 children of :math:`n` become children of the new node :math:`m`; and
    - the new node :math:`m` becomes the first child of :math:`n`.

    The number of children of :math:`n` is thus reduced by 1. This operation is repeated :math:`k-2` times, i.e.
    until :math:`n` has only 2 children. The resulting binary tree has the same leaves as the input tree and
    :math:`2L - 1` nodes, where :math:`L` is the number of leaves.

    The returned ``node_map`` is an array that maps any node index :math:`i` of the new tree to the index of the
    corresponding node in the input tree: the extra nodes created for a node :math:`n` are mapped to :math:`n`.

    :Complexity:

    The computation takes :math:`\\mathcal{O}(N)` time, where :math:`N` is the number of nodes of the input tree.

    :Example:

    Consider the following tree, whose node 5 has 4 children:

    .. code-block:: text

                         +------6-------+
                         |              |
                +--------5--------+     |
                |     |     |     |     |
                0     1     2     3     4

    .. code-block:: python

        tree = hg.Tree((5, 5, 5, 5, 6, 6, 6))
        new_tree, node_map = hg.tree_2_binary_tree(tree)
        new_tree.parents()
        # array([5, 5, 6, 7, 8, 6, 7, 8, 8])
        node_map
        # array([0, 1, 2, 3, 4, 5, 5, 5, 6])

    The node 5 is replaced by a chain of 3 binary nodes, which are all mapped to the node 5 of the input tree:

    .. code-block:: text

                            +-----8-----+
                            |           |
                       +----7-----+     |
                       |          |     |
                   +---6----+     |     |
                   |        |     |     |
                +--5--+     |     |     |
                |     |     |     |     |
                0     1     2     3     4

    The node map makes it possible to recover the altitudes of the new hierarchy from the altitudes of the input
    hierarchy, for example to get a binary hierarchy from a watershed hierarchy:

    .. code-block:: python

        tree, altitudes = hg.watershed_hierarchy_by_area(graph, edge_weights)
        new_tree, node_map = hg.tree_2_binary_tree(tree)
        new_altitudes = altitudes[node_map]

    :param tree: input tree, whose non-leaf nodes have at least 2 children
    :return: a binary tree (Concept :class:`~higra.CptHierarchy` if the input tree satisfies this concept) and its
        node map (1d array with one element per node of the new tree)
    """

    assert np.all(tree.num_children() >= 2), "Each non-leaf node of the input tree must have at least 2 children!"

    res = hg.cpp._tree_2_binary_tree(tree)
    ntree = res.tree()
    node_map = res.node_map()

    if hg.CptHierarchy.validate(tree):
        hg.CptHierarchy().link(ntree, hg.CptHierarchy.get_leaf_graph(tree))

    return ntree, node_map
