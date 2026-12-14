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


def watershed_hierarchy_by_area(graph, edge_weights, vertex_area=None, canonize_tree=True):
    """
    Compute the watershed hierarchy by area of the given edge weighted graph.

    This is the watershed hierarchy for the regional attribute area (see
    :func:`~higra.watershed_hierarchy_by_attribute` for the definition of a watershed hierarchy): the importance of a
    minimum is the area of the region flooded from it when this region meets a region of larger or equal area (ties
    are broken arbitrarily).

    The area of a region is the sum of the areas of its vertices (see :func:`~higra.attribute_area`). The areas of the
    vertices are given by :attr:`vertex_area` and must be positive. By default, they are computed with
    :func:`~higra.attribute_vertex_area`: each vertex has an area of 1, unless the graph is a region adjacency graph.

    :Complexity:

    The computation takes :math:`\\mathcal{O}(m\\log(m))` time, where :math:`m` is the number of edges of the graph
    (see :func:`~higra.watershed_hierarchy_by_attribute`). If :attr:`vertex_area` is not given and the graph is a
    region adjacency graph, add the time taken by :func:`~higra.attribute_vertex_area`, which is linear in the number
    of vertices of the underlying graph.

    :Example:

    Consider the following 1 x 7 graph, whose edges are labelled with their weights:

    .. code-block:: text

        (0)-- 1 --(1)-- 4 --(2)-- 1 --(3)-- 0 --(4)-- 10 --(5)-- 8 --(6)

    It has three minima: the edges :math:`\\{0, 1\\}` (weight 1), :math:`\\{3, 4\\}` (weight 0) and :math:`\\{5, 6\\}`
    (weight 8). Its catchment basins are :math:`\\{0, 1\\}`, :math:`\\{2, 3, 4\\}` and :math:`\\{5, 6\\}`.

    .. code-block:: python

        graph = hg.get_4_adjacency_graph((1, 7))
        edge_weights = np.asarray((1, 4, 1, 0, 10, 8))
        tree, altitudes = hg.watershed_hierarchy_by_area(graph, edge_weights)
        tree.parents()
        # array([ 7,  7,  8,  8,  8,  9,  9, 10, 10, 10, 10])
        altitudes
        # array([0., 0., 0., 0., 0., 0., 0., 0., 0., 0., 2.])

    The nodes 7, 8 and 9 are the catchment basins. The region :math:`\\{0, 1\\}`, of area 2, meets the region
    :math:`\\{2, 3, 4\\}`, of area 3, through the edge of weight 4: the minimum :math:`\\{0, 1\\}` goes extinct with an
    extinction value of 2. The region :math:`\\{5, 6\\}`, of area 2, then meets the region :math:`\\{0, \\ldots, 4\\}`,
    of area 5, through the edge of weight 10: the minimum :math:`\\{5, 6\\}` also goes extinct with an extinction
    value of 2. The three catchment basins are thus merged in the root, of altitude 2.

    If the vertices 5 and 6 have an area of 5:

    .. code-block:: python

        vertex_area = np.asarray((1, 1, 1, 1, 1, 5, 5))
        tree, altitudes = hg.watershed_hierarchy_by_area(graph, edge_weights, vertex_area)
        tree.parents()
        # array([ 7,  7,  8,  8,  8,  9,  9, 10, 10, 11, 11, 11])
        altitudes
        # array([0., 0., 0., 0., 0., 0., 0., 0., 0., 0., 2., 5.])

    The minimum :math:`\\{0, 1\\}` still goes extinct first, with an extinction value of 2 (node 10). Then, the region
    :math:`\\{5, 6\\}`, of area 10, absorbs the region :math:`\\{0, \\ldots, 4\\}`, of area 5: the minimum
    :math:`\\{3, 4\\}` goes extinct with an extinction value of 5 (root 11), and :math:`\\{5, 6\\}` becomes the most
    important minimum.

    :param graph: input graph, a connected :class:`~higra.UndirectedGraph`
    :param edge_weights: edge weights of the input graph (1d array with one element per edge)
    :param vertex_area: positive areas of the vertices of the input graph (NumPy array with one element per vertex, or
        with the shape of the image for a grid graph; default: computed with :func:`~higra.attribute_vertex_area`)
    :param canonize_tree: if ``True`` (default), the resulting hierarchy is canonized (see
        :func:`~higra.canonize_hierarchy`), otherwise it is a binary tree
    :return: a tree (Concept :class:`~higra.CptHierarchy` whose leaf graph is :attr:`graph`, and Concept
        :class:`~higra.CptBinaryHierarchy` if :attr:`canonize_tree` is ``False``) and its node altitudes (1d array of
        dtype ``float64`` with one element per node of the tree)
    """
    if vertex_area is None:
        vertex_area = hg.attribute_vertex_area(graph)

    vertex_area = hg.linearize_vertex_weights(vertex_area, graph)

    return watershed_hierarchy_by_attribute(graph, edge_weights,
                                            lambda tree, _: hg.attribute_area(tree, vertex_area, graph),
                                            canonize_tree)


def watershed_hierarchy_by_volume(graph, edge_weights, vertex_area=None, canonize_tree=True):
    """
    Compute the watershed hierarchy by volume of the given edge weighted graph.

    This is the watershed hierarchy for the regional attribute volume (see
    :func:`~higra.watershed_hierarchy_by_attribute` for the definition of a watershed hierarchy): the importance of a
    minimum is the volume of the region flooded from it when this region meets a region of larger or equal volume
    (ties are broken arbitrarily).

    The volume of a region flooded up to the level :math:`\\lambda` is the quantity of water it contains: each vertex
    contributes its area times the difference between :math:`\\lambda` and the level of the vertex, which is the
    smallest weight of its incident edges (see :func:`~higra.attribute_volume`). The areas of the vertices are given by
    :attr:`vertex_area` and must be positive. By default, they are computed with :func:`~higra.attribute_vertex_area`:
    each vertex has an area of 1, unless the graph is a region adjacency graph.

    :Complexity:

    The computation takes :math:`\\mathcal{O}(m\\log(m))` time, where :math:`m` is the number of edges of the graph
    (see :func:`~higra.watershed_hierarchy_by_attribute`). If :attr:`vertex_area` is not given and the graph is a
    region adjacency graph, add the time taken by :func:`~higra.attribute_vertex_area`, which is linear in the number
    of vertices of the underlying graph.

    :Example:

    Consider the following 1 x 7 graph, whose edges are labelled with their weights:

    .. code-block:: text

        (0)-- 1 --(1)-- 4 --(2)-- 1 --(3)-- 0 --(4)-- 10 --(5)-- 8 --(6)

    It has three minima: the edges :math:`\\{0, 1\\}` (weight 1), :math:`\\{3, 4\\}` (weight 0) and :math:`\\{5, 6\\}`
    (weight 8). Its catchment basins are :math:`\\{0, 1\\}`, :math:`\\{2, 3, 4\\}` and :math:`\\{5, 6\\}`.

    .. code-block:: python

        graph = hg.get_4_adjacency_graph((1, 7))
        edge_weights = np.asarray((1, 4, 1, 0, 10, 8))
        tree, altitudes = hg.watershed_hierarchy_by_volume(graph, edge_weights)
        tree.parents()
        # array([ 7,  7,  8,  8,  8,  9,  9, 11, 10, 10, 11, 11])
        altitudes
        # array([0., 0., 0., 0., 0., 0., 0., 0., 0., 0., 4., 6.])

    The region :math:`\\{5, 6\\}`, made of 2 vertices, is flooded from the level 8 to the level 10 before it meets the
    region :math:`\\{0, \\ldots, 4\\}`: the minimum :math:`\\{5, 6\\}` goes extinct with an extinction value of
    :math:`2 \\times 2 = 4` (node 10). The region :math:`\\{0, 1\\}` is flooded from the level 1 to the level 4: the
    minimum :math:`\\{0, 1\\}` goes extinct with an extinction value of :math:`2 \\times 3 = 6` (root 11).

    :param graph: input graph, a connected :class:`~higra.UndirectedGraph`
    :param edge_weights: edge weights of the input graph (1d array with one element per edge)
    :param vertex_area: positive areas of the vertices of the input graph (NumPy array with one element per vertex, or
        with the shape of the image for a grid graph; default: computed with :func:`~higra.attribute_vertex_area`)
    :param canonize_tree: if ``True`` (default), the resulting hierarchy is canonized (see
        :func:`~higra.canonize_hierarchy`), otherwise it is a binary tree
    :return: a tree (Concept :class:`~higra.CptHierarchy` whose leaf graph is :attr:`graph`, and Concept
        :class:`~higra.CptBinaryHierarchy` if :attr:`canonize_tree` is ``False``) and its node altitudes (1d array of
        dtype ``float64`` with one element per node of the tree)
    """
    if vertex_area is None:
        vertex_area = hg.attribute_vertex_area(graph)

    vertex_area = hg.linearize_vertex_weights(vertex_area, graph)

    return watershed_hierarchy_by_attribute(graph, edge_weights,
                                            lambda tree, altitudes:
                                            hg.attribute_volume(tree,
                                                                altitudes,
                                                                hg.attribute_area(tree, vertex_area)),
                                            canonize_tree)


def watershed_hierarchy_by_dynamics(graph, edge_weights, canonize_tree=True):
    """
    Compute the watershed hierarchy by dynamics of the given edge weighted graph.

    This is the watershed hierarchy for the regional attribute dynamics (see
    :func:`~higra.watershed_hierarchy_by_attribute` for the definition of a watershed hierarchy): the importance of a
    minimum is its dynamics, that is the difference between the level at which the region flooded from it meets a
    region flooded from a deeper minimum, or from a minimum of the same depth (ties are broken arbitrarily), and the
    level of the minimum (see :func:`~higra.attribute_dynamics`).

    :Complexity:

    The computation takes :math:`\\mathcal{O}(m\\log(m))` time, where :math:`m` is the number of edges of the graph
    (see :func:`~higra.watershed_hierarchy_by_attribute`).

    :Example:

    Consider the following 1 x 7 graph, whose edges are labelled with their weights:

    .. code-block:: text

        (0)-- 1 --(1)-- 4 --(2)-- 1 --(3)-- 0 --(4)-- 10 --(5)-- 8 --(6)

    It has three minima: the edges :math:`\\{0, 1\\}` (weight 1), :math:`\\{3, 4\\}` (weight 0) and :math:`\\{5, 6\\}`
    (weight 8). Its catchment basins are :math:`\\{0, 1\\}`, :math:`\\{2, 3, 4\\}` and :math:`\\{5, 6\\}`.

    .. code-block:: python

        graph = hg.get_4_adjacency_graph((1, 7))
        edge_weights = np.asarray((1, 4, 1, 0, 10, 8))
        tree, altitudes = hg.watershed_hierarchy_by_dynamics(graph, edge_weights)
        tree.parents()
        # array([ 7,  7,  8,  8,  8,  9,  9, 11, 10, 10, 11, 11])
        altitudes
        # array([0., 0., 0., 0., 0., 0., 0., 0., 0., 0., 2., 3.])

    The resulting tree (altitudes on the left) is:

    .. code-block:: text

        3        +---------11----------+
                 |                     |
        2        |              +-----10-------+
                 |              |              |
        0     +--7--+     +-----8-----+     +--9--+
              |     |     |     |     |     |     |
              0     1     2     3     4     5     6

    The nodes 7, 8 and 9 are the catchment basins. The minimum :math:`\\{5, 6\\}`, at level 8, meets the region of the
    deeper minimum :math:`\\{3, 4\\}` at level 10: its dynamics is :math:`10 - 8 = 2` (node 10). The minimum
    :math:`\\{0, 1\\}`, at level 1, meets it at level 4: its dynamics is :math:`4 - 1 = 3` (root 11).

    :param graph: input graph, a connected :class:`~higra.UndirectedGraph`
    :param edge_weights: edge weights of the input graph (1d array with one element per edge)
    :param canonize_tree: if ``True`` (default), the resulting hierarchy is canonized (see
        :func:`~higra.canonize_hierarchy`), otherwise it is a binary tree
    :return: a tree (Concept :class:`~higra.CptHierarchy` whose leaf graph is :attr:`graph`, and Concept
        :class:`~higra.CptBinaryHierarchy` if :attr:`canonize_tree` is ``False``) and its node altitudes (1d array of
        dtype ``float64`` with one element per node of the tree)
    """
    return watershed_hierarchy_by_attribute(graph, edge_weights,
                                            lambda tree, altitudes:
                                            hg.attribute_dynamics(tree,
                                                                  altitudes,
                                                                  "increasing"),
                                            canonize_tree)


def watershed_hierarchy_by_number_of_parents(graph, edge_weights, canonize_tree=True):
    """
    Compute the watershed hierarchy by number of parents of the given edge weighted graph.

    This is the watershed hierarchy for the regional attribute number of parents (see
    :func:`~higra.watershed_hierarchy_by_attribute` for the definition of a watershed hierarchy): the importance of a
    minimum is the number of parents of the region flooded from it when this region meets a region with a larger or
    equal number of parents (ties are broken arbitrarily).

    The number of parents of a region :math:`R` is 1 plus the number of regions of the quasi-flat zone hierarchy of the
    graph (see :func:`~higra.quasi_flat_zone_hierarchy`) that are included in :math:`R` and that have at least one
    child which is not a leaf. This attribute was proposed in:

        B. Perret, J. Cousty, S. J. F. Guimarães and D. S. Maia.
        `Evaluation of Hierarchical Watersheds
        <https://hal.archives-ouvertes.fr/hal-01430865/file/PCGM%20-%20TIP%202018%20-%20Evaluation%20of%20hierarchical%20watersheds.pdf>`_.
        IEEE Transactions on Image Processing 27, no. 4 (2018): 1676-1688.

    :Complexity:

    The computation takes :math:`\\mathcal{O}(m\\log(m))` time, where :math:`m` is the number of edges of the graph
    (see :func:`~higra.watershed_hierarchy_by_attribute`).

    :Example:

    Consider the following 1 x 7 graph, whose edges are labelled with their weights:

    .. code-block:: text

        (0)-- 1 --(1)-- 4 --(2)-- 1 --(3)-- 0 --(4)-- 10 --(5)-- 8 --(6)

    It has three minima: the edges :math:`\\{0, 1\\}` (weight 1), :math:`\\{3, 4\\}` (weight 0) and :math:`\\{5, 6\\}`
    (weight 8). Its catchment basins are :math:`\\{0, 1\\}`, :math:`\\{2, 3, 4\\}` and :math:`\\{5, 6\\}`.

    .. code-block:: python

        graph = hg.get_4_adjacency_graph((1, 7))
        edge_weights = np.asarray((1, 4, 1, 0, 10, 8))
        tree, altitudes = hg.watershed_hierarchy_by_number_of_parents(graph, edge_weights)
        tree.parents()
        # array([ 7,  7,  8,  8,  8,  9,  9, 10, 10, 10, 10])
        altitudes
        # array([0., 0., 0., 0., 0., 0., 0., 0., 0., 0., 1.])

    The regions :math:`\\{0, 1\\}` and :math:`\\{5, 6\\}` contain no nested region: their number of parents is 1. The
    region :math:`\\{2, 3, 4\\}` contains the region :math:`\\{3, 4\\}`, flooded at a lower level: its number of
    parents is 2. The minima :math:`\\{0, 1\\}` and :math:`\\{5, 6\\}` thus both go extinct with an extinction value
    of 1, and the three catchment basins are merged in the root, of altitude 1.

    :param graph: input graph, a connected :class:`~higra.UndirectedGraph`
    :param edge_weights: edge weights of the input graph (1d array with one element per edge)
    :param canonize_tree: if ``True`` (default), the resulting hierarchy is canonized (see
        :func:`~higra.canonize_hierarchy`), otherwise it is a binary tree
    :return: a tree (Concept :class:`~higra.CptHierarchy` whose leaf graph is :attr:`graph`, and Concept
        :class:`~higra.CptBinaryHierarchy` if :attr:`canonize_tree` is ``False``) and its node altitudes (1d array of
        dtype ``float64`` with one element per node of the tree)
    """

    def num_parents(bpt_tree, altitudes):
        # construct quasi flat zone hierarchy from input bpt
        tree, node_map = hg.simplify_tree(bpt_tree, altitudes == altitudes[bpt_tree.parents()])

        # determine inner nodes of the min tree, i.e. nodes of qfz having at least one node that is not a leaf
        num_children = tree.num_children(np.arange(tree.num_vertices()))
        num_children_leaf = np.zeros((tree.num_vertices(),), dtype=np.int64)
        np.add.at(num_children_leaf, tree.parents()[:tree.num_leaves()], 1)
        inner_nodes = num_children != num_children_leaf

        # go back into bpt space
        inner_nodes_bpt = np.zeros((bpt_tree.num_vertices(),), dtype=np.int64)
        inner_nodes_bpt[node_map] = inner_nodes
        inner_nodes = inner_nodes_bpt

        # count number of min tree inner nodes in the subtree rooted in the given node
        res = hg.accumulate_and_add_sequential(bpt_tree,
                                               inner_nodes,
                                               inner_nodes[:tree.num_leaves()],
                                               hg.Accumulators.sum)

        # add 1 to avoid having a zero measure in a minima
        res[bpt_tree.num_leaves():] = res[bpt_tree.num_leaves():] + 1

        return res

    return hg.watershed_hierarchy_by_attribute(graph, edge_weights, num_parents, canonize_tree)


def watershed_hierarchy_by_attribute(graph, edge_weights, attribute_functor, canonize_tree=True):
    """
    Compute the watershed hierarchy of the given edge weighted graph for a user defined regional attribute.

    A *minimum* of an edge weighted graph :math:`(G, w)` is a connected subgraph of :math:`G` with at least one edge,
    whose edges all have the same weight :math:`k`, and such that every other edge with an extremity in this subgraph
    has a weight strictly greater than :math:`k`. A watershed segmentation of :math:`(G, w)` divides its vertices into
    *catchment basins*, one per minimum: the regions obtained by flooding the graph from its minima. When the graph has
    plateaus that are not minima, several watershed segmentations exist: one of them is used.

    The importance of each minimum is measured by its *extinction value* for a regional attribute, such as the area or
    the volume (see :func:`~higra.attribute_extinction_value`). Flood the graph from its minima, level by level, by
    increasing edge weight: at each level :math:`\\lambda`, the regions flooded from the minima that become connected
    by edges of weight :math:`\\lambda` merge. The region with the largest attribute value, computed just before the
    level :math:`\\lambda`, absorbs the other ones (ties are broken arbitrarily): in each absorbed region, the minimum
    that survived goes extinct, and its extinction value is the attribute value of this region. Only the most
    important minimum never goes extinct.

    The watershed hierarchy for this attribute is the hierarchy of watershed segmentations obtained by removing the
    minima one by one, by increasing extinction value:

    - the regions of altitude 0 are the catchment basins of a watershed segmentation, one per minimum; and
    - when a minimum goes extinct, its region is merged with a neighboring region, and the new region has an altitude
      equal to the extinction value of this minimum.

    The definition of hierarchical watersheds follows the one given in:

        J. Cousty, L. Najman.
        `Incremental algorithm for hierarchical minimum spanning forests and saliency of watershed cuts
        <https://hal-upec-upem.archives-ouvertes.fr/hal-00622505/document>`_.
        ISMM 2011: 272-283.

    The attribute is computed by :attr:`attribute_functor`. This function takes two arguments: the binary partition
    tree by altitude ordering of the graph (see :func:`~higra.bpt_canonical`), whose leaf graph is :attr:`graph` but
    which has no minimum spanning tree (Concept :class:`~higra.CptHierarchy` only), and the altitudes of its nodes. It
    returns an array with the attribute value of each node of this tree, which is converted to ``float64``. The
    regions of the flooding are the nodes of this tree whose altitude differs from the altitude of their parent: the
    values of the other nodes are not used. The attribute must be positive and increasing: the attribute value of a
    node must be smaller than or equal to the attribute value of its parent. A ``RuntimeError`` is raised if the
    attribute functor does not return a 1d array with one value per node of the tree.

    If :attr:`canonize_tree` is ``True`` (default), the resulting hierarchy is canonized (see
    :func:`~higra.canonize_hierarchy`): a non-leaf node never has the same altitude as its parent, except the root.
    Otherwise, it is a binary tree, with :math:`|V| - 1` non-leaf nodes, in which consecutive nodes may have the same
    altitude.

    :Complexity:

    The algorithm used is described in:

        Laurent Najman, Jean Cousty, Benjamin Perret.
        `Playing with Kruskal: Algorithms for Morphological Trees in Edge-Weighted Graphs
        <https://hal.archives-ouvertes.fr/file/index/docid/798621/filename/ismm2013-algo.pdf>`_.
        ISMM 2013: 135-146.

    The computation takes :math:`\\mathcal{O}(m\\log(m))` time, where :math:`m` is the number of edges of the graph
    (computation of two binary partition trees by altitude ordering, dominated by the sort of the edge weights), plus
    the time taken by :attr:`attribute_functor`, which is called once.

    :Example:

    Consider the following 1 x 7 graph, whose edges are labelled with their weights:

    .. code-block:: text

        (0)-- 1 --(1)-- 4 --(2)-- 1 --(3)-- 0 --(4)-- 10 --(5)-- 8 --(6)

    It has three minima: the edges :math:`\\{0, 1\\}` (weight 1), :math:`\\{3, 4\\}` (weight 0) and :math:`\\{5, 6\\}`
    (weight 8). Its catchment basins are :math:`\\{0, 1\\}`, :math:`\\{2, 3, 4\\}` and :math:`\\{5, 6\\}`. Its watershed
    hierarchy by area (see also :func:`~higra.watershed_hierarchy_by_area`) is computed with
    :func:`~higra.attribute_area` as attribute:

    .. code-block:: python

        graph = hg.get_4_adjacency_graph((1, 7))
        edge_weights = np.asarray((1, 4, 1, 0, 10, 8))
        tree, altitudes = hg.watershed_hierarchy_by_attribute(graph, edge_weights,
                                                             lambda bpt, _: hg.attribute_area(bpt))
        tree.parents()
        # array([ 7,  7,  8,  8,  8,  9,  9, 10, 10, 10, 10])
        altitudes
        # array([0., 0., 0., 0., 0., 0., 0., 0., 0., 0., 2.])

    The nodes 7, 8 and 9 are the catchment basins. The region :math:`\\{0, 1\\}`, of area 2, meets the region
    :math:`\\{2, 3, 4\\}`, of area 3, at the level 4: it is absorbed, and the minimum :math:`\\{0, 1\\}` goes extinct
    with an extinction value of 2. The region :math:`\\{5, 6\\}`, of area 2, then meets the region
    :math:`\\{0, \\ldots, 4\\}`, of area 5, at the level 10: the minimum :math:`\\{5, 6\\}` also goes extinct with an
    extinction value of 2. The three catchment basins are thus merged in the root, of altitude 2.

    :param graph: input graph, a connected :class:`~higra.UndirectedGraph`
    :param edge_weights: edge weights of the input graph (1d array with one element per edge)
    :param attribute_functor: function computing the regional attribute on a binary partition tree from the tree and
        its node altitudes
    :param canonize_tree: if ``True`` (default), the resulting hierarchy is canonized (see
        :func:`~higra.canonize_hierarchy`), otherwise it is a binary tree
    :return: a tree (Concept :class:`~higra.CptHierarchy` whose leaf graph is :attr:`graph`, and Concept
        :class:`~higra.CptBinaryHierarchy` if :attr:`canonize_tree` is ``False``) and its node altitudes (1d array of
        dtype ``float64`` with one element per node of the tree)
    :raises RuntimeError: if :attr:`attribute_functor` does not return a 1d array with one value per node of the
        binary partition tree
    """

    def helper_functor(tree, altitudes):
        hg.CptHierarchy.link(tree, graph)

        return attribute_functor(tree, altitudes)

    tree, altitudes, mst_edge_map = hg.cpp._watershed_hierarchy_by_attribute(graph, edge_weights, helper_functor)

    hg.CptHierarchy.link(tree, graph)

    if canonize_tree:
        tree, altitudes = hg.canonize_hierarchy(tree, altitudes)
    else:
        mst = hg.subgraph(graph, mst_edge_map)
        hg.CptMinimumSpanningTree.link(mst, graph, mst_edge_map)
        hg.CptBinaryHierarchy.link(tree, mst_edge_map, mst)

    return tree, altitudes


def watershed_hierarchy_by_minima_ordering(graph, edge_weights, minima_ranks, minima_altitudes=None, canonize_tree=True):
    """
    Compute the watershed hierarchy of the given edge weighted graph for the given ordering of its minima.

    A *minimum* of an edge weighted graph :math:`(G, w)` is a connected subgraph of :math:`G` with at least one edge,
    whose edges all have the same weight :math:`k`, and such that every other edge with an extremity in this subgraph
    has a weight strictly greater than :math:`k`. A watershed segmentation of :math:`(G, w)` divides its vertices into
    *catchment basins*, one per minimum: the regions obtained by flooding the graph from its minima. When the graph has
    plateaus that are not minima, several watershed segmentations exist: one of them is used.

    The minima of :math:`(G, w)` are ordered by their rank, from 1 for the least important minimum to :math:`n` for
    the most important one, where :math:`n` is the number of minima. The watershed hierarchy for this ordering is the
    hierarchy of watershed segmentations obtained by removing the minima one by one, by increasing rank:

    - the regions of altitude 0 are the catchment basins of a watershed segmentation, one per minimum; and
    - when the minimum of rank :math:`i` is removed, its region is merged with a neighboring region, and the new region
      has an altitude equal to :math:`i`, or to :math:`minima\\_altitudes[i]` if :attr:`minima_altitudes` is given.

    This definition follows the ones given in:

        J. Cousty, L. Najman.
        `Incremental algorithm for hierarchical minimum spanning forests and saliency of watershed cuts
        <https://hal-upec-upem.archives-ouvertes.fr/hal-00622505/document>`_.
        ISMM 2011: 272-283.

        J. Cousty, L. Najman, B. Perret.
        `Constructive links between some morphological hierarchies on edge-weighted graphs
        <https://hal.archives-ouvertes.fr/file/index/docid/806851/filename/ismm2013.pdf>`_.
        ISMM 2013: 86-97.

    The ranks are given by :attr:`minima_ranks`, a NumPy array of non-negative integers with one value per vertex of
    the graph, such that:

    - each minimum contains exactly one vertex with a non-zero value, which is the rank of this minimum;
    - all the other vertices have the value 0; and
    - two different minima have different ranks.

    Only one vertex of each minimum must be given its rank: if several vertices of a minimum have a non-zero value,
    the result can be wrong (a minimum can be split into several catchment basins).

    :attr:`minima_altitudes` is an optional non-decreasing 1d NumPy array of :math:`n + 1` values such that
    :math:`minima\\_altitudes[i]` is the altitude associated to the minimum of rank :math:`i`. Its first value, at
    index 0, does not correspond to a minimum and must be 0, and the other values must be positive.

    If :attr:`canonize_tree` is ``True`` (default), the hierarchy is canonized (see :func:`~higra.canonize_hierarchy`)
    according to the ranks, before :attr:`minima_altitudes` is applied. Hence, if :attr:`minima_altitudes` contains
    equal values, a non-leaf node may have the same altitude as its parent: apply :func:`~higra.canonize_hierarchy` to
    the result to remove such nodes.

    :Complexity:

    The algorithm used is adapted from the algorithm described in:

        Laurent Najman, Jean Cousty, Benjamin Perret.
        `Playing with Kruskal: Algorithms for Morphological Trees in Edge-Weighted Graphs
        <https://hal.archives-ouvertes.fr/file/index/docid/798621/filename/ismm2013-algo.pdf>`_.
        ISMM 2013: 135-146.

    The computation takes :math:`\\mathcal{O}(m\\log(m))` time, where :math:`m` is the number of edges of the graph
    (computation of two binary partition trees by altitude ordering, dominated by the sort of the edge weights).

    :Example:

    Consider the following 1 x 7 graph, whose edges are labelled with their weights:

    .. code-block:: text

        (0)-- 1 --(1)-- 4 --(2)-- 1 --(3)-- 0 --(4)-- 10 --(5)-- 8 --(6)

    It has three minima: the edges :math:`\\{0, 1\\}` (weight 1), :math:`\\{3, 4\\}` (weight 0) and :math:`\\{5, 6\\}`
    (weight 8). Its catchment basins are :math:`\\{0, 1\\}`, :math:`\\{2, 3, 4\\}` and :math:`\\{5, 6\\}`. The minima
    are given the ranks 2, 3 and 1 respectively, on one of their vertices (0, 3 and 5); the other vertices have the
    value 0:

    .. code-block:: python

        graph = hg.get_4_adjacency_graph((1, 7))
        edge_weights = np.asarray((1, 4, 1, 0, 10, 8))
        minima_ranks = np.asarray((2, 0, 0, 3, 0, 1, 0))
        tree, altitudes = hg.watershed_hierarchy_by_minima_ordering(graph, edge_weights, minima_ranks)
        tree.parents()
        # array([ 7,  7,  8,  8,  8,  9,  9, 11, 10, 10, 11, 11])
        altitudes
        # array([0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 1, 2], dtype=uint64)

    The minimum :math:`\\{5, 6\\}`, of rank 1, is removed first (node 10), then the minimum :math:`\\{0, 1\\}`, of
    rank 2 (root 11). These ranks order the minima by increasing dynamics. With the dynamics of the minima as minima
    altitudes, the tree and the altitudes are the ones given by :func:`~higra.watershed_hierarchy_by_dynamics`:

    .. code-block:: python

        minima_altitudes = np.asarray((0, 2, 3, 10))
        tree, altitudes = hg.watershed_hierarchy_by_minima_ordering(graph, edge_weights, minima_ranks,
                                                                   minima_altitudes)
        altitudes
        # array([0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 2, 3])

    :param graph: input graph, a connected :class:`~higra.UndirectedGraph`
    :param edge_weights: edge weights of the input graph (1d array with one element per edge)
    :param minima_ranks: rank of each minimum, given on exactly one of its vertices, and 0 for all the other vertices
        (1d NumPy array of non-negative integers with one element per vertex)
    :param minima_altitudes: altitude associated to each rank (optional, 1d NumPy array with :math:`n + 1` elements)
    :param canonize_tree: if ``True`` (default), the resulting hierarchy is canonized according to the ranks (see
        :func:`~higra.canonize_hierarchy`), otherwise it is a binary tree
    :return: a tree (Concept :class:`~higra.CptHierarchy` whose leaf graph is :attr:`graph`, and Concept
        :class:`~higra.CptBinaryHierarchy` if :attr:`canonize_tree` is ``False``) and its node altitudes (1d array with
        one element per node of the tree, of dtype ``uint64`` if :attr:`minima_altitudes` is ``None``, and of the
        dtype of :attr:`minima_altitudes` otherwise)
    """

    minima_ranks = hg.cast_to_dtype(minima_ranks, np.uint64)
    tree, altitudes, mst_edge_map = hg.cpp._watershed_hierarchy_by_minima_ordering(graph, edge_weights, minima_ranks)

    hg.CptHierarchy.link(tree, graph)

    if canonize_tree:
        tree, altitudes = hg.canonize_hierarchy(tree, altitudes)
    else:
        mst = hg.subgraph(graph, mst_edge_map)
        hg.CptMinimumSpanningTree.link(mst, graph, mst_edge_map)
        hg.CptBinaryHierarchy.link(tree, mst_edge_map, mst)

    if minima_altitudes is not None:
        altitudes = minima_altitudes[altitudes]

    return tree, altitudes
