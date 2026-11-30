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
from .partition import _labels_as_int64


def _altitudes_for_binding(altitudes):
    """
    Convert node altitudes to one of the types accepted by the horizontal cut binding (int64, uint64 or float64).

    Signed integers and booleans are converted to int64, unsigned integers to uint64, and floating-point values to
    float64. These conversions do not change any value, except for floating-point types wider than float64, which
    are rounded. Complex altitudes raise a TypeError. Other types are returned unchanged.

    :param altitudes: array-like of node altitudes
    :return: a numpy array
    """
    altitudes = np.asarray(altitudes)
    kind = altitudes.dtype.kind
    if kind in 'ib':
        return hg.cast_to_dtype(altitudes, np.int64)
    if kind == 'u':
        return hg.cast_to_dtype(altitudes, np.uint64)
    if kind == 'f':
        return hg.cast_to_dtype(altitudes, np.float64)
    if kind == 'c':
        raise TypeError("Altitudes must be real numbers, got an array of dtype " + str(altitudes.dtype) + ".")
    return altitudes


__AssesserFragmentationOptimalCut_init = hg.AssesserFragmentationOptimalCut.__init__


@hg.extend_class(hg.AssesserFragmentationOptimalCut, method_name="__init__")
def __init_AssesserFragmentationOptimalCut(self, tree, ground_truth, *args, **kwargs):
    """
    __init__(self, tree, ground_truth, optimal_cut_measure=OptimalCutMeasure.BCE, vertex_map=[0], max_regions=200)

    Create an assesser for hierarchy optimal cuts w.r.t. a given ground-truth partition of the base graph vertices
    and the given optimal cut measure (see :class:`~higra.OptimalCutMeasure`). The algorithms will explore optimal
    cuts containing at most max_regions regions.

    Prefer :func:`~higra.make_assesser_fragmentation_optimal_cut`, which deduces the vertex map from the hierarchy.

    :param tree: input binary hierarchy
    :param ground_truth: labelisation of base graph vertices (non-negative integer labels; they do not need to be
        contiguous; a floating-point array is accepted if all its values are integers)
    :param optimal_cut_measure: evaluation measure to use (see enumeration :class:`~higra.OptimalCutMeasure`)
    :param vertex_map: vertex mapping if the hierarchy is build on a region adjacency graph: index of the leaf of
        `tree` containing each base graph vertex; ``[0]`` (default) if the leaves of `tree` are the base graph
        vertices
    :param max_regions: maximum number of regions in the cuts (must be positive)
    """
    __AssesserFragmentationOptimalCut_init(self, tree, _labels_as_int64(ground_truth, "ground_truth"), *args,
                                           **kwargs)


@hg.argument_helper(hg.CptHierarchy, ("leaf_graph", hg.CptRegionAdjacencyGraph))
def make_assesser_fragmentation_optimal_cut(tree,
                                            ground_truth,
                                            measure,
                                            max_regions=200,
                                            vertex_map=None):
    """
    Creates an assesser for hierarchy optimal cuts w.r.t. a given ground-truth partition of the base graph vertices
    and the given optimal cut measure (see :class:`~higra.OptimalCutMeasure`).
    The algorithms will explore optimal cuts containing at most max_regions regions.

    The base graph of the hierarchy is:

        * the leaf graph of the hierarchy if it is not a region adjacency graph
        * the original graph of the leaf graph of the hierarchy if it is a region adjacency graph

    If the hierarchy is built on a region adjacency graph, a region that contains no vertex of the base graph has a
    score of 0 for every measure.

    The scores of the nodes of the hierarchy are computed with memory linear in the size of the hierarchy and of
    the base graph, whatever the number of ground-truth regions. The optimal cut search stores, for each node of the
    hierarchy, its best cuts with up to :attr:`max_regions` regions (or up to the number of leaves below the node if it
    is smaller): its memory usage grows with :attr:`max_regions` and is largest on unbalanced hierarchies.
    Computation time grows with the number of distinct ground-truth labels found in each node of the
    hierarchy: ground truths with many small regions (for example one region per vertex) on deep or unbalanced
    hierarchies can take much longer than ground truths with a few large regions.

    :param tree: input binary hierarchy (Concept :class:`~higra.CptHierarchy`)
    :param ground_truth: labelisation of base graph vertices (non-negative integer labels; they do not need to be
        contiguous; a floating-point array is accepted if all its values are integers)
    :param measure: evaluation measure to use (see enumeration :class:`~higra.OptimalCutMeasure`)
    :param max_regions: maximum number of regions in the cuts (must be positive)
    :param vertex_map: optional, vertex mapping if the hierarchy is build on a region adjacency graph: index of the leaf of `tree` containing each base graph vertex (deduced from :class:`~higra.CptRegionAdjacencyGraph` on the leaf graph of `tree`)
    :return: an object of type :class:`~higra.AssesserFragmentationOptimalCut`
    """
    if vertex_map is None:
        return hg.AssesserFragmentationOptimalCut(tree, ground_truth, measure, max_regions=int(max_regions))
    else:
        vertex_map = hg.cast_to_dtype(vertex_map, np.int64)
        return hg.AssesserFragmentationOptimalCut(tree, ground_truth, measure, max_regions=int(max_regions),
                                                  vertex_map=vertex_map)


@hg.argument_helper(hg.CptHierarchy, ("leaf_graph", hg.CptRegionAdjacencyGraph))
def assess_fragmentation_optimal_cut(tree,
                                     ground_truth,
                                     measure,
                                     max_regions=200,
                                     vertex_map=None):
    """
    Fragmentation curve of the optimal cuts in a hierarchy w.r.t. a given measure.

    The base graph of the hierarchy is:

        * the leaf graph of the hierarchy if it is not a region adjacency graph
        * the original graph of the leaf graph of the hierarchy if it is a region adjacency graph

    See :func:`~higra.make_assesser_fragmentation_optimal_cut` for the score of regions that contain no vertex and for
    memory usage and computation time.

    :param tree: input binary hierarchy (Concept :class:`~higra.CptHierarchy`)
    :param ground_truth: labelisation of base graph vertices (non-negative integer labels; they do not need to be
        contiguous; a floating-point array is accepted if all its values are integers)
    :param measure: evaluation measure to use (see enumeration :class:`~higra.OptimalCutMeasure`)
    :param max_regions: maximum number of regions in the cuts (must be positive)
    :param vertex_map: optional, vertex mapping if the hierarchy is build on a region adjacency graph: index of the leaf of `tree` containing each base graph vertex (deduced from :class:`~higra.CptRegionAdjacencyGraph` on the leaf graph of `tree`)
    :return: an object of type :class:`~higra.FragmentationCurve`
    """
    assesser = make_assesser_fragmentation_optimal_cut(tree, ground_truth, measure, max_regions, vertex_map)
    return assesser.fragmentation_curve()


@hg.argument_helper(hg.CptHierarchy, ("leaf_graph", hg.CptRegionAdjacencyGraph))
def assess_fragmentation_horizontal_cut(tree,
                                        altitudes,
                                        ground_truth,
                                        measure,
                                        max_regions=200,
                                        vertex_map=None):
    """
    Fragmentation curve of the horizontal cuts in a hierarchy w.r.t. a given measure.

    The base graph of the hierarchy is:

        * the leaf graph of the hierarchy if it is not a region adjacency graph
        * the original graph of the leaf graph of the hierarchy if it is a region adjacency graph

    :param tree: input hierarchy (Concept :class:`~higra.CptHierarchy`)
    :param altitudes: altitudes of the nodes of the input hierarchy (non-negative integer or floating point values, 0
        for the leaves)
    :param ground_truth: labelisation of base graph vertices (non-negative integer labels; they do not need to be
        contiguous; a floating-point array is accepted if all its values are integers)
    :param measure: evaluation measure to use (see enumeration :class:`~higra.PartitionMeasure`)
    :param max_regions: maximum number of regions in the cuts
    :param vertex_map: optional, vertex mapping if the hierarchy is build on a region adjacency graph: index of the leaf of `tree` containing each base graph vertex (deduced from :class:`~higra.CptRegionAdjacencyGraph` on the leaf graph of `tree`)
    :return: an object of type :class:`~higra.FragmentationCurve`
    """

    altitudes = _altitudes_for_binding(altitudes)
    ground_truth = _labels_as_int64(ground_truth, "ground_truth")
    if vertex_map is None:
        return hg.cpp._assess_fragmentation_horizontal_cut(tree, altitudes, ground_truth, measure,
                                                           max_regions=int(max_regions))
    else:
        vertex_map = hg.cast_to_dtype(vertex_map, np.int64)
        return hg.cpp._assess_fragmentation_horizontal_cut(tree, altitudes, ground_truth, measure,
                                                           max_regions=int(max_regions),
                                                           vertex_map=vertex_map)
