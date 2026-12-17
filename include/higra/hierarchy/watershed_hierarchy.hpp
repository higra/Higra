/***************************************************************************
* Copyright ESIEE Paris (2018)                                             *
*                                                                          *
* Contributor(s) : Benjamin Perret                                         *
*                                                                          *
* Distributed under the terms of the CECILL-B License.                     *
*                                                                          *
* The full license is in the file LICENSE, distributed with this software. *
****************************************************************************/

#pragma once

#include "common.hpp"
#include "higra/graph.hpp"
#include "hierarchy_core.hpp"
#include "higra/attribute/tree_attribute.hpp"
#include "higra/algo/graph_core.hpp"

namespace hg {

    namespace watershed_hierarchy_internal {

        template<typename tree_t, typename T1, typename T2>
        auto correct_attribute_BPT(const tree_t &tree,
                                   const T1 &altitude,
                                   const T2 &attribute) {
            using value_type = typename T2::value_type;
            tree.compute_children();
            array_1d<value_type> result = hg::empty_like(attribute);
            for (auto n: leaves_iterator(tree)) {
                result(n) = 0;
            }
            for (auto n: leaves_to_root_iterator(tree, leaves_it::exclude, root_it::exclude)) {
                if (altitude(n) != altitude(parent(n, tree))) {
                    result(n) = attribute(n);
                } else {
                    value_type maxc = std::numeric_limits<value_type>::lowest();
                    for (auto c: children_iterator(n, tree)) {
                        maxc = (std::max)(maxc, (is_leaf(c, tree)) ? 0 : result(c));
                    }
                    result(n) = maxc;
                }
            }
            result(root(tree)) = attribute(root(tree));
            return result;
        };

        /*
         * Compute the binary partition tree by altitude ordering of the minimum spanning tree mst of graph, weighted
         * by mst_edge_weights, and express its mst_edge_map in terms of the edges of graph: mst_edge_map maps the
         * edges of mst to the edges of graph.
         */
        template<typename graph_t, typename T>
        auto bpt_canonical_on_mst(const graph_t &mst,
                                  const T &mst_edge_weights,
                                  const array_1d<index_t> &mst_edge_map) {
            auto res = bpt_canonical(mst, mst_edge_weights);
            for (index_t i = 0; i < (index_t) res.mst_edge_map.size(); i++) {
                res.mst_edge_map(i) = mst_edge_map(res.mst_edge_map(i));
            }
            return res;
        };
    }

    /**
     * Compute the watershed hierarchy of the given edge weighted graph for a user defined regional attribute.
     *
     * A *minimum* of an edge weighted graph \f$(G, w)\f$ is a connected subgraph of \f$G\f$ with at least one edge,
     * whose edges all have the same weight \f$k\f$, and such that every other edge with an extremity in this subgraph
     * has a weight strictly greater than \f$k\f$. A watershed segmentation of \f$(G, w)\f$ divides its vertices into
     * *catchment basins*, one per minimum: the regions obtained by flooding the graph from its minima. When the graph
     * has plateaus that are not minima, several watershed segmentations exist: one of them is used.
     *
     * The importance of each minimum is measured by its *extinction value* for a regional attribute, such as the area
     * or the volume. Flood the graph from its minima, level by level, by increasing edge weight: at each level
     * \f$\lambda\f$, the regions flooded from the minima that become connected by edges of weight \f$\lambda\f$ merge.
     * The region with the largest attribute value, computed just before the level \f$\lambda\f$, absorbs the other ones
     * (ties are broken arbitrarily): in each absorbed region, the minimum that survived goes extinct, and its
     * extinction value is the attribute value of this region. Only the most important minimum never goes extinct.
     *
     * The watershed hierarchy for this attribute is the hierarchy of watershed segmentations obtained by removing the
     * minima one by one, by increasing extinction value:
     *
     * - the regions of altitude 0 are the catchment basins of a watershed segmentation, one per minimum; and
     * - when a minimum goes extinct, its region is merged with a neighboring region, and the new region has an altitude
     *   equal to the extinction value of this minimum.
     *
     * The definition of hierarchical watersheds follows the one given in:
     *
     * J. Cousty, L. Najman. "Incremental algorithm for hierarchical minimum spanning forests and saliency of watershed
     * cuts" (https://hal-upec-upem.archives-ouvertes.fr/hal-00622505/document). ISMM 2011: 272-283.
     *
     * The attribute is computed by attribute_functor. This function takes two arguments: the binary partition tree by
     * altitude ordering of the graph (see bpt_canonical), and the altitudes of its nodes (a 1d array of the same
     * element type as edge_weights). It returns a 1d array with the attribute value of each node of this tree. The
     * regions of the flooding are the nodes of this tree whose altitude differs from the altitude of their parent: the
     * values of the other nodes are not used. The attribute must be positive and increasing: the attribute value of a
     * node must be smaller than or equal to the attribute value of its parent. A std::runtime_error is thrown if the
     * result of the attribute functor is not a 1d array with one value per node of the tree.
     *
     * The resulting hierarchy is a binary tree, with \f$|V| - 1\f$ non-leaf nodes, in which consecutive nodes may have
     * the same altitude (see canonize_hierarchy to remove them). The graph must be connected, otherwise an exception is
     * raised.
     *
     * Complexity: The algorithm used is described in:
     *
     * Laurent Najman, Jean Cousty, Benjamin Perret. "Playing with Kruskal: Algorithms for Morphological Trees in
     * Edge-Weighted Graphs" (https://hal.archives-ouvertes.fr/file/index/docid/798621/filename/ismm2013-algo.pdf). ISMM
     * 2013: 135-146.
     *
     * The computation takes \f$\mathcal{O}(m\log(m))\f$ time, where \f$m\f$ is the number of edges of the graph
     * (computation of two binary partition trees by altitude ordering, dominated by the sort of the edge weights), plus
     * the time taken by attribute_functor, which is called once.
     *
     * @tparam graph_t graph type
     * @tparam T element type of edge_weights
     * @tparam F type of attribute_functor
     * @param graph input graph, connected
     * @param edge_weights edge weights of the input graph (1d array with one element per edge)
     * @param attribute_functor function computing the regional attribute on a binary partition tree from the tree and
     *     its node altitudes
     * @return a node_weighted_tree_and_mst structure composed of the binary tree, its node altitudes (a 1d array with
     *     one element per node of the tree, of the element type of the attribute values), and a mst_edge_map (a 1d
     *     array with one element per non-leaf node of the tree): mst_edge_map(i) is the index of the edge of graph
     *     that created the non-leaf node num_leaves(tree) + i, and these edges form a minimum spanning tree of graph
     */
    template<typename graph_t, typename T, typename F>
    auto watershed_hierarchy_by_attribute(
            const graph_t &graph,
            array_view<const T> edge_weights,
            const F &attribute_functor) {
        hg_assert_edge_weights(graph, edge_weights);
        hg_assert_1d_array(edge_weights);

        auto bptc = bpt_canonical(graph, edge_weights);
        auto &bpt = bptc.tree;
        auto &altitude = bptc.altitudes;
        auto &mst_edge_map = bptc.mst_edge_map;
        auto mst = subgraph_spanning(graph, mst_edge_map);

        auto bpt_attribute = attribute_functor(bpt, altitude);
        hg_assert(bpt_attribute.dimension() == 1,
                  "The result of the attribute function must be a 1d array, got an array of dimension " +
                  std::to_string(bpt_attribute.dimension()) + ".");
        hg_assert((index_t) bpt_attribute.shape()[0] == num_vertices(bpt),
                  "The result of the attribute function must contain one value per node of the binary partition "
                  "tree: expected " + std::to_string(num_vertices(bpt)) + " values, got " +
                  std::to_string(bpt_attribute.shape()[0]) + ".");
        auto corrected_attribute = watershed_hierarchy_internal::correct_attribute_BPT(bpt, altitude, bpt_attribute);
        auto persistence = accumulate_parallel(bpt, corrected_attribute, accumulator_min());
        persistence.slice(0, num_leaves(bpt)).fill(0);

        auto mst_edge_weights = persistence.slice(num_leaves(bpt), num_vertices(bpt));

        return watershed_hierarchy_internal::bpt_canonical_on_mst(mst, mst_edge_weights, mst_edge_map);
    };

    /**
     * Compute the watershed hierarchy of the given edge weighted graph for the given ordering of its minima.
     *
     * A *minimum* of an edge weighted graph \f$(G, w)\f$ is a connected subgraph of \f$G\f$ with at least one edge,
     * whose edges all have the same weight \f$k\f$, and such that every other edge with an extremity in this subgraph
     * has a weight strictly greater than \f$k\f$. A watershed segmentation of \f$(G, w)\f$ divides its vertices into
     * *catchment basins*, one per minimum: the regions obtained by flooding the graph from its minima. When the graph
     * has plateaus that are not minima, several watershed segmentations exist: one of them is used.
     *
     * The minima of \f$(G, w)\f$ are ordered by their rank, from 1 for the least important minimum to \f$n\f$ for the
     * most important one, where \f$n\f$ is the number of minima. The watershed hierarchy for this ordering is the
     * hierarchy of watershed segmentations obtained by removing the minima one by one, by increasing rank:
     *
     * - the regions of altitude 0 are the catchment basins of a watershed segmentation, one per minimum; and
     * - when the minimum of rank \f$i\f$ is removed, its region is merged with a neighboring region, and the new region
     *   has an altitude equal to \f$i\f$.
     *
     * This definition follows the ones given in:
     *
     * J. Cousty, L. Najman. "Incremental algorithm for hierarchical minimum spanning forests and saliency of watershed
     * cuts" (https://hal-upec-upem.archives-ouvertes.fr/hal-00622505/document). ISMM 2011: 272-283.
     *
     * J. Cousty, L. Najman, B. Perret. "Constructive links between some morphological hierarchies on edge-weighted
     * graphs" (https://hal.archives-ouvertes.fr/file/index/docid/806851/filename/ismm2013.pdf). ISMM 2013: 86-97.
     *
     * The ranks are given by minima_ranks, an array of non-negative integers with one value per vertex of the graph,
     * such that:
     *
     * - each minimum contains exactly one vertex with a non-zero value, which is the rank of this minimum;
     * - all the other vertices have the value 0; and
     * - two different minima have different ranks.
     *
     * Only one vertex of each minimum must be given its rank: if several vertices of a minimum have a non-zero value,
     * the result can be wrong (a minimum can be split into several catchment basins).
     *
     * The resulting hierarchy is a binary tree, with \f$|V| - 1\f$ non-leaf nodes, in which consecutive nodes may have
     * the same altitude (see canonize_hierarchy to remove them). The graph must be connected, otherwise an exception is
     * raised.
     *
     * Complexity: The algorithm used is adapted from the algorithm described in:
     *
     * Laurent Najman, Jean Cousty, Benjamin Perret. "Playing with Kruskal: Algorithms for Morphological Trees in
     * Edge-Weighted Graphs" (https://hal.archives-ouvertes.fr/file/index/docid/798621/filename/ismm2013-algo.pdf). ISMM
     * 2013: 135-146.
     *
     * The computation takes \f$\mathcal{O}(m\log(m))\f$ time, where \f$m\f$ is the number of edges of the graph
     * (computation of two binary partition trees by altitude ordering, dominated by the sort of the edge weights).
     *
     * @tparam graph_t graph type
     * @tparam T1 element type of edge_weights
     * @tparam T2 element type of minima_ranks, an integral type
     * @param graph input graph, connected
     * @param edge_weights edge weights of the input graph (1d array with one element per edge)
     * @param minima_ranks rank of each minimum, given on exactly one of its vertices, and 0 for all the other vertices
     *     (1d array of non-negative integers with one element per vertex)
     * @return a node_weighted_tree_and_mst structure composed of the binary tree, its node altitudes (a 1d array with
     *     one element per node of the tree, of the same element type as minima_ranks), and a mst_edge_map (see
     *     watershed_hierarchy_by_attribute)
     */
    template<typename graph_t, typename T1, typename T2>
    auto watershed_hierarchy_by_minima_ordering(
            const graph_t &graph,
            array_view<const T1> edge_weights,
            array_view<const T2> minima_ranks) {
        hg_assert_edge_weights(graph, edge_weights);
        hg_assert_1d_array(edge_weights);
        hg_assert_vertex_weights(graph, minima_ranks);
        hg_assert_1d_array(minima_ranks);
        hg_assert_integral_value_type(minima_ranks);

        auto bptc = bpt_canonical(graph, edge_weights);
        auto &bpt = bptc.tree;
        auto &mst_edge_map = bptc.mst_edge_map;
        auto mst = subgraph_spanning(graph, mst_edge_map);

        auto extinction = accumulate_sequential(bpt, minima_ranks, accumulator_max());
        extinction.slice(0, num_leaves(bpt)).fill(0);
        auto persistence = accumulate_parallel(bpt, extinction, accumulator_min());
        persistence.slice(0, num_leaves(bpt)).fill(0);

        auto mst_edge_weights = persistence.slice(num_leaves(bpt), num_vertices(bpt));

        return watershed_hierarchy_internal::bpt_canonical_on_mst(mst, mst_edge_weights, mst_edge_map);
    };

    /**
     * Compute the watershed hierarchy by area of the given edge weighted graph.
     *
     * This is the watershed hierarchy for the regional attribute area (see watershed_hierarchy_by_attribute for the
     * definition of a watershed hierarchy): the importance of a minimum is the area of the region flooded from it when
     * this region meets a region of larger or equal area (ties are broken arbitrarily).
     *
     * The area of a region is the sum of the areas of its vertices (see attribute_area). The areas of the vertices are
     * given by vertex_area and must be positive. If vertex_area is omitted, each vertex has an area of 1.
     *
     * The resulting hierarchy is a binary tree, with \f$|V| - 1\f$ non-leaf nodes, in which consecutive nodes may have
     * the same altitude (see canonize_hierarchy to remove them).
     *
     * Complexity: The computation takes \f$\mathcal{O}(m\log(m))\f$ time, where \f$m\f$ is the number of edges of the
     * graph (see watershed_hierarchy_by_attribute).
     *
     * @tparam graph_t graph type
     * @tparam T1 element type of edge_weights
     * @tparam T2 element type of vertex_area
     * @param graph input graph, connected
     * @param edge_weights edge weights of the input graph (1d array with one element per edge)
     * @param vertex_area positive areas of the vertices of the input graph (1d array with one element per vertex;
     *     default: 1 for each vertex)
     * @return a node_weighted_tree_and_mst structure composed of the binary tree, its node altitudes (a 1d array with
     *     one element per node of the tree, of the same element type as vertex_area, or index_t if vertex_area is
     *     omitted), and a mst_edge_map (see watershed_hierarchy_by_attribute)
     */
    template<typename graph_t, typename T1, typename T2>
    auto watershed_hierarchy_by_area(
            const graph_t &graph,
            array_view<const T1> edge_weights,
            array_view<const T2> vertex_area) {

        return watershed_hierarchy_by_attribute(
                graph,
                edge_weights,
                [&vertex_area](const tree &t, const auto &) {
                    return attribute_area(t, vertex_area);
                });
    };
 
    template<typename graph_t, typename T1>
    auto watershed_hierarchy_by_area(
            const graph_t &graph,
            array_view<const T1> xedge_weights) {
        array_1d<index_t> vertex_area = hg::ones<index_t>({num_vertices(graph)});
        return watershed_hierarchy_by_area(graph, xedge_weights, vertex_area);
    };

    /**
     * Compute the watershed hierarchy by volume of the given edge weighted graph.
     *
     * This is the watershed hierarchy for the regional attribute volume (see watershed_hierarchy_by_attribute for the
     * definition of a watershed hierarchy): the importance of a minimum is the volume of the region flooded from it
     * when this region meets a region of larger or equal volume (ties are broken arbitrarily).
     *
     * The volume of a region flooded up to the level \f$\lambda\f$ is the quantity of water it contains: each vertex
     * contributes its area times the difference between \f$\lambda\f$ and the level of the vertex, which is the
     * smallest weight of its incident edges (see attribute_volume). The areas of the vertices are given by vertex_area
     * and must be positive. If vertex_area is omitted, each vertex has an area of 1.
     *
     * The resulting hierarchy is a binary tree, with \f$|V| - 1\f$ non-leaf nodes, in which consecutive nodes may have
     * the same altitude (see canonize_hierarchy to remove them).
     *
     * Complexity: The computation takes \f$\mathcal{O}(m\log(m))\f$ time, where \f$m\f$ is the number of edges of the
     * graph (see watershed_hierarchy_by_attribute).
     *
     * @tparam graph_t graph type
     * @tparam T1 element type of edge_weights
     * @tparam T2 element type of vertex_area
     * @param graph input graph, connected
     * @param edge_weights edge weights of the input graph (1d array with one element per edge)
     * @param vertex_area positive areas of the vertices of the input graph (1d array with one element per vertex;
     *     default: 1 for each vertex)
     * @return a node_weighted_tree_and_mst structure composed of the binary tree, its node altitudes (a 1d array of
     *     doubles with one element per node of the tree), and a mst_edge_map (see watershed_hierarchy_by_attribute)
     */
    template<typename graph_t, typename T1, typename T2>
    auto watershed_hierarchy_by_volume(
            const graph_t &graph,
            array_view<const T1> edge_weights,
            array_view<const T2> vertex_area) {

        return watershed_hierarchy_by_attribute(
                graph,
                edge_weights,
                [&vertex_area](const tree &t, const auto &altitude) {
                    return attribute_volume(t, altitude, attribute_area(t, vertex_area));
                });
    };

    template<typename graph_t, typename T1>
    auto watershed_hierarchy_by_volume(
            const graph_t &graph,
            array_view<const T1> xedge_weights) {
        array_1d<index_t> vertex_area = hg::ones<index_t>({num_vertices(graph)});
        return watershed_hierarchy_by_volume(graph, xedge_weights, vertex_area);
    };

    /**
     * Compute the watershed hierarchy by dynamics of the given edge weighted graph.
     *
     * This is the watershed hierarchy for the regional attribute dynamics (see watershed_hierarchy_by_attribute for the
     * definition of a watershed hierarchy): the importance of a minimum is its dynamics, that is the difference between
     * the level at which the region flooded from it meets a region flooded from a deeper minimum, or from a minimum of
     * the same depth (ties are broken arbitrarily), and the level of the minimum (see attribute_dynamics).
     *
     * The resulting hierarchy is a binary tree, with \f$|V| - 1\f$ non-leaf nodes, in which consecutive nodes may have
     * the same altitude (see canonize_hierarchy to remove them).
     *
     * Complexity: The computation takes \f$\mathcal{O}(m\log(m))\f$ time, where \f$m\f$ is the number of edges of the
     * graph (see watershed_hierarchy_by_attribute).
     *
     * @tparam graph_t graph type
     * @tparam T element type of edge_weights
     * @param graph input graph, connected
     * @param edge_weights edge weights of the input graph (1d array with one element per edge)
     * @return a node_weighted_tree_and_mst structure composed of the binary tree, its node altitudes (a 1d array with
     *     one element per node of the tree, of the same element type as edge_weights), and a mst_edge_map (see
     *     watershed_hierarchy_by_attribute)
     */
    template<typename graph_t, typename T>
    auto watershed_hierarchy_by_dynamics(
            const graph_t &graph,
            array_view<const T> edge_weights) {

        return watershed_hierarchy_by_attribute(
                graph,
                edge_weights,
                [](const tree &t, const auto &altitude) {
                    return attribute_dynamics(t, altitude, true);
                });
    };

}
