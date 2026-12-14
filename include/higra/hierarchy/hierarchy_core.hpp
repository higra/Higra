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
#include "higra/structure/unionfind.hpp"
#include "higra/graph.hpp"
#include "higra/sorting.hpp"
#include "higra/accumulator/tree_accumulator.hpp"
#include "higra/structure/lca_fast.hpp"
#include <utility>
#include <tuple>
#include <queue>

namespace hg {

    /**
     * A simple structure to hold the result of canonical bpt function.
     *
     * See make_node_weighted_tree_and_mst for construction
     *
     * @tparam tree_t
     * @tparam altitude_t
     * @tparam mst_t
     */
    template<typename tree_t, typename altitude_t>
    struct node_weighted_tree_and_mst {
        tree_t tree;
        altitude_t altitudes;
        array_1d<index_t> mst_edge_map;
    };

    template<typename tree_t, typename altitude_t>
    decltype(auto) make_node_weighted_tree_and_mst(
            tree_t &&tree,
            altitude_t &&node_altitude,
            array_1d<index_t> &&mst_edge_map) {
        return node_weighted_tree_and_mst<tree_t, altitude_t>{std::forward<tree_t>(tree),
                                                              std::forward<altitude_t>(node_altitude),
                                                              std::forward<array_1d<index_t> >(mst_edge_map)};
    }

    namespace hierarchy_core_internal {
        /**
         * @tparam S1 1d indexable sequence type (see ``is_1d_indexable_v``): edge sources
         * @tparam S2 1d indexable sequence type: edge targets
         */
        template<typename S1, typename S2, typename T>
        auto bpt_canonical_from_sorted_edges(const S1 &sources,
                                             const S2 &targets,
                                             array_view<const T> sorted_edge_indices,
                                             const index_t num_vertices) {
            HG_TRACE();
            static_assert(is_1d_indexable_v<S1> && is_1d_indexable_v<S2>,
                          "Edge sources and targets must be 1d indexable sequences.");
            assert_1d_indexable(sources, "sources");
            assert_1d_indexable(targets, "targets");
            hg_assert((index_t) sources.size() == (index_t) targets.size(),
                      "Shapes of 'sources' and 'targets' must be equal.");
            hg_assert_1d_array(sorted_edge_indices);
            hg_assert((index_t) sources.size() == (index_t) sorted_edge_indices.size(),
                      "Shapes of 'sources' and 'sorted_edge_indices' must be equal.");
            static_assert(std::is_integral<indexable_1d_value_t<S1>>::value,
                          "Array values of 'sources' must be integral (char, short, int, long...).");
            static_assert(std::is_integral<indexable_1d_value_t<S2>>::value,
                          "Array values of 'targets' must be integral (char, short, int, long...).");
            hg_assert_integral_value_type(sorted_edge_indices);

            auto num_edge_mst = num_vertices - 1;

            array_1d<index_t> mst_edge_map = hg::empty<index_t>({num_edge_mst});

            union_find uf(num_vertices);

            array_1d<index_t> roots = hg::arange<index_t>(num_vertices);
            array_1d<index_t> parents = hg::arange<index_t>(num_vertices * 2 - 1);

            index_t num_nodes = num_vertices;
            index_t num_edge_found = 0;
            index_t i = 0;

            while (num_edge_found < num_edge_mst && i < (index_t) sorted_edge_indices.size()) {
                auto ei = sorted_edge_indices[i];
                auto c1 = uf.find(sources(ei));
                auto c2 = uf.find(targets(ei));
                if (c1 != c2) {
                    parents[roots[c1]] = num_nodes;
                    parents[roots[c2]] = num_nodes;
                    auto newRoot = uf.link(c1, c2);
                    roots[newRoot] = num_nodes;
                    mst_edge_map(num_edge_found) = ei;
                    num_nodes++;
                    num_edge_found++;
                }
                i++;
            }
            hg_assert(num_edge_found == num_edge_mst, "Input graph must be connected.");

            return std::make_pair(
                    parents,
                    std::move(mst_edge_map));
        };
    }

    /**
     * Compute the *canonical binary partition tree*, also called *binary partition tree by altitude ordering* or
     * *connectivity constrained single linkage clustering*, of the given edge weighted graph.
     *
     * The following definition is adapted from:
     *
     * Cousty, Jean, Laurent Najman, Yukiko Kenmochi, and Silvio Guimarães. "Hierarchical segmentations with graphs:
     * quasi-flat zones, minimum spanning trees, and saliency maps."
     * (https://hal.archives-ouvertes.fr/hal-01344727/document) Journal of Mathematical Imaging and Vision 60, no. 4
     * (2018): 479-502.
     *
     * Let \f$G=(V,E)\f$ be a connected undirected graph and let \f$\prec\f$ be a total order on \f$E\f$. Let
     * \f$e_1 \prec e_2 \prec \cdots \prec e_{|E|}\f$ be the edges of \f$G\f$ sorted according to \f$\prec\f$. The
     * *canonical binary partition hierarchy* of \f$G\f$ for \f$\prec\f$ is the sequence of nested partitions
     * \f$P_0, \ldots, P_{|E|}\f$ of \f$V\f$ defined by:
     *
     * - \f$P_0 = \{\{v\} \mid v \in V\}\f$: the finest partition is composed of every singleton of \f$V\f$; and
     * - for \f$n \geq 1\f$, with \f$e_n = \{x, y\}\f$ and \f$P_{n-1}^x\f$ and \f$P_{n-1}^y\f$ the regions of
     *   \f$P_{n-1}\f$ that contain \f$x\f$ and \f$y\f$ respectively:
     *
     * \f[
     *     P_n = \begin{cases}
     *         P_{n-1} & \textrm{if } P_{n-1}^x = P_{n-1}^y\\
     *         \left(P_{n-1} \setminus \{P_{n-1}^x, P_{n-1}^y\}\right) \cup \{P_{n-1}^x \cup P_{n-1}^y\}
     *         & \textrm{otherwise}
     *     \end{cases}
     * \f]
     *
     * At the step \f$n\f$, if the two extremities of the \f$n\f$-th smallest edge are in two different regions, these
     * two regions are replaced by their union. Otherwise, the partition is unchanged.
     *
     * The *canonical binary partition tree* is the tree representing the merging steps of this sequence: its leaves are
     * the vertices of \f$G\f$, and each non-leaf node is the union of two regions, which are its two children. The tree
     * is thus binary, with \f$|V|\f$ leaves and \f$|V| - 1\f$ non-leaf nodes. Each merging step, and thus each non-leaf
     * node of the tree, is associated to the edge of the graph that led to this merge, called its *building edge*. The
     * set of all the building edges is a minimum spanning tree of the graph for the given edge ordering \f$\prec\f$.
     *
     * The map that associates every non-leaf node of the tree to its building edge is called the *mst_edge_map*. It is
     * an array of size \f$tree.num\_vertices() - tree.num\_leaves()\f$ such that, for any non-leaf node \f$i\f$ of the
     * tree, \f$mst\_edge\_map[i - tree.num\_leaves()]\f$ is the index of the building edge of \f$i\f$ in \f$G\f$.
     *
     * The ordering \f$\prec\f$ is given by the edge weights: the edges are sorted by increasing weight, and edges of
     * equal weights are ordered by increasing index.
     *
     * The altitudes of the nodes of the tree are computed as follows:
     *
     * - the altitude of a leaf is 0; and
     * - the altitude of a non-leaf node is the weight of its building edge.
     *
     * The graph must be connected, otherwise an exception is raised.
     *
     * Complexity: The algorithm used is based on Kruskal's minimum spanning tree algorithm and is described in:
     *
     * Laurent Najman, Jean Cousty, Benjamin Perret. "Playing with Kruskal: Algorithms for Morphological Trees in
     * Edge-Weighted Graphs" (https://hal.archives-ouvertes.fr/file/index/docid/798621/filename/ismm2013-algo.pdf). ISMM
     * 2013: 135-146.
     *
     * The computation takes \f$\mathcal{O}(m\log(m))\f$ time, where \f$m\f$ is the number of edges of the graph: it is
     * dominated by the sort of the edge weights, the construction of the tree itself taking
     * \f$\mathcal{O}(m\,\alpha(n))\f$ time, where \f$n\f$ is the number of vertices of the graph and \f$\alpha\f$ is
     * the inverse Ackermann function.
     *
     * @tparam graph_t graph type
     * @tparam T element type of edge_weights
     * @param graph input graph, connected
     * @param edge_weights edge weights of the input graph (1d array with one element per edge)
     * @return a node_weighted_tree_and_mst structure composed of the tree, its node altitudes (a 1d array with one
     *     element per node of the tree, of the same element type as edge_weights), and its mst_edge_map
     */
    template<typename graph_t, typename T>
    auto bpt_canonical(const graph_t &graph, array_view<const T> edge_weights) {
        HG_TRACE();
        hg_assert_edge_weights(graph, edge_weights);
        hg_assert_1d_array(edge_weights);

        array_1d<index_t> sorted_edges_indices = stable_arg_sort(edge_weights);

        auto res = hierarchy_core_internal::bpt_canonical_from_sorted_edges(sources(graph),
                                                                            targets(graph),
                                                                            sorted_edges_indices,
                                                                            num_vertices(graph));
        auto &parents = res.first;
        auto &mst_edge_map = res.second;

        auto num_points = num_vertices(graph);

        array_1d<T> levels = hg::zeros<T>({parents.size()});
        hg::assign(levels.slice(num_points, levels.size()), hg::take(edge_weights, mst_edge_map));

        return make_node_weighted_tree_and_mst(
                tree(std::move(parents)),
                std::move(levels),
                std::move(mst_edge_map));
    };


    /**
     * Create a copy of the given tree in which the nodes \f$i\f$ such that \f$criterion(i)\f$ is true are removed.
     *
     * When a node is removed, its children become children of its closest ancestor that is not removed. The root of the
     * tree is never removed. The leaves are handled according to process_leaves:
     *
     * - if process_leaves is false (default), a leaf is never removed, whatever the value of \f$criterion(i)\f$;
     * - if process_leaves is true, the leaves may also be removed. A node that is not removed but whose descendants are
     *   all removed then becomes a leaf of the new tree. As the leaves must have the smallest indices of a tree, the
     *   nodes are reordered: this is a more complex and slower operation.
     *
     * The returned node_map is an array that maps any node index \f$i\f$ of the new tree to the index of the
     * corresponding node in the input tree. The new tree has the same category as the input tree.
     *
     * Complexity: The computation takes \f$\mathcal{O}(N)\f$ time, where \f$N\f$ is the number of nodes of the input
     * tree.
     *
     * @tparam criterion_t type of the criterion: a predicate on the node indices (for example a boolean array with one
     *     element per node of the tree)
     * @param t input tree
     * @param criterion for any node n of the tree, n is removed if criterion(n) is true
     * @param process_leaves if true, the leaves may also be removed (default is false)
     * @return a remapped_tree structure composed of the new tree and its node map (a 1d array with one element per node
     *     of the new tree)
     */
    template<typename criterion_t>
    auto simplify_tree(const tree &t, const criterion_t &criterion, bool process_leaves = false) {
        HG_TRACE();

        // the root is never removed: a tree reduced to its root is returned unchanged
        if (num_vertices(t) == 1) {
            return make_remapped_tree(tree(array_1d<index_t>{0}, t.category()), array_1d<index_t>{0});
        }

        // this case is significantly harder because a reordering of the nodes
        // may append if an internal node becomes a leaf
        if (process_leaves) {

            t.compute_children();

            // ********************************
            // identification of deleted sub-trees
            // true if all nodes below a given  node are deleted
            // a non deleted non leaf node i such that removed_branch(i) && !removed_branch(parent(i)) is thus a new leaf
            array_1d<bool> removed_branch = hg::zeros<bool>({num_vertices(t)});
            for (index_t i = 0; i < num_leaves(t); i++) {
                removed_branch(i) = criterion(i);
            }

            for (index_t i = num_leaves(t); i < num_vertices(t); i++) {
                bool flag = true;
                for (index_t c = 0; flag && c < num_children(i, t); c++) {
                    auto cc = child(c, i, t);
                    flag = flag && removed_branch(cc) && criterion(cc);
                }
                removed_branch(i) = flag;
            }

            // ********************************
            // Identification and labeling of leaves

            std::vector<index_t> new_leaves;
            index_t removed = 0;

            for (index_t i : leaves_iterator(t)) {
                if (!removed_branch(i)) {
                    new_leaves.push_back(i);
                } else {
                    removed++;
                }
            }

            for (index_t i : leaves_to_root_iterator(t, leaves_it::exclude, root_it::exclude)) {
                if (!criterion(i)) {
                    if (removed_branch(i) && !removed_branch(parent(i, t))) {
                        new_leaves.push_back(i);
                    }
                } else {
                    removed++;
                }
            }

            if (removed_branch(root(t))) {
                new_leaves.push_back(root(t));
            }

            // *******************************
            // Topological sort of remaining vertices
            // (with top-down traversal)
            // *******************************
            auto num_nodes_new_tree = num_vertices(t) - removed;
            array_1d<index_t> new_parent = hg::empty<index_t>({num_nodes_new_tree});
            array_1d<index_t> node_map = hg::empty<index_t>({num_nodes_new_tree});
            index_t node_number = num_nodes_new_tree - 1;

            std::queue<index_t> queue;

            // new index of each node
            array_1d<index_t> new_order({num_vertices(t)}, invalid_index);
            for (index_t i = 0; i < (index_t) new_leaves.size(); i++) {
                new_order(new_leaves[i]) = i;
            }


            queue.push(root(t));
            while (!queue.empty()) {
                auto e = queue.front();
                queue.pop();
                if (!criterion(e) || e == root(t)) {
                    new_order(e) = node_number;
                    new_parent(node_number) = new_order(parent(e, t));
                    node_map(node_number) = e;
                    node_number--;
                } else {
                    new_order(e) = new_order(parent(e, t));
                }

                for (auto c: children_iterator(e, t)) {
                    if (new_order(c) == invalid_index) { // new leaves
                        queue.push(c);
                    }
                }
            }

            index_t i = 0;
            for (auto n: new_leaves) {
                new_parent(i) = new_order(parent(n, t));
                node_map(i) = n;
                i++;
            }
            return make_remapped_tree(tree(new_parent, t.category()), std::move(node_map));
        } else {
            auto n_nodes = num_vertices(t);
            auto n_leaves = num_leaves(t);

            array_1d<index_t> new_ranks = hg::empty<index_t>({n_nodes});

            hg::assign(new_ranks.slice(0, n_leaves), hg::arange<index_t>(n_leaves));
            index_t count = n_leaves;

            for (auto i: leaves_to_root_iterator(t, leaves_it::exclude, root_it::exclude)) {
                if (!criterion(i)) {
                    new_ranks(i) = count;
                    ++count;
                }
            }

            new_ranks(root(t)) = count;
            ++count;

            array_1d<index_t> new_parent = hg::empty<index_t>({count});
            array_1d<index_t> node_map = hg::empty<index_t>({count});

            count = new_parent.size() - 1;

            new_parent(count) = count;
            node_map(count) = root(t);
            --count;

            for (auto i: root_to_leaves_iterator(t, leaves_it::include, root_it::exclude)) {
                if (!criterion(i) || is_leaf(i, t)) {
                    new_parent(count) = new_ranks(parent(i, t));
                    node_map(count) = i;
                    --count;
                } else {
                    new_ranks(i) = new_ranks(parent(i, t));
                }
            }

            return make_remapped_tree(tree(std::move(new_parent), t.category()), std::move(node_map));
        }

    };

    /**
     * Compute the quasi-flat zone hierarchy of the given edge weighted graph.
     *
     * For a threshold \f$\lambda\f$, a set of vertices \f$X\f$ is \f$\lambda\f$-connected if any two vertices \f$x\f$
     * and \f$y\f$ of \f$X\f$ are linked by a path in \f$X\f$ composed of edges whose weights are smaller than or equal
     * to \f$\lambda\f$. The \f$\lambda\f$-connected components (the \f$\lambda\f$-connected sets of maximal extent)
     * form a partition of the vertices of the graph, called the \f$\lambda\f$-partition.
     *
     * The quasi-flat zone hierarchy is the tree of the \f$\lambda\f$-connected components, for all the edge weights
     * \f$\lambda\f$, ordered by inclusion. Each component appears only once, even if it is a \f$\lambda\f$-connected
     * component for several thresholds: its altitude is the smallest of these thresholds.
     *
     * The resulting tree is made of:
     *
     * - the leaves, which are the vertices of the graph, with an altitude of 0; and
     * - the non-leaf nodes, which are the \f$\lambda\f$-connected components that are not singletons. The altitudes are
     *   non-decreasing from the leaves to the root, and a non-leaf node never has the same altitude as its parent,
     *   except the root, which is its own parent.
     *
     * The quasi-flat zone hierarchy is obtained from the canonical binary partition tree (see bpt_canonical) of the
     * same edge weighted graph by removing, with simplify_tree, the non-leaf nodes that have the same altitude as their
     * parent.
     *
     * The graph must be connected, otherwise an exception is raised. The edge weights must be scalars.
     *
     * Complexity: The computation takes \f$\mathcal{O}(m\log(m))\f$ time, where \f$m\f$ is the number of edges of the
     * graph (computation of the canonical binary partition tree, dominated by the sort of the edge weights).
     *
     * @tparam graph_t graph type
     * @tparam T element type of edge_weights
     * @param graph input graph, connected
     * @param edge_weights edge weights of the input graph (1d array with one element per edge)
     * @return a node_weighted_tree structure composed of the tree and its node altitudes (a 1d array with one element
     *     per node of the tree, of the same element type as edge_weights)
     */
    template<typename graph_t, typename T>
    auto quasi_flat_zone_hierarchy(const graph_t &graph, array_view<const T> edge_weights) {
        HG_TRACE();
        hg_assert_edge_weights(graph, edge_weights);
        hg_assert_1d_array(edge_weights);

        auto bpt = bpt_canonical(graph, edge_weights);
        auto &tree = bpt.tree;
        auto &altitudes = bpt.altitudes;

        auto altitude_parents = propagate_parallel(tree, altitudes);

        array_1d<bool> same_altitude_as_parent = array_1d<bool>::from_shape({altitudes.size()});
        for (index_t i = 0; i < (index_t) altitudes.size(); i++) {
            same_altitude_as_parent(i) = altitudes(i) == altitude_parents(i);
        }
        auto qfz = simplify_tree(tree, same_altitude_as_parent);
        auto &qfz_tree = qfz.tree;
        auto &node_map = qfz.node_map;

        auto qfz_altitude = hg::take(altitudes, node_map);

        return make_node_weighted_tree(std::move(qfz_tree), std::move(qfz_altitude));
    }

    /**
     * Compute the saliency map of the given hierarchy for the given graph, whose vertices are the leaves of the tree.
     *
     * The saliency map of the hierarchy \f$(T, alt)\f$ for the graph \f$G = (V, E)\f$ gives to each edge \f$\{i, j\}\f$
     * of \f$G\f$ the ultrametric distance between \f$i\f$ and \f$j\f$ in the hierarchy, that is the altitude of the
     * lowest common ancestor of \f$i\f$ and \f$j\f$ in \f$T\f$:
     *
     * \f[
     *     sm(\{i, j\}) = alt(lca_T(i, j))
     * \f]
     *
     * Complexity: The computation takes \f$\mathcal{O}(N\log(N) + M)\f$ time, where \f$N\f$ is the number of nodes of
     * the tree and \f$M\f$ is the number of edges of the graph (computation of the lowest common ancestors).
     *
     * @tparam graph_t graph type
     * @tparam tree_t tree type
     * @tparam T element type of altitudes
     * @param graph graph whose vertices are the leaves of the tree
     * @param tree input tree
     * @param altitudes altitudes of the nodes of the tree (array whose first dimension is the number of nodes of the
     *     tree)
     * @return an array of edge weights whose first dimension is the number of edges of the graph, of the same element
     *     type as altitudes
     */
    template<typename graph_t, typename tree_t, typename T>
    auto saliency_map(const graph_t &graph,
                      const tree_t &tree,
                      array_view<const T> altitudes) {
        lca_fast lca(tree);
        auto lca_edges = lca.lca(edge_iterator(graph));
        return hg::take(altitudes, lca_edges);
    }

    /**
     * Transform the given tree into a binary tree.
     *
     * Each non-leaf node of the input tree must have at least 2 children (this precondition is not checked).
     *
     * Whenever a non-leaf node \f$n\f$ with \f$k > 2\f$ children is found:
     *
     * - an extra node \f$m\f$ is created;
     * - the first 2 children of \f$n\f$ become children of the new node \f$m\f$; and
     * - the new node \f$m\f$ becomes the first child of \f$n\f$.
     *
     * The number of children of \f$n\f$ is thus reduced by 1. This operation is repeated \f$k-2\f$ times, i.e. until
     * \f$n\f$ has only 2 children. The resulting binary tree has the same leaves as the input tree and \f$2L - 1\f$
     * nodes, where \f$L\f$ is the number of leaves.
     *
     * The returned node_map is an array that maps any node index \f$i\f$ of the new tree to the index of the
     * corresponding node in the input tree: the extra nodes created for a node \f$n\f$ are mapped to \f$n\f$.
     *
     * Complexity: The computation takes \f$\mathcal{O}(N)\f$ time, where \f$N\f$ is the number of nodes of the input
     * tree.
     *
     * @tparam tree_t tree type
     * @param tree input tree, whose non-leaf nodes have at least 2 children
     * @return a remapped_tree structure composed of the binary tree and its node map (a 1d array with one element per
     *     node of the new tree)
     */
    template<typename tree_t>
    auto tree_2_binary_tree(const tree_t &tree) {

        auto num_v = num_vertices(tree);
        auto num_l = num_leaves(tree);
        auto num_v_res = num_l * 2 - 1;

        tree.compute_children();
        array_1d<index_t> node_map = array_1d<index_t>::from_shape({num_v});
        array_1d<index_t> reverse_node_map = array_1d<index_t>::from_shape({num_v_res});
        for (index_t i = 0; i < (index_t) num_l; i++) {
            node_map(i) = i;
            reverse_node_map(i) = i;
        }

        array_1d<index_t> new_parents = array_1d<index_t>::from_shape({num_v_res});
        index_t cur_par_index = num_l;

        for (auto i: leaves_to_root_iterator(tree, leaves_it::exclude)) {
            auto num_c = num_children(i, tree);
            new_parents(node_map(child(0, i, tree))) = cur_par_index;
            new_parents(node_map(child(1, i, tree))) = cur_par_index;

            for (index_t c = 2; c < num_c; c++) {
                new_parents(cur_par_index) = cur_par_index + 1;
                reverse_node_map(cur_par_index) = i;
                cur_par_index++;
                new_parents(node_map(child(c, i, tree))) = cur_par_index;
            }
            node_map(i) = cur_par_index;
            reverse_node_map(cur_par_index) = i;
            cur_par_index++;
        }

        new_parents(num_v_res - 1) = num_v_res - 1;

        return make_remapped_tree(hg::tree(new_parents, tree.category()), std::move(reverse_node_map));
    }
}
