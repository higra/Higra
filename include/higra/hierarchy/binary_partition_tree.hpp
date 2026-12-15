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
#include "../graph.hpp"
#include "hierarchy_core.hpp"
#include "../structure/fibonacci_heap.hpp"
#include <cmath>
#include <string>

namespace hg {

    namespace binary_partition_tree_internal {

        template<typename T>
        struct heap_element {
            using self_t = heap_element<T>;
            T value;
            index_t index;

            bool operator==(const self_t &rhs) const { return value == rhs.value; }

            bool operator!=(const self_t &rhs) const { return value != rhs.value; }

            bool operator<(const self_t &rhs) const { return value < rhs.value; }

            bool operator>(const self_t &rhs) const { return value > rhs.value; }

            bool operator<=(const self_t &rhs) const { return value <= rhs.value; }

            bool operator>=(const self_t &rhs) const { return value >= rhs.value; }

        };

        /**
         * This structure is provided by the binary partition algorithm when two nodes are merged in order to
         * compute the edge weight between the newly created node and one of its neighbouring node.
         * @tparam T Value type of edge weights
         */
        template<typename T>
        struct new_neighbour {
            using value_type = T;
        private:
            index_t m_neighbour_vertex;
            index_t m_edge1_index;
            index_t m_edge2_index;
            mutable T m_new_edge_weight;

        public:

            /**
             *
             * @param neighbour_vertex The index of the existing neighbour of the newly created node
             * @param edge1_index The index of the edge linking the first merged node with the neighbouring node
             * @param edge2_index The index of the edge linking the second merged node with the neighbouring node:
             * might be set to invalid_index (default value) if no such edge exists.
             */
            new_neighbour(index_t neighbour_vertex, index_t edge1_index, index_t edge2_index = invalid_index) :
                    m_neighbour_vertex(neighbour_vertex), m_edge1_index(edge1_index), m_edge2_index(edge2_index) {

            }

            /**
             * Number of edges between the merged nodes and the neighbour node.
             * @return
             */
            auto num_edges() const {
                return (m_edge2_index == invalid_index) ? 1 : 2;
            }

            /**
             * The index of the edge linking the first merged node with the neighbouring node.
             * @return
             */
            const auto &first_edge_index() const {
                return m_edge1_index;
            }

            /**
             * The index of the edge linking the first merged node with the neighbouring node.
             * @return
             */
            auto &first_edge_index() {
                return m_edge1_index;
            }

            /**
             * The index of the edge linking the second merged node with the neighbouring node (invalid_index if num_edges() < 2).
             * @return
             */
            const auto &second_edge_index() const {
                return m_edge2_index;
            }

            /**
            * The index of the edge linking the second merged node with the neighbouring node (invalid_index if num_edges() < 2).
            * @return
            */
            auto &second_edge_index() {
                return m_edge2_index;
            }

            /**
             * The index of the neighbour node.
             * @return
             */
            const auto &neighbour_vertex() const {
                return m_neighbour_vertex;
            }

            /**
             * The index of the neighbour node.
             * @return
             */
            auto &neighbour_vertex() {
                return m_neighbour_vertex;
            }

            /**
             * The new value of the edge linking the new node to the new neighbour.
             * @return
             */
            auto &new_edge_weight() const {
                return m_new_edge_weight;
            }

            /**
             * The index of the edge linking the new node to the neighbour node.
             * @return
             */
            auto new_edge_index() const {
                return m_edge1_index;
            }

        };

        /**
     * Weighting function to be used in conjunction to the binary_partition_tree method in order to perform a single linkage clustering.
     *
     * Given a graph G, with initial edge weights W,
     * the distance d(X,Y) between any two regions X, Y is defined as :
     *      d(X,Y) = min {W({x,y}) | x in X, y in Y, {x,y} in G }
     *
     * Warning: this is a demonstration: in practice, the bptCanonical function (hierarchy_core.hpp)
     * can compute the single linkage clustering more efficiently.
     *
     * Consider using the helper factory function make_binary_partition_tree_min_linkage
     *
     * @tparam T
     */
        // no used, better implementation in bpt_canonical
        /*
        template<typename T>
        struct binary_partition_tree_min_linkage {

            T &m_weights;


            binary_partition_tree_min_linkage(T &weights) : m_weights(weights) {
                HG_LOG_INFO("Please consider using bpt_canonical to compute the minimum linkage binary partition tree for improved performances.");
            }

            template<typename graph_t, typename neighbours_t>
            void operator()(const graph_t &g,
                            index_t fusion_edge_index,
                            index_t new_region,
                            index_t merged_region1,
                            index_t merged_region2,
                            neighbours_t &new_neighbours) {

                for (auto &n: new_neighbours) {
                    auto min_value = m_weights[n.first_edge_index()];
                    if (n.num_edges() > 1) {
                        if (m_weights[n.second_edge_index()] < min_value)
                            min_value = m_weights[n.second_edge_index()];
                    }
                    n.new_edge_weight() = min_value;
                    m_weights[n.new_edge_index()] = min_value;
                }
            }
        };*/


        /**
        * Weighting function to be used in conjunction to the binary_partition_tree method in order to perform a complete linkage clustering.
        *
        * Given a graph G, with initial edge weights W,
        * the distance d(X,Y) between any two regions X, Y is defined as :
        *      d(X,Y) = max {W({x,y}) | x in X, y in Y, {x,y} in G }
        *
        *
        * @tparam T
        */
        template<typename T>
        struct binary_partition_tree_complete_linkage_weighting_functor {
            using value_type = T;

            array_1d<value_type> m_weights;

            /**
             * Initialize the clustering with given edge weights
             * @param weights
             */
            binary_partition_tree_complete_linkage_weighting_functor(array_view<const T> weights) :
                    m_weights(weights) {
            }

            template<typename graph_t, typename neighbours_t>
            void operator()(const graph_t &g,
                            index_t fusion_edge_index,
                            index_t new_region,
                            index_t merged_region1,
                            index_t merged_region2,
                            neighbours_t &new_neighbours) {

                for (auto &n: new_neighbours) {
                    auto max_value = m_weights[n.first_edge_index()];
                    if (n.num_edges() > 1) {
                        if (max_value < m_weights[n.second_edge_index()])
                            max_value = m_weights[n.second_edge_index()];
                    }
                    n.new_edge_weight() = max_value;
                    m_weights[n.new_edge_index()] = max_value;
                }
            }
        };

        /**
        * Weighting function to be used in conjunction to the binary_partition_tree method in order to perform an average linkage clustering.
        *
        * Given a graph G, with initial edge values V with associated weights W,
        * the distance d(X,Y) between any two regions X, Y is defined as :
        *      d(X,Y) = (1 / Z) + sum_{x in X, y in Y, {x,y} in G} V({x,y}) x W({x,y})
        * with Z = sum_{x in X, y in Y, {x,y} in G} W({x,y})
        *
        * @tparam T
        */
        template<typename T>
        struct binary_partition_tree_average_linkage_weighting_functor {
            using value_type = T;

            array_1d<value_type> m_values;
            array_1d<value_type> m_weights;

            binary_partition_tree_average_linkage_weighting_functor(array_view<const T> values,
                                                                    array_view<const T> weights)
                    : m_values(values), m_weights(weights) {
                hg_assert_same_shape(m_values, m_weights);
            }

            template<typename graph_t, typename neighbours_t>
            void operator()(const graph_t &g,
                            index_t fusion_edge_index,
                            index_t new_region,
                            index_t merged_region1,
                            index_t merged_region2,
                            neighbours_t &new_neighbours) {

                for (auto &n: new_neighbours) {
                    value_type new_value;
                    value_type new_weight;
                    if (n.num_edges() > 1) {
                        new_weight = m_weights[n.first_edge_index()] + m_weights[n.second_edge_index()];
                        new_value = (m_values[n.first_edge_index()] * m_weights[n.first_edge_index()]
                                     + m_values[n.second_edge_index()] * m_weights[n.second_edge_index()])
                                    / new_weight;
                    } else {
                        new_weight = m_weights[n.first_edge_index()];
                        new_value = m_values[n.first_edge_index()];
                    }
                    n.new_edge_weight() = new_value;
                    m_values[n.new_edge_index()] = new_value;
                    m_weights[n.new_edge_index()] = new_weight;
                }
            }
        };

        /**
       * Weighting function to be used in conjunction to the binary_partition_tree method in order to perform an exponential linkage clustering.
       *
       * Given a graph G, with initial edge values V with associated weights W and a parameter alpha in R,
       * the distance d(X,Y) between any two regions X, Y is defined as :
       *      d(X,Y) = (1 / Z) + sum_{x in X, y in Y, {x,y} in G} W({x,y}) x exp(alpha * V({x,y})) x V({x,y})
       * with Z = sum_{x in X, y in Y, {x,y} in G} W({x,y}) x exp(alpha * V({x,y}))
       *
       * @tparam T
       */
        template<typename T>
        struct binary_partition_tree_exponential_linkage_weighting_functor {
            using value_type = T;

            array_1d<value_type> m_values;
            array_1d<value_type> m_weights;
            value_type m_alpha;

            binary_partition_tree_exponential_linkage_weighting_functor(
                    array_view<const T> values,
                    array_view<const T> weights,
                    const value_type &alpha)
                    : m_alpha(alpha) {
                hg_assert_same_shape(values, weights);

                const value_type *v = values.data();
                const value_type *w = weights.data();
                const size_t n = (size_t) values.size();
                m_weights = array_1d<value_type>::from_shape({n});
                m_values = array_1d<value_type>::from_shape({n});
                for (size_t i = 0; i < n; i++) {
                    m_weights(i) = w[i] * std::exp(alpha * v[i]);
                    m_values(i) = m_weights(i) * v[i];
                }
            }

            template<typename graph_t, typename neighbours_t>
            void operator()(const graph_t &g,
                            index_t fusion_edge_index,
                            index_t new_region,
                            index_t merged_region1,
                            index_t merged_region2,
                            neighbours_t &new_neighbours) {

                for (auto &n: new_neighbours) {
                    value_type new_value;
                    value_type new_weight;
                    if (n.num_edges() > 1) {
                        new_weight = m_weights[n.first_edge_index()] + m_weights[n.second_edge_index()];
                        new_value = (m_values[n.first_edge_index()] + m_values[n.second_edge_index()]);
                    } else {
                        new_weight = m_weights[n.first_edge_index()];
                        new_value = m_values[n.first_edge_index()];
                    }
                    n.new_edge_weight() = new_value / new_weight;
                    m_values[n.new_edge_index()] = new_value;
                    m_weights[n.new_edge_index()] = new_weight;
                }
            }
        };

        /**
       * Weighting function to be used in conjunction to the binary_partition_tree method in order to perform a Ward linkage clustering.
       *
       * @tparam T
       */
        template<typename T1, typename T2>
        struct binary_partition_tree_ward_linkage_weighting_functor {

        private:
            array_1d<double> m_sizes;
            array_2d<double> m_centroids;
            index_t m_dim;

        public:

            binary_partition_tree_ward_linkage_weighting_functor(
                    array_view<const T1> vertex_centroids,
                    array_view<const T2> vertex_sizes) {
                hg_assert_1d_array(vertex_sizes);
                hg_assert(vertex_centroids.dimension() == 2,
                          "vertex_centroids must be 2d (each vertex centroid is a 1d vector).");
                hg_assert(vertex_centroids.shape(0) == vertex_sizes.shape(0),
                          "vertex_centroids and vertex_sizes first dimension must be equal.");

                auto num_elem = vertex_sizes.size() * 2 - 1;
                m_dim = vertex_centroids.shape(1);

                m_sizes = hg::empty<double>({num_elem});
                hg::assign(m_sizes.slice(0, vertex_sizes.size()), vertex_sizes);
                m_centroids = hg::empty<double>({num_elem, vertex_centroids.shape(1)});
                hg::assign(m_centroids.slice(0, vertex_centroids.shape(0)), vertex_centroids);

            }

            template<typename graph_t>
            auto get_weights(const graph_t &graph) {
                array_1d<double> weights = hg::empty<double>({num_edges(graph)});
                for (auto e: edge_iterator(graph)) {
                    weights(e) = cluster_distance(source(e, graph), target(e, graph));
                }
                return weights;
            };

            template<typename graph_t, typename neighbours_t>
            void operator()(const graph_t &g,
                            index_t fusion_edge_index,
                            index_t new_region,
                            index_t merged_region1,
                            index_t merged_region2,
                            neighbours_t &new_neighbours) {

                // merge of c1 and c2, neighbour is c3
                auto n1 = m_sizes(merged_region1);
                auto n2 = m_sizes(merged_region2);
                auto new_size = n1 + n2;
                m_sizes(new_region) = new_size;

                for (index_t k = 0; k < m_dim; k++) {
                    m_centroids(new_region, k) =
                            (n1 * m_centroids(merged_region1, k) +
                             n2 * m_centroids(merged_region2, k)) / new_size;
                }

                for (auto &n: new_neighbours) {
                    double new_weight = cluster_distance(new_region, n.neighbour_vertex());

                    n.new_edge_weight() = new_weight;
                }
            }

        private:
            auto cluster_distance(index_t ci, index_t cj) {
                auto si = m_sizes(ci);
                auto sj = m_sizes(cj);
                return (si * sj) * squared_cluster_euclidean_distance(ci, cj) / (si + sj);
            }

            auto squared_cluster_euclidean_distance(index_t ci, index_t cj) {
                double r = 0;
                for (index_t k = 0; k < m_dim; k++) {
                    double tmp = m_centroids(ci, k) - m_centroids(cj, k);
                    r += tmp * tmp;
                }
                return r;
            }
        };


    }

    /**
     * Compute the binary partition tree of the given edge weighted graph with a cluster distance defined by a user
     * provided function.
     *
     * The algorithm works on a graph whose vertices are the current clusters, initially the vertices of the input
     * graph, and whose edge weights are the distances between the clusters, initially the weights edge_weights. At
     * each step:
     *
     * 1. the algorithm finds the edge of smallest weight;
     * 2. the two vertices linked by this edge are merged: the new vertex is the parent of the two merged vertices in
     *    the tree, and its altitude is equal to the weight of this edge;
     * 3. for each vertex linked to one of the merged vertices, the one or two edges linking it to the merged vertices
     *    are replaced by a single edge linking it to the new vertex, whose weight is computed by the user provided
     *    function weight_function;
     * 4. this is repeated until a single vertex remains.
     *
     * The leaves of the tree are the vertices of the input graph and the altitude of a leaf is 0. The new vertices
     * are numbered in creation order, starting from the number of vertices of the input graph: the index of a vertex
     * is also the index of the corresponding node in the tree.
     *
     * The edge weights edge_weights and the function weight_function determine the shape of the hierarchy. Note that
     * the altitudes of the constructed hierarchy are not necessarily non-decreasing from the leaves to the root.
     *
     * When several edges have the smallest weight, the order in which they are processed is not specified.
     *
     * The graph must be connected, otherwise an exception is raised. It must not contain self-loops nor multiple
     * edges between the same two vertices.
     *
     * The weight_function callback can be any object defining the operator() with the following pattern:
     *
     * \code{.cpp}
     * struct my_weighter {
     *     ...
     *
     *     template<typename graph_t, typename neighbours_t>
     *     void operator()(const graph_t &g,               // the current state of the graph
     *                     index_t fusion_edge_index,      // the edge between the two vertices being merged
     *                     index_t new_region,             // the new vertex in the graph
     *                     index_t merged_region1,         // the first vertex merged
     *                     index_t merged_region2,         // the second vertex merged
     *                     neighbours_t &new_neighbours) { // list of edges to be weighted (see below)
     *         ...
     *         for (auto &n: new_neighbours) {
     *             ...
     *             n.new_edge_weight() = new_edge_value; // define the weight of this edge
     *         }
     *     }
     * };
     * \endcode
     *
     * It is called after each merge, except the last one, which leaves no vertex to link to the new vertex. When it
     * is called, the new vertex has already been added to g, without any edge, and the edges linking the merged
     * vertices to their neighbours have not been replaced yet.
     *
     * Each element of new_neighbours represents an edge between the new vertex and another vertex of the graph. For
     * each element, the following methods are available:
     *
     * - neighbour_vertex(): the other vertex;
     * - num_edges(): 2 if both merged vertices were linked to neighbour_vertex(), and 1 otherwise;
     * - first_edge_index(): the index of the edge linking one of the merged vertices to neighbour_vertex();
     * - second_edge_index(): the index of the edge linking the other merged vertex to neighbour_vertex() if
     *   num_edges() == 2, and invalid_index otherwise;
     * - new_edge_weight(): reference to the weight of the new edge. It must be assigned for every element of
     *   new_neighbours, otherwise the weight of the new edge is undefined;
     * - new_edge_index(): the index of the new edge, which is equal to first_edge_index(). The weighting function
     *   will probably have to store information about the new edge at this index.
     *
     * As the new edges reuse the indices of the replaced edges, the edge indices are always smaller than the number of
     * edges of the input graph: arrays with one element per edge of the input graph are sufficient to store
     * information about the edges.
     *
     * new_neighbours and its elements are only valid during the call to weight_function: they must not be stored or
     * used after the function returns.
     *
     * The array edge_weights is only used to initialize the edge weights and is not modified by the algorithm.
     *
     * Complexity: Without the time spent in weight_function, the computation takes \f$\mathcal{O}((m + K)\log(m))\f$
     * time, where \f$m\f$ is the number of edges of the graph and \f$K\f$ is the sum, over all the merges, of the
     * number of clusters adjacent to one of the two merged clusters, which is also the total number of elements given
     * to weight_function in new_neighbours. As \f$K\f$ and \f$m\f$ are smaller than \f$n^2\f$, where \f$n\f$ is the
     * number of vertices of the graph, the worst case time complexity is \f$\mathcal{O}(n^2\log(n))\f$. The
     * computation can be much faster on sparse graphs where the merged clusters have few neighbours.
     *
     * @tparam graph_t graph type
     * @tparam weighter type of the weighting function
     * @tparam T element type of edge_weights
     * @param graph input graph, connected, without self-loops nor multiple edges
     * @param edge_weights initial edge weights of the input graph (1d array with one element per edge)
     * @param weight_function weighting function computing the weights of the new edges (see detailed description
     *     above)
     * @return a node_weighted_tree structure composed of the tree and its node altitudes (a 1d array with one element
     *     per node of the tree, of the same element type as edge_weights)
     */
    template<typename graph_t, typename weighter, typename T>
    auto
    binary_partition_tree(const graph_t &graph, array_view<const T> edge_weights, weighter weight_function) {
        using weight_t = T;
        using heap_t = fibonacci_heap<binary_partition_tree_internal::heap_element<weight_t> >;

        hg_assert_edge_weights(graph, edge_weights);

        auto g = copy_graph<undirected_graph<hash_setS> >(graph); // optimized for removal

        auto num_points = num_vertices(g);
        auto num_nodes_tree = num_points * 2 - 1;

        array_1d<index_t> parents = hg::arange<index_t>(num_nodes_tree);
        array_1d<weight_t> levels = hg::zeros<weight_t>({num_nodes_tree});

        // optimization to detect already visited neighbours during neighbour search
        array_1d<index_t> new_neighbour_indices({num_nodes_tree}, invalid_index);

        // active edges are in the heap and still present in the graph (removed edges are leazily left in the heap)
        // TODO: check for performance impact
        array_1d<bool> active = hg::zeros<bool>({num_edges(g)});

        // special structure to store the list of neighbours adjacent to the fused regions.
        std::vector<binary_partition_tree_internal::new_neighbour<weight_t> > new_neighbours;
        const decltype(new_neighbours) &const_new_neighbours = new_neighbours;

        // init heap
        heap_t heap;
        array_1d<typename heap_t::value_handle> heap_handles({num_edges(g)}, nullptr);

        for (auto v: vertex_iterator(graph)) {
            for (auto &e: out_edge_iterator(v, g)) {
                if (!active(e)) {
                    heap_handles(e) = heap.push({edge_weights(e), e});
                    active(e) = true;
                }
            }
        }

        // main loop
        index_t current_num_nodes_tree = num_points;
        while (!heap.empty() && current_num_nodes_tree < num_nodes_tree) {

            auto heap_handle = heap.top();
            auto min_element = heap_handle->get_value();

            auto fusion_edge_index = min_element.index;
            auto fusion_edge_weight = min_element.value;

            heap.pop();
            heap_handles[fusion_edge_index] = nullptr;

            if (active[fusion_edge_index]) {
                active[fusion_edge_index] = false;
                // create new region, update tree
                auto new_parent = g.add_vertex();
                auto fusion_edge = edge_from_index(fusion_edge_index, g);
                auto region1 = source(fusion_edge, g);
                auto region2 = target(fusion_edge, g);
                parents[region1] = new_parent;
                parents[region2] = new_parent;
                levels[new_parent] = fusion_edge_weight;
                current_num_nodes_tree++;

                // remove fusion edge
                remove_edge(fusion_edge_index, g);
                active[fusion_edge_index] = false;

                // search for neighbours of region1 and region2 and store them in new_neighbours
                new_neighbours.clear();
                auto explore_region = [&active, &g, &new_neighbours, &new_neighbour_indices](
                        index_t region, index_t other_region) {
                    for (auto e: out_edge_iterator(region, g)) {
                        auto n = other_vertex(e, region, g);
                        if (n != other_region) { // may happen with multiple edges
                            if (new_neighbour_indices[n] != invalid_index) {
                                new_neighbours[new_neighbour_indices[n]].second_edge_index() = e;
                            } else {
                                new_neighbour_indices[n] = new_neighbours.size();
                                new_neighbours.emplace_back(n, e);
                            }
                        } else {
                            active[index(e, g)] = false;
                        }
                    }
                };

                explore_region(region1, region2);
                explore_region(region2, region1);
                for (auto &n: new_neighbours) {
                    new_neighbour_indices[n.neighbour_vertex()] = invalid_index;
                }

                // update edge weights
                if (!new_neighbours.empty()) { // should only happen at last iteration
                    // external callback : compute new edge weights
                    weight_function(g, fusion_edge_index, new_parent, region1, region2, const_new_neighbours);

                    // process new weights, update heap and things
                    for (auto &nn: new_neighbours) {
                        if (nn.num_edges() > 1) {
                            active[nn.second_edge_index()] = false;
                            // not removed from heap: maybe not necessary
                            remove_edge(nn.second_edge_index(), g);
                        }
                        set_edge(nn.first_edge_index(), nn.neighbour_vertex(), new_parent, g);
                        heap.update(heap_handles[nn.first_edge_index()], {nn.new_edge_weight(), nn.first_edge_index()});
                        active[nn.first_edge_index()] = true;
                    }
                }
            }
        }
        return make_node_weighted_tree(tree(parents), std::move(levels));
    }


    /**
     * Compute the binary partition tree of the given edge weighted graph with the single linkage distance, also
     * called minimum linkage distance.
     *
     * Given a graph \f$G=(V, E)\f$ with edge weights \f$w\f$, the single linkage distance \f$d(X,Y)\f$ between two
     * adjacent clusters (sets of vertices) \f$X\f$ and \f$Y\f$ is the smallest weight of the edges linking \f$X\f$
     * and \f$Y\f$:
     *
     * \f[
     *     d(X,Y) = \min \{w(\{x,y\}) \mid x \in X, y \in Y, \{x,y\} \in E \}
     * \f]
     *
     * Starting from the partition of \f$V\f$ into singletons, the two adjacent clusters with the smallest distance
     * are merged, and this is repeated until a single cluster remains. The tree represents these merges: its leaves
     * are the vertices of \f$G\f$, and each non-leaf node is the union of its two children, which are the two
     * clusters merged at this step. The tree is thus binary, with \f$|V|\f$ leaves and \f$|V| - 1\f$ non-leaf nodes.
     * The altitude of a leaf is 0 and the altitude of a non-leaf node is the distance between its two children. The
     * altitude of a non-leaf node is greater than or equal to the altitudes of its non-leaf children: if the edge
     * weights are non-negative, the altitudes are thus non-decreasing from the leaves to the root.
     *
     * The tree and its altitudes are the ones computed by bpt_canonical (hierarchy_core.hpp) for the same graph and
     * edge weights: the tree is the *canonical binary partition tree* of the graph, defined in the documentation of
     * bpt_canonical, which also details how ties are broken.
     *
     * The graph must be connected, otherwise an exception is raised.
     *
     * Complexity: The computation takes \f$\mathcal{O}(m\log(m))\f$ time, where \f$m\f$ is the number of edges of
     * the graph (see bpt_canonical).
     *
     * @tparam graph_t graph type
     * @tparam T element type of xedge_weights
     * @param graph input graph, connected
     * @param xedge_weights edge weights of the input graph (1d array with one element per edge)
     * @return a node_weighted_tree structure composed of the tree and its node altitudes (a 1d array with one element
     *     per node of the tree, of the same element type as xedge_weights)
     */
    template<typename graph_t, typename T>
    auto binary_partition_tree_min_linkage(const graph_t &graph, array_view<const T> xedge_weights) {
        auto res = bpt_canonical(graph, xedge_weights);
        return make_node_weighted_tree(std::move(res.tree), std::move(res.altitudes));
    }

    /**
     * Compute the binary partition tree of the given edge weighted graph with the complete linkage distance, also
     * called maximum linkage distance.
     *
     * Given a graph \f$G=(V, E)\f$ with edge weights \f$w\f$, the complete linkage distance \f$d(X,Y)\f$ between two
     * adjacent clusters (sets of vertices) \f$X\f$ and \f$Y\f$ is the largest weight of the edges linking \f$X\f$
     * and \f$Y\f$:
     *
     * \f[
     *     d(X,Y) = \max \{w(\{x,y\}) \mid x \in X, y \in Y, \{x,y\} \in E \}
     * \f]
     *
     * Starting from the partition of \f$V\f$ into singletons, the two adjacent clusters with the smallest distance
     * are merged, and this is repeated until a single cluster remains. The tree represents these merges: its leaves
     * are the vertices of \f$G\f$, and each non-leaf node is the union of its two children, which are the two
     * clusters merged at this step. The tree is thus binary, with \f$|V|\f$ leaves and \f$|V| - 1\f$ non-leaf nodes.
     * The altitude of a leaf is 0 and the altitude of a non-leaf node is the distance between its two children. The
     * altitude of a non-leaf node is greater than or equal to the altitudes of its non-leaf children: if the edge
     * weights are non-negative, the altitudes are thus non-decreasing from the leaves to the root.
     *
     * When several pairs of clusters are at the smallest distance, the order in which they are merged is not
     * specified.
     *
     * The graph must be connected, otherwise an exception is raised. It must not contain self-loops nor multiple
     * edges between the same two vertices.
     *
     * Complexity: The computation takes \f$\mathcal{O}((m + K)\log(m))\f$ time, where \f$m\f$ is the number of edges
     * of the graph and \f$K\f$ is the sum, over all the merges, of the number of clusters adjacent to one of the two
     * merged clusters. As \f$K\f$ and \f$m\f$ are smaller than \f$n^2\f$, where \f$n\f$ is the number of vertices of
     * the graph, the worst case time complexity is \f$\mathcal{O}(n^2\log(n))\f$.
     *
     * @tparam graph_t graph type
     * @tparam T element type of xedge_weights
     * @param graph input graph, connected, without self-loops nor multiple edges
     * @param xedge_weights edge weights of the input graph (1d array with one element per edge)
     * @return a node_weighted_tree structure composed of the tree and its node altitudes (a 1d array with one element
     *     per node of the tree, of the same element type as xedge_weights)
     */
    template<typename graph_t, typename T>
    auto binary_partition_tree_complete_linkage(const graph_t &graph, array_view<const T> xedge_weights) {
        return binary_partition_tree(
                graph,
                xedge_weights,
                binary_partition_tree_internal::binary_partition_tree_complete_linkage_weighting_functor<T>(
                        xedge_weights));
    }

    /**
     * Compute the binary partition tree of the given edge weighted graph with the average linkage distance.
     *
     * Given a graph \f$G=(V, E)\f$ with edge weights \f$w\f$ and positive weights \f$w_2\f$ associated to the edge
     * weights, the average linkage distance \f$d(X,Y)\f$ between two adjacent clusters (sets of vertices) \f$X\f$ and
     * \f$Y\f$ is the weighted mean of the weights of the edges linking \f$X\f$ and \f$Y\f$:
     *
     * \f[
     *     d(X,Y) = \frac{1}{Z} \sum_{x \in X, y \in Y, \{x,y\} \in E} w(\{x,y\}) \times w_2(\{x,y\})
     * \f]
     *
     * with \f$Z = \sum_{x \in X, y \in Y, \{x,y\} \in E} w_2(\{x,y\})\f$. The weights \f$w_2\f$ are given by
     * xedge_weight_weights. If they are all equal to 1, \f$d(X,Y)\f$ is the arithmetic mean of the weights of the
     * edges linking \f$X\f$ and \f$Y\f$.
     *
     * Starting from the partition of \f$V\f$ into singletons, the two adjacent clusters with the smallest distance
     * are merged, and this is repeated until a single cluster remains. The tree represents these merges: its leaves
     * are the vertices of \f$G\f$, and each non-leaf node is the union of its two children, which are the two
     * clusters merged at this step. The tree is thus binary, with \f$|V|\f$ leaves and \f$|V| - 1\f$ non-leaf nodes.
     * The altitude of a leaf is 0 and the altitude of a non-leaf node is the distance between its two children. The
     * altitude of a non-leaf node is greater than or equal to the altitudes of its non-leaf children, up to
     * floating-point rounding errors: if the edge weights are non-negative, the altitudes are thus non-decreasing from
     * the leaves to the root.
     *
     * The distances are computed with the element type T of the edge weights, which should be a floating point type:
     * with an integral type, the intermediate means are truncated and the result is not the average linkage
     * hierarchy.
     *
     * When several pairs of clusters are at the smallest distance, the order in which they are merged is not
     * specified.
     *
     * The graph must be connected, otherwise an exception is raised. It must not contain self-loops nor multiple
     * edges between the same two vertices.
     *
     * Complexity: The computation takes \f$\mathcal{O}((m + K)\log(m))\f$ time, where \f$m\f$ is the number of edges
     * of the graph and \f$K\f$ is the sum, over all the merges, of the number of clusters adjacent to one of the two
     * merged clusters. As \f$K\f$ and \f$m\f$ are smaller than \f$n^2\f$, where \f$n\f$ is the number of vertices of
     * the graph, the worst case time complexity is \f$\mathcal{O}(n^2\log(n))\f$.
     *
     * @tparam graph_t graph type
     * @tparam T element type of xedge_weights and xedge_weight_weights, preferably a floating point type
     * @param graph input graph, connected, without self-loops nor multiple edges
     * @param xedge_weights edge weights of the input graph (1d array with one element per edge)
     * @param xedge_weight_weights positive weights of the edge weights of the input graph (1d array with one element
     *     per edge)
     * @return a node_weighted_tree structure composed of the tree and its node altitudes (a 1d array with one element
     *     per node of the tree, of element type T)
     */
    template<typename graph_t, typename T>
    auto binary_partition_tree_average_linkage(const graph_t &graph,
                                               array_view<const T> xedge_weights,
                                               array_view<const T> xedge_weight_weights) {
        return binary_partition_tree(
                graph,
                xedge_weights,
                binary_partition_tree_internal::binary_partition_tree_average_linkage_weighting_functor<T>(
                        xedge_weights,
                        xedge_weight_weights));
    }

    /**
     * Compute the binary partition tree of the given edge weighted graph with the exponential linkage distance.
     *
     * Given a graph \f$G=(V, E)\f$ with edge weights \f$w\f$, positive weights \f$w_2\f$ associated to the edge
     * weights and a real parameter \f$\alpha\f$, the exponential linkage distance \f$d(X,Y)\f$ between two adjacent
     * clusters (sets of vertices) \f$X\f$ and \f$Y\f$ is
     *
     * \f[
     *     d(X,Y) = \frac{1}{Z} \sum_{x \in X, y \in Y, \{x,y\} \in E}
     *     w_2(\{x,y\}) \times \exp(\alpha \times w(\{x,y\})) \times w(\{x,y\})
     * \f]
     *
     * with \f$Z = \sum_{x \in X, y \in Y, \{x,y\} \in E} w_2(\{x,y\}) \times \exp(\alpha \times w(\{x,y\}))\f$. The
     * weights \f$w_2\f$ are given by xedge_weight_weights.
     *
     * \f$d(X,Y)\f$ is a weighted mean of the weights of the edges linking \f$X\f$ and \f$Y\f$, which gives more
     * importance to the largest weights if \f$\alpha > 0\f$, and to the smallest weights if \f$\alpha < 0\f$. In
     * particular:
     *
     * - if \f$\alpha = 0\f$, \f$d\f$ is the average linkage distance (see binary_partition_tree_average_linkage);
     * - when \f$\alpha\f$ tends to \f$+\infty\f$, \f$d\f$ tends to the complete linkage distance (see
     *   binary_partition_tree_complete_linkage); and
     * - when \f$\alpha\f$ tends to \f$-\infty\f$, \f$d\f$ tends to the single linkage distance (see
     *   binary_partition_tree_min_linkage).
     *
     * Starting from the partition of \f$V\f$ into singletons, the two adjacent clusters with the smallest distance
     * are merged, and this is repeated until a single cluster remains. The tree represents these merges: its leaves
     * are the vertices of \f$G\f$, and each non-leaf node is the union of its two children, which are the two
     * clusters merged at this step. The tree is thus binary, with \f$|V|\f$ leaves and \f$|V| - 1\f$ non-leaf nodes.
     * The altitude of a leaf is 0 and the altitude of a non-leaf node is the distance between its two children. The
     * altitude of a non-leaf node is greater than or equal to the altitudes of its non-leaf children, up to
     * floating-point rounding errors: if the edge weights are non-negative, the altitudes are thus non-decreasing from
     * the leaves to the root.
     *
     * The distances and the values \f$\exp(\alpha \times w(\{x,y\}))\f$ are computed with the element type T of the
     * edge weights, which should be a floating point type. \f$\alpha\f$ must be finite. If
     * \f$|\alpha \times w(\{x,y\})|\f$ is too large, the values \f$\exp(\alpha \times w(\{x,y\}))\f$ overflow or
     * underflow and the result is meaningless.
     *
     * When several pairs of clusters are at the smallest distance, the order in which they are merged is not
     * specified.
     *
     * The graph must be connected, otherwise an exception is raised. It must not contain self-loops nor multiple
     * edges between the same two vertices.
     *
     * See:
     *
     *      Nishant Yadav, Ari Kobren, Nicholas Monath, Andrew Mccallum.
     *      "Supervised Hierarchical Clustering with Exponential Linkage"
     *      (http://proceedings.mlr.press/v97/yadav19a.html)
     *      Proceedings of the 36th International Conference on Machine Learning, PMLR 97:6973-6983, 2019.
     *
     * Complexity: The computation takes \f$\mathcal{O}((m + K)\log(m))\f$ time, where \f$m\f$ is the number of edges
     * of the graph and \f$K\f$ is the sum, over all the merges, of the number of clusters adjacent to one of the two
     * merged clusters. As \f$K\f$ and \f$m\f$ are smaller than \f$n^2\f$, where \f$n\f$ is the number of vertices of
     * the graph, the worst case time complexity is \f$\mathcal{O}(n^2\log(n))\f$.
     *
     * @tparam graph_t graph type
     * @tparam T element type of xedge_weights and xedge_weight_weights, preferably a floating point type
     * @param graph input graph, connected, without self-loops nor multiple edges
     * @param xedge_weights edge weights of the input graph (1d array with one element per edge)
     * @param alpha exponential parameter (finite real number)
     * @param xedge_weight_weights positive weights of the edge weights of the input graph (1d array with one element
     *     per edge)
     * @return a node_weighted_tree structure composed of the tree and its node altitudes (a 1d array with one element
     *     per node of the tree, of element type T)
     */
    template<typename graph_t, typename T>
    auto binary_partition_tree_exponential_linkage(const graph_t &graph,
                                               array_view<const T> xedge_weights,
                                               const array_internal::identity_t<T> &alpha,
                                               array_view<const T> xedge_weight_weights) {
        return binary_partition_tree(
                graph,
                xedge_weights,
                binary_partition_tree_internal::binary_partition_tree_exponential_linkage_weighting_functor<T>(
                        xedge_weights,
                        xedge_weight_weights,
                        alpha));
    }

    /**
     * Compute the binary partition tree of the given graph with the Ward linkage distance.
     *
     * Each vertex \f$v\f$ of the graph \f$G=(V, E)\f$ is associated to a centroid \f$\vec{v}\f$ (a vector given by
     * xvertex_centroids) and to a positive size \f$s(v)\f$ (given by xvertex_sizes, for example the number of
     * elements represented by \f$v\f$). The size \f$|X|\f$ of a cluster (set of vertices) \f$X\f$ is the sum of the
     * sizes of its vertices, and its centroid \f$\vec{X}\f$ is the mean of the centroids of its vertices weighted by
     * their sizes:
     *
     * \f[
     *     |X| = \sum_{v \in X} s(v) \qquad \textrm{and} \qquad \vec{X} = \frac{1}{|X|} \sum_{v \in X} s(v)
     *     \times \vec{v}
     * \f]
     *
     * The Ward linkage distance \f$d(X,Y)\f$ between two adjacent clusters \f$X\f$ and \f$Y\f$ is
     *
     * \f[
     *     d(X,Y) = \frac{| X |\times| Y |}{| X |+| Y |} \| \vec{X} - \vec{Y} \|^2
     * \f]
     *
     * where \f$\| \cdot \|\f$ is the Euclidean norm.
     *
     * Starting from the partition of \f$V\f$ into singletons, the two adjacent clusters with the smallest distance
     * are merged, and this is repeated until a single cluster remains. The tree represents these merges: its leaves
     * are the vertices of \f$G\f$, and each non-leaf node is the union of its two children, which are the two
     * clusters merged at this step. The tree is thus binary, with \f$|V|\f$ leaves and \f$|V| - 1\f$ non-leaf nodes.
     *
     * When several pairs of clusters are at the smallest distance, the order in which they are merged is not
     * specified.
     *
     * The distance between two merged clusters can be smaller than the distance between the children of one of them:
     * the Ward distances of the nodes are not necessarily non-decreasing from the leaves to the root, unless the graph
     * is complete (up to floating-point rounding errors). The altitudes of the tree are computed from these distances
     * according to altitude_correction:
     *
     * - "none": the altitude of a leaf is 0 and the altitude of a non-leaf node is the Ward distance between its two
     *   children; these altitudes may decrease from a node to its parent;
     * - "max" (default): the altitude of a node \f$n\f$ is the maximum of the Ward distances of the non-leaf nodes of
     *   the subtree rooted in \f$n\f$ (0 for a leaf); these altitudes are non-decreasing from the leaves to the root.
     *
     * The graph must be connected, otherwise an exception is raised. It must not contain self-loops nor multiple
     * edges between the same two vertices.
     *
     * Complexity: The computation takes \f$\mathcal{O}((m + K)(D + \log(m)))\f$ time, where \f$m\f$ is the number of
     * edges of the graph, \f$D\f$ is the dimension of the centroids, and \f$K\f$ is the sum, over all the merges, of
     * the number of clusters adjacent to one of the two merged clusters. As \f$K\f$ and \f$m\f$ are smaller than
     * \f$n^2\f$, where \f$n\f$ is the number of vertices of the graph, the worst case time complexity is
     * \f$\mathcal{O}(n^2(D + \log(n)))\f$.
     *
     * @tparam graph_t graph type
     * @tparam T1 element type of xvertex_centroids
     * @tparam T2 element type of xvertex_sizes
     * @param graph input graph, connected, without self-loops nor multiple edges
     * @param xvertex_centroids centroids of the graph vertices (2d array: one row per vertex, one column per
     *     dimension)
     * @param xvertex_sizes positive sizes of the graph vertices (1d array with one element per vertex)
     * @param altitude_correction can be "none" or "max" (default), otherwise a std::runtime_error is thrown
     * @return a node_weighted_tree structure composed of the tree and its node altitudes (a 1d array of element type
     *     double with one element per node of the tree)
     */
    template<typename graph_t, typename T1, typename T2>
    auto binary_partition_tree_ward_linkage(const graph_t &graph,
                                            array_view<const T1> xvertex_centroids,
                                            array_view<const T2> xvertex_sizes,
                                            const std::string &altitude_correction = "max") {

        auto f = binary_partition_tree_internal::binary_partition_tree_ward_linkage_weighting_functor<T1, T2>
                (xvertex_centroids, xvertex_sizes);

        auto res = binary_partition_tree(
                graph,
                f.get_weights(graph),
                f);

        auto &tree = res.tree;
        auto &altitudes = res.altitudes;
        if (altitude_correction.compare("max") == 0) {
            for (auto i: leaves_to_root_iterator(tree, leaves_it::include, root_it::exclude)) {
                altitudes(parent(i, tree)) = (std::max)(altitudes(i), altitudes(parent(i, tree)));
            }
        } else if (altitude_correction.compare("none") == 0) {

        } else {
            throw std::runtime_error("Invalid altitude_correction mode.");
        }
        return res;
    }

}
