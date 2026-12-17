/***************************************************************************
* Copyright ESIEE Paris (2018)                                             *
*                                                                          *
* Contributor(s) : Benjamin Perret                                         *
*                                                                          *
* Distributed under the terms of the CECILL-B License.                     *
*                                                                          *
* The full license is in the file LICENSE, distributed with this software. *
****************************************************************************/

#include "../test_utils.hpp"
#include "higra/hierarchy/watershed_hierarchy.hpp"
#include "higra/image/graph_image.hpp"
#include "higra/algo/tree.hpp"

namespace test_watershed_hierarchy {

    using namespace hg;
    using namespace std;


    TEST_CASE("watershed hierarchy by area", "[watershed_hierarchy]") {

        auto g = hg::get_4_adjacency_graph({2, 3});
        array_1d<int> edge_weights{1, 0, 1, 0, 0, 0, 1};
        // x1x1x
        // 0 0 0
        // x0x1x

        auto res = watershed_hierarchy_by_area(g, edge_weights);
        auto &t = res.tree;
        auto &altitudes = res.altitudes;

        array_1d<index_t> ref_parents{6, 7, 8, 6, 7, 8, 9, 9, 10, 10, 10 };

        array_1d<int> ref_altitudes{0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 2};

        REQUIRE((ref_parents == t.parents()));
        REQUIRE((altitudes == ref_altitudes));
    }

    TEST_CASE("watershed hierarchy by area 2", "[watershed_hierarchy]") {

        auto g = hg::get_4_adjacency_graph({1, 19});
        array_1d<int> edge_weights{0, 1, 0, 0, 1, 0, 0, 0, 0, 0, 2, 0, 0, 0, 0, 2, 0, 0};

        auto res = watershed_hierarchy_by_area(g, edge_weights);
        auto &t = res.tree;
        auto &altitudes = res.altitudes;

        array_1d<index_t> ref_parents{19, 19, 20, 20, 21, 22, 22, 23, 24, 25, 26, 27, 27, 28, 29, 30, 31, 31, 32,
                                      33, 21, 33, 23, 24, 25, 26, 34, 28, 29, 30, 35, 32, 35, 34, 36, 36, 36};
        array_1d<int> ref_altitudes  {0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0,
                                      0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 2, 3, 3, 5};

        REQUIRE((ref_parents == t.parents()));
        REQUIRE((altitudes == ref_altitudes));
    }

    TEST_CASE("watershed hierarchy by area 3", "[watershed_hierarchy]") {

        auto g = hg::get_4_adjacency_graph({3, 3});
        array_1d<double> edge_weights{0, 0, 1, 1, 0, 1, 0, 0, 0, 0, 0, 0};

        auto res = watershed_hierarchy_by_area(g, edge_weights);

        REQUIRE((hg::sum(res.altitudes) == 0));
    }

    TEST_CASE("watershed hierarchy by dynamics", "[watershed_hierarchy]") {

        auto g = hg::get_4_adjacency_graph({1, 7});
        array_1d<int> edge_weights{1, 4, 1, 0, 10, 8};

        auto res = watershed_hierarchy_by_dynamics(g, edge_weights);
        auto &t = res.tree;
        auto &altitudes = res.altitudes;

        array_1d<index_t> ref_parents{8, 8, 9, 7, 7, 10, 10,
                                      9, 12, 11, 11, 12, 12};
        array_1d<int> ref_altitudes{0, 0, 0, 0, 0, 0, 0,
                                    0, 0, 0, 0, 2, 3};

        REQUIRE((ref_parents == t.parents()));
        REQUIRE((altitudes == ref_altitudes));
    }


    TEST_CASE("watershed hierarchy by volume", "[watershed_hierarchy]") {

        auto g = hg::get_4_adjacency_graph({1, 7});
        array_1d<int> edge_weights{1, 4, 1, 0, 10, 8};

        auto res = watershed_hierarchy_by_volume(g, edge_weights);
        auto &t = res.tree;
        auto &altitudes = res.altitudes;

        array_1d<index_t> ref_parents{8, 8, 9, 7, 7, 10, 10,
                                      9, 12, 11, 11, 12, 12};
        array_1d<int> ref_altitudes{0, 0, 0, 0, 0, 0, 0,
                                    0, 0, 0, 0, 4, 6};

        REQUIRE((ref_parents == t.parents()));
        REQUIRE((altitudes == ref_altitudes));
    }

    TEST_CASE("watershed hierarchy by minima ordering", "[watershed_hierarchy]") {

        auto g = hg::get_4_adjacency_graph({1, 7});
        array_1d<int> edge_weights{1, 4, 1, 0, 10, 8};
        //same as dynamics
        array_1d<int> minima_ranking{2, 2, 0, 3, 3, 1, 1};

        auto res = watershed_hierarchy_by_minima_ordering(g, edge_weights, minima_ranking);
        auto &t = res.tree;
        auto &altitudes = res.altitudes;

        array_1d<index_t> ref_parents{8, 8, 9, 7, 7, 10, 10,
                                      9, 12, 11, 11, 12, 12};
        array_1d<int> ref_altitudes{0, 0, 0, 0, 0, 0, 0,
                                    0, 0, 0, 0, 1, 2};

        REQUIRE((ref_parents == t.parents()));
        REQUIRE((altitudes == ref_altitudes));
    }

    TEST_CASE("watershed hierarchy by area and volume default vertex area", "[watershed_hierarchy]") {
        auto graph = get_4_adjacency_graph({4, 5});
        array_1d<double> edge_weights{1, 5, 2, 0, 3, 6, 4, 2, 8, 1, 7, 3, 2, 5, 9, 1, 4, 6, 3, 2, 7, 1, 8, 4, 2,
                                      6, 3, 5, 1, 9, 2};
        array_1d<index_t> ones = hg::ones<index_t>({num_vertices(graph)});

        auto res1 = watershed_hierarchy_by_area(graph, edge_weights);
        auto ref1 = watershed_hierarchy_by_area(graph, edge_weights, ones);
        REQUIRE((res1.tree.parents() == ref1.tree.parents()));
        REQUIRE((res1.altitudes == ref1.altitudes));

        auto res2 = watershed_hierarchy_by_volume(graph, edge_weights);
        auto ref2 = watershed_hierarchy_by_volume(graph, edge_weights, ones);
        REQUIRE((res2.tree.parents() == ref2.tree.parents()));
        REQUIRE((res2.altitudes == ref2.altitudes));
    }

    TEST_CASE("watershed hierarchy by attribute rejects an invalid attribute result", "[watershed_hierarchy]") {
        auto g = hg::get_4_adjacency_graph({2, 3});
        array_1d<int> edge_weights{1, 0, 1, 0, 0, 0, 1};

        auto too_short = [](const hg::tree &tree, const array_1d<int> &) {
            return array_1d<double>(hg::zeros<double>({num_vertices(tree) - 1}));
        };
        REQUIRE_THROWS_AS(watershed_hierarchy_by_attribute(g, edge_weights, too_short), std::runtime_error);

        auto too_long = [](const hg::tree &tree, const array_1d<int> &) {
            return array_1d<double>(hg::zeros<double>({num_vertices(tree) + 1}));
        };
        REQUIRE_THROWS_AS(watershed_hierarchy_by_attribute(g, edge_weights, too_long), std::runtime_error);

        auto scalar = [](const hg::tree &, const array_1d<int> &) {
            return hg::array<double>(hg::zeros<double>({}));
        };
        REQUIRE_THROWS_AS(watershed_hierarchy_by_attribute(g, edge_weights, scalar), std::runtime_error);

        auto two_dimensional = [](const hg::tree &tree, const array_1d<int> &) {
            return hg::array<double>(hg::zeros<double>({num_vertices(tree), (size_t) 2}));
        };
        REQUIRE_THROWS_AS(watershed_hierarchy_by_attribute(g, edge_weights, two_dimensional), std::runtime_error);

        auto area = [](const hg::tree &tree, const array_1d<int> &) {
            return hg::cast<double>(attribute_area(tree));
        };
        auto res = watershed_hierarchy_by_attribute(g, edge_weights, area);
        auto ref = watershed_hierarchy_by_area(g, edge_weights);
        REQUIRE((res.tree.parents() == ref.tree.parents()));
        REQUIRE((res.altitudes == ref.altitudes));
    }

    // checks that mst_edge_map(i) is an edge of graph whose extremities have the non-leaf node num_leaves(tree) + i as
    // lowest common ancestor
    template<typename graph_t, typename result_t>
    void check_mst_edge_map(const graph_t &graph, const result_t &res) {
        auto &tree = res.tree;
        auto &mst_edge_map = res.mst_edge_map;
        REQUIRE(((index_t) mst_edge_map.size() == num_vertices(tree) - num_leaves(tree)));
        auto depth = hg::zeros<index_t>({num_vertices(tree)});
        for (auto n: root_to_leaves_iterator(tree, leaves_it::include, root_it::exclude)) {
            depth(n) = depth(parent(n, tree)) + 1;
        }
        for (index_t i = 0; i < (index_t) mst_edge_map.size(); i++) {
            REQUIRE((mst_edge_map(i) >= 0));
            REQUIRE((mst_edge_map(i) < (index_t) num_edges(graph)));
            auto e = edge_from_index(mst_edge_map(i), graph);
            index_t u = source(e, graph);
            index_t v = target(e, graph);
            while (u != v) {
                if (depth(u) >= depth(v)) {
                    u = parent(u, tree);
                } else {
                    v = parent(v, tree);
                }
            }
            REQUIRE((u == (index_t) num_leaves(tree) + i));
        }
    }

    TEST_CASE("watershed hierarchies mst edge map indexes the edges of the graph", "[watershed_hierarchy]") {
        auto g = hg::get_4_adjacency_graph({3, 3});
        array_1d<int> edge_weights{0, 0, 1, 3, 0, 4, 2, 4, 1, 3, 4, 0};
        array_1d<int> vertex_weights{1, 2, 3, 4, 5, 6, 7, 8, 9};

        check_mst_edge_map(g, watershed_hierarchy_by_area(g, edge_weights));
        check_mst_edge_map(g, watershed_hierarchy_by_area(g, edge_weights, vertex_weights));
        check_mst_edge_map(g, watershed_hierarchy_by_volume(g, edge_weights));
        check_mst_edge_map(g, watershed_hierarchy_by_dynamics(g, edge_weights));
        auto area = [](const hg::tree &tree, const array_1d<int> &) {
            return hg::cast<double>(attribute_area(tree));
        };
        check_mst_edge_map(g, watershed_hierarchy_by_attribute(g, edge_weights, area));

        auto g2 = hg::get_4_adjacency_graph({4, 5});
        array_1d<double> edge_weights2{3, 1, 4, 1, 5, 9, 2, 6, 5, 3, 5, 8, 9, 7, 9, 3, 2, 3, 8, 4, 6, 2, 6, 4, 3, 3,
                                       8, 3, 2, 7, 9};
        check_mst_edge_map(g2, watershed_hierarchy_by_area(g2, edge_weights2));
        check_mst_edge_map(g2, watershed_hierarchy_by_dynamics(g2, edge_weights2));
    }

    TEST_CASE("watershed hierarchy by minima ordering mst edge map indexes the edges of the graph",
              "[watershed_hierarchy]") {
        auto g = hg::get_4_adjacency_graph({3, 3});
        array_1d<int> edge_weights{0, 0, 1, 3, 0, 4, 2, 4, 1, 3, 4, 0};
        // the minima are {0, 1, 3}, {2, 5} and {7, 8}: one vertex of each minimum is given its rank
        auto ranks = hg::zeros<unsigned int>({num_vertices(g)});
        ranks(0) = 3;
        ranks(2) = 1;
        ranks(7) = 2;
        check_mst_edge_map(g, watershed_hierarchy_by_minima_ordering(g, edge_weights, ranks));
    }
}
