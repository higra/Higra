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

#include "../graph.hpp"
#include "../attribute/tree_attribute.hpp"
#include "../algo/tree.hpp"
#include "../algo/rag.hpp"
#include "../algo/horizontal_cuts.hpp"
#include "partition.hpp"
#include <limits>

namespace hg {

    template<typename value_t=double>
    struct fragmentation_curve {

        fragmentation_curve(array_1d<value_t> &&num_regions,
                            array_1d<value_t> &&scores,
                            size_t num_regions_ground_truth) :
                m_num_regions(std::forward<array_1d<value_t>>(num_regions)),
                m_scores(std::forward<array_1d<value_t>>(scores)),
                m_num_regions_ground_truth(num_regions_ground_truth) {

        }

        /**
         * Number of regions in the ground truth labelisation of the hierarchy base graph
         * @return
         */
        auto num_regions_ground_truth() const {
            return m_num_regions_ground_truth;
        }

        /**
         * Number of regions in the optimal cut, or 0 if the curve is empty.
         * @return
         */
        auto optimal_number_of_regions() const {
            if (m_scores.size() == 0) {
                return value_t(0);
            }
            auto pos = std::max_element(m_scores.begin(), m_scores.end());
            return m_num_regions(std::distance(m_scores.begin(), pos));
        }

        /**
         * Score of the optimal cut: the largest score, NaN if a score is NaN, or the lowest value of
         * value_t if the curve is empty.
         * @return
         */
        auto optimal_score() const {
            return array_internal::max_or_lowest<value_t>(m_scores);
        }

        const auto &scores() const {
            return m_scores;
        }

        const auto &num_regions() const {
            return m_num_regions;
        }

        auto num_regions_normalized() const {
            array_1d<value_t> res = array_1d<value_t>::from_shape({m_num_regions.size()});
            const auto num_regions_ground_truth = (value_t) m_num_regions_ground_truth;
            for (index_t i = 0; i < (index_t) m_num_regions.size(); i++) {
                res(i) = m_num_regions(i) / num_regions_ground_truth;
            }
            return res;
        }

    private:
        array_1d<value_t> m_num_regions;
        array_1d<value_t> m_scores;
        size_t m_num_regions_ground_truth;
    };

    enum class optimal_cut_measure {
        BCE,
        DHamming,
        DCovering
    };

    namespace fragmentation_curve_internal {
        struct dynamic_node {
            size_t k; // number of regions
            double score;
            size_t back_track_k_left; // number of regions coming from left/first child
            size_t back_track_k_right; // number of regions coming from right/second  child
        };

        using partition_internal::label_count;

        /**
         * Sparse row of the card intersection matrix of a tree node: [b, e) points either into storage or into
         * a shared buffer that outlives the row.
         */
        struct sparse_row {
            const label_count *b = nullptr;
            const label_count *e = nullptr;
            std::vector<label_count> storage;

            void set_storage(std::vector<label_count> &&s) {
                storage = std::move(s);
                b = storage.data();
                e = b + storage.size();
            }

            void release() {
                std::vector<label_count>().swap(storage);
                b = e = nullptr;
            }
        };

        /**
         * Sum of two sparse rows sorted by label.
         */
        inline std::vector<label_count> merge_two_rows(const sparse_row &r1, const sparse_row &r2) {
            std::vector<label_count> res;
            res.reserve((r1.e - r1.b) + (r2.e - r2.b));
            const label_count *p1 = r1.b;
            const label_count *p2 = r2.b;
            while (p1 != r1.e && p2 != r2.e) {
                if (p1->label < p2->label) {
                    res.push_back(*p1++);
                } else if (p2->label < p1->label) {
                    res.push_back(*p2++);
                } else {
                    res.push_back({p1->label, p1->count + p2->count});
                    ++p1;
                    ++p2;
                }
            }
            res.insert(res.end(), p1, r1.e);
            res.insert(res.end(), p2, r2.e);
            return res;
        }

        /**
         * Sum of the sparse rows of the children of a node, using a dense accumulator (all zeros on entry and
         * on exit) indexed by label and the list of labels found in the rows, sorted at the end. The cost does
         * not depend on the number of children, unlike repeated two-way merges.
         */
        template<typename tree_t>
        std::vector<label_count> merge_children_rows(index_t node,
                                                     const tree_t &tree,
                                                     const std::vector<sparse_row> &rows,
                                                     std::vector<index_t> &accumulator) {
            std::vector<index_t> touched;
            for (auto c: children_iterator(node, tree)) {
                for (const label_count *p = rows[c].b; p != rows[c].e; ++p) {
                    if (accumulator[p->label] == 0) {
                        touched.push_back(p->label);
                    }
                    accumulator[p->label] += p->count;
                }
            }
            std::sort(touched.begin(), touched.end());
            std::vector<label_count> res;
            res.reserve(touched.size());
            for (auto l: touched) {
                res.push_back({l, accumulator[l]});
                accumulator[l] = 0;
            }
            return res;
        }
    }

    /**
     * This class is used to assess the optimal cuts of a hierarchy of partitions with respect to
     * a given ground-truth labelisation of its base graph and the BCE measure.
     */
    class assesser_fragmentation_optimal_cut {
    public:

        /**
         * Create an assesser for hierarchy optimal cuts w.r.t. a given ground-truth partition of hierarchy
         * leaves and the BCE quality measure. The algorithms will explore optimal cuts containing at most
         * max_regions regions.
         *
         * The labels of the ground truth labelisation must be non-negative integers; they do not need to be
         * contiguous.
         *
         * @tparam tree_t tree type
         * @tparam T type of labels
         * @param tree input hierarchy
         * @param xground_truth ground truth labelisation of the tree leaves
         * @param vertex_map super-vertices map (if tree is built on a rag, leave empty otherwise)
         * @param max_regions maximum number of regions in the considered cuts (must be positive).
         */
        template<typename tree_t, typename T>
        assesser_fragmentation_optimal_cut(
                const tree_t &tree,
                array_view<const T> ground_truth,
                optimal_cut_measure measure,
                array_view<const index_t> vertex_map = {},
                size_t max_regions = 200):
                m_tree(tree) {
            hg_assert_1d_array(ground_truth);
            hg_assert_integral_value_type(ground_truth);
            hg_assert(ground_truth.size() > 0, "The ground truth must not be empty.");

            hg_assert(max_regions > 0, "The maximum number of regions must be positive.");
            m_tree.compute_children();

            max_regions = (std::min)(max_regions, static_cast<size_t>(num_leaves(m_tree)));

            const auto compact_ground_truth = partition_internal::compact_labels(ground_truth);
            const auto &labels = compact_ground_truth.first;

            array_1d<index_t> region_gt_areas({(size_t) compact_ground_truth.second}, 0);
            for (auto v: labels) {
                region_gt_areas[v]++;
            }

            m_num_regions_ground_truth = hg::count_nonzero(region_gt_areas);

            array_1d<index_t> region_tree_area;

            // for a tree node i, a gt region j: card_intersection(i, j) is the number of pixels in R_i cap R_j
            array_2d<index_t> card_intersection_leaves{{num_leaves(m_tree), region_gt_areas.size()}, 0};
            if (vertex_map.size() <= 1) { // no rag
                hg_assert_leaf_weights(m_tree, ground_truth);
                for (auto i: leaves_iterator(m_tree)) {
                    card_intersection_leaves(i, labels(i))++;
                }
                region_tree_area = attribute_area(m_tree);
            } else { // tree on rag
                hg_assert(vertex_map.size() == ground_truth.size(), "Vertex map and ground truth sizes do not match.");
                for (index_t i = 0; i < (index_t) vertex_map.size(); i++) {
                    card_intersection_leaves(vertex_map(i), labels(i))++;
                }
                array_1d<index_t> ones = hg::ones<index_t>({vertex_map.size()});
                region_tree_area = attribute_area(m_tree,
                                                  rag_accumulate(vertex_map, ones, accumulator_counter()));
            }

            array_2d<double> card_intersection = hg::cast<double>(
                    accumulate_sequential(m_tree, card_intersection_leaves, accumulator_sum()));

            // score of each node of the tree taken as a single region, computed row by row
            const index_t num_nodes = (index_t) card_intersection.shape()[0];
            const index_t num_gt_regions = (index_t) card_intersection.shape()[1];
            const double *ci = card_intersection.data();
            array_1d<double> scores = array_1d<double>::from_shape({(size_t) num_nodes});

            switch (measure) {
                case optimal_cut_measure::BCE:
                    for (index_t i = 0; i < num_nodes; i++) {
                        const double *ci_row = ci + i * num_gt_regions;
                        const double tree_area = (double) region_tree_area(i);
                        double score = 0;
                        for (index_t j = 0; j < num_gt_regions; j++) {
                            const double c = ci_row[j];
                            const double a = c / (double) region_gt_areas(j);
                            const double b = c / tree_area;
                            score += c * ((a < b) ? a : b);
                        }
                        scores(i) = score;
                    }
                    break;
                case optimal_cut_measure::DHamming:
                    for (index_t i = 0; i < num_nodes; i++) {
                        const double *ci_row = ci + i * num_gt_regions;
                        double score = std::numeric_limits<double>::lowest();
                        for (index_t j = 0; j < num_gt_regions; j++) {
                            score = (score > ci_row[j]) ? score : ci_row[j];
                        }
                        scores(i) = score;
                    }
                    break;
                case optimal_cut_measure::DCovering:
                    for (index_t i = 0; i < num_nodes; i++) {
                        const double *ci_row = ci + i * num_gt_regions;
                        const double tree_area = (double) region_tree_area(i);
                        double score = std::numeric_limits<double>::lowest();
                        for (index_t j = 0; j < num_gt_regions; j++) {
                            const double c = ci_row[j];
                            const double card_union = -c + (double) region_gt_areas(j) + tree_area;
                            const double r = c / card_union;
                            score = (score > r) ? score : r;
                        }
                        scores(i) = score * tree_area;
                    }
                    break;
            }

            // initialize scoring for single region partitions (the node itself)
            for (auto i: leaves_to_root_iterator(m_tree)) {
                backtracking.push_back({{1, scores(i), 0, 0}});
            }

            for (auto i: leaves_to_root_iterator(m_tree, leaves_it::exclude)) {
                hg_assert(num_children(i, m_tree) == 2, "Only binary trees are supported.");

                auto &backtrack_i = backtracking[i];

                auto c1 = child(0, i, m_tree);
                auto c2 = child(1, i, m_tree);
                auto &backtrack_c1 = backtracking[c1];
                auto &backtrack_c2 = backtracking[c2];

                size_t max_regions_combination = backtrack_c1.size() + backtrack_c2.size(); // unlimited combinations
                max_regions_combination = (std::min)(max_regions, max_regions_combination);

                backtrack_i.resize(max_regions_combination);

                for (size_t k_c1 = 0;
                     k_c1 < (std::min)(static_cast<size_t>(backtrack_c1.size()), max_regions); k_c1++) {
                    auto &match_k_c1 = backtrack_c1[k_c1];
                    for (size_t k_c2 = 0;
                         k_c2 < (std::min)(static_cast<size_t>(backtrack_c2.size()),
                                           max_regions_combination - k_c1 - 1); k_c2++) {
                        auto &match_k_c2 = backtrack_c2[k_c2];
                        size_t fusion_num_regions = k_c1 + k_c2 + 2; // +2 for indexing

                        auto fusion_score = match_k_c1.score + match_k_c2.score;
                        if (fusion_score > backtrack_i[fusion_num_regions - 1].score) {
                            backtrack_i[fusion_num_regions - 1] = {fusion_num_regions, fusion_score, k_c1 + 1,
                                                                   k_c2 + 1};
                        }
                    }
                }
            }
        }

        /**
         * Fragmentation curve, i.e. for each number of region k between 1 and max_regions,
         * the BCE score of the optimal cut with k regions.
         * @return a fragmentation_curve
         */
        auto fragmentation_curve() const {
            auto &backtrack_root = backtracking[root(m_tree)];
            array_1d<double> final_scores({backtrack_root.size()}, 0);
            for (index_t i = 0; i < (index_t) backtrack_root.size(); i++) {
                final_scores(i) = backtrack_root[i].score;
            }

            const double n = (double) num_leaves(m_tree);
            for (index_t i = 0; i < (index_t) final_scores.size(); i++) {
                final_scores(i) = final_scores(i) / n;
            }

            return hg::fragmentation_curve<>{
                    hg::arange<double>(1, (double)((index_t)final_scores.size() + 1)),
                    std::move(final_scores),
                    m_num_regions_ground_truth};
        }

        /**
         * Number of regions in the optimal cut
         * @return
         */
        auto optimal_number_of_regions() const {
            auto &backtrack_root = backtracking[root(m_tree)];
            return 1 + std::distance(
                    backtrack_root.begin(),
                    std::max_element(backtrack_root.begin(),
                                     backtrack_root.end(),
                                     [](const auto &a, const auto &b) { return a.score < b.score; }));
        }

        /**
         * Score of the optimal cut
         * @return
         */
        auto optimal_score() const {
            auto &backtrack_root = backtracking[root(m_tree)];
            return std::max_element(backtrack_root.begin(),
                                    backtrack_root.end(),
                                    [](const auto &a, const auto &b) { return a.score < b.score; }
            )->score / (double) num_leaves(m_tree);
        }

        /**
         * Labelisation of the base graph that corresponds to the optimal cut with
         * the given number of regions. If the number of regions is equal to 0 (default),
         * the global optimal cut it returned (it will contain get_optimal_number_of_regions regions).
         *
         * @param num_regions
         * @return
         */
        auto optimal_partition(size_t num_regions = 0) const {
            if (num_regions == 0) {
                num_regions = optimal_number_of_regions();
            }
            array_1d<bool> non_cut_nodes({num_vertices(m_tree)}, true);
            std::stack<std::pair<index_t, size_t>> s;
            s.push({root(m_tree), num_regions});
            while (!s.empty()) {
                index_t n;
                size_t k_n;
                std::tie(n, k_n) = s.top();
                s.pop();
                auto &node = backtracking[n][k_n - 1];
                non_cut_nodes[n] = false;

                if (node.back_track_k_left != 0) { // && node.back_track_k_right != 0
                    s.push({child(0, n, m_tree), node.back_track_k_left});
                    s.push({child(1, n, m_tree), node.back_track_k_right});
                }

            }
            array_1d<size_t> vertex_indices = hg::arange<size_t>(num_vertices(m_tree));
            return reconstruct_leaf_data(m_tree,
                                         vertex_indices,
                                         non_cut_nodes);
        }

        /**
         * Compute tree node altitudes such that the horizontal cut of the resulting vertex valued hierarchy
         * corresponds to the optimal cut of the tree.
         *
         * @param gain_only If true, optimal cuts with a number of regions greater than optimal_number_of_regions() are ignored
         * @param normalize_result Ensure that altitudes[tree(root)] == optimal_score
         * @return
         */
        auto straightened_altitudes(bool gain_only = false, bool normalize_result = true) const {
            auto &backtrack_root = backtracking[root(m_tree)];
            auto score_max = backtrack_root[0].score;

            array_1d<double> altitudes({num_vertices(m_tree)}, 0);
            stackv<std::pair<index_t, size_t>> stack;

            auto back_track_cut = [&altitudes, &stack, this](size_t k, double score_gain) {
                stack.push({root(m_tree), k});
                while (!stack.empty()) {
                    index_t n;
                    size_t k_n;
                    std::tie(n, k_n) = stack.top();
                    stack.pop();
                    if (parent(n, m_tree) != n) {
                        altitudes(parent(n, m_tree)) += score_gain;
                    }
                    if (!is_leaf(n, m_tree)) {
                        auto &node = backtracking[n][k_n - 1];
                        if (node.back_track_k_left != 0) { // && node.back_track_k_right != 0
                            stack.push({child(0, n, m_tree), node.back_track_k_left});
                            stack.push({child(1, n, m_tree), node.back_track_k_right});
                        }
                    }
                }
            };

            for (index_t i = 1; i < (index_t) backtrack_root.size(); i++) {
                double score = backtrack_root[i].score;
                double previous_score = backtrack_root[i - 1].score;
                double score_gain = score - previous_score;
                if (!gain_only || score_gain > 0) {
                    score_max = (std::max)(score_max, score);
                    back_track_cut(i + 1, std::abs(score_gain) * 0.5); // *0.5 summation from two children
                }
            }
            if (normalize_result) {
                back_track_cut(backtrack_root.size(),
                               (score_max - altitudes[root(m_tree)]) * 0.5); // *0.5 summation from two children
            }

            return altitudes;
        }


    private:
        std::vector<std::vector<fragmentation_curve_internal::dynamic_node>> backtracking;
        const hg::tree m_tree;
        size_t m_num_regions_ground_truth;
    };

    template<typename tree_t, typename T1, typename T2, typename scorer_t>
    auto assess_fragmentation_horizontal_cut(
            const tree_t &tree,
            array_view<const T1> altitudes,
            array_view<const T2> ground_truth,
            const scorer_t &partition_scorer,
            array_view<const index_t> vertex_map = {},
            size_t max_regions = 200) {
        using fragmentation_curve_internal::label_count;
        using fragmentation_curve_internal::sparse_row;
        constexpr bool built_in_scorer = partition_internal::has_row_term<scorer_t>;

        hg_assert_node_weights(tree, altitudes);
        hg_assert_integral_value_type(ground_truth);
        hg_assert_1d_array(ground_truth);
        max_regions = (std::min)(max_regions, static_cast<size_t>(num_leaves(tree)));
        hg_assert(ground_truth.size() > 0, "The ground truth must not be empty.");

        const auto compact_ground_truth = partition_internal::compact_labels(ground_truth);
        const auto &labels = compact_ground_truth.first;
        const index_t num_gt_regions = compact_ground_truth.second;
        const index_t num_elements = (index_t) ground_truth.size();

        const bool use_vertex_map = vertex_map.size() > 1;
        if (!use_vertex_map) { // no rag
            hg_assert_leaf_weights(tree, ground_truth);
        } else { // tree on rag
            hg_assert(vertex_map.size() == ground_truth.size(), "Vertex map and ground truth sizes do not match.");
        }
        // leaf of the tree containing the element i of the ground truth
        auto leaf_of = [&vertex_map, use_vertex_map](index_t i) {
            return use_vertex_map ? vertex_map(i) : i;
        };

        auto hc_explorer = make_horizontal_cut_explorer(tree, altitudes);
        auto &num_regions_cuts = hc_explorer.num_regions_cuts();
        auto last_cut = std::upper_bound(num_regions_cuts.begin(), num_regions_cuts.end(), (index_t)max_regions);

        index_t num_cuts = std::distance(num_regions_cuts.begin(), last_cut);

        array_1d<double> scores = hg::empty<double>({num_cuts});
        array_1d<index_t> num_regions = hg::empty<index_t>({num_cuts});
        std::copy(num_regions_cuts.begin(), num_regions_cuts.begin() + num_cuts, num_regions.begin());

        const size_t num_regions_ground_truth = (size_t) num_gt_regions;
        if (num_cuts == 0) {
            return hg::fragmentation_curve<>{hg::cast<double>(num_regions),
                                             std::move(scores),
                                             num_regions_ground_truth};
        }

        // The rows of the card intersection matrix are computed only for the nodes of the cuts ("marked" nodes)
        // and their descendants that contain a marked node. Each leaf belongs to the region of its deepest marked
        // ancestor (its "owner"): the owners partition the leaves, and every marked node is the union of the
        // owners it contains.
        const index_t num_nodes = (index_t) num_vertices(tree);
        constexpr index_t not_marked = invalid_index;
        // slot of each marked node, in increasing node order, invalid_index for the other nodes
        std::vector<index_t> marked_slot((size_t) num_nodes, not_marked);
        for (index_t c = 0; c < num_cuts; c++) {
            for (auto n: hc_explorer.horizontal_cut_from_index(c).nodes) {
                marked_slot[n] = 0;
            }
        }
        index_t num_marked = 0;
        for (auto &s: marked_slot) {
            if (s != not_marked) {
                s = num_marked++;
            }
        }

        // owner of each node: deepest marked ancestor (the root belongs to the first cut)
        std::vector<index_t> owner((size_t) num_nodes);
        for (index_t i = num_nodes - 1; i >= 0; i--) {
            owner[i] = (marked_slot[i] != not_marked) ? i : owner[parent(i, tree)];
        }

        // node states: 1 = owner of at least one leaf, 2 = ancestor or self of an owner
        constexpr char is_owner = 1;
        constexpr char in_top = 2;
        std::vector<char> state((size_t) num_nodes, 0);
        for (index_t i = 0; i < (index_t) num_leaves(tree); i++) {
            state[owner[i]] = is_owner | in_top;
        }
        for (index_t i = 0; i < num_nodes - 1; i++) {
            if (state[i] & in_top) {
                const index_t p = parent(i, tree);
                hg_assert(!(state[p] & is_owner), "Horizontal cuts must be partitions of the leaves.");
                state[p] |= in_top;
            }
        }

        // ground truth areas, indexed by compact label
        std::vector<index_t> label_counts((size_t) num_gt_regions + 1, 0);
        for (auto l: labels) {
            label_counts[l + 1]++;
        }
        std::vector<double> gt_areas((size_t) num_gt_regions);
        for (index_t l = 0; l < num_gt_regions; l++) {
            gt_areas[l] = (double) label_counts[l + 1];
        }

        // base rows (rows of the owners): counting sort of the pairs (owner slot, label) by label, then
        // stable by owner slot, and run-length encoding
        std::vector<label_count> base_entries;
        std::vector<index_t> base_offsets((size_t) num_marked + 1, 0);
        {
            for (index_t l = 0; l < num_gt_regions; l++) {
                label_counts[l + 1] += label_counts[l];
            }
            std::vector<index_t> elements_by_label((size_t) num_elements);
            for (index_t i = 0; i < num_elements; i++) {
                elements_by_label[label_counts[labels(i)]++] = i;
            }

            std::vector<index_t> slot_counts((size_t) num_marked + 1, 0);
            for (index_t i = 0; i < num_elements; i++) {
                slot_counts[marked_slot[owner[leaf_of(i)]] + 1]++;
            }
            for (index_t s = 0; s < num_marked; s++) {
                slot_counts[s + 1] += slot_counts[s];
            }
            std::vector<index_t> sorted_labels((size_t) num_elements);
            for (auto i: elements_by_label) {
                sorted_labels[slot_counts[marked_slot[owner[leaf_of(i)]]]++] = labels(i);
            }
            std::vector<index_t>().swap(elements_by_label);

            // slot_counts[s] is now the end of the elements of slot s
            index_t start = 0;
            for (index_t s = 0; s < num_marked; s++) {
                const index_t end = slot_counts[s];
                for (index_t j = start; j < end;) {
                    const index_t l = sorted_labels[j];
                    index_t j2 = j + 1;
                    while (j2 < end && sorted_labels[j2] == l) {
                        j2++;
                    }
                    base_entries.push_back({l, j2 - j});
                    j = j2;
                }
                base_offsets[s + 1] = (index_t) base_entries.size();
                start = end;
            }
        }

        // rows of the nodes in the top set, by increasing index; terms (built-in scorers) or dense rows
        // (other scorers) of the marked nodes
        std::vector<double> marked_areas((size_t) num_marked);
        std::vector<double> marked_terms;
        array_2d<double> marked_rows;
        if constexpr (built_in_scorer) {
            marked_terms.resize((size_t) num_marked);
        } else {
            marked_rows = array_2d<double>({(size_t) num_marked, (size_t) num_gt_regions}, 0);
        }

        tree.compute_children();
        std::vector<sparse_row> rows((size_t) num_nodes);
        std::vector<index_t> accumulator;
        for (index_t i = 0; i < num_nodes; i++) {
            if (!(state[i] & in_top)) {
                continue;
            }
            auto &row = rows[i];
            if (state[i] & is_owner) {
                const index_t s = marked_slot[i];
                row.b = base_entries.data() + base_offsets[s];
                row.e = base_entries.data() + base_offsets[s + 1];
            } else {
                for (auto c: children_iterator(i, tree)) {
                    hg_assert(state[c] & in_top, "Horizontal cuts must be partitions of the leaves.");
                }
                const auto nc = num_children(i, tree);
                if (nc == 1) {
                    auto &child_row = rows[child(0, i, tree)];
                    row.b = child_row.b;
                    row.e = child_row.e;
                    row.storage = std::move(child_row.storage); // the buffer does not move
                } else if (nc == 2) {
                    row.set_storage(fragmentation_curve_internal::merge_two_rows(rows[child(0, i, tree)],
                                                                                 rows[child(1, i, tree)]));
                } else {
                    accumulator.resize((size_t) num_gt_regions, 0);
                    row.set_storage(fragmentation_curve_internal::merge_children_rows(i, tree, rows, accumulator));
                }
                for (auto c: children_iterator(i, tree)) {
                    rows[c].release();
                }
            }

            const index_t s = marked_slot[i];
            if (s != not_marked) {
                index_t area = 0;
                for (const label_count *p = row.b; p != row.e; ++p) {
                    area += p->count;
                }
                marked_areas[s] = (double) area;
                if constexpr (built_in_scorer) {
                    marked_terms[s] = partition_internal::row_term<std::decay_t<scorer_t>>::term(
                            row.b, row.e, marked_areas[s], gt_areas.data());
                } else {
                    double *dst = marked_rows.data() + s * num_gt_regions;
                    for (const label_count *p = row.b; p != row.e; ++p) {
                        dst[p->label] = (double) p->count;
                    }
                }
            }
        }
        std::vector<sparse_row>().swap(rows);
        std::vector<label_count>().swap(base_entries);

        array_2d<double> cut_card_intersection;
        for (index_t i = 0; i < num_cuts; i++) {
            auto hc = hc_explorer.horizontal_cut_from_index(i);
            const auto &nodes = hc.nodes;
            if constexpr (built_in_scorer) {
                // same evaluation order as the dense scorers: terms and areas summed in the order of the nodes
                double sum = 0;
                double total = 0;
                for (auto n: nodes) {
                    sum += marked_terms[marked_slot[n]];
                    total += marked_areas[marked_slot[n]];
                }
                hg_assert(total != 0, "The sum of the card intersection matrix must be non-zero.");
                scores(i) = sum / total;
            } else {
                cut_card_intersection.resize({nodes.size(), (size_t) num_gt_regions});
                for (index_t k = 0; k < (index_t) nodes.size(); k++) {
                    const auto *src = marked_rows.data() + marked_slot[nodes(k)] * num_gt_regions;
                    std::copy(src, src + num_gt_regions, cut_card_intersection.data() + k * num_gt_regions);
                }
                scores(i) = partition_scorer.score(cut_card_intersection);
            }
        }

        return hg::fragmentation_curve<>{hg::cast<double>(num_regions),
                                         std::move(scores),
                                         num_regions_ground_truth};
    };

};
