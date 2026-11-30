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

#include "../structure/array.hpp"
#include <algorithm>
#include <cstdint>
#include <limits>
#include <type_traits>
#include <utility>
#include <vector>

namespace hg {

    enum class partition_measure {
        BCE,
        DHamming,
        DCovering
    };

    namespace partition_internal {

        /**
         * Smaller of two values: b if a < b is false (NaN in b propagates).
         */
        template<typename V>
        inline V select_min(const V &a, const V &b) {
            return (a < b) ? a : b;
        }

        /**
         * Larger of two values: b if a > b is false (NaN in b propagates).
         */
        template<typename V>
        inline V select_max(const V &a, const V &b) {
            return (a > b) ? a : b;
        }

        /**
         * Term of one cell of a card intersection matrix in the BCE score: c * min(c / A, c / a), where c is the
         * number of elements in the cell, A the area of its ground-truth region (column sum) and a the area of
         * its candidate region (row sum). The cell must be non-empty (c != 0).
         */
        template<typename V>
        inline V bce_cell(const V &c, const V &A, const V &a) {
            return c * select_min<V>(c / A, c / a);
        }

        /**
         * Covering ratio of one cell of a card intersection matrix: c / (A + a - c), where c is the number of
         * elements in the cell, A the area of its ground-truth region (column sum) and a the area of its
         * candidate region (row sum). The cell must be non-empty (c != 0).
         */
        template<typename V>
        inline V covering_cell(const V &c, const V &A, const V &a) {
            V card_union;
            if constexpr (std::is_unsigned_v<V>) {
                // c <= A, no unsigned negation
                card_union = A - c + a;
            } else {
                card_union = -c + A + a;
            }
            return c / card_union;
        }

        template<typename T, bool = std::is_signed<T>::value>
        struct unsigned_label {
            using type = T;
        };

        template<typename T>
        struct unsigned_label<T, true> {
            using type = std::make_unsigned_t<T>;
        };

        /**
         * Largest label of a non-empty labelisation. Throws if a label is negative.
         *
         * The labels are compared as unsigned integers: a negative label is then larger than any non-negative
         * one, so a single comparison per element gives both the maximum and the check.
         */
        template<typename T>
        uint64_t label_max(array_view<const T> labels) {
            static_assert(std::is_integral<T>::value, "Labels must be integral.");
            using U = typename unsigned_label<T>::type;
            hg_assert(labels.size() > 0, "The labelisation must not be empty.");
            // a signed integer type and its unsigned counterpart may alias each other
            const U max_label = hg::max(array_view<const U>(reinterpret_cast<const U *>(labels.data()),
                                                            labels.shape(), labels.device()));
            if constexpr (std::is_signed<T>::value) {
                hg_assert(max_label <= (U) std::numeric_limits<T>::max(), "Labels must be non-negative.");
            }
            return (uint64_t) max_label;
        }

        /**
         * Relabels a labelisation with consecutive labels 0, 1, ..., k - 1, where k is the number of distinct
         * labels. The order of labels is preserved: if a < b, the new label of a is smaller than the new label
         * of b.
         *
         * Throws if a label is negative.
         *
         * @tparam T integral type of labels
         * @param labels input labelisation
         * @return a pair (new labels, k)
         */
        template<typename T>
        std::pair<array_1d<index_t>, index_t> compact_labels(array_view<const T> labels) {
            static_assert(std::is_integral<T>::value, "Labels must be integral.");
            const index_t n = labels.size();
            array_1d<index_t> result = array_1d<index_t>::from_shape({(size_t) n});
            if (n == 0) {
                return {std::move(result), 0};
            }

            const T *data = labels.data();
            const uint64_t max_label = label_max(labels);
            index_t num_labels = 0;
            if (max_label < (uint64_t) n) {
                // lookup table indexed by the labels, of size max_label + 1 <= n
                std::vector<index_t> table((size_t) max_label + 1, invalid_index);
                for (index_t i = 0; i < n; i++) {
                    table[(size_t) data[i]] = 0;
                }
                for (auto &v: table) {
                    if (v != invalid_index) {
                        v = num_labels++;
                    }
                }
                for (index_t i = 0; i < n; i++) {
                    result(i) = table[(size_t) data[i]];
                }
            } else {
                std::vector<T> sorted(data, data + n);
                std::sort(sorted.begin(), sorted.end());
                sorted.erase(std::unique(sorted.begin(), sorted.end()), sorted.end());
                num_labels = (index_t) sorted.size();
                for (index_t i = 0; i < n; i++) {
                    result(i) = (index_t) (std::lower_bound(sorted.begin(), sorted.end(), data[i]) - sorted.begin());
                }
            }
            return {std::move(result), num_labels};
        }

        /**
         * Contiguous view of a 2d matrix, its number of rows and
         * columns, the sum of each row (candidate region areas) and of each column (ground-truth
         * region areas). Sums are computed sequentially by increasing indices.
         *
         * Elements are read and summed in value_type: T for floating point types, int64_t for
         * signed integers and bool, uint64_t for unsigned integers.
         */
        template<typename T>
        struct card_intersection_matrix {
            using value_type = array_internal::sum_type_t<T>;

            /**
             * The matrix refers to the elements of card_intersection, which must outlive it.
             */
            explicit card_intersection_matrix(array_view<const T> card_intersection) {
                const auto &v = card_intersection;
                hg_assert(v.dimension() == 2, "The card intersection matrix must be 2d.");
                num_rows = v.shape(0);
                num_cols = v.shape(1);
                data = v.data();
                row_sums.assign(num_rows, value_type(0));
                col_sums.assign(num_cols, value_type(0));
                for (index_t j = 0; j < num_cols; j++) {
                    for (index_t i = 0; i < num_rows; i++) {
                        col_sums[j] += static_cast<value_type>(data[i * num_cols + j]);
                    }
                }
                for (index_t i = 0; i < num_rows; i++) {
                    for (index_t j = 0; j < num_cols; j++) {
                        row_sums[i] += static_cast<value_type>(data[i * num_cols + j]);
                    }
                }
            }

            value_type operator()(index_t i, index_t j) const {
                return static_cast<value_type>(data[i * num_cols + j]);
            }

            value_type total_row_sums() const {
                value_type res = 0;
                for (auto v: row_sums) {
                    res += v;
                }
                return res;
            }

            /**
             * total_row_sums(), checked to be non-zero.
             */
            value_type checked_total_row_sums() const {
                auto total = total_row_sums();
                hg_assert(total != 0, "The sum of the card intersection matrix must be non-zero.");
                return total;
            }

            const T *data;
            index_t num_rows;
            index_t num_cols;
            std::vector<value_type> row_sums;
            std::vector<value_type> col_sums;
        };

        /**
         * Removes the rows and the columns of a 2d matrix whose elements are all equal to zero. The matrix is
         * returned without copy if it has no such row or column.
         */
        template<typename value_type>
        array_2d<value_type> remove_empty_rows_and_columns(array_2d<value_type> &&m) {
            const index_t num_rows = m.shape(0);
            const index_t num_cols = m.shape(1);
            const value_type *data = m.data();
            std::vector<char> row_used((size_t) num_rows, 0);
            std::vector<char> col_used((size_t) num_cols, 0);
            for (index_t i = 0; i < num_rows; i++) {
                for (index_t j = 0; j < num_cols; j++) {
                    if (data[i * num_cols + j] != 0) {
                        row_used[i] = 1;
                        col_used[j] = 1;
                    }
                }
            }
            std::vector<index_t> rows;
            std::vector<index_t> cols;
            for (index_t i = 0; i < num_rows; i++) {
                if (row_used[i]) {
                    rows.push_back(i);
                }
            }
            for (index_t j = 0; j < num_cols; j++) {
                if (col_used[j]) {
                    cols.push_back(j);
                }
            }
            if ((index_t) rows.size() == num_rows && (index_t) cols.size() == num_cols) {
                return std::move(m);
            }
            array_2d<value_type> result = array_2d<value_type>::from_shape({rows.size(), cols.size()});
            for (index_t i = 0; i < (index_t) rows.size(); i++) {
                for (index_t j = 0; j < (index_t) cols.size(); j++) {
                    result(i, j) = data[rows[i] * num_cols + cols[j]];
                }
            }
            return result;
        }

        /**
         * Card intersection matrices between a candidate labelisation and one or several ground-truth
         * labelisations (stacked along the first axis).
         *
         * Labels must be non-negative. Labels of each labelisation are relabelled as with compact_labels:
         * element (i, j) of a matrix is the number of elements having the i-th smallest candidate label and
         * the j-th smallest label of the ground truth.
         *
         * If remove_unused_labels is false, a matrix may instead be indexed by the labels themselves when it
         * has at most as many elements as the labelisations: its rows and columns of unused labels are then
         * zero. The partition scorers give the same scores for both matrices.
         */
        template<typename value_type=index_t, typename T1, typename T2>
        auto card_intersections(array_view<const T1> candidate,
                                array_view<const T2> ground_truths,
                                bool remove_unused_labels = true) {

            hg_assert_integral_value_type(candidate);
            hg_assert_integral_value_type(ground_truths);

            std::vector<array_2d<value_type>> result;
            const index_t n = candidate.size();
            // largest candidate label (non-negative labels: the conversion is exact)
            const uint64_t max_candidate = (n > 0) ? label_max(candidate) : 0;
            // relabelled candidate, computed if a ground truth needs it
            std::pair<array_1d<index_t>, index_t> compact_candidate;
            bool candidate_compacted = false;

            auto compute = [&](const auto &ground_truth) {
                hg_assert_same_shape(candidate, ground_truth);
                if (n > 0) {
                    const uint64_t max_ground_truth = label_max(ground_truth);
                    if (max_candidate < (uint64_t) n && max_ground_truth < (uint64_t) n &&
                        max_candidate + 1 <= (uint64_t) n / (max_ground_truth + 1)) {
                        // the matrix indexed by the labels has at most n elements: count with the labels, then
                        // remove the rows and the columns of the unused labels
                        array_2d<value_type> r({(size_t) max_candidate + 1, (size_t) max_ground_truth + 1}, 0);
                        const auto *cf = candidate.data();
                        const auto *gtf = ground_truth.data();
                        for (index_t i = 0; i < n; i++) {
                            r(cf[i], gtf[i])++;
                        }
                        if (remove_unused_labels) {
                            result.push_back(remove_empty_rows_and_columns(std::move(r)));
                        } else {
                            result.push_back(std::move(r));
                        }
                        return;
                    }
                }

                if (!candidate_compacted) {
                    compact_candidate = compact_labels(candidate);
                    candidate_compacted = true;
                }
                const auto &candidate_labels = compact_candidate.first;
                const auto compact_ground_truth = compact_labels(ground_truth);
                const auto &ground_truth_labels = compact_ground_truth.first;
                array_shape shape_result{compact_candidate.second, compact_ground_truth.second};
                result.emplace_back(shape_result, 0);
                auto &r = result.back();

                for (index_t i = 0; i < candidate_labels.size(); i++) {
                    r(candidate_labels(i), ground_truth_labels(i))++;
                }
            };

            if (hg::same_shape(candidate.shape(), ground_truths.shape())) {
                compute(ground_truths);
            } else {
                for (index_t i = 0; i < ground_truths.shape(0); i++) {
                    compute(ground_truths.row(i));
                }
            }

            return result;
        }
    }

    struct scorer_partition_BCE {
        template<typename T>
        static
        auto score(array_view<const T> xcard_intersection) {
            const partition_internal::card_intersection_matrix<T> ci(xcard_intersection);
            using value_type = typename partition_internal::card_intersection_matrix<T>::value_type;
            const auto total = ci.checked_total_row_sums();

            // sum of the row sums
            value_type sum = 0;
            for (index_t i = 0; i < ci.num_rows; i++) {
                value_type row_sum = 0;
                for (index_t j = 0; j < ci.num_cols; j++) {
                    const value_type c = ci(i, j);
                    // a cell with an empty intersection contributes 0 (its row or column sum may be 0)
                    if (c != 0) {
                        row_sum += partition_internal::bce_cell<value_type>(c, ci.col_sums[j], ci.row_sums[i]);
                    }
                }
                sum += row_sum;
            }
            double score = sum;

            return score / total;
        }
    };

    struct scorer_partition_DHamming {
        template<typename T>
        static
        auto score(array_view<const T> xcard_intersection) {
            const partition_internal::card_intersection_matrix<T> ci(xcard_intersection);
            using value_type = typename partition_internal::card_intersection_matrix<T>::value_type;
            const auto total = ci.checked_total_row_sums();

            value_type sum_max = 0;
            for (index_t i = 0; i < ci.num_rows; i++) {
                value_type row_max = std::numeric_limits<value_type>::lowest();
                for (index_t j = 0; j < ci.num_cols; j++) {
                    row_max = partition_internal::select_max(row_max, ci(i, j));
                }
                sum_max += row_max;
            }

            // result type of T / T (int for uint8_t); an integer quotient is 0 or 1
            using result_type = decltype(std::declval<T>() / std::declval<T>());
            return static_cast<result_type>(sum_max / total);
        }
    };

    struct scorer_partition_DCovering {
        template<typename T>
        static
        auto score(array_view<const T> xcard_intersection) {
            const partition_internal::card_intersection_matrix<T> ci(xcard_intersection);
            using value_type = typename partition_internal::card_intersection_matrix<T>::value_type;
            const auto total = ci.checked_total_row_sums();

            value_type sum = 0;
            for (index_t i = 0; i < ci.num_rows; i++) {
                value_type row_max = std::numeric_limits<value_type>::lowest();
                for (index_t j = 0; j < ci.num_cols; j++) {
                    const value_type c = ci(i, j);
                    // a cell with an empty intersection has a ratio of 0 (its union may be empty)
                    if (c == 0) {
                        row_max = partition_internal::select_max<value_type>(row_max, value_type(0));
                        continue;
                    }
                    row_max = partition_internal::select_max<value_type>(
                            row_max, partition_internal::covering_cell<value_type>(c, ci.col_sums[j], ci.row_sums[i]));
                }
                sum += row_max * ci.row_sums[i];
            }
            double score = sum;

            return score / total;
        }
    };

    namespace partition_internal {

        /**
         * Entry of a sparse row of a card intersection matrix: a (compact) ground-truth label and the number of
         * elements of the candidate region having this label. Sparse rows are sorted by increasing label and
         * contain only entries with count > 0.
         */
        struct label_count {
            index_t label;
            index_t count;
        };

        /**
         * Term of a candidate region in the BCE score, computed from its sparse row [b, e): the sum of the BCE
         * cell terms in row order. The score of a partition is the sum of the terms of its regions divided by
         * the number of elements.
         *
         * @param b first entry of the sparse row
         * @param e end of the sparse row
         * @param a area of the candidate region (sum of the counts of the row)
         * @param A area of each ground-truth region, indexed by label
         * @return the term of the region (0 if the row is empty)
         */
        inline double bce_row_term(const label_count *b, const label_count *e, double a, const double *A) {
            double sum = 0.0;
            for (; b != e; ++b) {
                sum += bce_cell<double>((double) b->count, A[b->label], a);
            }
            return sum;
        }

        /**
         * Term of a candidate region in the DHamming score, computed from its sparse row [b, e): the largest
         * count of the row. See bce_row_term.
         */
        inline double dhamming_row_term(const label_count *b, const label_count *e, double /* a */,
                                        const double * /* A */) {
            if (b == e) {
                return 0.0;
            }
            double row_max = (double) b->count;
            for (++b; b != e; ++b) {
                row_max = select_max<double>(row_max, (double) b->count);
            }
            return row_max;
        }

        /**
         * Term of a candidate region in the DCovering score, computed from its sparse row [b, e): the largest
         * covering ratio of the row times the area of the region. See bce_row_term.
         */
        inline double dcovering_row_term(const label_count *b, const label_count *e, double a, const double *A) {
            if (b == e) {
                return 0.0;
            }
            double row_max = covering_cell<double>((double) b->count, A[b->label], a);
            for (++b; b != e; ++b) {
                row_max = select_max<double>(row_max, covering_cell<double>((double) b->count, A[b->label], a));
            }
            return row_max * a;
        }

        /**
         * Term of a candidate region in the score of a partition scorer, computed from a sparse row (see
         * bce_row_term). The primary template has no member: scorers without a specialisation are evaluated on
         * dense card intersection matrices.
         */
        template<typename scorer_t>
        struct row_term {
        };

        template<>
        struct row_term<scorer_partition_BCE> {
            static double term(const label_count *b, const label_count *e, double a, const double *A) {
                return bce_row_term(b, e, a, A);
            }
        };

        template<>
        struct row_term<scorer_partition_DHamming> {
            static double term(const label_count *b, const label_count *e, double a, const double *A) {
                return dhamming_row_term(b, e, a, A);
            }
        };

        template<>
        struct row_term<scorer_partition_DCovering> {
            static double term(const label_count *b, const label_count *e, double a, const double *A) {
                return dcovering_row_term(b, e, a, A);
            }
        };

        template<typename scorer_t, typename = void>
        struct has_row_term_impl : std::false_type {
        };

        template<typename scorer_t>
        struct has_row_term_impl<scorer_t, std::void_t<decltype(&row_term<scorer_t>::term)>> : std::true_type {
        };

        /**
         * True if row_term is specialised for the scorer type (cv-qualifiers and references are ignored).
         */
        template<typename scorer_t>
        constexpr bool has_row_term = has_row_term_impl<std::decay_t<scorer_t>>::value;
    }

    template<typename T, typename scorer_t>
    auto assess_partition(const std::vector<T> &card_intersections, const scorer_t &scorer) {
        hg_assert(!card_intersections.empty(), "At least one ground-truth partition is required.");
        double score = 0;
        for (const auto &card_intersection: card_intersections) {
            score += scorer.score(card_intersection);
        }
        return score / card_intersections.size();
    }

    template<typename T1, typename T2, typename scorer_t>
    auto assess_partition(array_view<const T1> xcandidate,
                          array_view<const T2> xground_truths,
                          const scorer_t &scorer) {
        hg_assert(xcandidate.size() > 0, "The candidate partition must not be empty.");
        // empty rows and columns do not change the scores
        auto card_intersections = partition_internal::card_intersections<double>(xcandidate, xground_truths, false);
        return assess_partition(card_intersections, scorer);
    }

}
