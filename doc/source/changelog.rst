Changelog
=========

Unreleased
----------

- Fix :func:`~higra.filter_non_relevant_node_from_tree`, :func:`~higra.filter_small_nodes_from_tree` and
  :func:`~higra.filter_weak_frontier_nodes_from_tree`, which modified the given ``altitudes`` array when the input
  tree is a binary hierarchy (:class:`~higra.CptBinaryHierarchy`).

- Fix :func:`~higra.component_tree_multivariate_tree_of_shapes_image2d` with ``padding`` set to ``"zero"`` or
  ``"mean"``, ``immersion=False`` and ``original_size=True``: the leaves of the returned tree did not correspond
  to the pixels of the input image.

- Fix :func:`~higra.component_tree_tree_of_shapes_image2d` and :func:`~higra.component_tree_tree_of_shapes_image3d`,
  which ignored the ``exterior_vertex`` argument and always used the vertex 0 as the exterior.

- The tree of shapes functions raise ``RuntimeError`` when ``exterior_vertex`` is negative or not smaller than the
  number of pixels of the padded/interpolated image, instead of reading and writing out of bounds.

- Fix the tree of shapes functions when the value of the exterior vertex is large: the altitude of the root could
  overflow (``int32`` and floating point images) or lose precision (``int64`` images).

- Fix the padding value of the tree of shapes functions with ``padding="mean"`` for 3d images whose first dimension
  is greater than 2 and whose last dimension is 1: the number of boundary voxels used to compute the mean was wrong.

- Fix the padding value of the tree of shapes functions with ``padding="mean"`` for integer images: the sum of the
  boundary pixels could overflow, and the mean of negative values was wrong. The sum is now computed with 64-bit
  integers for integer images with fewer than 64 bits per pixel; it may still overflow for 64-bit integer and
  floating point images with very large boundary values. The mean of integer images is truncated toward zero.

- :func:`~higra.component_tree_multivariate_tree_of_shapes_image2d` accepts images with a single channel: the result
  is the tree returned by :func:`~higra.component_tree_tree_of_shapes_image2d` for this channel. Such images
  previously raised an error.

- :func:`~higra.component_tree_tree_of_shapes_image` and :func:`~higra.component_tree_multivariate_tree_of_shapes_image2d`
  also raise ``RuntimeError`` for an empty image, and the multivariate function for an image without any channel.
  Empty images previously crashed (integer images with ``padding="mean"``), raised various errors, or returned a
  tree containing only padding pixels.

- :func:`~higra.accumulate_at` raises ``RuntimeError`` when an index is smaller than -1, instead of reading and
  writing out of bounds. Indices equal to -1 are still ignored.

- :func:`~higra.project_fine_to_coarse_labelisation` raises ``RuntimeError`` when a label is negative, or is not
  smaller than the number of regions given in ``num_regions_fine`` or ``num_regions_coarse``, instead of reading and
  writing out of bounds.

- Fix :attr:`Accumulators.mean <higra.Accumulators.mean>` in :func:`~higra.accumulate_parallel`,
  :func:`~higra.accumulate_sequential` and :func:`~higra.accumulate_and_add_sequential` (and the similar functions)
  on trees whose children were already computed, which is the case after many attribute functions, and in
  :func:`~higra.propagate_sequential_and_accumulate` and :func:`~higra.accumulate_on_contours`: the sum of the values
  of a node was divided by the number of values accumulated for this node and all the nodes processed before it.

- Fix :func:`~higra.accumulate_graph_edges` and :func:`~higra.accumulate_graph_vertices` with
  :attr:`Accumulators.mean <higra.Accumulators.mean>`, which returned the sum instead of the mean.

- Fix :attr:`Accumulators.mean <higra.Accumulators.mean>` with integer values when the number of values does not fit
  in their dtype (for example 256 values of dtype ``uint8``): the process crashed with a division by zero, or the mean
  was wrong. The mean of integer values is still computed in their dtype and truncated toward zero.

- :attr:`Accumulators.first <higra.Accumulators.first>` and :attr:`Accumulators.last <higra.Accumulators.last>` give
  0 for an empty list of values: leaves in :func:`~higra.accumulate_parallel`, rows of :func:`~higra.accumulate_at`
  that no index reaches, vertices without edges in the graph accumulators. These values were previously undefined.

- :attr:`Accumulators.argmin <higra.Accumulators.argmin>` and :attr:`Accumulators.argmax <higra.Accumulators.argmax>`
  give one ``int64`` position per result row, whatever the shape of the values. They previously returned positions
  in the dtype of the values, which could overflow (with ``uint8`` values, -1 became 255 and position 299 became
  43), and, for vectors, an array of the shape of a value in which only the first component was defined. They also
  returned -1 instead of 0 when every value was equal to the largest (``argmin``) or lowest (``argmax``) value of
  the dtype. The order used for vectors is now documented in :class:`~higra.Accumulators`.

- :attr:`Accumulators.counter <higra.Accumulators.counter>` gives ``int64`` counts in
  :func:`~higra.accumulate_parallel`, :func:`~higra.accumulate_at`, :func:`~higra.accumulate_graph_edges`,
  :func:`~higra.accumulate_graph_vertices` and :func:`~higra.accumulate_on_contours`. Counts were previously in the
  dtype of the values and could overflow. In the functions that accumulate their own results, the result keeps the
  dtype of the input values.

- :func:`~higra.accumulate_sequential`, :func:`~higra.accumulate_and_add_sequential`,
  :func:`~higra.accumulate_and_multiply_sequential`, :func:`~higra.accumulate_and_min_sequential`,
  :func:`~higra.accumulate_and_max_sequential` and :func:`~higra.propagate_sequential_and_accumulate` raise
  ``RuntimeError`` with ``argmin`` and ``argmax``: these functions accumulate their own results, which mixed
  positions with values.

- :func:`~higra.assess_fragmentation_horizontal_cut`, :func:`~higra.assess_fragmentation_optimal_cut` and
  :func:`~higra.make_assesser_fragmentation_optimal_cut` compute the region scores with memory linear in the size of
  the hierarchy and of the base graph, instead of memory proportional to the number of tree nodes times the number of
  ground-truth regions. The memory used by the optimal cut search of the last two functions still grows with
  ``max_regions``.
  Ground truths with many regions, such as one region per vertex, are supported; they previously raised
  ``MemoryError``. These functions are also faster with few ground-truth regions, especially
  :func:`~higra.assess_fragmentation_horizontal_cut`.

- Fix the BCE scores of :func:`~higra.assess_fragmentation_optimal_cut` and
  :func:`~higra.make_assesser_fragmentation_optimal_cut` for a hierarchy built on a region adjacency graph in which a
  region contains no vertex of the base graph: the score of this region was NaN, which could give wrong optimal
  cuts. Such a region now contributes 0, as with the other measures and with
  :func:`~higra.assess_fragmentation_horizontal_cut`.

- Fix :meth:`~higra.AssesserFragmentationOptimalCut.optimal_partition` with a number of regions larger than the
  maximum number of regions explored by the assesser (the smallest of ``max_regions`` and the number of leaves of the
  tree): it read invalid memory and could crash. It now raises ``RuntimeError``.

- Fix :func:`~higra.assess_fragmentation_horizontal_cut`, :func:`~higra.assess_fragmentation_optimal_cut` and
  :func:`~higra.make_assesser_fragmentation_optimal_cut` with an explicit ``vertex_map`` containing a value that is
  not a leaf index of the tree: the scores were wrong, or memory was corrupted. They now raise ``RuntimeError``.

- The label arguments of :func:`~higra.assess_partition`, :func:`~higra.assess_fragmentation_horizontal_cut`,
  :func:`~higra.assess_fragmentation_optimal_cut`, :func:`~higra.make_assesser_fragmentation_optimal_cut` and of the
  :class:`~higra.AssesserFragmentationOptimalCut` constructor are converted to ``int64``. Any integer dtype is accepted
  as before, including ``uint64`` labels larger than the largest ``int64`` value. Visible differences:

  - floating-point labels are accepted if all their values are integers, and are converted exactly; they were
    previously converted to ``int8``, which changed values outside of the ``int8`` range and truncated non-integral
    values. Non-integral, infinite or NaN values raise ``ValueError``, and complex labels raise ``TypeError``;
  - :func:`~higra.assess_fragmentation_horizontal_cut` accepts Python lists of labels.

- Fix floating-point labels given to :func:`~higra.make_region_adjacency_graph_from_labelisation`,
  :func:`~higra.labelisation_2_graph_cut`, :func:`~higra.align_hierarchies` and
  :func:`~higra.project_fine_to_coarse_labelisation`: they were converted to ``int8``, so that distinct labels
  outside of the ``int8`` range could be merged. They are now accepted if all their values are integers, and are
  converted exactly; other values raise ``ValueError``, and complex labels raise ``TypeError``. Floating-point markers
  given to :func:`~higra.binary_labelisation_from_markers` follow the documented rule: every non-zero value belongs to
  the marker (values such as 0.5 or 256 were previously ignored).

- Fix ``HierarchyAligner.from_labelisation`` and the array versions of :meth:`~higra.EmbeddingGrid2d.contains`,
  :meth:`~higra.EmbeddingGrid2d.lin2grid` and :meth:`~higra.EmbeddingGrid2d.grid2lin` (and the same methods of the
  other grid embeddings) with arrays of a type without a dedicated overload, such as floating-point arrays, or
  unsigned arrays for the embeddings: they were converted to ``int8``, which changed values outside of the ``int8``
  range. They are now converted to ``int64``.

- :func:`~higra.assess_fragmentation_horizontal_cut` keeps the values of the altitudes: ``float16`` and
  ``longdouble`` altitudes and Python lists of floats were previously truncated to integers, which usually gave a
  single cut. Complex altitudes raise ``TypeError``.

- :func:`~higra.assess_partition` and :func:`~higra.dendrogram_purity` use memory proportional to the number of
  distinct labels instead of the largest label value. Labels do not need to be contiguous in these functions and in
  the fragmentation curve functions (:func:`~higra.assess_fragmentation_horizontal_cut`,
  :func:`~higra.assess_fragmentation_optimal_cut` and :func:`~higra.make_assesser_fragmentation_optimal_cut`):
  large label values, such as node indices, previously raised ``MemoryError``.

- These five functions raise an error when a label is negative: ``RuntimeError``, or ``ValueError`` for
  :func:`~higra.dendrogram_purity`. Negative labels previously caused out of bounds accesses; in
  :func:`~higra.dendrogram_purity`, the label -1 was counted as the largest label, which gave a wrong score.

- C++ API:

  - ``hg::card_intersections`` moves to the namespace ``hg::partition_internal``. The rows and columns of its
    matrices correspond to the distinct labels of the candidate and of the ground truth, in increasing order:
    labels that do not appear no longer give empty rows or columns.
  - Copies of the lowest common ancestor solvers ``hg::lca_sparse_table`` and ``hg::lca_sparse_table_block`` no
    longer depend on the original object, which they previously read after it was destroyed.
  - ``hg::rag_back_project_weights`` throws an exception for weights of dimension 0, or when a map value is neither
    -1 nor a valid index of the weights, instead of reading out of bounds.
  - ``hg::attribute_children_pair_sum_product`` with integer node weights and a floating point result type computes
    the products in the result type, so that they no longer overflow.
  - The accumulating functions allocate their results with ``hg::accumulator_output_value_t<accumulator_t, T>``,
    which is ``hg::index_t`` for ``hg::accumulator_counter``, ``hg::accumulator_argmin`` and
    ``hg::accumulator_argmax`` and ``T`` otherwise. ``make_accumulator`` of ``hg::accumulator_argmin`` and
    ``hg::accumulator_argmax`` takes the value type and the number of components of the accumulated values
    (``make_accumulator<vectorial, value_t>(storage, row_size)``).
  - In builds where ``NDEBUG`` is not defined, the children functions of ``hg::tree`` (``children``,
    ``num_children``, ``child``, ``degree``, ``adjacent_vertices``...) throw an exception when the children relation
    has not been computed with ``compute_children``, and ``child(i, v)`` throws when ``i`` is not a valid child
    index of ``v``.

- Higra requires Python 3.10 or newer and NumPy 2.0 or newer. The package metadata now declares the Python
  requirement, so pip refuses to install Higra on older Python versions.

- The parallel stable sort used when Higra is built with TBB is now part of ``higra/sorting.hpp``. The bundled
  ``tbb-ssort`` headers are no longer installed: C++ extensions that included ``tbb-ssort/parallel_stable_sort.h``
  should call ``hg::stable_sort`` instead.

- Remove automatic result caching: attribute functions recompute on every call,
  including after input or output mutation. ``auto_cache`` and its state/clear
  APIs remain warning-emitting no-ops until the next release. Former implicit
  caching keywords are accepted but ignored with ``FutureWarning`` for one release.
  Keep results explicitly when reuse is needed; recompute them after input changes.

- Upgrade bundled pybind11 to 3.1.0; C++ extensions must be rebuilt
  against the installed wheel's exported headers.

- Replace the xtensor library by Higra's own array type. Python results are unchanged, except for the following
  points:

  - Arrays with any memory layout (slices with a step, reversed or transposed arrays...) are accepted by
    every function. The following functions, and the functions built on them, previously raised an error for
    non-contiguous arrays: :func:`~higra.accumulate_parallel`, :func:`~higra.accumulate_sequential`,
    :func:`~higra.accumulate_and_add_sequential`, :func:`~higra.accumulate_and_multiply_sequential`,
    :func:`~higra.accumulate_and_min_sequential`, :func:`~higra.accumulate_and_max_sequential`,
    :func:`~higra.propagate_parallel`, :func:`~higra.propagate_sequential`,
    :func:`~higra.propagate_sequential_and_accumulate`, :func:`~higra.accumulate_at`,
    :func:`~higra.accumulate_graph_edges`, :func:`~higra.accumulate_graph_vertices`,
    :func:`~higra.accumulate_on_contours`, :func:`~higra.weight_graph`,
    :func:`~higra.make_region_adjacency_graph_from_labelisation`,
    :func:`~higra.make_region_adjacency_graph_from_graph_cut`, :func:`~higra.rag_back_project_vertex_weights`
    and :func:`~higra.rag_back_project_edge_weights` (and, for example, :func:`~higra.reconstruct_leaf_data`
    and :func:`~higra.rag_accumulate_on_vertices`). These functions also accept empty arrays and arrays with a
    dimension of size 0, for which they previously raised the same error.
  - Arrays with more than 8 dimensions are not supported: they raise ``ValueError``.
  - The tree accumulators and propagators listed above, :func:`~higra.attribute_area`,
    :func:`~higra.attribute_volume`, :func:`~higra.attribute_depth` and :func:`~higra.reconstruct_leaf_data`
    return empty arrays for a tree without any vertex, instead of raising an error (or crashing, for
    :func:`~higra.attribute_depth`).
  - Invalid inputs raise ``RuntimeError`` instead of giving a wrong result, another error or a crash, for
    example: an image of shape ``(height, width, 1)`` in :func:`~higra.connected_alternating_sequential_filter`;
    an :class:`~higra.EmbeddingGrid2d` created from a shape array that is not one-dimensional; a list of
    coordinates whose length differs from the dimension of the grid in the ``grid2lin`` and ``contains``
    methods of the grid embeddings; an attribute function of :func:`~higra.watershed_hierarchy_by_attribute`
    that does not return one value per node; a graph without any vertex in :func:`~higra.bpt_canonical`,
    :func:`~higra.quasi_flat_zone_hierarchy`, :func:`~higra.watershed_hierarchy_by_area` and
    :func:`~higra.minimum_spanning_tree`; a labelisation of signed integers that is empty, or whose labels are
    all below -1, in :func:`~higra.project_fine_to_coarse_labelisation`.
  - Node altitudes of shape ``(n, 1)`` in :func:`~higra.assess_fragmentation_horizontal_cut`, and edge weights
    of shape ``(m, 1)`` in :func:`~higra.binary_partition_tree_average_linkage` and
    :func:`~higra.binary_partition_tree_complete_linkage`, give the same results as one-dimensional arrays
    (previously wrong results).
  - :func:`~higra.sort` raises ``ValueError`` for a read-only array, instead of sorting it in place despite the
    read-only flag, and ``TypeError`` for an unsupported input (an array of another dtype or byte order, a
    list...), instead of leaving it unchanged.
  - Fix :func:`~higra.save_tree`, which wrote wrong values for non-contiguous attribute arrays.
  - :func:`~higra.accumulate_at` with vectorial weights returns an empty array, instead of crashing, when there
    are no indices or when all indices are -1.
  - Altitudes computed by :func:`~higra.binary_partition_tree_exponential_linkage` may differ in the last digits.
  - Many functions are faster (for example :func:`~higra.weight_graph` on vectorial weights, :func:`~higra.dendrogram_purity`,
    the partition and fragmentation assessment functions, and :func:`~higra.component_tree_tree_of_shapes_image2d`
    with TBB).

- C++ API and extensions (breaking changes):

  - The bundled libraries xtensor, xtl, xsimd and xtensor-python are removed. Arrays are ``hg::array<T>``:
    owning, C-contiguous arrays with value semantics and a number of dimensions defined at run time.
    ``array_1d`` ... ``array_nd`` remain as other names of ``hg::array``. Non-owning access goes through
    ``hg::array_view<const T>`` and ``hg::array_view<T>``. There are no expression templates and no arithmetic
    operators on arrays: use the functions of namespace ``hg`` (``map``, ``sum``, ``take``...), see :ref:`arrays`.
  - Array parameters of type ``const xt::xexpression<E>&`` become ``array_view<const T>``, and mutable ones
    ``array_view<T>``, where ``T`` is the element type. Explicit template arguments must name the element type
    instead of the container type. Lazy expressions and xtensor views must be replaced by arrays or by
    ``array_view`` sub-views (``row``, ``slice``, ``reshaped``, ``flat``).
  - Extensions include ``higra/python/py_array.hpp`` to exchange arrays with NumPy, and take
    ``array_view<const T>``, ``array_view<T>`` or ``array<T>`` parameters instead of ``xt::pyarray`` and
    ``xt::pytensor``; ``xt::import_numpy()`` is not needed (see :ref:`extensions`).
  - ``hg::point`` is a plain fixed-size struct, without xtensor expressions or scalar arithmetic.
  - ``undirected_graph::sources()`` and ``targets()`` return ``hg::strided_span<const index_t>``;
    ``tree::sources()`` returns an ``array<index_t>`` and ``tree::targets()`` an ``array_view<const index_t>``;
    ``tree`` is constructed from an ``array_view<const T>`` or an ``array<index_t>&&``.
  - Other signature changes: ``rag_back_project_weights``, ``rag_accumulate``,
    ``assess_fragmentation_horizontal_cut``, ``assesser_fragmentation_optimal_cut`` and ``ComponentTreeCasf``
    take ``array_view`` parameters; ``accumulate_at`` takes its indices as an ``array_view<const TI>`` of any
    integer type ``TI``; ``oriented_watershed`` and ``mean_pb_hierarchy`` have separate overloads
    with and without edge orientations; ``save_pink_graph`` requires its vertex and edge value arrays.
  - ``details::light_axis_view<vectorial, T>`` takes the element type ``T`` (``const``-qualified for a
    read-only view) instead of the container type, and is created from arrays and views only.
  - The header ``higra/assessment/py_dendrogram_purity.hpp`` (a duplicate of ``dendrogram_purity.hpp``) is
    removed, as are the macro ``HG_ADAPT_STRUCT_ARRAY`` and the functions ``xt::adapt_struct_array``,
    ``xt::all(bool)`` and ``xt::any(bool)`` of ``higra/utils.hpp``.
  - New constants ``hg::pi`` and ``hg::pi_2``.
  - Functions on trees without any vertex return empty arrays (accumulators, propagators, ``attribute_area``,
    ``attribute_volume``, ``attribute_depth``), and ``leaves_to_root_iterator`` and ``root_to_leaves_iterator``
    return empty ranges. On a tree with a single node, these two iterators return an empty range when both the
    leaves and the root are excluded, instead of an invalid vertex.
  - ``grid2lin`` and ``contains`` of the grid embeddings throw ``std::runtime_error`` when given a
    ``std::vector`` or an initializer list whose size differs from the dimension of the grid.
  - ``watershed_hierarchy_by_attribute`` throws ``std::runtime_error`` when the attribute function does not
    return a one-dimensional array with one value per node.
  - ``fragmentation_curve::optimal_score()`` returns NaN when a score of the curve is NaN.

- Fix :func:`~higra.bipartite_graph_matching`: the result could contain fewer edges than a maximum cardinality
  matching, notably on large graphs or when every weight was zero or negative, and the process could crash for some
  weights (all zero, :math:`2^{31}`, :math:`2^{32}`, or very large values). Weight ranges too large for the size of
  the graph raise ``ValueError``, and floating point weights emit a ``RuntimeWarning`` when they are truncated to
  integers. Weights can be given as a list. Only the range of integer weights is limited, not their magnitude:
  unsigned integer weights of :math:`2^{63}` or more, which were converted to negative values and gave a wrong
  matching or a ``ValueError``, and lists of Python integers that do not fit in 64 bits, which raised
  ``OverflowError`` or were converted to floating point values, are handled exactly. Floating point weights outside
  the range of ``int64`` after truncation raise ``ValueError`` instead of giving a wrong matching.

- Fix :func:`~higra.match_pixels_image_2d`, which crashed when every matchable pair of pixels was at distance 0 (for
  example, images smaller than about 94 × 94 pixels with the default ``max_distance``). The cost of leaving pixels
  unmatched is now derived from ``max_distance`` instead of the largest distance between matchable pixels. As a
  result, the returned pairs may differ when several matchings are equally good, and in some configurations the
  number of matched pixels may differ.

- Build: NumPy is no longer needed to compile Higra or its extensions, only to run them. The CMake option
  ``USE_SIMD`` has no effect anymore and is deprecated. With multi-configuration generators (Visual Studio,
  Xcode, Ninja Multi-Config), traces (``HG_ENABLE_TRACE``) are enabled in every configuration except Release,
  as with single-configuration generators, instead of never. Array checks (``HG_ARRAY_CHECKS``, see
  :ref:`arrays`) follow the same rule.

- :func:`~higra.simplify_tree`, :func:`~higra.canonize_hierarchy`, :func:`~higra.quasi_flat_zone_hierarchy`,
  :func:`~higra.filter_non_relevant_node_from_tree` and the watershed hierarchies
  (:func:`~higra.watershed_hierarchy_by_area`, :func:`~higra.watershed_hierarchy_by_dynamics`...) accept a tree with a
  single node or a graph with a single vertex, for which they raised an error.

- The tree accumulators (:func:`~higra.accumulate_parallel`, :func:`~higra.accumulate_sequential`,
  :func:`~higra.accumulate_and_add_sequential`...) do not crash on a tree with a single node, and
  :func:`~higra.accumulate_and_add_sequential`, :func:`~higra.accumulate_and_multiply_sequential`,
  :func:`~higra.accumulate_and_min_sequential` and :func:`~higra.accumulate_and_max_sequential` give its
  leaf value to the root of such a tree. The result previously depended on whether the children of the tree
  had been computed.

- :func:`~higra.component_tree_max_tree` and :func:`~higra.component_tree_min_tree` raise ``RuntimeError``
  for a graph without any vertex, instead of crashing. :func:`~higra.component_tree_tree_of_shapes_image2d` and
  :func:`~higra.component_tree_tree_of_shapes_image3d` raise ``RuntimeError`` with an explicit message for an
  empty image.

- :func:`~higra.tree_fusion_depth_map` does not crash when every tree has a single node, and raises
  ``RuntimeError`` when the trees do not have the same number of leaves or have no leaf, for which it read outside
  its arrays.

- :func:`~higra.make_assesser_fragmentation_optimal_cut` and :func:`~higra.assess_fragmentation_optimal_cut`
  raise ``RuntimeError`` when ``max_regions`` is 0, for which the optimal number of regions and score were
  undefined. In C++, ``fragmentation_curve::optimal_number_of_regions()`` returns 0 for an empty curve, for
  example the one given by ``assess_fragmentation_horizontal_cut`` with ``max_regions`` equal to 0.

- :func:`~higra.assess_partition` returns the correct score when the labels of a partition are not
  contiguous (it returned NaN), and raises ``RuntimeError`` for empty partitions or an empty set of ground-truth
  partitions (it returned NaN). In C++, the partition scorers
  (``scorer_partition_BCE``, ``scorer_partition_DHamming`` and ``scorer_partition_DCovering``) accept
  intersection matrices with an empty row or column (a floating-point exception for integer matrices) and throw
  ``std::runtime_error`` for a matrix whose sum is 0 and for an empty vector of matrices.

- :func:`~higra.tree_fusion_depth_map` accepts the trees as separate arguments, as documented, in addition to a
  single sequence of trees. Separate arguments previously raised ``TypeError``.

- Add :func:`~higra.get_num_threads`. In Python, the environment variable ``HG_NUM_THREADS`` sets the maximum number
  of threads when Higra is imported. In C++, ``hg::set_num_threads`` and ``hg::get_num_threads`` are available in
  ``higra/parallel.hpp``; ``set_num_threads`` throws for a negative value.

- The benchmark executables read the maximum number of threads from ``HG_NUM_THREADS`` instead of ``TBB_NUM_THREADS``.

- C++ API: the numbers of vertices, edges, leaves and children, and the degrees of graphs and trees are signed
  ``index_t`` values instead of ``size_t`` (``num_vertices``, ``num_edges``, ``num_leaves``, ``num_children``,
  ``degree``, ``in_degree``, ``out_degree``, and the ``vertices_size_type``, ``edges_size_type`` and
  ``degree_size_type`` types of the graph and tree classes). The array versions of ``degree``, ``in_degree``,
  ``out_degree`` and ``num_children`` return arrays of ``index_t``. ``undirected_graph`` and ``add_vertices`` take
  the number of vertices as an ``index_t`` and throw ``std::runtime_error`` for a negative value. Code that stores
  these values in ``size_t`` variables may get new compiler warnings.

- The array versions of :meth:`~higra.UndirectedGraph.degree`, :meth:`~higra.UndirectedGraph.in_degree`,
  :meth:`~higra.UndirectedGraph.out_degree` (and the same methods of the other graph classes) and
  :meth:`~higra.Tree.num_children` return ``int64`` arrays instead of ``uint64`` arrays, like vertex indices.
  Arithmetic between these results and other integer arrays no longer gives floating point arrays.

- The iterators returned by the graph and tree methods (``vertices``, ``edges``, ``out_edges``, ``in_edges``,
  ``adjacent_vertices``, and :meth:`~higra.Tree.leaves`, :meth:`~higra.Tree.leaves_to_root_iterator` and
  :meth:`~higra.Tree.root_to_leaves_iterator`) keep their graph alive. Iterating on a graph that was no longer
  referenced elsewhere, for example ``hg.get_4_adjacency_implicit_graph(shape).adjacent_vertices(v)``, could
  previously return wrong values or crash.

- Fix lifetime errors in the contour classes returned by :func:`~higra.fit_contour_2d`: iterators, polyline
  contours and contour segments now keep the object they come from alive. Expressions such as ``contour[0][0]`` or
  ``list(contour[0])`` could previously return wrong values or crash.

- Indexing a :class:`~higra.Contour2d` returns the polyline contour stored in the contour instead of a copy:
  modifying it, for example with ``subdivide``, modifies the contour. In C++, ``contour_2d::operator[]`` returns a
  reference.

- Indexing a :class:`~higra.Contour2d`, :class:`~higra.PolylineContour2d` or :class:`~higra.ContourSegment2d`
  accepts negative indices, which count from the end, and raises ``IndexError`` for an index out of range instead
  of reading out of bounds.

- Fix the minimum spanning tree attached to the binary hierarchies returned by the watershed hierarchy functions
  (:func:`~higra.watershed_hierarchy_by_area`, :func:`~higra.watershed_hierarchy_by_volume`,
  :func:`~higra.watershed_hierarchy_by_dynamics`, :func:`~higra.watershed_hierarchy_by_number_of_parents`,
  :func:`~higra.watershed_hierarchy_by_attribute` and :func:`~higra.watershed_hierarchy_by_minima_ordering`) with
  ``canonize_tree=False``: the ``mst_edge_map`` and ``mst`` of the tree contained wrong edges of the input graph as
  soon as the graph was not a path. :func:`~higra.filter_small_nodes_from_tree`,
  :func:`~higra.filter_weak_frontier_nodes_from_tree` and :func:`~higra.filter_non_relevant_node_from_tree` could
  raise ``RuntimeError: Input graph must be connected`` on such hierarchies. In C++, the ``mst_edge_map`` returned
  by ``watershed_hierarchy_by_attribute``, ``watershed_hierarchy_by_minima_ordering`` and the functions based on
  them now contains edge indices of the input graph.

0.6.13
------

- Add support for Python 3.14 and remove Python 3.9 `#292 <https://github.com/higra/Higra/pull/292>`_
- Add wheels for Mac ARM  `#292 <https://github.com/higra/Higra/pull/292>`_
- Add option to change the reference node in  :func:`~higra.attribute_height`  `#289 <https://github.com/higra/Higra/pull/289>`_
- Add new example in the doc:  `*Attribute Maps - Component Tree Attribute as Image* <https://github.com/higra/Higra-Notebooks/blob/master/Component%20Tree%20Attribute%20as%20Image.ipynb>`_

0.6.12
------

- Add support for Python 3.13 and remove Python 3.8 `#283 <https://github.com/higra/Higra/pull/283>`_
- Add functions  :func:`~higra.component_tree_tree_of_shapes_image` and :func:`~higra.component_tree_tree_of_shapes_image3d` for 3D tree of shapes `#280 <https://github.com/higra/Higra/pull/280>`_
- Add utility functions  :func:`~higra.get_6_adjacency_graph` and :func:`~higra.get_6_adjacency_implicit_graph` for 3D regular graphs `#280 <https://github.com/higra/Higra/pull/280>`_

0.6.10
------

- Add support for Numpy 2.0 `#278 <https://github.com/higra/Higra/pull/278>`_
- Improve performance of function :func:`~higra.attribute_extrema` `#273 <https://github.com/higra/Higra/pull/273>`_

0.6.8
-----

- Add support for Python 3.12 and remove Python 3.7 `#272 <https://github.com/higra/Higra/pull/272>`_
- Fix bug with empty graphs in function :func:`~higra.bipartite_graph_matching` for minimum cost matching in bipartite graphs `#270 <https://github.com/higra/Higra/pull/270>`_
- Fix bug in function :func:`~higra.ultrametric_open` `#268 <https://github.com/higra/Higra/pull/268>`_

0.6.7
-----

- Add function :func:`~higra.is_bipartite_graph` `#265 <https://github.com/higra/Higra/pull/265>`_
- Add function :func:`~higra.bipartite_graph_matching` for minimum cost matching in bipartite graphs `#265 <https://github.com/higra/Higra/pull/265>`_
- Add function :func:`~higra.match_pixels_image_2d` to compute the optimal matching between the pixels/contours of 2 images `#265 <https://github.com/higra/Higra/pull/265>`_
- Add "similarity" mode in Dasgupta quality measure  :func:`~higra.dasgupta_cost` `#264 <https://github.com/higra/Higra/pull/264>`_
- Add :func:`~higra.Tree.to_undirected_graph` to the tree class `#263 <https://github.com/higra/Higra/pull/263>`_
- Add option to use a preexisting graph in :func:`~higra.graph_4_adjacency_2_khalimsky` `#262 <https://github.com/higra/Higra/pull/262>`_


0.6.6
-----

- Add support for Python 3.11  `#261 <https://github.com/higra/Higra/pull/261>`_
- Improve `notebooks section <https://higra.readthedocs.io/en/stable/notebooks.html>`_ of the doc and add new notebooks on 3D mesh processing:
  `*Watershed on a mesh with IGL* <https://github.com/higra/Higra-Notebooks/blob/master/Watershed_on_a_Mesh_IGL.ipynb>`_
  and
  `*Watershed on a mesh with Trimesh* <https://github.com/higra/Higra-Notebooks/blob/master/Watershed_on_a_Mesh_Trimesh.ipynb>`_
  `#258 <https://github.com/higra/Higra/pull/258>`_
- Fix unwanted behavior in :func:`~higra.reconstruct_leaf_data` `#254 <https://github.com/higra/Higra/pull/254>`_
- Fix crash when creating an empty tree in Python `#252 <https://github.com/higra/Higra/pull/252>`_

0.6.5
-----

- Add support for Python 3.10, remove support of Python 3.6  `#243 <https://github.com/higra/Higra/pull/243>`_
- Add an optional condition to the tree propagate and accumulate function  see documentation
  :ref:`tree conditional propagate and accumulate` :func:`~higra.propagate_sequential_and_accumulate`
  `#241 <https://github.com/higra/Higra/pull/241>`_

0.6.4
-----

- Add function to compute the line graph of a graph :func:`~higra.line_graph`
  `#239 <https://github.com/higra/Higra/pull/239>`_
- Add function to extract a subtree from a tree :func:`~higra.Tree.sub_tree`
  `#238 <https://github.com/higra/Higra/pull/238>`_
- Add new fast lowest common ancestor algorithm  :func:`~higra.Tree.lowest_common_ancestor_preprocess` with :math:`O(n)`
  time preprocessing and average :math:`O(1)` time query (based on sparse table with blocks). The expected speedup
  is comprised between 1.2 and 1.8 compared to the previous method  (parse table without block which is still available).
  `#237 <https://github.com/higra/Higra/pull/237>`_
- Add options to set a global thread number limit :func:`~higra.set_num_threads`
  `#234 <https://github.com/higra/Higra/pull/234>`_

0.6.2
-----

- Add support for Python 3.9, remove support of Python 3.5  `#233 <https://github.com/higra/Higra/pull/233>`_

0.6.1
-----

Breaking changes
****************

- C++ only: the children relation of trees is not computed automatically anymore, a call to the member function
  ``compute_children`` is required before accessing to any children information of a tree,
  see documentation :ref:`tree children`  `#228 <https://github.com/higra/Higra/pull/228>`_


Other changes
*************
- Function :func:`~higra.bpt_canonical` can now process a graph given as a edge list (arrays of source and target vertices)
  `#230 <https://github.com/higra/Higra/pull/230>`_
- Add functions :func:`~higra.UndirectedGraph.sources` and :func:`~higra.UndirectedGraph.targets` to
  the classes :class:`~higra.UndirectedGraph` and :class:`~higra.Tree` which will returns views whenever possible
  `#230 <https://github.com/higra/Higra/pull/230>`_
- Add options for memory pre-allocation in :class:`~higra.UndirectedGraph` constructor
  `#232 <https://github.com/higra/Higra/pull/232>`_
- Improve performance of regular grid graphs `#231 <https://github.com/higra/Higra/pull/231>`_
- Improve memory usage of marginal accumulators `#228 <https://github.com/higra/Higra/pull/228>`_
- Remove the need of the  children relation anymore of trees in several functions
  `#228 <https://github.com/higra/Higra/pull/228>`_
- Bugfix: Regular grid graph will now always fulfils the :class:`~higra.CptGridGraph` concept
  `#229 <https://github.com/higra/Higra/pull/229>`_

0.6.0
-----

Breaking changes
****************

- The functions :func:`~higra.filter_non_relevant_node_from_tree`, :func:`~higra.filter_small_nodes_from_tree`, and
  :func:`~higra.filter_weak_frontier_nodes_from_tree` now return canonized tree by default (old behaviour is obtained with
  the argument ``canonize_tree=False``) `#221 <https://github.com/higra/Higra/pull/221>`_
- C++ only: the function ``bpt_canonical`` does not compute an explicit representation of the minimum spanning tree.
  The mst can still be reconstructed with the field ``mst_edge_map`` in the result using the new function ``subgraph_spanning``
  `f50ebc8 <https://github.com/higra/Higra/commit/f50ebc86b516ef00d23472cafb201f9bba72f58b>`_
- C++ only: fields of the class ``regular_graph`` are now private with public const accessors
  `#211 <https://github.com/higra/Higra/pull/211>`_

Other changes
*************

- Major Python classes (Trees, graphs, ...) are now pickable `#212 <https://github.com/higra/Higra/pull/212>`_ and
  `#214 <https://github.com/higra/Higra/pull/214>`_
- Python classes now support dynamic attributes and higra attributes are now stored directly in the objects dictionaries
  with a direct access as class members. `#209 <https://github.com/higra/Higra/pull/209>`_ and `#210 <https://github.com/higra/Higra/pull/210>`_
- Function :func:`~higra.bpt_canonical` now supports: construction of the tree based on an arbitrary given ordering,
  avoid the explicit computation of the minimum spanning tree, multidimentional edge weights (with lexicographic sorting).
  The documentation has also been improved. `#222 <https://github.com/higra/Higra/pull/222>`_
- Fast lowest ancestor computation is now better integrated to the :class:`~higra.Tree` class.
  Calling :func:`~higra.Tree.lowest_common_ancestor_preprocess()` will now make any call to :func:`~higra.Tree.lowest_common_ancestor`
  to use the pre-processing `#216 <https://github.com/higra/Higra/pull/216>`_
- Add parallel sorting functions :func:`~higra.sort` and :func:`~higra.arg_sort` (also support lexicographic ordering).
  `#219 <https://github.com/higra/Higra/pull/219>`_
- Add function :func:`~higra.subgraph` to extract the subgraph induced by a set of edges from an undirected graph
  `4cfa9ac <https://github.com/higra/Higra/commit/4cfa9ac5f04859f8f0322d881addf07292179720>`_
- Functions for watershed hierarchies in Python can now return the non canonized tree (option ``canonize_tree=False``)
  `#220 <https://github.com/higra/Higra/pull/220>`_
- Function :func:`~higra.canonize_hierarchy` can now return the ``node_map`` which associates any node of the canonized tree to
  a node of the original tree.   `5701d29 <https://github.com/higra/Higra/commit/5701d29e60934aef72a2cf15532b2b6d72c4b52e>`_
- Fix bug in :func:`~higra.filter_small_nodes_from_tree` when the base graph is a region adjacency graph
  `#215 <https://github.com/higra/Higra/pull/215>`_

0.5.3
-----

- Fix bug in :func:`~higra.watershed_hierarchy_by_attribute`: on some conditions a large minima could be split in two
  or more regions.
  `#205 <https://github.com/higra/Higra/pull/205>`_

0.5.2
-----

- Add function :func:`~higra.tree_monotonic_regression`: perform regression on a tree with an increasingness constraint
  `#198 <https://github.com/higra/Higra/pull/198>`_
- Add attribute :func:`~higra.attribute_moment_of_inertia`: first Hu moment on hierarchies constructed on 2d pixel graphs.
  `#197 <https://github.com/higra/Higra/pull/197>`_
- Add attribute :func:`~higra.attribute_topological_height`: number of edges on the longest path from a node to the leaf.
  `#194 <https://github.com/higra/Higra/pull/194>`_
- Improve support for regular graphs: add functions :func:`~higra.RegularGraph2d.as_explicit_graph`
  (convert an implicit graph to an explicit graph), :func:`~higra.mask_2_neighbours` (create an neighbour list from
  an adjacency mask), :func:`~higra.get_nd_regular_graph` and :func:`~higra.get_nd_regular_implicit_graph` (create
  a regular implicit or explicit regular graph)
  `#204 <https://github.com/higra/Higra/pull/204>`_
- Improve conversions functions between adjacency matrices and undirected graphs: improve functions
  :func:`~higra.adjacency_matrix_2_undirected_graph` and :func:`~higra.undirected_graph_2_adjacency_matrix`
  (support for *Scipy* sparse matrix), and :func:`~higra.make_graph_from_points` (add symmetrization strategies).
  `#201 <https://github.com/higra/Higra/pull/201>`_
- Improve documentation of :func:`~higra.binary_partition_tree`, fix typos in :ref:`tree`, add section :ref:`troubleshooting`.
  `#199 <https://github.com/higra/Higra/pull/199>`_ `#196 <https://github.com/higra/Higra/pull/196>`_
- Add altitudes increasingness assertions in several functions
  `#193 <https://github.com/higra/Higra/pull/193>`_
- Fix incorrect overload resolution in :func:`~higra.RegularGraph2d.as_explicit_graph` when seeds are not of
  type ``np.int64``
  `#203 <https://github.com/higra/Higra/pull/203>`_
- Fix incorrect number of regions computation in fragmentation curves when ground-truth labels are not contiguous
  :ref:`fragmentation_curve`
  `#200 <https://github.com/higra/Higra/pull/200>`_
- Fix :func:`~higra.delinearize_vertex_weights` not supporting `Numpy` arrays as shapes.
  `#188 <https://github.com/higra/Higra/pull/188>`_
- Fix :func:`~higra.save_tree` incorrectly failing with no tree attributes.
  `#181 <https://github.com/higra/Higra/pull/181>`_



0.5.1
-----

- Decrease ABI compatibility of linux wheels to 8 (G++ 4.9)
  `#177 <https://github.com/higra/Higra/pull/177>`_

0.5.0
-----

Breaking change
***************

- Removed overload of function :func:`~higra.weight_graph` taking a custom weighting function.
  An equivalent, and much efficient, behavior can be achieved be applying a vectorized
  function on the edge list (see :func:`~higra.UndirectedGraph.edge_list`)
  `5914574 <https://github.com/higra/Higra/commit/5914574e825258a3d0bb7fddd108ec59e6a65919>`_
- Removed support for Python 3.4
  `#174 <https://github.com/higra/Higra/pull/174>`_

Other changes
*************

- Add support for Python 3.8
  `#174 <https://github.com/higra/Higra/pull/174>`_
- Fix and add more efficient implementation of seeded watershed labelisation :func:`~higra.labelisation_seeded_watershed`
  `#173 <https://github.com/higra/Higra/pull/173>`_
- Parallelize several algorithms with Intel TBB (parallel sort, hierarchy construction, fast LCA, graph weighting)
  `#168 <https://github.com/higra/Higra/pull/168>`_ `#169 <https://github.com/higra/Higra/pull/169>`_
- Add support for Intel Threading Building Blocks (TBB), see usage in :ref:`installation_instruction`
  `#168 <https://github.com/higra/Higra/pull/168>`_ `#175 <https://github.com/higra/Higra/pull/175>`_
- Update third party libs
  `#170 <https://github.com/higra/Higra/pull/170>`_
- Fix agglomerative clustering when the input graph has duplicated edges :ref:`binary_partition_tree`
  `#167 <https://github.com/higra/Higra/pull/167>`_
- Fix missing overloads for unsigned types in :func:`~higra.weight_graph`
  `#166 <https://github.com/higra/Higra/pull/166>`_
- Fix a bug in hierarchical watershed when leaves had non zero values :ref:`watershed_hierarchy`
  `#165 <https://github.com/higra/Higra/pull/165>`_

0.4.5
-----

- Add new notebook: `*Visualizing hierarchical image segmentations* <https://github.com/higra/Higra-Notebooks/blob/master/Visualizing%20hierarchical%20image%20segmentations.ipynb>`_
  `#159 <https://github.com/higra/Higra/pull/159>`_
- Add hierarchical cost function :func:`~higra.tree_sampling_divergence`
  `#158 <https://github.com/higra/Higra/pull/158>`_
- Add attribute :func:`~higra.attribute_tree_sampling_probability`
  `9faf740 <https://github.com/higra/Higra/commit/9faf7408b878962c5146df7f19533cd2c843702a>`_
- Add attribute :func:`~higra.attribute_children_pair_sum_product`
  `0c6c958 <https://github.com/higra/Higra/commit/0c6c95860293d65776058a9f449d819e725d0fee>`_
- Improvements in documentation
  `#157 <https://github.com/higra/Higra/pull/157>`_
- Add hierarchy algorithm :func:`~higra.component_tree_multivariate_tree_of_shapes_image2d`
  `#156 <https://github.com/higra/Higra/pull/156>`_
- Fix return policy in :func:`~higra.Tree.parents()`, now returns a non writable reference
  `e3eb5aa <https://github.com/higra/Higra/commit/e3eb5aa902e81e2d6ce38b54d2e41171256035d6>`_
- Add option to deactivate immersion in tree of shapes
  `9efb6b6 <https://github.com/higra/Higra/commit/9efb6b670beb7f42a28f05bdd3c9ead1062180b9>`_
- Add algorithm :func:`~higra.tree_fusion_depth_map`
  `11e4f53 <https://github.com/higra/Higra/commit/11e4f530f07778247f04833b0e90d607aef228ac>`_

0.4.4
-----

- Fix *codecov* incorrectly including third party libs
  `#152 <https://github.com/higra/Higra/pull/152>`_
- Add hierarchical cost :func:`~higra.dasgupta_cost`
  `#151 <https://github.com/higra/Higra/pull/151>`_
- Add new attribute :func:`~higra.attribute_child_number`
  `#149 <https://github.com/higra/Higra/pull/149>`_
- Fix bug in :func:`~higra.simplify_tree`
  `#148 <https://github.com/higra/Higra/pull/148>`_ and `#150 <https://github.com/higra/Higra/pull/150>`_
- Add *argmin* and *argmax* accumulators
  `#146 <https://github.com/higra/Higra/pull/146>`_
- Add new notebooks: *PRL article illustrations* and *Astromical object detection with the Max-Tree*
  `#145 <https://github.com/higra/Higra/pull/145>`_ and `#155 <https://github.com/higra/Higra/pull/155>`_
- Documentation improvements
  `#143 <https://github.com/higra/Higra/pull/143>`_, `#153 <https://github.com/higra/Higra/pull/153>`_,
  `#154 <https://github.com/higra/Higra/pull/154>`_
- Update third party libs
  `#141 <https://github.com/higra/Higra/pull/141>`_


0.4.2
-----

Breaking change
***************

- Rename function `attribute_mean_weights` into :func:`~higra.attribute_mean_vertex_weights`
  `#136 <https://github.com/higra/Higra/pull/136>`_


Other changes
*************

- Add SoftwareX illustrations notebook
  `#140 <https://github.com/higra/Higra/pull/140>`_
- Replace specialized C++ bindings for hierarchical watershed by a generic calls to :func:`~higra.watershed_hierarchy_by_attribute`
  `#139 <https://github.com/higra/Higra/pull/139>`_
- Fix inconsistency between Python and C++ definitions of :func:`~higra.attribute_volume`
  `#138 <https://github.com/higra/Higra/pull/138>`_
- Separate code and documentation on graph and tree attributes
  `#137 <https://github.com/higra/Higra/pull/137>`_
- Fix bug in  :func:`~higra.attribute_mean_vertex_weights`
  `#136 <https://github.com/higra/Higra/pull/136>`_

0.4.1
-----

- Add function :func:`~higra.accumulate_on_contours`.
  `#134 <https://github.com/higra/Higra/pull/134>`_
- Better handling of null perimeter in :func:`~higra.attribute_contour_strength`.
  `#133 <https://github.com/higra/Higra/pull/133>`_
- Add links to :ref:`notebooks` in the documentation.
  `#132 <https://github.com/higra/Higra/pull/132>`_
- Fix bug in :func:`~higra.common_type` support for `bool` type was missing.
  `#131 <https://github.com/higra/Higra/pull/131>`_
- Fix bug in :func:`~higra.attribute_contour_length` with tree of shapes when interpolated are removed.
  `#129 <https://github.com/higra/Higra/pull/129>`_


0.4.0
-----

Breaking change
***************

- Refactor attributes related to perimeter: there is now a single homogeneous function
  :func:`~higra.attribute_contour_length` that replaces `attribute_perimeter_length`,
  `attribute_perimeter_length_component_tree`, and `attribute_perimeter_length_partition_tree`
  `#121 <https://github.com/higra/Higra/pull/121>`_ and `#124 <https://github.com/higra/Higra/pull/124>`_
- Add decorator :func:`~higra.auto_cache` for auto-caching of function results which replaces the
  decorator `data_provider`.
  `#122 <https://github.com/higra/Higra/pull/122>`_ and `#127 <https://github.com/higra/Higra/pull/127>`_

Other changes
*************

- Add a Cookiecutter project for c++ higra extension development `Higra-cppextension-cookiecutter <https://github.com/higra/Higra-cppextension-cookiecutter>`_
- Add more documentation for installation and compiling
  `#123 <https://github.com/higra/Higra/pull/123>`_
- Fix bug with integer data in  :func:`~higra.attribute_gaussian_region_weights_model`
  `#126 <https://github.com/higra/Higra/pull/126>`_
- Fix bug in graph associated to the :func:`~higra.component_tree_tree_of_shapes_image2d`
  `#120 <https://github.com/higra/Higra/pull/120>`_
- Improve algorithm for :func:`~higra.attribute_extrema`
  `#119 <https://github.com/higra/Higra/pull/119>`_
- Moved repository to `higra` Github organization
  `#118 <https://github.com/higra/Higra/pull/118>`_



0.3.8
-----

- Add attributes: :func:`~higra.attribute_height`, :func:`~higra.attribute_extrema`,
  :func:`~higra.attribute_extinction_value`, and :func:`~higra.attribute_dynamics`
  `#110 <https://github.com/PerretB/Higra/pull/110>`_
- Fix tree category propagation
  `#109 <https://github.com/PerretB/Higra/pull/109>`_

0.3.7
-----

- Hardening: add range checks in various Python bindings
  `#107 <https://github.com/PerretB/Higra/pull/107>`_
- Bundle ``Higra`` and third party libraries into pip wheel for easy C++ extension development:
  :func:`~higra.get_include`, :func:`~higra.get_lib_include`, :func:`~higra.get_lib_cmake`
  `#106 <https://github.com/PerretB/Higra/pull/106>`_
- Make ``deleted_nodes`` parameter of :func:`~higra.reconstruct_leaf_data` optional
  `#105 <https://github.com/PerretB/Higra/pull/105>`_


0.3.6
-----

- Add ``plot_graph`` and :func:`~higra.plot_partition_tree`
  `#104 <https://github.com/PerretB/Higra/pull/104>`_
- Add :func:`~higra.make_graph_from_points`
  `#104 <https://github.com/PerretB/Higra/pull/104>`_
- Add :func:`~higra.print_partition_tree`
  `#103 <https://github.com/PerretB/Higra/pull/103>`_
- Add :func:`~higra.tree_2_binary_tree`
  `#101 <https://github.com/PerretB/Higra/pull/101>`_
- Add :func:`~higra.Tree.num_children` overload that returns the number of children of every non leaf nodes
  `#101 <https://github.com/PerretB/Higra/pull/101>`_


0.3.5
-----

Breaking change
***************

- Rename ``quasi_flat_zones_hierarchy`` to :func:`~higra.quasi_flat_zone_hierarchy`
  `<https://github.com/PerretB/Higra/commit/8aa95694fc7b8b59fd61ffe264943586e935a686>`_

Other changes
*************

- Add ``exponential-linkage`` for agglomerative clustering :func:`~higra.binary_partition_tree_exponential_linkage`
  `<https://github.com/PerretB/Higra/commit/a523d8cc484576907e356113dde23adf832eb13b>`_
- Add :func:`~higra.canonize_hierarchy`
  `<https://github.com/PerretB/Higra/commit/9a2c8d9e103fc3444f733e0c5a83b2bd775fdea8>`_

0.3.4
-----

- Add :func:`~higra.filter_non_relevant_node_from_tree`, :func:`~higra.filter_small_nodes_from_tree`,
  and :func:`~higra.filter_weak_frontier_nodes_from_tree`
  `<https://github.com/PerretB/Higra/commit/521f2416b9b649ace76168728c6d5c06edfde8c6>`_
- Add :func:`~higra.labelisation_horizontal_cut_from_num_regions`
  `<https://github.com/PerretB/Higra/commit/cb9cc0d6ebeaa97f76c60ae1b879f2bfb777c01b>`_
- Add ``at_least`` and ``at_most`` parameters for :func:`~higra.HorizontalCutExplorer.horizontal_cut_from_num_regions`
  `<https://github.com/PerretB/Higra/commit/7b5d00422562840de93df9fcef247b27a2d7365d>`_
- Optimize Horizontal cut explorer construction
  `<https://github.com/PerretB/Higra/commit/68128b9f0201360888d7409dad397ceba23b100d>`_
- Add :func:`~higra.Tree.child` overload that returns the i-th child of every non leaf nodes
  `<https://github.com/PerretB/Higra/commit/6d47a21e942debfdebb633d6e7b7de88238c30ba>`_

0.3.3
-----

- Add :func:`~higra.accumulate_at`
  `<https://github.com/PerretB/Higra/commit/4dadfad522aa6f8d59fa185507a0941c6fc0d0b0>`_
- Add ``altitude_correction`` parameter to Ward linkage :func:`~higra.binary_partition_tree_ward_linkage`
  `<https://github.com/PerretB/Higra/commit/196386fe7e96aa9c8d97dd269b40ca022bb5dfbb>`_
- Make ``edge_weights`` parameter of :func:`~higra.undirected_graph_2_adjacency_matrix` optional
  `<https://github.com/PerretB/Higra/commit/ca195a9d26ef7eaeb24afc7df5db9b90ba8e5ee7>`_

0.3.2
-----

- Add :func:`~higra.dendrogram_purity`
  `<https://github.com/PerretB/Higra/commit/fb84d6fbc908d2bc1971cf6fc840f3da8c23c5bb>`_
- Add :func:`~higra.random_binary_partition_tree`
  `<https://github.com/PerretB/Higra/commit/46ff1e54d65b658c8d90682761fd77606b764e3c>`_
- Fix altitudes increasingness in Ward linkage :func:`~higra.binary_partition_tree_ward_linkage`
  `<https://github.com/PerretB/Higra/commit/82ba29f940a85c328df76bf9642cfc85f0b94dc7>`_

0.3.1
-----

- Code cleanup
  `#95 <https://github.com/PerretB/Higra/pull/95>`_
- Add Ward linkage :func:`~higra.binary_partition_tree_ward_linkage`
  `#94 <https://github.com/PerretB/Higra/pull/94>`_
- Add :func:`~higra.make_lca_fast` for fast lca result caching
  `#93 <https://github.com/PerretB/Higra/pull/93>`_

0.3.0
-----

Breaking change
***************

- Refactor Python concepts
  `#88 <https://github.com/PerretB/Higra/pull/88>`_


Other changes
*************

- Fix bug with :func:`~higra.saliency` working on rags
  `#92 <https://github.com/PerretB/Higra/pull/92>`_
- Fix bug in wheels generation (test result were ignored)
  `#90 <https://github.com/PerretB/Higra/pull/90>`_
- Fix bug in :func:`~higra.linearize_vertex_weights`
  `#89 <https://github.com/PerretB/Higra/pull/89>`_
- Update ``xtensor``
  `#86 <https://github.com/PerretB/Higra/pull/86>`_
- Add :func:`~higra.Tree.lowest_common_ancestor`
  `#85 <https://github.com/PerretB/Higra/pull/85>`_
- Add ``attribute_perimeter_length_component_tree``
  `#84 <https://github.com/PerretB/Higra/pull/84>`_
- Add Tree of shapes :func:`~higra.component_tree_tree_of_shapes_image2d`
  `#82 <https://github.com/PerretB/Higra/pull/82>`_




