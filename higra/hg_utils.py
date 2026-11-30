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
from operator import index as _shape_index


def is_iterable(obj):
    """
    Test if the given object is iterable

    :param obj: an object
    :return: True if obj is iterable, False otherwise
    """
    try:
        _ = iter(obj)
        return True
    except TypeError:
        return False


def extend_class(cls, method_name=None):
    """
    Decorator: add the decorated function to the specified class.
    If no name is specified the name of the function is used.

    :example:

    >>> class A:
    >>>    pass
    >>>
    >>> @extend_class(A, "shiny_method")
    >>> def hello(self, name):
    >>>     print("Hello", name)
    >>>
    >>> a = A()
    >>> a.shiny_method("foo")

    :param cls The class to extend
    :param method_name The name that the new method will take (If None, it will be determined from the decorated function)
    """

    def decorate(funct):
        tmp = method_name
        if tmp is None:
            if hasattr(funct, "__name__"):
                tmp = funct.__name__
            else:
                raise RuntimeError("Name attribute cannot be found in " + str(funct))
        setattr(cls, tmp, funct)
        return funct

    return decorate


def normalize_shape(shape):
    """
    This function ensure that the given shape will be easily convertible
    in a c++ callback (ie that it won't interfere badly in pybind11
    overload resolution algorithm)

    :example:

        >>> normalize_shape([4, 5])
        (4, 5)

    :param shape: an iterable of integers
    :return: the equivalent normalized shape
    """
    return tuple(int(i) for i in shape)


def _vertex_weights_shape_size(shape, graph):
    shape = tuple(_shape_index(i) for i in shape)
    num_elements = 1
    for i in shape:
        if i < 0:
            raise ValueError("Shape dimensions must be non-negative.")
        num_elements *= i
    if graph is not None and graph.num_vertices() != num_elements:
        raise ValueError("Graph vertex count " + str(graph.num_vertices()) +
                         " is not compatible with shape " + str(shape) +
                         " (" + str(num_elements) + " vertices).")
    return shape, num_elements


@hg.argument_helper(("graph", hg.CptGridGraph))
def linearize_vertex_weights(vertex_weights, graph=None, shape=None):
    """
    Linearize the given ndarray according to the given shape.

    The shape can be supplied without a graph. If omitted, it is inferred from
    ``graph`` when the graph satisfies :class:`~higra.CptGridGraph`.
    If no shape is available, the input array is returned unchanged.
    When both a graph and a shape are available, the graph's vertex count must
    equal the product of the shape dimensions.

    If ``shape`` is a prefix of ``vertex_weights.shape`` then the ``len(shape)`` first dimensions of ``vertex_weights`` are
    collapsed (linearized).

    Else if ``vertex_weights.shape[0]`` is equal to the product of the elements in ``shape`` then the input array is
    returned (array was already linearized).

    Else: an exception is raised.

    A matching spatial prefix takes precedence over a matching first axis.

    :Examples:

        >>> r = hg.linearize_vertex_weights(np.ones((4, 5)), shape=(4, 5))
        >>> r.shape
        (20,)

        >>> r = hg.linearize_vertex_weights(np.ones((4, 5, 10, 12)), shape=(4, 5))
        >>> r.shape
        (20, 10, 12)

        >>> r = hg.linearize_vertex_weights(np.ones((20,)), shape=(4, 5))
        >>> r.shape
        (20,)

        >>> r = hg.linearize_vertex_weights(np.ones((20, 4, 5, 2, 3)), shape=(4, 5))
        >>> r.shape
        (20, 4, 5, 2, 3)

    Raises:
        ValueError: if ``vertex_weights.shape`` and ``shape`` are incompatible,
            a shape dimension is negative, or the graph's vertex count differs
            from the product of the shape dimensions.
        TypeError: if ``shape`` is not a sequence of integers.

    :See:
        :func:`~higra.delinearize_vertex_weights`

    :param vertex_weights: an ndarray representing vertex weights on a square nd-grid
    :param graph: a graph (optional, Concept :class:`~higra.CptGridGraph`)
    :param shape: a sequence of non-negative integers (optional, deduced from Concept :class:`~higra.CptGridGraph`)
    :return: maybe reshaped vertex_weights
    """
    if shape is None:
        return vertex_weights

    shape, num_elements = _vertex_weights_shape_size(shape, graph)
    v_shape = vertex_weights.shape
    shape_prefix_of_v_shape = True
    if len(v_shape) >= len(shape):
        for i in range(len(shape)):
            if v_shape[i] != shape[i]:
                shape_prefix_of_v_shape = False
                break
    else:
        shape_prefix_of_v_shape = False

    if shape_prefix_of_v_shape:
        return vertex_weights.reshape([num_elements] + list(v_shape[len(shape):]))

    if v_shape and num_elements == v_shape[0]:
        return vertex_weights

    raise ValueError("Vertex weights shape " + str(v_shape) +
                     " is not compatible with graph shape " + str(shape) + ".")


@hg.argument_helper(("graph", hg.CptGridGraph))
def delinearize_vertex_weights(vertex_weights, graph=None, shape=None):
    """
    De-Linearize the given ndarray according to the given shape.

    The shape can be supplied without a graph. If omitted, it is inferred from
    ``graph`` when the graph satisfies :class:`~higra.CptGridGraph`.
    If no shape is available, the input array is returned unchanged.
    When both a graph and a shape are available, the graph's vertex count must
    equal the product of the shape dimensions.

    If ``shape`` is a prefix of ``vertex_weights.shape`` then the input array is returned.

    Else if ``vertex_weights.shape[0]`` is equal to the product of the elements in ``shape`` then the first dimension of
    ``vertex_weights`` is expanded (delinearized) into the sequence of dimensions given by ``shape``

    Else: an exception is raised.

    A matching spatial prefix takes precedence over a matching first axis.

    :Examples:

        >>> r = hg.delinearize_vertex_weights(np.ones((20,)), shape=(4, 5))
        >>> r.shape
        (4, 5)

        >>> r = hg.delinearize_vertex_weights(np.ones((20, 4, 5, 2, 3)), shape=(4, 5))
        >>> r.shape
        (4, 5, 4, 5, 2, 3)

        >>> r = hg.delinearize_vertex_weights(np.ones((4, 5)), shape=(4, 5))
        >>> r.shape
        (4, 5)

        >>> r = hg.delinearize_vertex_weights(np.ones((4, 5, 10, 12)), shape=(4, 5))
        >>> r.shape
        (4, 5, 10, 12)

    Raises:
        ValueError: if ``vertex_weights.shape`` and ``shape`` are incompatible,
            a shape dimension is negative, or the graph's vertex count differs
            from the product of the shape dimensions.
        TypeError: if ``shape`` is not a sequence of integers.

    :See:
        :func:`~higra.linearize_vertex_weights`

    :param vertex_weights: an ndarray representing vertex weights on a square nd-grid
    :param graph: a graph (optional, Concept :class:`~higra.CptGridGraph`)
    :param shape: a sequence of non-negative integers (optional, deduced from Concept :class:`~higra.CptGridGraph`)
    :return: maybe reshaped vertex_weights
    """
    if shape is None:
        return vertex_weights

    shape, num_elements = _vertex_weights_shape_size(shape, graph)
    v_shape = vertex_weights.shape

    if len(v_shape) >= len(shape):
        if np.array_equal(shape, v_shape[:len(shape)]):
            return vertex_weights

    if not v_shape or v_shape[0] != num_elements:
        raise ValueError("Vertex weights shape " + str(v_shape) +
                         " is not compatible with shape " + str(shape) +
                         " (" + str(num_elements) + " vertices).")

    return vertex_weights.reshape(list(shape) + list(v_shape[1:]))


def is_in_bijection(a, b):
    """
    Test if a bijection exists between the elements of :attr:`a` and the elements of :attr:`b`.

    Given two numpy arrays :attr:`a` and :attr:`b` returns ``True`` if

        - :attr:`a` and :attr:`b` have same size
        - there exists a bijective function :math:`f` such that, for all :math:`i`, :math:`a(i) = f(b(i))`

    Note that input arrays are flattened.

    :param a: an nd array
    :param b: an nd array
    :return: ``True`` if a bijection exists and ``False`` otherwise
    """
    aa = a.flatten()
    bb = b.flatten()

    if aa.size != bb.size:
        return False

    equiv1 = {}
    equiv2 = {}

    for i in range(aa.size):
        v1 = aa[i]
        v2 = bb[i]

        if v1 in equiv1:
            if equiv1[v1] != v2:
                return False
        else:
            equiv1[v1] = v2

        if v2 in equiv2:
            if equiv2[v2] != v1:
                return False
        else:
            equiv2[v2] = v1

    return True


def mean_angle_mod_pi(angles1, angles2):
    """
    Compute the element wise mean of two arrays of angles (radian) handling a modulo :math:`\pi` wrapping.

    eg: the modulo :math:`\pi` mean angle between 0 and 3.0 is roughly 3.07

    :param angles1: must be in :math:`[0; \pi]`
    :param angles2: must be in :math:`[0; \pi]`
    :return: average of angles1 and angles2 with correct wrapping in :math:`[0; \pi]`
    """
    min_angles = np.minimum(angles1, angles2)
    max_angles = np.maximum(angles1, angles2)
    differences = max_angles - min_angles

    # places where we should have wrapped
    problems = differences > np.pi / 2
    ok = np.logical_not(problems)

    # handle wrapping
    differences[problems] = (np.pi - differences[problems]) / 2 + max_angles[problems]
    differences[ok] = min_angles[ok] + differences[ok] / 2

    # modulo pi
    differences[differences > np.pi] -= np.pi
    return differences


def dtype_info(dtype):
    """
    Returns a ``numpy.iinfo`` object if given ``dtype`` is an integral type,
    and a ``numpy.finfo`` if given ``dtype`` is a float type.

    Raises:

        ValueError: if ``dtype`` is a more complex type.

    :param dtype: a numpy dtype
    :return: an info object on given ``dtype``
    """
    int_types = (np.uint8, np.int8, np.uint16, np.int16, np.uint32, np.int32, np.uint64, np.int64)
    float_types = (np.float32, np.float64)

    if dtype in int_types:
        return np.iinfo(dtype)
    elif dtype in float_types:
        return np.finfo(dtype)
    else:
        raise ValueError("Given dtype is not suported or invalid.")


__bool = 'bool'
__int8 = 'int8'
__int16 = 'int16'
__int32 = 'int32'
__int64 = 'int64'
__uint8 = 'uint8'
__uint16 = 'uint16'
__uint32 = 'uint32'
__uint64 = 'uint64'
__float32 = 'float32'
__float64 = 'float64'

__minimum_type_order = {
    __bool: {
        __bool: __bool,
        __int8: __int8,
        __uint8: __int16,
        __int16: __int16,
        __uint16: __int32,
        __int32: __int32,
        __uint32: __int64,
        __int64: __int64,
        __uint64: __int64,
        __float32: __float32,
        __float64: __float64
    },
    __int8: {
        __bool: __int8,
        __int8: __int8,
        __uint8: __int16,
        __int16: __int16,
        __uint16: __int32,
        __int32: __int32,
        __uint32: __int64,
        __int64: __int64,
        __uint64: __int64,
        __float32: __float32,
        __float64: __float64
    },
    __uint8: {
        __bool: __uint8,
        __int8: __int16,
        __uint8: __uint8,
        __int16: __int16,
        __uint16: __uint16,
        __int32: __int32,
        __uint32: __uint32,
        __int64: __int64,
        __uint64: __uint64,
        __float32: __float32,
        __float64: __float64
    },
    __int16: {
        __bool: __int16,
        __int8: __int16,
        __uint8: __int16,
        __int16: __int16,
        __uint16: __int32,
        __int32: __int32,
        __uint32: __int64,
        __int64: __int64,
        __uint64: __int64,
        __float32: __float32,
        __float64: __float64
    },
    __uint16: {
        __bool: __uint16,
        __int8: __int32,
        __uint8: __uint16,
        __int16: __int32,
        __uint16: __uint16,
        __int32: __int32,
        __uint32: __uint32,
        __int64: __int64,
        __uint64: __uint64,
        __float32: __float32,
        __float64: __float64
    },
    __int32: {
        __bool: __int32,
        __int8: __int32,
        __uint8: __int32,
        __int16: __int32,
        __uint16: __int32,
        __int32: __int32,
        __uint32: __int64,
        __int64: __int64,
        __uint64: __int64,
        __float32: __float32,
        __float64: __float64
    },
    __uint32: {
        __bool: __uint32,
        __int8: __int64,
        __uint8: __uint32,
        __int16: __int64,
        __uint16: __uint32,
        __int32: __int64,
        __uint32: __uint32,
        __int64: __int64,
        __uint64: __uint64,
        __float32: __float32,
        __float64: __float64
    },
    __int64: {
        __bool: __int64,
        __int8: __int64,
        __uint8: __int64,
        __int16: __int64,
        __uint16: __int64,
        __int32: __int64,
        __uint32: __int64,
        __int64: __int64,
        __uint64: __int64,
        __float32: __float32,
        __float64: __float64
    },
    __uint64: {
        __bool: __uint64,
        __int8: __int64,
        __uint8: __uint64,
        __int16: __int64,
        __uint16: __uint64,
        __int32: __int64,
        __uint32: __uint64,
        __int64: __int64,
        __uint64: __uint64,
        __float32: __float32,
        __float64: __float64
    },
    __float32: {
        __bool: __float32,
        __int8: __float32,
        __uint8: __float32,
        __int16: __float32,
        __uint16: __float32,
        __int32: __float32,
        __uint32: __float32,
        __int64: __float32,
        __uint64: __float32,
        __float32: __float32,
        __float64: __float64
    },
    __float64: {
        __bool: __float64,
        __int8: __float64,
        __uint8: __float64,
        __int16: __float64,
        __uint16: __float64,
        __int32: __float64,
        __uint32: __float64,
        __int64: __float64,
        __uint64: __float64,
        __float32: __float64,
        __float64: __float64
    },
}


def common_type(*arrays, safety_level='minimum'):
    """
    Find a common type to a list of numpy arrays.

    If safety level is equal to 'minimum', then the result type is the smallest that ensures that all values in all
    arrays can be represented exactly in the given type (except for `np.uint64` which is allowed to fit in a `np.int64`!)
    In this case the function also guaranties that the result type is integral if all the arrays have integral types.

    If safety level is equal to 'overflow', the result type ensures a to have a type suitable to contain the result of common
    operations involving the input arrays (additions, divisions...). This relies on ``numpy.common_type``: The return type will always
    be an inexact (i.e. floating point) scalar type, even if all the arrays are integer arrays. If one of the inputs is
    an integer array, the minimum precision type that is returned is a 64-bit floating point dtype.

    All input arrays except ``int64`` and ``uint64`` can be safely cast to the returned ``dtype`` without loss of information.

    :param arrays: a sequence of numpy arrays
    :param safety_level: either 'minimum' or 'overflow'
    :return: a numpy dtype
    """

    if safety_level == 'overflow':
        non_bool_arrays = [a for a in arrays if str(a.dtype) != __bool]
        if len(non_bool_arrays) == 0:
            return np.float32
        return np.common_type(*non_bool_arrays)

    if safety_level != 'minimum':
        raise ValueError('Unknown safety level: should be "minimum" or "overflow"')

    ctype = str(arrays[0].dtype)
    for i in range(1, len(arrays)):
        ctype = __minimum_type_order[ctype][str(arrays[i].dtype)]

    return np.dtype(ctype)


def cast_to_common_type(*arrays, safety_level='minimum'):
    """
    Find a common type to a list of numpy arrays, cast all arrays that need to be cast to this type and returns the
    list of arrays (with some of them casted).



    If safety level is equal to 'minimum', then the result type is the smallest that ensures that all values in all
    arrays can be represented exactly in the given type (except for `np.uint64` which is allowed to fit in a `np.int64`!)
    In this case the function also guaranties that the result type is integral if all the arrays have integral types.

    If safety level is equal to 'overflow', the result type ensures a to have a type suitable to contain the result of common
    operations involving the input arrays (additions, divisions...). This relies on `numpy.common_type`: The return type will always
    be an inexact (i.e. floating point) scalar type, even if all the arrays are integer arrays. If one of the inputs is
    an integer array, the minimum precision type that is returned is a 64-bit floating point dtype.

    All input arrays except int64 and uint64 can be safely cast to the returned dtype without loss of information.

    :See:
        :func:`~higra.common_type`

    :param arrays: a sequence of numpy arrays
    :param safety_level: either 'minimum' or 'overflow'
    :return: a list of arrays
    """

    ctype = common_type(*arrays, safety_level=safety_level)

    return [a if a.dtype == ctype else a.astype(ctype) for a in arrays]


def cast_to_dtype(array, dtype):
    """
    Cast the given numpy array to the given dtype and returns the result.
    If the input array dtype is already equal to the given dtype, the input array is returned.

    :param array: a numpy array
    :param dtype: a numpy dtype
    :return: a numpy array
    """
    if array.dtype != dtype:
        array = array.astype(dtype)
    return array


def _integral_labels(labels, name="labels"):
    """
    Check that an array-like of labels holds integer values and return it as a numpy array of integral type.

    Boolean and integer arrays are returned unchanged. Floating-point arrays are converted to int64 if all their
    values are integers in the int64 range: a ValueError is raised otherwise (non-integral, NaN, infinite or out of
    range values).
    Complex arrays raise a TypeError. Arrays of other types are returned unchanged.

    :param labels: array-like of labels
    :param name: name of the argument, used in error messages
    :return: a numpy array
    """
    labels = np.asarray(labels)
    kind = labels.dtype.kind
    if kind == 'c':
        raise TypeError(name + " must be integers, got an array of dtype " + str(labels.dtype) + ".")
    if kind == 'f':
        valid = np.isfinite(labels) & (labels == np.trunc(labels))
        if labels.dtype.itemsize > 2:  # float16 values cannot exceed the int64 range (and 2 ** 63 overflows it)
            valid &= (labels >= -2.0 ** 63) & (labels < 2.0 ** 63)
        if not np.all(valid):
            raise ValueError(name + " must be integers: the floating-point array of dtype " + str(labels.dtype) +
                             " contains non-integral, infinite, NaN or out of range values.")
        labels = labels.astype(np.int64)
    return labels


def get_include():
    """
    Return the path to higra include files.
    To be used for c++ extension writing.

    :return:
    """
    import os.path
    d = os.path.join(os.path.dirname(hg.__file__), 'include')

    if not os.path.exists(d):
        import warnings
        warnings.warn("Include directory does not seem to exist, get_include only works when "
                      "higra is installed with pip.")

    return d


def get_lib_include():
    """
    Return the path to higra lib include files.
    To be used for c++ extension writing.

    :return:
    """
    import os.path
    d = os.path.join(os.path.dirname(hg.__file__), 'lib', 'include')

    if not os.path.exists(d):
        import warnings
        warnings.warn("Include directory does not seem to exist, get_lib_include only works when higra "
                      "is installed with pip.")

    return d


def get_lib_cmake():
    """
    Return the path to higra lib cmake files.
    To be used for c++ extension writing.

    :return:
    """
    import os.path
    d = os.path.join(os.path.dirname(hg.__file__), 'lib', 'lib', 'cmake')

    if not os.path.exists(d):
        import warnings
        warnings.warn("Cmake lib directory does not seem to exist, get_lib_cmake only works when higra "
                      "is installed with pip.")

    return d


def has_method(obj, method_name):
    """
    Test if the given object has method member called :attr:`method_name`.

    :param obj: an object
    :param method_name: a string
    :return: ``True`` if ``object.method_name`` is a valid callable expression, ``False`` otherwise
    """
    return callable(getattr(obj, method_name, None))
