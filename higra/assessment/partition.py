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
from ..hg_utils import _integral_labels


def _labels_as_int64(labels, name="labels"):
    """
    Convert a labelisation to an int64 numpy array with the same shape.

    Unsigned labels larger than the largest int64 value are replaced by consecutive labels that preserve their
    order, which represents the same partition(s). Other labels are cast to int64. Floating-point labels must hold
    integer values (ValueError otherwise) and complex labels raise a TypeError.

    :param labels: array-like of labels
    :param name: name of the argument, used in error messages
    :return: a numpy array of dtype int64
    """
    labels = _integral_labels(labels, name)
    if labels.dtype.kind == 'u' and labels.size > 0 and labels.max() > np.iinfo(np.int64).max:
        # labels outside of the int64 range: relabel them with consecutive labels, preserving their order
        _, inverse = np.unique(labels, return_inverse=True)
        labels = inverse.reshape(labels.shape)
    return hg.cast_to_dtype(labels, np.int64)


def assess_partition(candidate, ground_truth, partition_measure):
    """
    Assess a given candidate partition with a ground-truth segmentation and an evaluation measure
    (see enumeration :class:`~higra.PartitionMeasure`).

    The candidate and ground-truth partitions must be given as labelisations with non-negative integer labels;
    the labels do not need to be contiguous. A floating-point array is accepted if all its values are integers: a
    :class:`ValueError` is raised otherwise.

    Several ground-truth partitions can be given by stacking them along the first axis of :attr:`ground_truth`:
    the result is then the mean of the scores of the candidate with respect to each ground truth.

    :param candidate: labelisation of the candidate partition
    :param ground_truth: labelisation of the ground-truth partition, with the same shape as :attr:`candidate`, or
        a stack of such labelisations
    :param partition_measure: evaluation measure to use (see enumeration :class:`~higra.PartitionMeasure`)
    :return: the score of the candidate partition (a float)
    """
    candidate = _labels_as_int64(candidate, "candidate")
    ground_truth = _labels_as_int64(ground_truth, "ground_truth")
    return hg.cpp._assess_partition(candidate, ground_truth, partition_measure)
