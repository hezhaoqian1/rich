from fractions import Fraction
from math import ceil
from typing import Protocol, Sequence, cast


class Edge(Protocol):
    """Any object that defines an edge (such as Layout)."""

    size: int | None = None
    ratio: int = 1
    minimum_size: int = 1


def ratio_resolve(total: int, edges: Sequence[Edge]) -> list[int]:
    """Divide total space to satisfy size, ratio, and minimum_size, constraints.

    The returned list of integers should add up to total in most cases, unless it is
    impossible to satisfy all the constraints. For instance, if there are two edges
    with a minimum size of 20 each and `total` is 30 then the returned list will be
    greater than total. In practice, this would mean that a Layout object would
    clip the rows that would overflow the screen height.

    Args:
        total (int): Total number of characters.
        edges (list[Edge]): Edges within total space.

    Returns:
        list[int]: Number of characters for each edge.
    """
    # Size of edge or None for yet to be determined
    sizes = [None if edge.size is None else max(0, edge.size) for edge in edges]

    _Fraction = Fraction

    # While any edges haven't been calculated
    while None in sizes:
        # Get flexible edges and index to map these back on to sizes list
        flexible_edges = [
            (index, edge)
            for index, (size, edge) in enumerate(zip(sizes, edges))
            if size is None
        ]
        # Remaining space in total
        remaining = total - sum(size or 0 for size in sizes)
        if remaining <= 0:
            # No room for flexible edges
            return [
                (max(0, edge.minimum_size) if size is None else size)
                for size, edge in zip(sizes, edges)
            ]
        # Calculate number of characters in a ratio portion
        total_ratio = sum(max(0, edge.ratio) for _, edge in flexible_edges)
        if total_ratio <= 0:
            return [
                (max(0, edge.minimum_size) if size is None else size)
                for size, edge in zip(sizes, edges)
            ]
        portion = _Fraction(remaining, total_ratio)

        # If any edges will be less than their minimum, replace size with the minimum
        for index, edge in flexible_edges:
            minimum_size = max(0, edge.minimum_size)
            if portion * max(0, edge.ratio) <= minimum_size:
                sizes[index] = minimum_size
                # New fixed size will invalidate calculations, so we need to repeat the process
                break
        else:
            # Distribute flexible space and compensate for rounding error
            # Since edge sizes can only be integers we need to add the remainder
            # to the following line
            remainder = _Fraction(0)
            for index, edge in flexible_edges:
                size, remainder = divmod(portion * edge.ratio + remainder, 1)
                sizes[index] = size
            break
    # Sizes now contains integers only
    return cast(list[int], sizes)


def ratio_reduce(
    total: int, ratios: list[int], maximums: list[int], values: list[int]
) -> list[int]:
    """Divide an integer total in to parts based on ratios.

    Args:
        total (int): The total to divide.
        ratios (list[int]): A list of integer ratios.
        maximums (list[int]): List of maximums values for each slot.
        values (list[int]): List of values

    Returns:
        list[int]: A list of integers guaranteed to sum to total.
    """
    ratios = [ratio if _max else 0 for ratio, _max in zip(ratios, maximums)]
    total_ratio = sum(ratios)
    if not total_ratio:
        return values[:]
    total_remaining = total
    result: list[int] = []
    append = result.append
    for ratio, maximum, value in zip(ratios, maximums, values):
        if ratio and total_ratio > 0:
            distributed = min(maximum, round(ratio * total_remaining / total_ratio))
            append(value - distributed)
            total_remaining -= distributed
            total_ratio -= ratio
        else:
            append(value)
    return result


def ratio_distribute(
    total: int, ratios: list[int], minimums: list[int] | None = None
) -> list[int]:
    """Distribute an integer total in to parts based on ratios.

    Args:
        total (int): The total to divide.
        ratios (list[int]): A list of integer ratios.
        minimums (list[int]): List of minimum values for each slot.

    Returns:
        list[int]: A list of integers guaranteed to sum to total.
    """
    if minimums:
        ratios = [ratio if _min else 0 for ratio, _min in zip(ratios, minimums)]
    total_ratio = sum(ratios)
    assert total_ratio > 0, "Sum of ratios must be > 0"

    if minimums is not None:
        result = minimums[: len(ratios)]
        min_sum = sum(result)
        if not result or min_sum == total:
            return result
        if min_sum < total:
            active = [index for index, ratio in enumerate(ratios) if ratio > 0]
            remaining = total - sum(
                minimum for ratio, minimum in zip(ratios, result) if ratio <= 0
            )
            active_ratio = sum(ratios[index] for index in active)
            while active:
                unlocked: list[int] = []
                for index in active:
                    if ratios[index] * remaining <= result[index] * active_ratio:
                        remaining -= result[index]
                        active_ratio -= ratios[index]
                    else:
                        unlocked.append(index)
                if len(unlocked) == len(active):
                    break
                active = unlocked
            remaining_min = sum(result[index] for index in active)
            for index in active:
                ratio, minimum = ratios[index], result[index]
                remaining_min -= minimum
                raw = -(-(ratio * remaining) // active_ratio)
                distributed = max(minimum, min(raw, remaining - remaining_min))
                result[index] = distributed
                active_ratio -= ratio
                remaining -= distributed
            return result

    total_remaining = total
    distributed_total: list[int] = []
    append = distributed_total.append
    _minimums = [0] * len(ratios) if minimums is None else minimums
    for ratio, minimum in zip(ratios, _minimums):
        if total_ratio > 0:
            distributed = max(minimum, ceil(ratio * total_remaining / total_ratio))
        else:
            distributed = max(minimum, total_remaining)
        append(distributed)
        total_ratio -= ratio
        total_remaining -= distributed
    return distributed_total


if __name__ == "__main__":
    from dataclasses import dataclass

    @dataclass
    class E:
        size: int | None = None
        ratio: int = 1
        minimum_size: int = 1

    resolved = ratio_resolve(110, [E(None, 1, 1), E(None, 1, 1), E(None, 1, 1)])
    print(sum(resolved))
