# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

from collections.abc import Sequence

import pytest

from dynamo.frontend.token_id_prefix import TokenIdPrefix

pytestmark = [
    pytest.mark.unit,
    pytest.mark.gpu_0,
    pytest.mark.pre_merge,
]


def test_empty_prefix():
    prefix = TokenIdPrefix()
    assert isinstance(prefix, Sequence)
    assert len(prefix) == 0
    assert not prefix
    assert list(prefix) == []
    assert list(reversed(prefix)) == []
    assert 0 not in prefix
    assert prefix == []
    assert prefix == TokenIdPrefix()
    assert prefix.count(0) == 0
    assert repr(prefix) == "[]"
    with pytest.raises(IndexError):
        _ = prefix[0]
    with pytest.raises(IndexError):
        _ = prefix[-1]
    with pytest.raises(ValueError):
        prefix.index(0)


def test_extend_preserves_previous_view_and_membership():
    p0 = TokenIdPrefix()
    p1 = p0.extend([10])
    p2 = p1.extend([20, 30])
    p3 = p2.extend([10, 40])
    p4 = p3.extend([])

    assert p4 is p3

    assert list(p0) == []
    assert list(p1) == [10]
    assert list(p2) == [10, 20, 30]
    assert list(p3) == [10, 20, 30, 10, 40]

    # Tokens appearing only in later chunks must not be reported in earlier views.
    assert 10 not in p0
    assert 10 in p1
    assert 20 not in p1
    assert 30 not in p1
    assert 20 in p2
    assert 30 in p2
    assert 40 not in p2
    assert 40 in p3

    # Duplicate token keeps its earliest index, so earlier views still see it.
    assert p1.index(10) == 0
    assert p3.index(10) == 0
    assert p3.index(10, 1) == 3
    assert p2.count(10) == 1
    assert p3.count(10) == 2
    assert p2.count(40) == 0
    assert p3.count(40) == 1

    # Negative indexing on older snapshots must be relative to the view length.
    assert p1[-1] == 10
    assert p2[-1] == 30
    assert p2[-2] == 20
    assert p3[-1] == 40
    with pytest.raises(IndexError):
        _ = p2[3]
    with pytest.raises(IndexError):
        _ = p2[-4]

    assert list(reversed(p2)) == [30, 20, 10]
    assert p2 == [10, 20, 30]
    assert p2 != [10, 20, 30, 10, 40]
    assert p2 == TokenIdPrefix([10, 20, 30])
    assert repr(p2) == "[10, 20, 30]"


def test_clear_empty_view_with_shared_backing():
    empty = TokenIdPrefix()
    assert empty.cleared() is empty

    active = empty.extend([10])
    cleared = empty.cleared()
    assert cleared._tokens == []
    assert cleared._first_index == {}
    assert cleared._counts == {}
    assert list(active) == [10]


def test_unhashable_and_numeric_membership():
    prefix = TokenIdPrefix([1, 2, 3])
    assert [1] not in prefix
    assert {} not in prefix
    assert 1.0 in prefix
    assert True in prefix
    assert prefix.count([1]) == 0
    with pytest.raises(ValueError):
        prefix.index([1])


def test_slice_matches_list_exhaustively_on_non_tip_snapshot():
    # Extend past the snapshot so _length < len(_tokens) while testing every slice.
    base = [10, 20, 30, 40, 50]
    snap = TokenIdPrefix(base)
    _tip = snap.extend([60, 70, 80])

    bounds = [None, -7, -6, -5, -4, -3, -2, -1, 0, 1, 2, 3, 4, 5, 6, 7]
    steps = [None, -3, -2, -1, 1, 2, 3]
    for start in bounds:
        for stop in bounds:
            for step in steps:
                s = slice(start, stop, step)
                assert snap[s] == base[s], f"mismatch on slice {s}"


def test_index_bounds_match_list_on_non_tip_snapshot():
    base = [5, 6, 5, 7]
    snap = TokenIdPrefix(base)
    _tip = snap.extend([8, 5])

    assert snap.index(5) == 0
    assert snap.index(5, 1) == 2
    assert snap.index(5, -2) == 2
    assert snap.index(7, 0, 4) == 3
    with pytest.raises(ValueError):
        snap.index(8)
    with pytest.raises(ValueError):
        snap.index(5, 3)
    with pytest.raises(ValueError):
        snap.index(7, 0, 3)
    with pytest.raises(ValueError):
        snap.index(7, 0, -1)


def test_extend_on_non_tip_snapshot_forks_safely():
    p1 = TokenIdPrefix([1, 2])
    branch_a = p1.extend([3, 4])
    branch_b = p1.extend([5, 6])

    assert list(p1) == [1, 2]
    assert list(branch_a) == [1, 2, 3, 4]
    assert list(branch_b) == [1, 2, 5, 6]
    assert 3 in branch_a and 3 not in branch_b and 3 not in p1
    assert 5 in branch_b and 5 not in branch_a and 5 not in p1


def test_extend_shares_backing_structures_across_tip_extensions():
    p0 = TokenIdPrefix()
    p1 = p0.extend([100])
    p2 = p1.extend([101])
    p3 = p2.extend([102, 100])

    assert p0._tokens is p1._tokens is p2._tokens is p3._tokens
    assert p0._first_index is p1._first_index is p2._first_index is p3._first_index
    assert p0._counts is p1._counts is p2._counts is p3._counts

    assert 100 not in p0
    assert 100 in p1 and 101 not in p1
    assert 101 in p2 and 102 not in p2
    assert p2.count(100) == 1
    assert p3.count(100) == 2


def test_count_matches_list_on_tip_and_non_tip_snapshots():
    start_id = 100
    end_id = 101
    # Build several snapshots so both the short-tail (previous_token_ids) and
    # short-prefix (early snapshot) branches in count() are exercised.
    s0 = TokenIdPrefix([start_id, 1, 2, end_id])
    s1 = s0.extend([3, start_id, 4, 5, 6, 7, 8, 9, end_id])
    s2 = s1.extend([start_id])
    s3 = s2.extend([10, end_id])

    snapshots = [
        (s0, [start_id, 1, 2, end_id]),
        (s1, [start_id, 1, 2, end_id, 3, start_id, 4, 5, 6, 7, 8, 9, end_id]),
        (s2, [start_id, 1, 2, end_id, 3, start_id, 4, 5, 6, 7, 8, 9, end_id, start_id]),
        (
            s3,
            [
                start_id,
                1,
                2,
                end_id,
                3,
                start_id,
                4,
                5,
                6,
                7,
                8,
                9,
                end_id,
                start_id,
                10,
                end_id,
            ],
        ),
    ]
    for snap, expected in snapshots:
        for needle in (start_id, end_id, 1, 10, 999, 1.0, True, [start_id]):
            assert snap.count(needle) == expected.count(needle)
