"""A rope: an immutable binary tree of text chunks, built so that
indexing, splitting, and concatenating large pieces of text never
require copying the whole string - every operation touches only the
O(log n) nodes on the path from the root to the relevant leaf (or
leaves), not the full text.

Each internal node's ``weight`` is the character count of its *left*
subtree only - that single number is what makes index-by-position
routing work: to find character i, go left if i is within the left
subtree's weight, otherwise go right with i reduced by that weight.
Getting this comparison's boundary (``<`` vs ``<=``, and which side
subtracts the weight) wrong is the single most common rope bug, so
it's exercised directly at every boundary a test can name.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Union

__all__ = ["Rope", "RopeError"]


class RopeError(ValueError):
    pass


@dataclass(frozen=True)
class _Leaf:
    text: str

    @property
    def weight(self) -> int:
        return len(self.text)


@dataclass(frozen=True)
class _Concat:
    left: "_Node"
    right: "_Node"
    weight: int  # length of the left subtree, cached rather than recomputed


_Node = Union[_Leaf, _Concat]

# Leaves shorter than this are left alone; concatenation above this
# combined length would otherwise accumulate an ever-deepening chain
# of tiny leaves under repeated small edits - merging small adjacent
# leaves on concat keeps the tree from degenerating purely from leaf
# bloat (full rebalancing of the tree's overall shape is a separate,
# unaddressed concern - see the README's known limitations).
_MERGE_THRESHOLD = 64


def _node_length(node: _Node) -> int:
    # Iterative, not recursive: repeated end-appends to a rope build a
    # linearly deep, left-skewed tree (this rope never rebalances -
    # see the README), and a naive recursive walk blows Python's
    # default recursion limit on exactly that realistic usage pattern
    # (a few thousand one-character inserts), long before performance
    # would otherwise become the concern.
    total = 0
    stack = [node]
    while stack:
        current = stack.pop()
        if isinstance(current, _Leaf):
            total += len(current.text)
        else:
            total += current.weight
            stack.append(current.right)
    return total


def _node_str(node: _Node) -> str:
    if isinstance(node, _Leaf):
        return node.text
    # Collecting all leaves first, then joining once, avoids the
    # O(n^2) blowup that repeated "+" string concatenation across many
    # small leaves would cause on a large rope.
    parts: list[str] = []
    _collect_leaves(node, parts)
    return "".join(parts)


def _collect_leaves(node: _Node, out: list[str]) -> None:
    # Iterative in-order traversal via an explicit stack, for the same
    # stack-depth reason as _node_length above.
    stack = [node]
    while stack:
        current = stack.pop()
        if isinstance(current, _Leaf):
            out.append(current.text)
        else:
            stack.append(current.right)
            stack.append(current.left)


def _make_concat(left: _Node, right: _Node) -> _Node:
    if _node_length(left) == 0:
        return right
    if _node_length(right) == 0:
        return left
    if (
        isinstance(left, _Leaf)
        and isinstance(right, _Leaf)
        and len(left.text) + len(right.text) <= _MERGE_THRESHOLD
    ):
        return _Leaf(left.text + right.text)
    return _Concat(left, right, weight=_node_length(left))


def _node_index(node: _Node, index: int) -> str:
    # Iterative descent, for the same unbounded-depth reason as
    # _node_length: a deeply left-skewed rope must not blow the stack
    # on a simple character lookup.
    current = node
    while not isinstance(current, _Leaf):
        if index < current.weight:
            current = current.left
        else:
            index -= current.weight
            current = current.right
    return current.text[index]


def _node_split(node: _Node, index: int) -> tuple[_Node, _Node]:
    """Split so the left result has exactly ``index`` characters.

    Walks down iteratively, recording at each internal node which side
    was *not* taken (and so stays whole, attached to the final split
    point on its corresponding side) - then re-attaches all of those
    untouched siblings on the way back "up" by iterating the recorded
    list in reverse, which is what a recursive version would otherwise
    do via its own call stack unwinding. Avoids the same unbounded
    recursion depth as _node_length and _node_index.
    """
    current = node
    # Each entry is (side, sibling): "left" means this node's right
    # child is the untouched sibling to reattach on the left result's
    # right edge; "right" means the left child reattaches on the
    # right result's left edge.
    path: list[tuple[str, _Node]] = []
    while not isinstance(current, _Leaf):
        if index <= current.weight:
            path.append(("left", current.right))
            current = current.left
        else:
            index -= current.weight
            path.append(("right", current.left))
            current = current.right

    left_result: _Node = _Leaf(current.text[:index])
    right_result: _Node = _Leaf(current.text[index:])
    for side, sibling in reversed(path):
        if side == "left":
            right_result = _make_concat(right_result, sibling)
        else:
            left_result = _make_concat(sibling, left_result)
    return left_result, right_result


class Rope:
    __slots__ = ("_root",)

    def __init__(self, text: str = "") -> None:
        self._root: _Node = _Leaf(text)

    @classmethod
    def _from_node(cls, node: _Node) -> "Rope":
        rope = cls.__new__(cls)
        rope._root = node
        return rope

    def __len__(self) -> int:
        return _node_length(self._root)

    def __str__(self) -> str:
        return _node_str(self._root)

    def __eq__(self, other: object) -> bool:
        if isinstance(other, Rope):
            return str(self) == str(other)
        if isinstance(other, str):
            return str(self) == other
        return NotImplemented

    def __getitem__(self, index: int) -> str:
        length = len(self)
        if not (0 <= index < length):
            raise RopeError(f"index {index} out of range for rope of length {length}")
        return _node_index(self._root, index)

    def concat(self, other: "Rope") -> "Rope":
        return Rope._from_node(_make_concat(self._root, other._root))

    def split(self, index: int) -> tuple["Rope", "Rope"]:
        length = len(self)
        if not (0 <= index <= length):
            raise RopeError(f"split index {index} out of range for rope of length {length}")
        left_node, right_node = _node_split(self._root, index)
        return Rope._from_node(left_node), Rope._from_node(right_node)

    def insert(self, index: int, text: str) -> "Rope":
        left, right = self.split(index)
        return left.concat(Rope(text)).concat(right)

    def delete(self, start: int, end: int) -> "Rope":
        length = len(self)
        if not (0 <= start <= end <= length):
            raise RopeError(
                f"invalid delete range [{start}, {end}) for rope of length {length}"
            )
        left, remainder = self.split(start)
        _, right = remainder.split(end - start)
        return left.concat(right)

    def substring(self, start: int, end: int) -> str:
        length = len(self)
        if not (0 <= start <= end <= length):
            raise RopeError(
                f"invalid substring range [{start}, {end}) for rope of length {length}"
            )
        _, remainder = self.split(start)
        middle, _ = remainder.split(end - start)
        return str(middle)

    def __repr__(self) -> str:
        text = str(self)
        preview = text if len(text) <= 30 else text[:27] + "..."
        return f"Rope({preview!r}, length={len(self)})"
