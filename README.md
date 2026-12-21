# rope-text

A rope: an immutable binary tree of text chunks, built so indexing,
splitting, and concatenating large text never requires copying the
whole string - every operation touches only the nodes on the path to
the relevant leaf, not the full text.

## Decisions worth knowing

- **Each internal node's `weight` is the length of its *left* subtree
  only.** That single cached number is what makes position-based
  routing work: to find index `i`, go left if `i` is within the left
  subtree's weight, otherwise go right with `i` reduced by that
  weight. Every boundary a test can name - exactly at a concat split
  point, one character before it, one character after it - is
  exercised directly, since getting this comparison backwards is the
  single most common rope bug.
- **A real bug was found and fixed while smoke-testing, before any
  test was written**: the original implementation walked the tree
  recursively for length, string conversion, indexing, and splitting.
  A realistic editing pattern - a few thousand single-character
  appends at the end, the way someone typing continuously into a
  growing document would generate them - builds a linearly deep,
  left-skewed tree in this non-rebalancing rope, and that recursive
  walk hit Python's `RecursionError` on exactly that pattern, long
  before any actual performance concern. Fixed by converting every
  traversal (`_node_length`, `_collect_leaves`, `_node_index`,
  `_node_split`) to use an explicit stack instead of the call stack -
  the same algorithm, just not bounded by Python's recursion limit.
  This is now the project's primary regression test
  (`TestDeepTreeDoesNotOverflowTheStack`), covering both end-appends
  and the mirror case (start-inserts, which skew the tree the other
  direction).
- **Small adjacent leaves merge on concat** (up to 64 combined
  characters) so that many tiny single-character edits don't leave an
  ever-growing chain of one-character leaf nodes cluttering the tree -
  a cheap, partial mitigation for leaf bloat specifically, distinct
  from (and not a substitute for) real tree rebalancing, which this
  project does not implement (see Known limitations).
- **Correctness is cross-checked against Python's own strings** in a
  500-step randomized fuzz test: every insert and delete is mirrored
  on a plain `str`/slicing reference, and the rope's text and length
  are compared against it after every single step, not just at the
  end.

## Usage

```python
from rope_text import Rope

doc = Rope("The quick brown fox")
doc = doc.insert(9, "very ")      # "The quick very brown fox"
doc = doc.delete(0, 4)            # "quick very brown fox"
doc.substring(0, 5)               # "quick"
```

## Tests

`pytest` (32 tests) plus an end-to-end demo simulating an editing
session (appends, a typo fix, a deletion) and a 5000-character
sequential-append stress test exercising the exact pattern that found
the recursion bug above.

- `test_index_across_a_concat_boundary` and
  `test_split_one_character_off_from_a_concat_boundary` are the
  direct regression coverage for the weight-comparison boundary.
- `test_many_sequential_end_appends` and
  `test_many_sequential_start_inserts` are the direct regression
  coverage for the recursion-depth fix.
- `test_random_edit_sequence_matches_a_plain_string` is the fuzz test
  cross-checking 500 random inserts/deletes against plain Python
  string operations.

## Known limitations

- **No tree rebalancing.** Leaf merging (above) only mitigates leaf
  bloat from many tiny edits; it does nothing for the tree's overall
  shape. A long sequence of edits concentrated at one end still
  produces a deeply skewed (though no longer stack-overflowing) tree,
  so the O(log n) complexity a rope is meant to provide is not actually
  guaranteed here - true rebalancing (e.g. periodic reconstruction, or
  a self-balancing scheme like a weight-balanced or AVL rope) is real
  additional work this project does not do.
- No persistence to disk, no undo/redo history - this is a pure
  in-memory data structure.
