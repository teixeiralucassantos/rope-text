import random

import pytest

from rope_text.rope import Rope, RopeError


class TestBasics:
    def test_empty_rope(self):
        assert str(Rope()) == ""
        assert len(Rope()) == 0

    def test_construction_from_string(self):
        rope = Rope("hello")
        assert str(rope) == "hello"
        assert len(rope) == 5

    def test_equality_with_string(self):
        assert Rope("hello") == "hello"

    def test_equality_with_another_rope(self):
        assert Rope("hello") == Rope("hello")
        assert Rope("hello") != Rope("world")


class TestIndexing:
    def test_index_within_a_single_leaf(self):
        rope = Rope("hello")
        assert rope[0] == "h"
        assert rope[4] == "o"

    def test_index_across_a_concat_boundary(self):
        """The boundary case the weight comparison exists for: index
        exactly at, just before, and just after a concat's split point."""
        rope = Rope("hello").concat(Rope("world"))
        assert rope[4] == "o"  # last char of the left side
        assert rope[5] == "w"  # first char of the right side

    def test_out_of_range_index_raises(self):
        rope = Rope("hi")
        with pytest.raises(RopeError):
            rope[2]
        with pytest.raises(RopeError):
            rope[-1]


class TestConcat:
    def test_concat_joins_text(self):
        assert str(Rope("foo").concat(Rope("bar"))) == "foobar"

    def test_concat_with_empty_rope_on_either_side(self):
        assert str(Rope("foo").concat(Rope(""))) == "foo"
        assert str(Rope("").concat(Rope("foo"))) == "foo"

    def test_concat_length_is_the_sum(self):
        a, b = Rope("hello"), Rope(" world")
        assert len(a.concat(b)) == len(a) + len(b)

    def test_original_ropes_unaffected_by_concat(self):
        """Ropes are immutable - concatenating must never mutate
        either operand."""
        a, b = Rope("foo"), Rope("bar")
        a.concat(b)
        assert str(a) == "foo"
        assert str(b) == "bar"


class TestSplit:
    def test_split_at_zero(self):
        left, right = Rope("hello").split(0)
        assert str(left) == "" and str(right) == "hello"

    def test_split_at_end(self):
        left, right = Rope("hello").split(5)
        assert str(left) == "hello" and str(right) == ""

    def test_split_in_the_middle(self):
        left, right = Rope("hello").split(2)
        assert str(left) == "he" and str(right) == "llo"

    def test_split_exactly_at_a_concat_boundary(self):
        rope = Rope("hello").concat(Rope("world"))
        left, right = rope.split(5)
        assert str(left) == "hello" and str(right) == "world"

    def test_split_one_character_off_from_a_concat_boundary(self):
        rope = Rope("hello").concat(Rope("world"))
        left, right = rope.split(4)
        assert str(left) == "hell" and str(right) == "oworld"
        left, right = rope.split(6)
        assert str(left) == "hellow" and str(right) == "orld"

    def test_split_pieces_concatenate_back_to_the_original(self):
        rope = Rope("the quick brown fox")
        for index in range(len(rope) + 1):
            left, right = rope.split(index)
            assert str(left) + str(right) == str(rope)

    def test_out_of_range_split_raises(self):
        rope = Rope("hi")
        with pytest.raises(RopeError):
            rope.split(3)
        with pytest.raises(RopeError):
            rope.split(-1)


class TestInsertDelete:
    def test_insert_in_the_middle(self):
        assert str(Rope("helloworld").insert(5, ", ")) == "hello, world"

    def test_insert_at_start_and_end(self):
        assert str(Rope("bc").insert(0, "a")) == "abc"
        assert str(Rope("ab").insert(2, "c")) == "abc"

    def test_insert_does_not_mutate_the_original(self):
        rope = Rope("hello")
        rope.insert(2, "X")
        assert str(rope) == "hello"

    def test_delete_a_range(self):
        assert str(Rope("hello world").delete(5, 6)) == "helloworld"

    def test_delete_entire_rope(self):
        rope = Rope("hello")
        assert str(rope.delete(0, 5)) == ""

    def test_delete_empty_range_is_a_no_op(self):
        rope = Rope("hello")
        assert str(rope.delete(2, 2)) == "hello"

    def test_delete_invalid_range_raises(self):
        rope = Rope("hello")
        with pytest.raises(RopeError):
            rope.delete(3, 2)  # end before start
        with pytest.raises(RopeError):
            rope.delete(0, 100)


class TestSubstring:
    def test_substring_in_the_middle(self):
        assert Rope("hello world").substring(6, 11) == "world"

    def test_substring_across_many_concats(self):
        rope = Rope("a").concat(Rope("b")).concat(Rope("c")).concat(Rope("d"))
        assert rope.substring(1, 3) == "bc"

    def test_empty_substring(self):
        assert Rope("hello").substring(2, 2) == ""

    def test_full_substring_equals_the_whole_rope(self):
        rope = Rope("hello world")
        assert rope.substring(0, len(rope)) == str(rope)


class TestDeepTreeDoesNotOverflowTheStack:
    def test_many_sequential_end_appends(self):
        """A realistic editor usage pattern - appending one character
        at a time, thousands of times - builds a deeply left-skewed
        tree in this non-rebalancing rope. Every operation (length,
        str, index, split) must handle that depth without a
        RecursionError, which a naive recursive tree walk would hit
        long before any performance concern."""
        rope = Rope("")
        expected = []
        for i in range(3000):
            char = str(i % 10)
            rope = rope.insert(len(rope), char)
            expected.append(char)
        expected_text = "".join(expected)

        assert len(rope) == 3000
        assert str(rope) == expected_text
        assert rope[0] == expected_text[0]
        assert rope[2999] == expected_text[2999]
        assert rope.substring(1000, 1010) == expected_text[1000:1010]

    def test_many_sequential_start_inserts(self):
        """The mirror case: inserting at the front every time, which
        skews the tree the other direction."""
        rope = Rope("")
        expected = []
        for i in range(3000):
            char = str(i % 10)
            rope = rope.insert(0, char)
            expected.insert(0, char)
        assert str(rope) == "".join(expected)


class TestFuzzAgainstPythonStrings:
    def test_random_edit_sequence_matches_a_plain_string(self):
        """Cross-check a long, randomized sequence of inserts and
        deletes against Python's own str/list operations (the
        simplest possible correct reference) at every single step -
        the only real way to gain confidence that split/concat/insert/
        delete never drift out of sync with each other."""
        rng = random.Random(123)
        rope = Rope("")
        reference = ""
        for _ in range(500):
            if reference and rng.random() < 0.4:
                start = rng.randint(0, len(reference) - 1)
                end = rng.randint(start, len(reference))
                rope = rope.delete(start, end)
                reference = reference[:start] + reference[end:]
            else:
                position = rng.randint(0, len(reference))
                text = rng.choice(["x", "ab", "hello", ""])
                rope = rope.insert(position, text)
                reference = reference[:position] + text + reference[position:]
            assert str(rope) == reference
            assert len(rope) == len(reference)
