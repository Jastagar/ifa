import unittest

from ifa.core import moods


class SplitTests(unittest.TestCase):
    def test_leading_tag_sets_the_mood_and_is_removed(self):
        self.assertEqual(moods.split("[annoyed] Ugh, fine."), [("annoyed", "Ugh, fine.")])

    def test_text_without_a_tag_changes_nothing(self):
        self.assertEqual(moods.split("Just words."), [(None, "Just words.")])

    def test_mood_can_change_mid_reply(self):
        self.assertEqual(
            moods.split("[sad] Oh no. [happy] But it worked."),
            [("sad", "Oh no."), ("happy", "But it worked.")],
        )

    def test_tags_are_case_insensitive(self):
        self.assertEqual(moods.split("[Happy] Hi!"), [("happy", "Hi!")])

    def test_unknown_tags_are_dropped_and_never_spoken(self):
        self.assertEqual(moods.split("[sigh] Fine."), [(None, "Fine.")])
        self.assertEqual(moods.split("[happy] Yes [laugh] really."), [("happy", "Yes"), (None, "really.")])

    def test_a_tag_with_no_words_still_counts(self):
        self.assertEqual(moods.split("[tired]"), [("tired", "")])

    def test_brackets_that_are_not_single_words_are_left_alone(self):
        self.assertEqual(moods.split("See [the docs] for more."), [(None, "See [the docs] for more.")])

    def test_plain_removes_tags_for_the_guards(self):
        self.assertEqual(moods.plain("[neutral] Playing music now."), "Playing music now.")

    def test_framing_lists_every_mood(self):
        text = moods.framing()
        for mood in moods.MOODS:
            self.assertIn(f"[{mood}]", text)


if __name__ == "__main__":
    unittest.main()
