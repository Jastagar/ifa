import os
import unittest
from unittest import mock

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
        self.assertEqual(moods.split("[wave] Fine."), [(None, "Fine.")])
        self.assertEqual(moods.split("[happy] Yes [wave] really."), [("happy", "Yes really.")])

    def test_sound_tags_stay_in_the_spoken_words(self):
        self.assertEqual(moods.split("[sigh] Fine."), [(None, "[sigh] Fine.")])
        self.assertEqual(moods.split("[happy] Yes [laugh] really."), [("happy", "Yes [laugh] really.")])
        self.assertEqual(moods.split("[Clear Throat] Well."), [(None, "[clear throat] Well.")])

    def test_sound_tags_can_be_switched_off(self):
        with mock.patch.dict(os.environ, {"IFA_SOUND_TAGS": "0"}):
            self.assertEqual(moods.split("[sigh] Fine."), [(None, "Fine.")])
            self.assertNotIn("[laugh]", moods.framing())

    def test_display_removes_sound_and_style_tags(self):
        self.assertEqual(moods.display("[sigh] Oh no, [laugh] really? [happy] Yes."), "Oh no, really? Yes.")

    def test_a_tag_with_no_words_still_counts(self):
        self.assertEqual(moods.split("[tired]"), [("tired", "")])

    def test_other_brackets_are_never_spoken(self):
        self.assertEqual(moods.split("See [the docs] for more."), [(None, "See for more.")])
        self.assertEqual(moods.split("Result [1] and [a longer phrase]."), [(None, "Result and.")])

    def test_state_tags_with_a_wrong_id_or_shape_are_dropped_too(self):
        for text in ("Hello [go: 1] there.", "Hello [go: Playful_Mode] there.", "Hello [go to playful] there.",
                     "Hello [do: dance now] there.", "Hello [state: calm] there."):
            self.assertEqual(moods.split(text), [(None, "Hello there.")], text)
        self.assertEqual(moods.directives("[go: 1]"), [("go", "1")])  # kept so the machine can refuse it and log it

    def test_plain_removes_tags_for_the_guards(self):
        self.assertEqual(moods.plain("[neutral] Playing music now."), "Playing music now.")
        self.assertEqual(moods.plain("[sad] [sigh] Oh no."), "Oh no.")

    def test_voice_text_is_untouched_unless_the_experiments_are_on(self):
        with mock.patch.dict(os.environ, {"IFA_MOOD_SOUNDS": "", "IFA_VOICE_STYLE": ""}):
            self.assertEqual(moods.for_voice("Oh no.", "sad", True), "Oh no.")

    def test_style_token_goes_on_every_sentence_in_a_mood_that_has_one(self):
        with mock.patch.dict(os.environ, {"IFA_VOICE_STYLE": "1"}):
            self.assertEqual(moods.for_voice("Yay.", "happy", False), "[happy] Yay.")
            self.assertEqual(moods.for_voice("Oh no.", "sad", False), "Oh no.")

    def test_mood_sound_comes_once_per_change_and_never_on_top_of_the_models_own(self):
        with mock.patch.dict(os.environ, {"IFA_MOOD_SOUNDS": "1"}):
            lucky = mock.Mock(random=lambda: 0.0)
            self.assertEqual(moods.for_voice("Oh no.", "sad", True, lucky), "[sigh] Oh no.")
            self.assertEqual(moods.for_voice("Oh no.", "sad", False, lucky), "Oh no.")
            self.assertEqual(moods.for_voice("Oh [laugh] no.", "sad", True, lucky), "Oh [laugh] no.")

    def test_framing_tells_her_about_her_avatar_and_moods(self):
        text = moods.framing()
        self.assertIn("virtual avatar", text)
        self.assertIn("how you feel", text)

    def test_framing_lists_every_mood(self):
        text = moods.framing()
        for mood in moods.MOODS:
            self.assertIn(f"[{mood}]", text)


if __name__ == "__main__":
    unittest.main()
