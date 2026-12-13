import tempfile
import unittest
from pathlib import Path

from ifa.core import moods, states


def machine(tmp: Path, config: dict | None = None) -> states.StateMachine:
    config_path = tmp / "states.json"
    if config is not None:
        config_path.write_text(__import__("json").dumps(config), encoding="utf-8")
    return states.StateMachine(config_path=config_path, example_path=states.EXAMPLE_FILE, runtime_path=tmp / "ifa_state.json")


class DirectiveTests(unittest.TestCase):
    def test_directives_are_found_and_never_spoken_or_shown(self):
        text = "[annoyed] [go: playful] Fine, [do: dance] watch."
        self.assertEqual(moods.directives(text), [("go", "playful"), ("do", "dance")])
        self.assertEqual(moods.split(text), [("annoyed", "Fine, watch.")])
        self.assertNotIn("go:", moods.display(text))

    def test_other_brackets_are_not_directives(self):
        self.assertEqual(moods.directives("go: now [go now] [go to calm]"), [])

    def test_a_number_is_parsed_so_it_can_be_refused_and_logged_but_is_never_spoken(self):
        self.assertEqual(moods.directives("Hi [go: 1] there"), [("go", "1")])
        self.assertEqual(moods.split("Hi [go: 1] there"), [(None, "Hi there")])


class StateMachineTests(unittest.TestCase):
    def setUp(self):
        self.tmp = Path(tempfile.mkdtemp(prefix="ifa_states_test_"))
        self.m = machine(self.tmp)

    def test_starts_in_the_default_state_and_the_note_lists_its_actions_and_exits(self):
        self.assertEqual(self.m.snapshot()["state"], "calm")
        note = self.m.block()
        self.assertIn("- [do: wave]:", note)
        self.assertIn("- [go: playful] (Playful):", note)
        self.assertNotIn("dance", note)

    def test_only_listed_exits_and_actions_are_accepted(self):
        self.assertTrue(self.m.apply("go", "annoyed"))
        self.assertEqual(self.m.apply("go", "sleepy"), [])
        self.assertEqual(self.m.apply("do", "dance"), [])
        self.assertEqual(self.m.apply("go", "nonsense"), [])
        self.assertEqual(self.m.snapshot()["state"], "annoyed")

    def test_a_loop_is_held_until_the_state_changes_and_survives_a_restart(self):
        self.m.apply("go", "playful")
        self.assertEqual(self.m.apply("do", "dance")[0]["kind"], "loop")
        again = machine(self.tmp)
        self.assertEqual(again.snapshot()["held"]["id"], "dance")
        again.apply("go", "calm")
        self.assertIsNone(again.snapshot()["held"])

    def test_a_one_shot_is_never_held(self):
        self.m.apply("do", "wave")
        self.assertIsNone(self.m.snapshot()["held"])

    def test_the_state_sets_the_baseline_mood(self):
        self.m.apply("go", "annoyed")
        self.assertEqual(self.m.baseline_mood(), "annoyed")

    def test_a_bad_states_file_falls_back_to_the_example(self):
        bad = machine(self.tmp, {"states": [{"id": "Bad Id"}]})
        self.assertTrue(bad.active)

    def test_a_saved_state_that_no_longer_exists_falls_back_to_the_default(self):
        self.m.apply("go", "annoyed")
        only = machine(self.tmp, {"states": [{"id": "only"}]})
        self.assertEqual(only.snapshot()["state"], "only")


class ValidateTests(unittest.TestCase):
    def test_rejects_what_would_break_the_machine(self):
        for bad in (
            {"states": []},
            {"states": [{"id": "a", "transitions": [{"to": "a"}]}]},
            {"states": [{"id": "a", "actions": [{"id": "x", "clip": "../x.vrma"}]}]},
            {"states": [{"id": "a", "actions": [{"id": "x", "kind": "forever"}]}]},
            {"states": [{"id": "a", "mood": "furious"}]},
            {"states": [{"id": "a"}, {"id": "a"}]},
        ):
            with self.assertRaises(ValueError, msg=bad):
                states.validate(bad)


if __name__ == "__main__":
    unittest.main()
