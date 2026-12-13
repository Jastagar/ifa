import tempfile
import unittest
from pathlib import Path
from unittest import mock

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


class StateAnimationsAndOutfitsTests(unittest.TestCase):
    def setUp(self):
        import json
        from ifa.core import wardrobe

        self.tmp = Path(tempfile.mkdtemp(prefix="ifa_outfits_test_"))
        (self.tmp / "models").mkdir()
        for name in ("casual.vrm", "dress.vrm"):
            (self.tmp / "models" / name).write_bytes(b"x")
        (self.tmp / "wardrobe.json").write_text(json.dumps({"outfits": [
            {"id": "party", "label": "Party", "model": "dress.vrm", "when": "parties"},
            {"id": "ghost", "label": "Ghost", "model": "missing.vrm", "when": "x"}]}))
        self.patches = [mock.patch.object(wardrobe, "WARDROBE_FILE", self.tmp / "wardrobe.json"),
                        mock.patch.object(wardrobe, "MODELS_DIR", self.tmp / "models")]
        for patch in self.patches:
            patch.start()
        self.addCleanup(lambda: [patch.stop() for patch in self.patches])
        config = {"default": "calm", "states": [
            {"id": "calm", "label": "Calm", "transitions": [{"to": "party", "when": "party time"}]},
            {"id": "party", "label": "Party", "outfit": "party", "animations": {"idle": ["bounce.vrma"], "talking": ["hands.vrma"]},
             "transitions": [{"to": "calm", "when": "over"}]}]}
        self.m = machine(self.tmp, config)

    def test_outfits_without_a_model_file_are_not_offered(self):
        from ifa.core import wardrobe
        self.assertEqual([o["id"] for o in wardrobe.load_outfits()], ["party"])
        self.assertIn("[wear: party]", self.m.block())
        self.assertNotIn("ghost", self.m.block())

    def test_wear_names_the_model_and_is_refused_for_unknown_or_current_outfits(self):
        event = self.m.apply("wear", "party")[0]
        self.assertEqual(event, {"type": "outfit", "id": "party", "model": "dress.vrm"})
        self.assertEqual(self.m.apply("wear", "party"), [])
        self.assertEqual(self.m.apply("wear", "nope"), [])

    def test_entering_a_state_puts_on_its_outfit_and_sends_its_animations(self):
        events = self.m.apply("go", "party")
        self.assertEqual([e["type"] for e in events], ["state", "action", "animations", "outfit"])
        self.assertEqual(events[2]["idle"], ["bounce.vrma"])
        self.assertEqual(self.m.snapshot()["outfit"], "party")

    def test_the_outfit_survives_a_restart(self):
        self.m.apply("wear", "party")
        self.assertEqual(machine(self.tmp).outfit_event()["model"], "dress.vrm")

    def test_turning_control_off_stops_wear_and_hides_the_note(self):
        with mock.patch.dict("os.environ", {"IFA_WARDROBE_CONTROL": "0"}):
            self.assertEqual(self.m.apply("wear", "party"), [])
            self.assertNotIn("wardrobe note", self.m.block())

    def test_bad_animation_sets_are_rejected(self):
        for bad in ({"idle": ["../x.vrma"]}, {"talking": ["x.mp3"]}, [], {"idle": ["a.vrma"] * 11}):
            with self.assertRaises(ValueError):
                states.validate({"states": [{"id": "a", "animations": bad}]})


if __name__ == "__main__":
    unittest.main()
