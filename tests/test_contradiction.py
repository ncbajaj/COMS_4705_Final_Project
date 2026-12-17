import unittest

from rarecrash.contradiction import check, mine_rules, paragraph, rates, run_label


REQUESTED = {"surface": "wet", "lighting": "daylight", "vehicles": "2", "primary_cause": "Speeding"}


def narrative(surface="Wet", weather="Rain", control="No Controls", cause="Speeding",
              secondary="Not Applicable", headings=("North", "South"), stated=None, tail=""):
    stated = len(headings) if stated is None else stated
    text = (f"The road surface was {surface} with Daylight lighting conditions and "
            f"{weather} weather at the time of the crash. The crash occurred on a Four way with "
            f"{control} in place, and it was confirmed that the crash did not occur in a work zone. "
            f"The crash involved {stated} vehicles. The primary cause of the crash was {cause}, "
            f"with secondary contributing cause ({secondary}).")
    for i, heading in enumerate(headings):
        text += f"Vehicle {i}, a 2015 model, was moving {heading} and was traveling straight ahead before the crash."
    return text + tail


class CheckTests(unittest.TestCase):
    def test_clean_report_has_no_flags(self):
        self.assertEqual(check(narrative(), REQUESTED, {}), ([], []))

    def test_condition_and_count_mismatch(self):
        flags, _ = check(narrative(surface="Dry", stated=3), REQUESTED, {})
        self.assertIn("condition_mismatch", flags)
        self.assertIn("count_mismatch", flags)

    def test_truncated_and_placeholder(self):
        flags, _ = check(narrative(tail="A 30-year-old nan driver was"), REQUESTED, {})
        self.assertIn("truncated", flags)
        self.assertIn("placeholder", flags)

    def test_paragraph_rules(self):
        tail = "Three drivers were involved, each with a blood alcohol content of 96%."
        flags, _ = check(narrative(tail=tail), REQUESTED, {})
        self.assertIn("paragraph_count_conflict", flags)
        self.assertIn("impossible_bac", flags)
        ok = "Two drivers were involved, with a blood alcohol content of 0.096."
        self.assertEqual(check(narrative(tail=ok), REQUESTED, {})[0], [])

    def test_cause_control_conflict(self):
        flags, _ = check(narrative(secondary="Disregarding Stop Sign"), REQUESTED, {})
        self.assertIn("cause_control_conflict", flags)
        flags, _ = check(narrative(control="Stop Sign", secondary="Disregarding Stop Sign"),
                         REQUESTED, {})
        self.assertNotIn("cause_control_conflict", flags)

    def test_impossible_pair_from_rules(self):
        rule = (("surface", "dry"), ("weather", "Snow"))
        requested = dict(REQUESTED, surface="dry")
        flags, pairs = check(narrative(surface="Dry", weather="Snow"), requested, {rule: 40.0})
        self.assertEqual(flags, ["impossible_pair"])
        self.assertEqual(pairs, [rule])

    def test_paragraph_is_text_after_last_vehicle(self):
        self.assertEqual(paragraph(narrative(tail="X.")), "X.")
        self.assertEqual(paragraph("no vehicles here"), "")


class MineRulesTests(unittest.TestCase):
    def test_never_seen_frequent_pair_becomes_rule(self):
        texts = [narrative(surface="Dry", weather="Clear")] * 30 + \
                [narrative(surface="Wet", weather="Rain")] * 30
        rules, info = mine_rules(texts, min_expected=5)
        self.assertIn((("surface", "dry"), ("weather", "Rain")), rules)
        self.assertNotIn((("surface", "dry"), ("weather", "Clear")), rules)
        self.assertEqual(info["reports"], 60)

    def test_bonferroni_threshold_grows_with_tests(self):
        texts = [narrative(surface="Dry", weather="Clear"), narrative(surface="Wet", weather="Rain")]
        _, info = mine_rules(texts)
        self.assertGreater(info["min_expected"], 3)


class SummaryTests(unittest.TestCase):
    def test_rates_split_contradiction_and_malformed(self):
        r = rates([["count_mismatch"], ["truncated"], []])
        self.assertAlmostEqual(r["contradiction"], 1 / 3)
        self.assertAlmostEqual(r["malformed"], 1 / 3)
        self.assertAlmostEqual(r["any"], 2 / 3)

    def test_run_label_drops_seeds(self):
        self.assertEqual(run_label("runs/gpu/eval/uniform-s4705-sample-s2/predictions.jsonl"),
                         ("gpu", "uniform-sample"))
        self.assertEqual(run_label("runs/dev-eval-pilot/predictions.jsonl"),
                         ("dev-eval-pilot", "dev-eval-pilot"))


if __name__ == "__main__":
    unittest.main()
