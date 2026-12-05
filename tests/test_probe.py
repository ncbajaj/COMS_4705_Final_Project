import unittest

from rarecrash.probe import (normalize, rarity, stop_prefix, total_variation,
                             weather_given_surface, weather_prefix)


TARGET = ("The road surface was Wet with Dusk lighting conditions and Rain weather at the time of "
          "the crash. The crash occurred on a Four way with Stop Sign in place, and it was "
          "confirmed that the crash did not occur in a work zone. The crash involved 2 vehicles. "
          "The primary cause of the crash was Speeding, with secondary contributing cause "
          "(Not Applicable).Vehicle 0, a 2015 model, was moving North and was traveling straight "
          "ahead before the crash.Vehicle 1, a 2016 model, was moving East and was traveling "
          "straight ahead before the crash.")
RECORD = {"surface": "wet", "lighting": "dusk", "vehicles": "2", "target": TARGET}


class ProbeHelperTests(unittest.TestCase):
    def test_stop_prefix_ends_after_first_vehicle(self):
        prefix = stop_prefix(RECORD)
        self.assertTrue(prefix.endswith("Vehicle 0, a 2015 model, was moving North and was "
                                        "traveling straight ahead before the crash."))
        self.assertNotIn("Vehicle 1", prefix)

    def test_stop_prefix_rewrites_count(self):
        self.assertIn("The crash involved 1 vehicles", stop_prefix(RECORD, "1"))
        self.assertIn("The crash involved 3 vehicles", stop_prefix(RECORD, "3+"))
        self.assertIsNone(stop_prefix({"target": "no vehicle sentences here"}))

    def test_stop_prefix_with_scenario_sentence(self):
        record = dict(RECORD, collision_type_label="FRONT TO REAR")
        prefix = stop_prefix(record, scenario=True)
        self.assertIn("The manner of collision was front to rear.", prefix)
        self.assertTrue(prefix.endswith("traveling straight ahead before the crash."))
        self.assertNotIn("Vehicle 1", prefix)

    def test_weather_prefix_matches_template(self):
        self.assertEqual(weather_prefix(RECORD),
                         "The road surface was Wet with Dusk lighting conditions and")
        self.assertTrue(TARGET.startswith(weather_prefix(RECORD)))
        swapped = weather_prefix(dict(RECORD, surface="ice"))
        self.assertTrue(swapped.startswith("The road surface was Ice with Dusk"))

    def test_total_variation_and_normalize(self):
        self.assertEqual(total_variation({"a": 1.0}, {"a": 1.0}), 0.0)
        self.assertEqual(total_variation({"a": 1.0}, {"b": 1.0}), 1.0)
        p = normalize({"a": 0.0, "b": 0.0})
        self.assertAlmostEqual(p["a"], 0.5)
        self.assertAlmostEqual(sum(normalize({"a": -3.0, "b": -1.0, "c": -2.0}).values()), 1.0)

    def test_weather_given_surface(self):
        snowy = dict(RECORD, surface="snow/slush",
                     target=TARGET.replace("Rain weather", "Snow weather"))
        dist = weather_given_surface([RECORD, RECORD, snowy])
        self.assertEqual(dist["wet"], {"Rain": 1.0})
        self.assertEqual(dist["snow/slush"], {"Snow": 1.0})

    def test_rarity_groups(self):
        self.assertEqual(rarity(5), "rare")
        self.assertEqual(rarity(20), "rare")
        self.assertEqual(rarity(21), "common")
        self.assertEqual(rarity(4), "very rare (<5)")


if __name__ == "__main__":
    unittest.main()
