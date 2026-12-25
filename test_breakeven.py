import contextlib
import io
import json
import unittest

import breakeven
from breakeven import SAMPLE_INPUTS, capacity, compute


def run(*argv):
    out, err = io.StringIO(), io.StringIO()
    with contextlib.redirect_stdout(out), contextlib.redirect_stderr(err):
        try:
            code = breakeven.main(list(argv))
        except SystemExit as exc:
            code = exc.code
    return code, out.getvalue(), err.getvalue()


class ComputeTests(unittest.TestCase):
    def test_sample_costs_and_payback(self):
        r = compute(**SAMPLE_INPUTS)
        self.assertAlmostEqual(r["api_monthly_cost"], 6000)
        self.assertAlmostEqual(r["selfhost_monthly_cost"], 2920)
        self.assertAlmostEqual(r["busy_gpu_hours"], 2e9 / 3.6e6)
        self.assertAlmostEqual(r["payback_months"], 5000 / 3080)
        self.assertAlmostEqual(r["api_total_cost"], 72000)
        self.assertAlmostEqual(r["selfhost_total_cost"], 2920 * 12 + 5000)
        self.assertEqual(r["cheaper_monthly"], "self_host")

    def test_break_even_volume_equalises_costs(self):
        first = compute(**SAMPLE_INPUTS)
        at = compute(**{**SAMPLE_INPUTS,
                        "monthly_tokens": first["breakeven_monthly_tokens"]})
        self.assertAlmostEqual(at["api_monthly_cost"], at["selfhost_monthly_cost"])
        self.assertEqual(at["cheaper_monthly"], "equal")
        self.assertIsNone(at["payback_months"])

    def test_payback_never_when_api_is_cheaper(self):
        for posttrain in (0, 5000):
            r = compute(**{**SAMPLE_INPUTS, "monthly_tokens": 1e6,
                           "posttrain_cost": posttrain})
            self.assertIsNone(r["payback_months"])
            self.assertEqual(r["cheaper_monthly"], "api")

    def test_zero_posttrain_cost_pays_back_immediately(self):
        r = compute(**{**SAMPLE_INPUTS, "posttrain_cost": 0})
        self.assertEqual(r["payback_months"], 0)

    def test_capacity_exact_fit_and_just_over(self):
        # 1 GPU, 1000 tok/s, 50% busy -> 1,314,000,000 tokens a month.
        fit = capacity(1_314_000_000, 1000, 1, 0.5)
        self.assertFalse(fit["exceeded"])
        self.assertEqual(fit["gpus_required"], 1)
        over = capacity(1_314_000_001, 1000, 1, 0.5)
        self.assertTrue(over["exceeded"])
        self.assertEqual(over["gpus_required"], 2)

    def test_utilization_changes_capacity(self):
        self.assertFalse(capacity(2e9, 1000, 1, 1.0)["exceeded"])
        self.assertTrue(capacity(2e9, 1000, 1, 0.5)["exceeded"])

    def test_exceeded_capacity_does_not_claim_a_saving_payback(self):
        r = compute(**{**SAMPLE_INPUTS, "monthly_tokens": 10e9})
        self.assertTrue(r["capacity_exceeded"])
        self.assertEqual(r["gpus_required"], 8)
        self.assertIsNone(r["payback_months"])
        self.assertEqual(r["cheaper_monthly"], "capacity_exceeded")
        self.assertAlmostEqual(r["sized"]["selfhost_monthly_cost"], 8 * 2 * 730)
        self.assertIn("GPUs required: 8", r["warnings"][0])

    def test_unreachable_break_even_is_flagged(self):
        r = compute(**{**SAMPLE_INPUTS, "api_price_per_million": 0.1})
        self.assertFalse(r["breakeven_reachable"])
        self.assertTrue(any("cannot reach" in w for w in r["warnings"]))

    def test_invalid_inputs_rejected(self):
        bad = [("monthly_tokens", 0), ("api_price_per_million", -1),
               ("gpu_hourly", 0), ("tokens_per_second", float("nan")),
               ("gpus", 0), ("gpus", 1.5), ("months", 0),
               ("posttrain_cost", -1), ("utilization", 0),
               ("utilization", 1.01), ("monthly_tokens", float("inf")),
               ("api_price_per_million", 1e-320)]
        for name, value in bad:
            with self.subTest(name=name, value=value):
                with self.assertRaises(ValueError):
                    compute(**{**SAMPLE_INPUTS, name: value})


class CliTests(unittest.TestCase):
    CALC = ("calc", "--monthly-tokens", "1e6", "--api-price-per-million", "3",
            "--gpu-hourly", "2", "--tokens-per-second", "1000")

    def test_json_shape_and_defaults(self):
        code, out, _ = run(*self.CALC, "--format", "json")
        self.assertEqual(code, 0)
        data = json.loads(out)
        self.assertLessEqual(
            {"inputs", "api_monthly_cost", "busy_gpu_hours",
             "selfhost_monthly_cost", "capacity_exceeded", "gpus_required",
             "breakeven_monthly_tokens", "payback_months", "api_total_cost",
             "selfhost_total_cost", "sized", "warnings"}, data.keys())
        self.assertIsNone(data["payback_months"])
        for key, value in (("gpus", 1), ("posttrain_cost", 0),
                           ("months", 12), ("utilization", 0.5)):
            self.assertEqual(data["inputs"][key], value)

    def test_text_says_never(self):
        self.assertIn("never", run(*self.CALC)[1])

    def test_demo_is_labelled(self):
        self.assertIn("SAMPLE DATA", run("demo")[1])
        self.assertTrue(json.loads(run("demo", "--format", "json")[1])["sample_data"])

    def test_bad_flag_value_exits_2(self):
        code, _, err = run(*self.CALC, "--utilization", "2")
        self.assertEqual(code, 2)
        self.assertIn("utilization", err)


if __name__ == "__main__":
    unittest.main()
