#!/usr/bin/env python3
"""Closed API vs self-hosted open base model: monthly cost and break-even."""
import argparse
import json
import math
import sys

HOURS_PER_MONTH = 730

# Made-up inputs for illustration only. Not quotes, not benchmarks.
SAMPLE_INPUTS = {
    "monthly_tokens": 2_000_000_000,
    "api_price_per_million": 3.0,
    "gpu_hourly": 2.0,
    "tokens_per_second": 1000.0,
    "gpus": 2,
    "posttrain_cost": 5000.0,
    "months": 12,
    "utilization": 0.5,
}


def capacity(monthly_tokens, tokens_per_second, gpus, utilization):
    """Pure capacity check. tokens_per_second is per GPU, while generating."""
    busy_hours = monthly_tokens / (tokens_per_second * 3600)
    usable_per_gpu = HOURS_PER_MONTH * utilization
    # The small tolerance stops float rounding from adding a GPU at an exact fit.
    required = max(1, math.ceil(busy_hours / usable_per_gpu * (1 - 1e-12)))
    return {
        "busy_gpu_hours": busy_hours,
        "usable_busy_gpu_hours": gpus * usable_per_gpu,
        "capacity_tokens": gpus * usable_per_gpu * 3600 * tokens_per_second,
        "gpus_required": required,
        "exceeded": required > gpus,
    }


def _payback(posttrain_cost, saving):
    """Months to recover posttrain_cost, or None if it never happens."""
    if saving <= 0:
        return None
    return posttrain_cost / saving


def _validate(values):
    for name, value in values.items():
        if not math.isfinite(value):
            raise ValueError(f"{name} must be a finite number")
        if name == "posttrain_cost":
            if value < 0:
                raise ValueError("posttrain_cost must be 0 or more")
        elif value <= 0:
            raise ValueError(f"{name} must be greater than 0")
    if values["utilization"] > 1:
        raise ValueError("utilization must be in (0, 1]")
    for name in ("gpus", "months"):
        if values[name] != int(values[name]):
            raise ValueError(f"{name} must be a whole number")


def compute(monthly_tokens, api_price_per_million, gpu_hourly, tokens_per_second,
            gpus=1, posttrain_cost=0.0, months=12, utilization=0.5):
    inputs = dict(locals())
    _validate(inputs)

    api_monthly = monthly_tokens / 1e6 * api_price_per_million
    cap = capacity(monthly_tokens, tokens_per_second, gpus, utilization)
    selfhost_monthly = gpus * gpu_hourly * HOURS_PER_MONTH
    saving = api_monthly - selfhost_monthly
    breakeven_tokens = selfhost_monthly / api_price_per_million * 1e6

    required = cap["gpus_required"]
    sized_gpus = max(gpus, required)
    sized_monthly = sized_gpus * gpu_hourly * HOURS_PER_MONTH

    warnings = []
    if cap["exceeded"]:
        warnings.append(
            f"Capacity exceeded: {cap['busy_gpu_hours']:,.1f} busy GPU-hours needed, "
            f"{gpus} GPU(s) supply {cap['usable_busy_gpu_hours']:,.1f} at "
            f"{utilization:.0%} utilization. GPUs required: {required}."
        )
    if breakeven_tokens > cap["capacity_tokens"]:
        warnings.append(
            "Break-even volume is above the capacity of the chosen GPUs, so this "
            "setup cannot reach it."
        )

    if cap["exceeded"]:
        cheaper = "capacity_exceeded"
    elif math.isclose(saving, 0, abs_tol=1e-9):
        cheaper, saving = "equal", 0.0
    else:
        cheaper = "self_host" if saving > 0 else "api"

    result = {
        "inputs": inputs,
        "api_monthly_cost": api_monthly,
        "busy_gpu_hours": cap["busy_gpu_hours"],
        "selfhost_monthly_cost": selfhost_monthly,
        "capacity_tokens": cap["capacity_tokens"],
        "capacity_exceeded": cap["exceeded"],
        "gpus_required": required,
        "breakeven_monthly_tokens": breakeven_tokens,
        "breakeven_reachable": breakeven_tokens <= cap["capacity_tokens"],
        "monthly_saving": saving,
        # An under-provisioned setup cannot serve the load, so it has no payback.
        "payback_months": None if cap["exceeded"] else _payback(posttrain_cost, saving),
        "api_total_cost": api_monthly * months,
        "selfhost_total_cost": selfhost_monthly * months + posttrain_cost,
        "sized": {
            "gpus": sized_gpus,
            "selfhost_monthly_cost": sized_monthly,
            "payback_months": _payback(posttrain_cost, api_monthly - sized_monthly),
            "selfhost_total_cost": sized_monthly * months + posttrain_cost,
        },
        "cheaper_monthly": cheaper,
        "warnings": warnings,
    }
    numbers = [v for v in (*result.values(), *result["sized"].values())
               if isinstance(v, float)]
    if not all(map(math.isfinite, numbers)):
        raise ValueError("inputs are too extreme: a result overflowed")
    return result


def _money(value):
    return f"{value:,.2f}"


def _months(value):
    return "never" if value is None else f"{value:,.1f} months"


def format_text(r):
    i = r["inputs"]
    n, months = i["gpus"], i["months"]
    lines = [
        f"API monthly cost:            {_money(r['api_monthly_cost'])}",
        f"Self-host monthly cost:      {_money(r['selfhost_monthly_cost'])}"
        f"  ({n} GPU x {i['gpu_hourly']:g}/h x {HOURS_PER_MONTH} h, provisioned)",
        f"Busy GPU-hours needed/month: {r['busy_gpu_hours']:,.1f}",
        f"Token capacity/month:        {r['capacity_tokens']:,.0f}",
        f"Break-even tokens/month:     {r['breakeven_monthly_tokens']:,.0f}",
    ]
    if r["capacity_exceeded"]:
        s = r["sized"]
        lines += [
            f"Payback:                     n/a ({n} GPU(s) cannot serve this load)",
            f"API total, {months} months:       {_money(r['api_total_cost'])}",
            f"With {s['gpus']} GPUs instead:",
            f"  Self-host monthly cost:    {_money(s['selfhost_monthly_cost'])}",
            f"  Payback:                   {_months(s['payback_months'])}",
            f"  Self-host total:           {_money(s['selfhost_total_cost'])}",
        ]
    else:
        lines += [
            f"Monthly saving:              {_money(r['monthly_saving'])}",
            f"Post-training payback:       {_months(r['payback_months'])}",
            f"API total, {months} months:       {_money(r['api_total_cost'])}",
            f"Self-host total, {months} months: {_money(r['selfhost_total_cost'])}"
            "  (includes post-training)",
        ]
    lines += [f"WARNING: {w}" for w in r["warnings"]]
    return "\n".join(lines)


def build_parser():
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)
    demo = sub.add_parser("demo", help="worked example with sample inputs")
    calc = sub.add_parser("calc", help="calculate with your own numbers")
    for flag in ("--monthly-tokens", "--api-price-per-million", "--gpu-hourly"):
        calc.add_argument(flag, type=float, required=True)
    calc.add_argument("--tokens-per-second", type=float, required=True,
                      help="output rate of ONE GPU while generating")
    calc.add_argument("--gpus", type=int, default=1)
    calc.add_argument("--posttrain-cost", type=float, default=0.0)
    calc.add_argument("--months", type=int, default=12)
    calc.add_argument("--utilization", type=float, default=0.5,
                      help="fraction of GPU time actually generating, (0, 1]")
    for p in (demo, calc):
        p.add_argument("--format", choices=("text", "json"), default="text")
    return parser


def main(argv=None):
    parser = build_parser()
    args = vars(parser.parse_args(argv))
    command, fmt = args.pop("command"), args.pop("format")
    inputs = SAMPLE_INPUTS if command == "demo" else args
    try:
        result = compute(**inputs)
    except (ValueError, OverflowError) as exc:
        parser.error(str(exc))
    if command == "demo":
        result["sample_data"] = True
    if fmt == "json":
        print(json.dumps(result, indent=2, allow_nan=False))
    else:
        if command == "demo":
            print("SAMPLE DATA: made-up inputs for illustration, not quotes or benchmarks.")
            for key, value in inputs.items():
                print(f"  --{key.replace('_', '-')} {value:,}")
            print()
        print(format_text(result))
    return 0


if __name__ == "__main__":
    sys.exit(main())
