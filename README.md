# base-model-breakeven

## The problem

A closed API charges per token: no usage, no bill. A self-hosted open base model
charges per GPU-hour, whether or not the GPU is generating, and usually needs
post-training before it does your job. So the question is not "which is cheaper
per token" but "is my volume high and steady enough to fill the GPUs I pay for,
and how long until the post-training spend is recovered?"

This tool answers that with simple arithmetic on numbers you supply.

## Usage

Python 3, standard library only.

```sh
python3 breakeven.py demo                  # worked example, sample data
python3 breakeven.py demo --format json

python3 breakeven.py calc \
  --monthly-tokens 2e9 \
  --api-price-per-million 3 \
  --gpu-hourly 2 \
  --tokens-per-second 1000 \
  --gpus 2 --posttrain-cost 5000 --months 12 --utilization 0.5

python3 -m unittest -v                     # tests
```

`index.html` is the same calculator for a browser. Open the file directly; it
loads nothing from the network.

| Flag | Meaning | Default |
|---|---|---|
| `--monthly-tokens` | tokens generated per month | required |
| `--api-price-per-million` | API price per million tokens | required |
| `--gpu-hourly` | price of one GPU for one hour | required |
| `--tokens-per-second` | output rate of **one** GPU while generating | required |
| `--gpus` | GPUs provisioned all month | 1 |
| `--posttrain-cost` | one-off post-training spend | 0 |
| `--months` | horizon for totals | 12 |
| `--utilization` | fraction of GPU time actually generating, (0, 1] | 0.5 |

Use one currency throughout.

## Formulas

A month is 730 hours.

| Quantity | Formula |
|---|---|
| API monthly | `monthly_tokens / 1e6 * api_price` |
| Self-host monthly | `gpus * gpu_hourly * 730` |
| Busy GPU-hours | `monthly_tokens / (tokens_per_second * 3600)` |
| Token capacity | `gpus * 730 * utilization * 3600 * tokens_per_second` |
| GPUs required | `ceil(busy_hours / (730 * utilization))` |
| Break-even tokens | `self_host_monthly / api_price * 1e6` |
| Payback months | `posttrain_cost / (api_monthly - self_host_monthly)` |
| API total | `api_monthly * months` |
| Self-host total | `self_host_monthly * months + posttrain_cost` |

**Cost is for provisioned time.** You pay for all 730 hours of each GPU, so
utilization does not reduce the bill. It limits how many tokens those hours can
produce.

**Capacity.** The warning appears when busy hours exceed
`730 * gpus * utilization`. The configured GPUs then cannot serve the load, so no
payback is reported for them. The output shows the cost with the required number
of GPUs instead (`sized` in JSON).

**Payback** is "never" (`null` in JSON) when self-hosting saves nothing each
month. It can be longer than `--months`; compare the two.

**Break-even** is for the GPU count you chose. If it is above that count's
capacity, the tool says it cannot be reached.

## Sample data

`demo` and the page defaults use made-up inputs: 2,000,000,000 tokens/month, API
price 3 per million, GPU 2 per hour, 1,000 tokens/s per GPU, 2 GPUs,
post-training 5,000, 12 months, utilization 0.5. They are not price quotes or
throughput benchmarks. Measure your own throughput and use your own prices.

## Limits

- Ignores engineering time, on-call and operations.
- Ignores accuracy differences. A cheaper model that does the job worse is not
  a like-for-like saving.
- Ignores egress, storage and networking.
- One blended token price: no separate input and output rates, caching or batch
  discounts. Input processing time is not modelled either, so set price and
  throughput to match your own token mix.
- Assumes steady load. Peaks can need more GPUs than the monthly average shows.
- No redundancy, price changes or discounting of future money.
- The GPUs are billed all month; autoscaling and scale-to-zero are not modelled.

## Screenshots

Sample data only. The inputs are made up for illustration, not quotes or benchmarks.

![Base model break-even calculator at high volume, where self-hosting is cheaper per month](screenshot.png)

![Base model break-even calculator at low volume, where the API is cheaper per month and post-training payback is never](screenshot-low-volume.png)
