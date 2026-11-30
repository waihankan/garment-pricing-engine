# Garment Pricing Engine

Estimate a garment’s brand and full-retail price from one front-view photo and its category. If you already have a brand or brand probabilities, you can use the valuation engine on CPU.

## Use the API

Use Python 3.11 and a CUDA-enabled GPU for photo inference. Install the pinned requirements and set the artifact location **before importing** the API.

```bash
python -m pip install -r requirements.txt
export GARMENT_STUDY=../private-study-artifacts
python -m pytest -q
```

```python
from inference_api import predict_brand, predict_garment, predict_price_quantiles

# CPU valuation accepts a canonical brand, "unknown", or joint probabilities.
category_price = predict_price_quantiles("unknown", "jacket")
blend = predict_price_quantiles({"prada": 0.6}, "jacket")  # 40% category weight

# Choose one entry point depending on the outputs you need.
brand = predict_brand("jacket.jpg", "jacket")
print(brand["brand"], brand["conservative_brand"], brand["p_known"])
print(predict_price_quantiles(brand, "jacket")["usd"])

garment = predict_garment("jacket.jpg", "jacket")
print(garment["quantiles"]["usd"], garment["percentile"], garment["predicted_usd"])
```

Categories are `jacket`, `shirt`, `pants`, `shorts` and `dress`. Quantiles are p10, p25, p50, p75 and p90 in USD and natural-log USD. The end-to-end estimate uses an additional masked-image model to place the item within the price distribution.

## External artifacts

Point `GARMENT_STUDY` to the root of the trusted frozen study bundle. The relative layout below lists what each entry point adds.

| Entry point | Required files beneath the artifact root |
|---|---|
| Valuation | `output/price_lock.json`, `frozen/brand_families.csv`, and the selected catalog tables. `frozen/E1.parquet` holds Non-Farfetch Retailers (5 stores). `frozen/E2.parquet` supplies the additional listings for All External Stores (+ External Farfetch). |
| Brand recognition | `stage1_v2/siglip/` pretrained vision model, plus `stage1_v2/artifacts/` containing `candidate.json`, its named head checkpoint, `validation.json`, `spatial.pt`, `gate.joblib` and `train_gallery.npz`. |
| End-to-end garment | Both sets above, plus the positioning encoder in `model/` and `output/localizer.npz`, `output/position.npz` and `output/stage3_lock.json`. |

Use a normal image path for a new item. Package imports and fixture tests work without the bundle. The optional catalog integration test requires the frozen catalog. The photo smoke test requires the visual bundle, CUDA and the vision dependencies.

## Results on 14,139 held-out photos

**Valuation.** With the true brand supplied, adding external Farfetch listings reduced mean five-quantile log-price error from **0.16159 to 0.11626**. Brand/category pairs with at most five non-Farfetch products accounted for **81.2%** of that gain. Verified parent houses supplied price evidence for sparse sub-labels, with uncertain average benefit. At 30 matched products per source, Farfetch still had lower error, although assortment and market differences limit causal attribution. [Valuation report](docs/VALUATION_REPORT.md)

![Five pricing strategies and error reduction by brand coverage](assets/task2_valuation_summary.png)

**Brand recognition.** The 384px detector raised recall for brands with one to five training photos from **8.62% to 36.62%**. Its conservative decision accepted **19.36%** of photos at **90.94%** precision (95% family-bootstrap interval **83.36–95.91%**). The default decision accepted **21.27%** at **87.57%** precision. [Recognition report](docs/BRAND_DETECTIVE_V2.md)

![Risk versus coverage and change in pricing error with v2 recognition](assets/test_results_v2.png)
