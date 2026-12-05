# Kestrel Home — Returns Risk (Variant A)

A local, explainable decision-support prototype for pre-dispatch return-risk scoring.

## Run locally (Python 3.10+)
```bash
python -m venv .venv
# Windows: .venv\Scripts\activate
# macOS/Linux: source .venv/bin/activate
pip install -r requirements.txt
uvicorn app:app --reload
```
Open http://127.0.0.1:8000. API docs: http://127.0.0.1:8000/docs
Health check: GET /health. Prediction: POST /predict with one order JSON.

No paid API key or external model service is used. Model inference runs locally.

## Example API request
```json
{
  "order_placed_at":"2026-12-05 10:30",
  "sales_channel":"web",
  "payment_mode":"cod",
  "discount_pct":20,
  "qty":1,
  "order_value_inr":4500,
  "promised_delivery_days":7,
  "delivery_pincode":"000000",
  "is_gift":"N",
  "customer_prior_orders":4,
  "customer_prior_returns":1,
  "delivery_note":"Call before delivery",
  "customer_city":"Pune",
  "customer_state":"MH",
  "shield_member":"N",
  "product_family":"Air Fryer",
  "product_model_name":"Kestrel Air Fryer Pro",
  "list_price_inr":6499,
  "warranty_months":12,
  "launch_date":"2023-09-07"
}
```
The reference context fields (customer_city/state/shield_member and product metadata) should be enriched by Kestrel's authenticated internal systems in production. They are optional and default to Unknown/0 in this demo. Do not expose customer reference exports in a public repository.

## What is included
- `predictions.csv`: required `order_id,score` output for all 2,096 unlabelled orders.
- `model.cbm`: trained CatBoost binary classifier.
- `app.py` and `static/index.html`: JSON scoring API and one-screen UI.
- `validation_metrics.json`: chronological holdout evidence.
- `memo_to_ritu.md`: non-technical decision memo.

## Modelling choices
- 10,504 unique historical orders after removing 651 duplicate order IDs; CRM copy retained ahead of partner-feed re-import.
- Chronological holdout: latest 20% by order timestamp (2,101 orders); earlier records used for validation training.
- Model: CatBoost, selected using holdout ROC-AUC with early stopping.
- Excluded `last_service_event_type`, `pickup_scheduled_at`, and `source`: service/pickup events may be written after a return is initiated, so they risk leaking the answer into a purported pre-dispatch model. `source` is a system provenance field and duplicates are resolved first.
- Free-text note is reduced to simple keyword/length features. No external LLM/API.
- `predictions.csv` scores are probabilities/ranks, not binary decisions.

## Validation (chronological holdout)
See `validation_metrics.json`. ROC-AUC and PR-AUC are the principal ranking measures. At the illustrative call threshold p >= 45/(1,150*0.35) = 11.18%, the holdout confusion matrix (TN, FP; FN, TP) is shown in the metrics file. Accuracy is not the sole objective because the return rate is only about 11.5%; a model predicting no returns would already be about 88.5% accurate while catching none.

## Operational recommendation
Do not automatically hold dispatch. Policy says holds over 24 hours lead to customer cancellation about 12% of the time. Start with a small confirmation-call pilot on high-score orders, preserve Shield relationships, and measure actual incremental prevention and cancellation. The 11.18% threshold is a first-pass economic break-even for a ₹45 call that prevents 35% of returns, before operational and segment effects.

## Limitations
- The holdout is one temporal slice; performance can drift.
- Data contains duplicate order IDs and potentially inconsistent gateway order values (as flagged in the email thread).
- Shield/customer/product enrichment in the API should be supplied by authenticated internal lookups; this demo defaults missing context.
- Business explanations are heuristic summaries, not causal explanations or per-row SHAP values.
- No claim of 95% accuracy. The holdout does not support that promise.
- The return-prevention pilot estimate is an assumption from policy, not a causal result of this model.
