# PromoAlign

PromoAlign helps retail marketing, merchandising, and store operations choose offers that fit shopper preferences, local demand, stock, and gross profit. The Python application runs locally. The source generates a synthetic retail experiment and trains a demand forecaster before serving the planner.

## Run locally

Use Python 3.12. Run these commands from the repository root.

```bash
python -m venv .venv
```

Activate the environment on Windows PowerShell with `.\.venv\Scripts\Activate.ps1`, or on macOS and Linux with `source .venv/bin/activate`. You can also use the environment's Python executable directly.

```bash
python -m pip install -r requirements.txt
python data.py
python preprocess.py
python models.py
python -m pytest -q
python -m streamlit run app.py
```

Open [localhost:8501](http://localhost:8501). The default run produces 20,000 customers, 40 products, 6 stores, 104 observation weeks, and 5,815,680 assignment rows. The processed panel has 199,680 offer cohorts, including full-price controls. Generated data, artifacts and campaign decisions are in the ignored `workspace/` directory. Training prints the held-out metrics. Run `python demo.py` for the four scenarios and the approval-to-learning flow in an isolated temporary directory.

## Deploy on Streamlit Community Cloud

Use repository `PraveenReddy-06/TcsHack`, branch `main`, and entry point `app.py`. The dependencies support Python 3.12, 3.13 and 3.14. On a clean deployment, the app generates its synthetic data, preprocesses it and trains the model on first launch. Keep the app open until the planner appears. The generated data and trained models are reused on later visits to the same running deployment. Cloud-hosted demo data and campaign decisions are stored on the running instance, so a rebuild can start a fresh workspace.

## Demo

| Scenario | Planner selection | Expected behavior |
|---|---|---|
| Popular product with low stock | Coastal Andhra → Vijayawada → Footwear → Velocity Running Shoes → Value seekers | The 10% offer is blocked for stockout risk. |
| Clearance | Coastal Andhra → Visakhapatnam → Footwear → Stride Walking Shoes → Value seekers → Clear stock | An eligible discount sells more units than the full-price comparison. Submit it with a Marketing comment. |
| Regional demand spike | Telangana → Hyderabad → Fitness → Core Training Mat → Value seekers → Clear stock | The adaptive model recommends 10% off and the history-only model recommends 30% off. |
| Full-price protection | Coastal Andhra → Visakhapatnam → Footwear → Stride Walking Shoes → Premium loyalists → inspect 10% off | The planner reports how many full-price shoppers are excluded and reserves stock for their expected full-price demand. |
| Verify missing stock | Telangana → Warangal → Footwear → City Loafers → inspect 10% off → Save draft | In **Store operations → Stock counts requested**, enter a verified on-hand count and comment. Marketing receives the recalculated draft in **Campaign status**. |

For clearance, submit from **Marketing planner**. **Campaign status** shows who has the campaign. In **Merchandising**, approve it to send it to **Store operations**, where the final approval is recorded. Add a comment for each amber approval. Open **Learning**, run the campaign and inspect predicted and observed sales for the 10% full-price holdout. Retrain a future candidate using uncensored simulated outcomes.

## Data and forecasting

The fixed-seed generator uses a Poisson basket draw. Its mean combines a product effect, store effect, annual season, local browsing signal, regional festival indicator, and a segment-specific price response. A bundle converts each qualifying basket to two units. Loyalty points affect purchase propensity separately. Assortments are active in all weeks. Stock limits observed sales, and censored SKU-store-weeks are flagged. Calibration receipts precede the 104 weeks and establish stable K-Means segment centers.

| Table | Core columns |
|---|---|
| Customers | Raw customer ID, home store, synthetic name and email |
| Products | Product ID, product, category, description, price, cost |
| Stores | Store ID, store name, region |
| Calibration and organic purchases | Raw customer ID, week, purchase facts; calibration establishes segments, organic receipts inform loyalty profiles |
| Offer assignments | Assignment ID, raw customer ID, product, store, week, eligible, offer or control, assignment date |
| Transactions | Assignment ID, customer, store, product, offer, week, observed units |
| Inventory | SKU/store/week, stock, safety stock, incoming units, arrival date/week, stockout flag, clearance target |
| Promotions | SKU/store/week, historical segment, randomized treatment, eligible count, control count |
| Web signals | SKU category/store/week, observation availability date, views, carts, local signal, spike indicator |
| Contact log | Customer, day, channel, status |
| Festival calendar | Region, week, date and festival indicator |

The pipeline hashes customer identifiers in derived customer tables and removes names and emails. Each eligible assignment creates exposure, including when no purchase occurs. One assigned promotional offer is randomly drawn per weekly segment/product/store cohort, and eligible customers are randomly split into treatment and approximately 10% full-price control. The demand trainer sees aggregate cohorts, product attributes, and point-in-time features. The generated demand formula remains in the simulator.

K-Means uses standardized recency, frequency, spend, and discount-share features from the initial calibration window. Category lift uses a 30-day half-life. The demand model predicts units per assigned customer using Poisson histogram gradient boosting weighted by audience size. Straight percent discounts are monotonic. Bundles and points have distinct features. Both weeks of the forecast share the same observed demand, affinity and browsing snapshot, with calendar effects specific to each week. TF-IDF similarity supports existing products and description queries.

Evaluation uses weeks 0–77 for training, 78–90 as a separate validation window and 91–103 as the test window. The fixed hyperparameters do not use the test signal or the validation window. Baseline and model metrics use the same uncensored test rows and known assigned audience counts. The last-four-weeks baseline takes the recent average rate times that audience. The history-only model omits browsing, current affinity, and the latest four weeks of sales from its features.

| Held-out forecast | MAE, units | WAPE | WAPE during spikes |
|---|---:|---:|---:|
| Last four weeks | 5.03 | 32.30% | 43.43% |
| History-only model | 3.88 | 24.91% | 39.73% |
| Adaptive model | 3.02 | 19.41% | 16.61% |

These are results from the default fixed seed on 22,728 held-out cohorts, including 2,144 spike rows. The Model quality screen reads the actual metrics and permutation importance from the current training run.

## Decisions and readiness

| Team | Green | Amber | Red |
|---|---|---|---|
| Marketing, gross profit uplift vs. full price | At least 10% | Positive and below 10% | Zero, negative or unavailable |
| Merchandising, margin after reward cost | At least 20% | 15% to below 20% | Below 15% |
| Store operations, peak weekly demand ÷ available stock | Below 80% | 80%–100% | Above 100%, or unknown stock |

Marketing creates and modifies campaigns. Submitting a draft counts as Marketing approval and sends the unchanged plan to the Merchandising queue. Merchandising approval moves it to the Store operations queue. Reviewers see the submitted offer and their team’s metrics. A change request routes it back to Marketing in **Campaign status**, and a rejection closes the review. Store operations verifies missing stock in a separate queue before submission. A red check blocks submission and approval, and each amber team must include a comment when approving. Requesting changes, rejecting, modifying, and verifying stock require comments. Modifying or verifying stock creates a new draft revision and clears existing approvals. Every recorded action has a timestamp, team, revision and comment.

The engine applies full-price protection and the rolling two-contacts-per-14-days maximum before forecasting. It caps sales against shared stock after safety stock, confirmed arrivals, existing commitments, and demand from excluded shoppers. Stock earmarked for a later week cannot be consumed early. Expected incremental gross profit is candidate gross profit less full-price gross profit, outreach and rewards. The budget limits outreach and reward spending. Discount cost is already included in sale price. A group can be ranked by incremental profit, units cleared or historical repeat purchase by segment and observed offer. Sales are recorded weekly, and repeat purchase uses the next observed purchase date within 60 days in the same category.

Templates provide verifiable wording and show blocked offers. Setting `PROMOALIGN_LLM_KEY` enables an optional OpenAI request when the user clicks the summary button. The model selects one precomputed explanation to emphasize. Output is accepted only as a recognized fact key. Set `PROMOALIGN_LLM_MODEL` to override the default model name. The core app runs without an API key.

## Limitations

- Synthetic data and segment-level personalization. Cohort rates assume the remaining eligible audience has a comparable demand rate within the same segment.
- No product cannibalization or purchase pull-forward. Excluding stockout weeks can bias estimates toward periods with adequate supply.
- The demo plans two weeks from a fixed launch snapshot. Local roles are simulated, and the JSON workflow is intended for one Streamlit server process.
- The 60-day repeat estimate is descriptive. The simulated holdout reports incremental response and profit for the simulated campaign. Retraining saves a future candidate so follow-up outcomes cannot leak into the original launch forecasts or backtest.
