"""Generate a deterministic retail experiment with observed sales constrained by stock.

The simulator draws baskets from a Poisson rate with product, store, season,
regional interest and segment-price response terms. Each offer is
assigned before purchase outcomes. Models are fitted to the resulting CSVs.
"""
import argparse
import gzip
from contextlib import ExitStack
from pathlib import Path

import numpy as np
import pandas as pd

from config import CATEGORIES, DATA, OFFERS, REGIONS, SEED, SEGMENT_NAMES, TREATMENTS, WEEKS, week_date
from preprocess import fit_segments

STORES = ("Vijayawada", "Visakhapatnam", "Hyderabad", "Warangal", "Tirupati", "Kurnool")
PRODUCT_NAMES = (
    "Velocity Running Shoes", "Stride Walking Shoes", "Trail Hiking Boots", "Canvas Sneakers",
    "City Loafers", "Studio Trainers", "Everyday Sandals", "Racing Flats",
    "Wave Headphones", "Pocket Speaker", "USB Hub", "Desk Webcam", "Power Bank",
    "Travel Charger", "Wireless Mouse", "Digital Clock",
    "Roasted Coffee", "Breakfast Oats", "Basmati Rice", "Green Tea", "Mixed Nuts",
    "Dark Chocolate", "Trail Mix", "Granola",
    "Woven Throw", "Linen Pillow", "Bath Towel", "Ceramic Mug", "Storage Basket",
    "Desk Lamp", "Glass Bottle", "Room Diffuser",
    "Core Training Mat", "Fitness Dumbbells", "Resistance Bands", "Yoga Blocks",
    "Foam Roller", "Training Bag", "Jump Rope", "Grip Trainer",
)


def expected_baskets(segment, product_id, store_id, week, offer_id, signal, festival):
    """Private simulator response surface. The trainer imports no generator functions."""
    segment_index = SEGMENT_NAMES.index(segment)
    elasticity = (2.9, 2.1, 1.7, .35)[segment_index]
    baseline = (.32, .30, .36, .39)[segment_index]
    sku = 1 + .23 * np.cos(product_id * 1.2)
    store = 1 + .09 * (store_id % 3)
    season = 1 + .20 * np.cos(2 * np.pi * (week - product_id % 13) / 52)
    offer = OFFERS[offer_id]
    response = np.exp(elasticity * offer.discount)
    if offer.bundle == 2:
        response *= .53
    if offer.points:
        response *= (1.08, 1.10, 1.16, 1.23)[segment_index]
    return float(baseline * sku * store * season * np.exp(.31 * signal)
                 * (1 + .27 * festival) * response)


def simulated_units(rng, audience, segment, product_id, store_id, week, offer, signal, festival):
    rate = expected_baskets(segment, product_id, store_id, week, offer, signal, festival)
    baskets = rng.poisson(rate, size=audience)
    return baskets * OFFERS[offer].bundle


def lookback(rng, customers):
    rows = []
    for customer in customers.itertuples(index=False):
        band = customer.customer_id % 4
        purchases = rng.integers(3, 7) + (0, -2, 4, 12)[band]
        for _ in range(purchases):
            week = -int(rng.integers(1, (9, 14, 7, 5)[band]))
            amount = round(float(rng.uniform(75, 115) * (1, .8, 1.5, 3.5)[band]), 2)
            discounted = int(rng.random() < (.86, .42, .32, .035)[band])
            rows.append((customer.customer_id, week, amount, discounted))
    return pd.DataFrame(rows, columns=["customer_id", "week", "amount", "discounted"])


def generate(path=DATA, n_customers=20000):
    if n_customers < 480:
        raise ValueError("Use at least 480 customers to populate the retail cohorts.")
    rng = np.random.default_rng(SEED)
    raw = path / "raw"
    raw.mkdir(parents=True, exist_ok=True)
    customers = pd.DataFrame({
        "customer_id": np.arange(n_customers), "store_id": np.arange(n_customers) // 4 % 6,
        "synthetic_name": [f"Shopper {i:05}" for i in range(n_customers)],
        "synthetic_email": [f"shopper{i:05}@example.invalid" for i in range(n_customers)],
    })
    stores = pd.DataFrame({"store_id": range(6), "store": STORES, "region": np.repeat(REGIONS, 2)})
    products = pd.DataFrame({
        "product_id": range(40), "product": PRODUCT_NAMES, "category": np.repeat(CATEGORIES, 8),
        "description": [f"{name} for everyday use in {CATEGORIES[i // 8]}. {('Lightweight durable premium', 'Compact practical essentials')[i % 2]}"
                        for i, name in enumerate(PRODUCT_NAMES)],
        "price": [float(640 + 40 * (i % 8) + 90 * (i // 8)) for i in range(40)],
    })
    products["cost"] = (products.price * np.tile([.53, .55, .61, .66, .62, .58, .72, .57], 5)).round(2)
    products.loc[32, "cost"] = round(float(products.loc[32, "price"]) * .40, 2)
    history = lookback(rng, customers)
    traits, _, _ = fit_segments(customers, history)
    membership = customers[["customer_id", "store_id"]].merge(traits[["customer_id", "segment"]], on="customer_id")
    pools = {key: rows.customer_id.to_numpy() for key, rows in membership.groupby(["store_id", "segment"])}
    organic_rng = np.random.default_rng(SEED + 7)
    organic = []
    for shopper in membership.itertuples(index=False):
        if shopper.segment == "Premium loyalists" and organic_rng.random() < .83:
            category = int(organic_rng.integers(5))
            for week in np.r_[organic_rng.integers(0, WEEKS - 12, 70), organic_rng.integers(WEEKS - 12, WEEKS, 17)]:
                organic.append((shopper.customer_id, shopper.store_id, category * 8 + int(organic_rng.integers(8)),
                                int(week), "none", 1))
    pd.DataFrame(organic, columns=["customer_id", "store_id", "product_id", "week", "offer", "units"]).to_csv(
        raw / "organic_purchases.csv", index=False)
    for name, df in [("customers", customers), ("products", products), ("stores", stores), ("customer_history", history)]:
        df.to_csv(raw / f"{name}.csv", index=False)

    by_store = {key: rows.customer_id.to_numpy() for key, rows in customers.groupby("store_id")}
    inventory, calendar, web_logs, promotions, contacts = [], [], [], [], []
    next_id = 0
    launch_signals = {}
    with ExitStack() as stack:
        assignments_file = stack.enter_context(gzip.open(raw / "offer_assignments.csv.gz", "wt", compresslevel=2))
        receipts_file = stack.enter_context(gzip.open(raw / "transactions.csv.gz", "wt", compresslevel=2))
        for week in range(WEEKS + 2):
            as_of = min(week, WEEKS)
            seasonal = {region: int((week + j * 2) % 26 in (4, 5, 16, 17)) for j, region in enumerate(REGIONS)}
            for region, indicator in seasonal.items():
                calendar.append((region, week, week_date(week), indicator))
            for store_id in range(6):
                region = REGIONS[store_id // 2]
                signals = {}
                for category_id, category in enumerate(CATEGORIES):
                    pulse = (as_of + store_id // 2 * 3 + category_id * 2) % 15 in (3, 4)
                    demo_pulse = as_of == WEEKS and store_id == 2 and category_id == 4
                    signal = round(float((1.8 if pulse else 0) + (2.75 if demo_pulse else 0)
                                         + rng.normal(0, .18)), 4)
                    key = (store_id, category)
                    if week == WEEKS:
                        launch_signals[key] = signal
                    if week > WEEKS:
                        signal = launch_signals[key]
                    signals[category] = signal
                    web_logs.append((week, store_id, category, week_date(as_of - 1), signal,
                                     round(1000 * np.exp(.19 * signal)), round(95 * np.exp(.34 * signal)),
                                     int(signal > 1.3)))
                assignment_rows, receipt_rows = [], []
                for product_id, category in enumerate(products.category):
                    stock = int(rng.integers(118, 390))
                    incoming = int(rng.integers(10, 45)) if rng.random() < .16 else 0
                    arrival = week + 1
                    safety = int(rng.integers(8, 22))
                    missing = rng.random() < .015
                    if week >= WEEKS:
                        stock, safety, incoming, missing = 430, 20, 0, False
                        conditions = {(0, 0): (24, 19, 0), (1, 1): (1600, 20, 0), (2, 32): (2850, 16, 0), (4, 36): (540, 20, 200)}
                        if (store_id, product_id) in conditions:
                            stock, safety, incoming = conditions[store_id, product_id]
                        if (store_id, product_id) == (3, 4):
                            missing = True
                    stockout = False
                    if week < WEEKS:
                        exposure = []
                        for segment in SEGMENT_NAMES:
                            pool = pools.get((store_id, segment), np.array([], dtype=int))
                            size = min(len(pool), 58)
                            if size < 2:
                                continue
                            selected = rng.choice(pool, size=size, replace=False)
                            treatment = rng.choice(TREATMENTS)
                            number_control = max(1, round(.1 * size))
                            offer_ids = np.repeat(treatment, size).astype(object)
                            offer_ids[:number_control] = "none"
                            promotions.append((week, store_id, product_id, segment, treatment, size, number_control))
                            for offer in ("none", treatment):
                                ids = selected[offer_ids == offer]
                                # Loyalty groups often self-select full-price channels outside assigned campaigns;
                                # assigned offers remain randomized across cohorts.
                                units = simulated_units(rng, len(ids), segment, product_id, store_id, week,
                                                        offer, signals[category], seasonal[region])
                                exposure.extend(zip(ids.tolist(), [offer] * len(ids), units.tolist()))
                        rng.shuffle(exposure)
                        remaining = stock
                        for customer, offer, demand in exposure:
                            assignment_rows.append((next_id, customer, store_id, product_id, week, True, offer, week_date(week)))
                            sold = min(remaining, demand)
                            sold -= sold % OFFERS[offer].bundle
                            stockout |= sold < demand
                            remaining -= sold
                            if sold:
                                receipt_rows.append((next_id, customer, store_id, product_id, week, offer, sold))
                            next_id += 1
                        # Log one untargeted shopper outside this SKU's assigned audience.
                        exposed = {customer for customer, _, _ in exposure}
                        ineligible = next((customer for customer in by_store[store_id] if customer not in exposed), None)
                        if ineligible is not None:
                            assignment_rows.append((next_id, ineligible, store_id, product_id, week, False, "ineligible", week_date(week)))
                            next_id += 1
                    inventory.append((week, store_id, product_id, np.nan if missing else stock, incoming,
                                      arrival, week_date(arrival), safety, stockout, stock * .34))
                if week < WEEKS:
                    for rows, handle, columns in [
                        (assignment_rows, assignments_file,
                         ["assignment_id", "customer_id", "store_id", "product_id", "week", "eligible", "offer", "assigned_at"]),
                        (receipt_rows, receipts_file,
                         ["assignment_id", "customer_id", "store_id", "product_id", "week", "offer", "units"]),
                    ]:
                        pd.DataFrame.from_records(rows, columns=columns).to_csv(
                            handle, index=False, header=week == store_id == 0)
            if week >= WEEKS - 3 and week < WEEKS:
                for customer in rng.choice(n_customers, size=n_customers // 12, replace=False):
                    day = int(rng.integers(7))
                    contacts.append((int(customer), week * 7 + day, "email", "sent"))
    for name, rows, columns in [
        ("inventory", inventory, ["week", "store_id", "product_id", "stock", "incoming", "arrival_week", "arrival_date",
                                  "safety", "stockout", "target_stock"]),
        ("promotions", promotions, ["week", "store_id", "product_id", "historical_segment", "offer", "eligible", "control"]),
        ("web_logs", web_logs, ["week", "store_id", "category", "known_at", "web_signal", "views", "add_to_cart", "regional_spike"]),
        ("contact_log", contacts, ["customer_id", "day", "channel", "status"]),
        ("festival_calendar", calendar, ["region", "week", "date", "festival"]),
    ]:
        pd.DataFrame(rows, columns=columns).to_csv(raw / f"{name}.csv", index=False)
    print(f"Generated {n_customers:,} customers, 40 products, 6 stores, {WEEKS} weeks, {next_id:,} assignments.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--path", type=Path, default=DATA)
    parser.add_argument("--customers", type=int, default=20000)
    options = parser.parse_args()
    generate(options.path, options.customers)
