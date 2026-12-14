"""Construct point-in-time, auditable training and planner inputs."""

import argparse
import hashlib
from functools import lru_cache

import numpy as np
import pandas as pd
from sklearn.cluster import KMeans
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from threadpoolctl import threadpool_limits

from config import DATA, SEED, SEGMENT_NAMES, WEEKS

KEY = ["store_id", "product_id", "segment"]
ARM = KEY + ["week", "offer"]
RFM = ["recency", "frequency", "spend", "discount_share"]


@lru_cache(maxsize=50000)
def hash_id(raw):
    return hashlib.sha256(f"promoalign-demo-v1:{raw}".encode()).hexdigest()[:24]


def read(path, name, **kwargs):
    plain = path / f"{name}.csv"
    return pd.read_csv(plain if plain.exists() else path / f"{name}.csv.gz", **kwargs)


def fit_segments(customers, receipts):
    """Fit on the enrollment lookback only. Week zero starts after the last receipt."""
    if not receipts["week"].lt(0).all():
        raise ValueError("Segmentation calibration must precede the observation window.")
    traits = receipts.groupby("customer_id").agg(
        recency=("week", "max"), frequency=("week", "size"),
        spend=("amount", "sum"), discount_share=("discounted", "mean"),
    ).reindex(customers["customer_id"])
    traits["recency"] = -traits["recency"].fillna(-14)
    traits = traits.fillna(0).reset_index()
    pipeline = make_pipeline(StandardScaler(), KMeans(4, n_init=10, random_state=SEED))
    with threadpool_limits(limits=2):
        traits["cluster"] = pipeline.fit_predict(traits[RFM])
    centers = traits.groupby("cluster")[RFM].mean()
    value = centers["discount_share"].idxmax()
    remaining = centers.drop(index=value)
    premium = remaining["spend"].idxmax()
    occasional, regular = remaining.drop(index=premium).sort_values("frequency").index
    mapping = dict(zip([value, occasional, regular, premium], SEGMENT_NAMES))
    traits["segment"] = traits.pop("cluster").map(mapping)
    return traits, pipeline, mapping


def lag_features(panel):
    """Rolling rates use fully observed prior weeks for the relevant candidate arm."""
    weekly = panel.sort_values(KEY + ["week"]).copy()
    groups = weekly.groupby(KEY, sort=False)
    for field, destination in [("hist_rate", "lag4"), ("hist_rate", "lag12")]:
        window = int(destination[3:])
        weekly[destination] = groups[field].transform(
            lambda x: x.shift(5 if window == 12 else 1).rolling(window, min_periods=1).mean()
        )
    return weekly


def add_offer_features(rows):
    rows = rows.copy()
    rows["discount"] = rows["offer"].map({"none": 0.0, "off10": .1, "off20": .2, "off30": .3, "bundle": 0.0, "points": 0.0})
    rows["bundle"] = rows["offer"].eq("bundle").astype(int)
    rows["points"] = rows["offer"].eq("points").astype(int)
    angle = 2 * np.pi * rows["week"] / 52
    rows["season_sin"], rows["season_cos"] = np.sin(angle), np.cos(angle)
    return rows


def affinity_features(panel):
    """Compute category lift using prior observed transactions at a 30-day half-life."""
    prior = panel.groupby(["week", "segment", "category"], as_index=False).units.sum()
    weeks = sorted(prior.week.unique())
    wide = prior.pivot(index="week", columns=["segment", "category"], values="units").reindex(weeks).fillna(0)
    decayed = wide.ewm(halflife=30 / 7, adjust=False).mean().shift().fillna(0)
    overall = decayed.T.groupby(level="category").sum().T
    seg_totals = decayed.T.groupby(level="segment").sum().T
    result = {}
    for segment, category in decayed:
        share = (decayed[segment, category] + 1) / (seg_totals[segment] + len(overall.columns))
        market_share = (overall[category] + 1) / (overall.sum(axis=1) + len(overall.columns))
        result[(segment, category)] = share / market_share
    return pd.DataFrame(result, index=wide.index).rename_axis(columns=["segment", "category"]).stack(
        ["segment", "category"], future_stack=True
    ).rename("affinity").reset_index()


def preprocess(path=DATA):
    raw = path / "raw"
    customers = read(raw, "customers", usecols=["customer_id", "store_id"])
    history = read(raw, "customer_history")
    traits, pipeline, mapping = fit_segments(customers, history)
    import joblib
    path.mkdir(parents=True, exist_ok=True)
    joblib.dump({"pipeline": pipeline, "names": mapping, "trained_before_week": 0}, path / "segments.joblib")
    amounts = read(raw, "transactions")
    quantities = amounts.set_index("assignment_id")["units"]
    membership = traits.set_index("customer_id")["segment"]
    blocks = []
    for assignments in read(raw, "offer_assignments", chunksize=300000):
        assignments = assignments[assignments["eligible"]].copy()
        assignments["segment"] = assignments.customer_id.map(membership)
        assignments["units"] = assignments.assignment_id.map(quantities).fillna(0).astype(int)
        blocks.append(assignments.groupby(ARM, as_index=False).agg(units=("units", "sum"), audience=("units", "size")))
    panel = pd.concat(blocks).groupby(ARM, as_index=False).sum()
    inventory = read(raw, "inventory")
    inventory["stock_missing"] = inventory.stock.isna()
    inventory.to_csv(path / "inventory.csv", index=False)
    web = read(raw, "web_logs")
    products = read(raw, "products")
    base = panel.merge(products[["product_id", "category"]], on="product_id")
    keys = products[["product_id", "category"]].merge(read(raw, "stores"), how="cross").merge(
        pd.DataFrame({"segment": SEGMENT_NAMES}), how="cross")
    future = keys[KEY + ["category"]].merge(pd.DataFrame({"week": [WEEKS, WEEKS + 1]}), how="cross")
    future["units"] = 0
    base["rate"] = base.units / base.audience
    weekly = base.groupby(KEY + ["week"], as_index=False).agg(units=("units", "sum"), audience=("audience", "sum"))
    weekly = pd.concat([weekly, future.drop(columns="category").assign(audience=0)], ignore_index=True)
    weekly = weekly.merge(inventory[["store_id", "product_id", "week", "stockout", "stock_missing"]],
                          how="left", on=["store_id", "product_id", "week"])
    weekly["hist_rate"] = (weekly.units / weekly.audience.replace(0, np.nan)).mask(weekly.stockout)
    weekly = lag_features(weekly)
    # Both forecast weeks reuse the demand observations available at campaign start.
    locked = weekly.loc[weekly.week.eq(WEEKS), KEY + ["lag4", "lag12"]]
    for col in ["lag4", "lag12"]:
        mask = weekly.week.eq(WEEKS + 1)
        weekly.loc[mask, col] = weekly.loc[mask, KEY].merge(locked, on=KEY, how="left")[col].to_numpy()
    affinities = affinity_features(pd.concat([base, future], ignore_index=True))
    affinity_locked = affinities.loc[affinities.week.eq(WEEKS)].assign(week=WEEKS + 1)
    affinities = pd.concat([affinities.loc[affinities.week.ne(WEEKS + 1)], affinity_locked])
    data = pd.concat([base, future.assign(offer="none", audience=0)], ignore_index=True).merge(
        weekly[KEY + ["week", "lag4", "lag12", "stockout", "stock_missing"]], on=KEY + ["week"])
    data = data.merge(affinities, on=["week", "segment", "category"])
    data = data.merge(web, on=["week", "store_id", "category"])
    data = data.merge(read(raw, "stores"), on="store_id")
    data = data.merge(read(raw, "festival_calendar")[["region", "week", "festival"]], on=["region", "week"])
    data = add_offer_features(data)
    data.loc[data.week.lt(WEEKS)].to_csv(path / "panel.csv.gz", index=False)
    data.loc[data.week.ge(WEEKS)].to_csv(path / "forecast.csv", index=False)

    shoppers = customers.merge(traits[["customer_id", "segment"]], on="customer_id")
    amounts = pd.concat([amounts, read(raw, "organic_purchases")], ignore_index=True)
    amounts["category"] = amounts.product_id.map(products.set_index("product_id").category)
    receipts = amounts.copy()
    receipts["full_price"] = receipts.offer.isin(["none", "points"])
    receipts["latest"] = receipts.week
    profiles = receipts.groupby(["customer_id", "category"], as_index=False).agg(
        full_price_share=("full_price", "mean"), latest=("latest", "max"), purchases=("latest", "size"))
    profiles = shoppers.merge(pd.DataFrame({"category": products.category.unique()}), how="cross").merge(
        profiles, on=["customer_id", "category"], how="left")
    profiles["full_price_buyer"] = profiles.full_price_share.ge(.8) & ((WEEKS - profiles.latest) * 7).le(90)
    profiles["customer"] = profiles.pop("customer_id").map(hash_id)
    profiles.to_csv(path / "profiles.csv.gz", index=False)
    contacts = read(raw, "contact_log")
    contacts["customer"] = contacts.pop("customer_id").map(hash_id)
    contacts.to_csv(path / "contacts.csv", index=False)

    buyer_keys = ["customer_id", "category", "week"]
    opportunities = amounts[buyer_keys].drop_duplicates().sort_values("week")
    opportunities["next_week"] = opportunities.groupby(["customer_id", "category"]).week.shift(-1)
    buyers = amounts.drop_duplicates(buyer_keys + ["offer"]).merge(opportunities, on=buyer_keys)
    # Purchases are observed weekly; 8 weeks is the conservative fully observed part of 60 days.
    buyers = buyers[buyers.week.lt(WEEKS - 9)].copy()
    buyers["repeated"] = (buyers.next_week - buyers.week).between(1, 8)
    buyers["segment"] = buyers.customer_id.map(membership)
    buyers["repeated"].groupby([buyers.segment, buyers.offer]).agg(["mean", "count"]).reset_index().to_csv(
        path / "repeat.csv", index=False)
    print(f"Preprocessed {len(panel):,} observed offer cohorts and {len(profiles):,} customer-category profiles.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--path", type=str, default=str(DATA))
    args = parser.parse_args()
    from pathlib import Path
    preprocess(Path(args.path))
