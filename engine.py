"""Evaluate, reserve, approve and simulate two-week campaigns."""
import hashlib
import json
import os
import threading
import uuid
from datetime import datetime, timezone
from pathlib import Path
from tempfile import NamedTemporaryFile

import joblib
import numpy as np
import pandas as pd

from config import CONTACT_COST, DATA, DEFAULT_BUDGET, MIN_MARGIN, OFFERS, POINT_COST, SEED, TEAMS, WEEKS, week_date
from models import predict
from preprocess import read

LOCK = threading.RLock()


def net_unit_price(price, offer):
    return round(price * (1 - OFFERS[offer].discount), 2)


def unit_margin(price, cost, reward=0):
    return (price - cost - reward) / price if price else 0


def projected_profit(units, price, cost, contacts=0, rewards=0):
    return round(units * (price - cost) - contacts - rewards, 2)


def cap_demand(demand, opening, arrivals, reservations):
    """Use a single stock pool. Existing reservations take precedence."""
    remaining = float(opening)
    sold, available = [], []
    future_reserve = 0.0
    keep = [0.0] * len(reservations)
    for index in range(len(reservations) - 1, -1, -1):
        keep[index] = future_reserve
        future_reserve = max(0.0, future_reserve + reservations[index] - arrivals[index])
    for expected, incoming, reserved, future in zip(demand, arrivals, reservations, keep, strict=True):
        remaining += incoming
        remaining -= min(max(remaining, 0.0), reserved)
        free = max(0.0, remaining - future)
        available.append(free)
        sold.append(min(expected, free))
        remaining -= sold[-1]
    return sold, available


def better_offer(row, goal):
    field = {"Grow profit": "extra_profit", "Clear stock": "extra_units", "Build loyalty": "repeat_gain"}[goal]
    return (-float(row[field]), -float(row["extra_profit"]), row["offer"])


def empty_state():
    return {"campaigns": [], "stock_confirmations": {}}


def now():
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def read_state(path):
    state_file = path / "campaigns.json"
    with LOCK:
        return json.loads(state_file.read_text(encoding="utf-8")) if state_file.is_file() else empty_state()


def write_state(path, state):
    path.mkdir(exist_ok=True, parents=True)
    with NamedTemporaryFile(mode="w", encoding="utf-8", dir=path, delete=False) as stream:
        json.dump(state, stream, indent=2, allow_nan=False)
        stream.flush()
        os.fsync(stream.fileno())
        temp = Path(stream.name)
    try:
        temp.replace(path / "campaigns.json")
    finally:
        temp.unlink(missing_ok=True)


def approval_ready(campaign):
    return all(campaign["reviews"].get(team, {}).get("decision") == "Approved" for team in TEAMS)


def next_reviewer(campaign):
    """Derive the current review stage from persisted approvals, including older campaigns."""
    if (campaign["status"] != "Pending"
            or campaign["reviews"].get(TEAMS[0], {}).get("decision") != "Approved"):
        return None
    return next((team for team in TEAMS[1:]
                 if campaign["reviews"].get(team, {}).get("decision") != "Approved"), None)


def readiness(uplift, margin, ratio, budget_ok=True, has_audience=True):
    return {
        "Marketing": "Red" if uplift is None or uplift <= 0 or not budget_ok or not has_audience else
                     "Amber" if uplift < .10 else "Green",
        "Merchandising": "Red" if margin < MIN_MARGIN else "Amber" if margin < .20 else "Green",
        "Store operations": "Red" if ratio is None or ratio > 1 else "Amber" if ratio >= .80 else "Green",
    }


def log_action(campaign, team, action, comment):
    campaign["log"].append({"at": now(), "team": team, "action": action, "comment": comment.strip(),
                            "revision": campaign["revision"]})


def require_ready(estimate, team, comment):
    if not estimate["eligible_to_approve"]:
        raise ValueError("Approval blocked: " + ", ".join(estimate["flags"] or ["Choose a promotion"]))
    if estimate["readiness"][team] == "Amber" and not comment.strip():
        raise ValueError(f"{team} readiness is amber. Add a comment to proceed.")


def contact_eligible(customer, contact_days, start_day):
    # A proposed contact may not cause any 14-day window containing it to exceed two.
    existing = sorted(day for day in contact_days.get(customer, []) if abs(day - start_day) < 14)
    return not any(max(first, second, start_day) - min(first, second, start_day) < 14
                   for first, second in zip(existing, existing[1:]))


class Planner:
    def __init__(self, path=DATA):
        self.path = Path(path)
        self.products = read(self.path / "raw", "products").set_index("product_id")
        self.stores = read(self.path / "raw", "stores").set_index("store_id")
        self.inventory = read(self.path, "inventory").query("week == @WEEKS").set_index(["store_id", "product_id"])
        self.features = read(self.path, "forecast").sort_values("week").reset_index(drop=True)
        self.profiles = read(self.path, "profiles")
        self.contacts = read(self.path, "contacts").groupby("customer").day.agg(list).to_dict()
        repeats = read(self.path, "repeat")
        self.repeat = repeats.set_index(["segment", "offer"])["mean"].to_dict()
        self.bundle = joblib.load(self.path / "models.joblib")
        for mode in ("adaptive", "history_only"):
            for offer in OFFERS:
                self.features[f"{mode}_{offer}"] = predict(self.bundle, self.features, offer, mode)
        self.predictors = dict(tuple(self.features.groupby(["store_id", "product_id", "segment"], sort=False)))
        self.audiences = dict(tuple(self.profiles.groupby(["store_id", "category", "segment"], sort=False)))

    def campaigns(self):
        return read_state(self.path)["campaigns"]

    def active(self, campaigns, ignore=None):
        return [item for item in campaigns if item["id"] != ignore
                and item["status"] in {"Approved", "Simulated"}]

    def evaluate(self, store_id, product_id, segment, offer, budget=DEFAULT_BUDGET,
                 mode="adaptive", campaigns=None, ignore=None, stock_confirmations=None):
        if not np.isfinite(budget) or budget < 0:
            raise ValueError("Budget must be a finite nonnegative amount.")
        if campaigns is None or stock_confirmations is None:
            state = read_state(self.path)
            campaigns = state["campaigns"] if campaigns is None else campaigns
            stock_confirmations = state.get("stock_confirmations", {}) if stock_confirmations is None else stock_confirmations
        product = self.products.loc[product_id]
        stock = self.inventory.loc[(store_id, product_id)]
        verified = stock_confirmations.get(f"{store_id}:{product_id}")
        on_hand = stock.stock if verified is None else verified["quantity"]
        feature = self.predictors[(store_id, product_id, segment)]
        audience = self.audiences.get((store_id, product.category, segment), self.profiles.iloc[:0])
        active = self.active(campaigns, ignore)
        contacts = {customer: list(days) for customer, days in self.contacts.items()}
        earmarked = set()
        reserved = np.zeros(2)
        for other in active:
            estimate = other["estimate"]
            if estimate["offer"] != "none":
                for customer in other["audience"]:
                    contacts.setdefault(customer, []).append(WEEKS * 7)
            if (estimate["store_id"], estimate["product_id"]) == (store_id, product_id):
                reserved += estimate["reserved_by_week"]
                if estimate["segment"] == segment:
                    earmarked.update(audience.customer)
        eligible, full_price, contact_limited = [], 0, 0
        for customer, loyal in zip(audience.customer, audience.full_price_buyer):
            if customer in earmarked:
                continue
            if offer != "none" and OFFERS[offer].discount and loyal:
                full_price += 1
            elif offer != "none" and not contact_eligible(customer, contacts, WEEKS * 7):
                contact_limited += 1
            else:
                eligible.append(customer)
        organic = set(audience.customer).difference(eligible, earmarked)
        full_rate = feature[f"{mode}_none"].to_numpy()
        campaign_rate = feature[f"{mode}_{offer}"].to_numpy()
        expected = campaign_rate * len(eligible)
        expected_baseline = full_rate * len(eligible)
        organic_demand = full_rate * len(organic)
        missing = bool(pd.isna(on_hand))
        opening = 0 if missing else float(on_hand) - float(stock.safety)
        arrivals = [0.0, 0.0]
        delta = int(stock.arrival_week) - WEEKS
        if delta < 2:
            arrivals[max(0, delta)] = float(stock.incoming)
        capacity_reservations = reserved + organic_demand
        sold, available = cap_demand(expected, opening, arrivals, capacity_reservations)
        full_sold, _ = cap_demand(expected_baseline, opening, arrivals, capacity_reservations)
        price, cost = net_unit_price(float(product.price), offer), float(product.cost)
        reward_unit = POINT_COST if OFFERS[offer].points else 0
        outreach = CONTACT_COST * len(eligible) if offer != "none" else 0
        reward = reward_unit * sum(sold)
        profit = projected_profit(sum(sold), price, cost, outreach, reward)
        baseline = projected_profit(sum(full_sold), float(product.price), cost)
        margin = unit_margin(price, cost, reward_unit)
        extra_profit = round(profit - baseline, 2)
        shortfall = max(0.0, float(expected.sum() - sum(sold)))
        uplift = extra_profit / baseline if baseline > 0 else None
        ratios = [wanted / available_units if available_units else (float("inf") if wanted else 0.0)
                  for wanted, available_units in zip(expected, available, strict=True)]
        ratio = max(ratios)
        budget_ok = outreach + reward <= budget
        colors = readiness(uplift, margin, None if missing else ratio, budget_ok, bool(eligible))
        flags = []
        if missing:
            flags.append("Verify missing stock")
        elif ratio > 1:
            flags.append("Stockout risk: forecast exceeds available stock")
        if price < cost or margin < MIN_MARGIN:
            flags.append("Margin below 15% or price below cost")
        if not budget_ok:
            flags.append("Budget exceeded")
        if not eligible:
            flags.append("No eligible shoppers")
        if offer != "none" and (uplift is None or uplift <= 0):
            flags.append("No incremental gross profit")
        repeat = self.repeat.get((segment, offer), self.repeat.get((segment, "none"), 0.0))
        full_repeat = self.repeat.get((segment, "none"), 0.0)
        row = {
            "store_id": int(store_id), "product_id": int(product_id), "segment": segment, "offer": offer,
            "mode": mode, "budget": float(budget), "eligible": len(eligible), "full_price": full_price,
            "contact_limited": contact_limited, "demand": float(expected.sum()),
            "no_offer_demand": float(expected_baseline.sum()), "sold": float(sum(sold)),
            "sold_by_week": [float(x) for x in sold], "available_by_week": [float(x) for x in available],
            "reserved_by_week": [float(sold_units + organic_units) for sold_units, organic_units in zip(sold, organic_demand)],
            "readiness": colors, "uplift": uplift, "stock_ratio": float(ratio) if np.isfinite(ratio) and not missing else None,
            "organic_reserved": float(sum(organic_demand)), "extra_units": float(sum(sold) - sum(full_sold)),
            "price": price, "cost": cost, "margin": margin, "extra_profit": extra_profit,
            "offer_profit": profit, "baseline_profit": baseline, "contact_cost": outreach, "reward_cost": reward,
            "shortfall": shortfall, "repeat": float(repeat), "repeat_gain": float(repeat - full_repeat),
            "rates": campaign_rate.tolist(), "control_rates": full_rate.tolist(),
            "flags": flags, "eligible_to_approve": "Red" not in colors.values() and not flags and offer != "none",
            "affinity": float(feature.affinity.iloc[0]), "web_signal": float(feature.web_signal.iloc[0]),
            "regional_spike": bool(feature.regional_spike.iloc[0]),
            "stock": None if missing else float(on_hand), "safety": float(stock.safety),
            "incoming": float(stock.incoming), "arrival": str(stock.arrival_date),
        }
        return row, eligible

    def rank(self, store_id, product_id, segment, budget=DEFAULT_BUDGET, goal="Grow profit", mode="adaptive", campaigns=None):
        campaigns = self.campaigns() if campaigns is None else campaigns
        rows = [self.evaluate(store_id, product_id, segment, offer, budget, mode, campaigns)[0] for offer in OFFERS]
        return sorted(rows, key=lambda row: (not row["eligible_to_approve"], *better_offer(row, goal)))

    def _draft(self, store_id, product_id, segment, offer, budget, state):
        if offer not in OFFERS or offer == "none":
            raise ValueError("Choose a promotional offer.")
        estimate, audience = self.evaluate(store_id, product_id, segment, offer, budget,
                                           campaigns=state["campaigns"],
                                           stock_confirmations=state.get("stock_confirmations", {}))
        campaign = {"id": uuid.uuid4().hex[:10], "revision": 1, "status": "Draft",
                    "estimate": estimate, "audience": audience, "reviews": {},
                    "start": str(week_date(WEEKS)), "end": str(week_date(WEEKS + 2)), "log": []}
        log_action(campaign, TEAMS[0], "Created", "")
        state["campaigns"].insert(0, campaign)
        return campaign

    def create(self, store_id, product_id, segment, offer, budget=DEFAULT_BUDGET):
        with LOCK:
            state = read_state(self.path)
            campaign = self._draft(store_id, product_id, segment, offer, budget, state)
            write_state(self.path, state)
            return campaign

    def submit(self, store_id, product_id, segment, offer, budget=DEFAULT_BUDGET, comment=""):
        with LOCK:
            state = read_state(self.path)
            campaign = self._draft(store_id, product_id, segment, offer, budget, state)
            self._submission(campaign, comment)
            write_state(self.path, state)
            return campaign

    def _submission(self, campaign, comment):
        require_ready(campaign["estimate"], TEAMS[0], comment)
        campaign["reviews"] = {TEAMS[0]: {"decision": "Approved", "comment": comment.strip()}}
        campaign["status"] = "Pending"
        log_action(campaign, TEAMS[0], "Submitted and approved", comment)

    def _refresh(self, campaign, state, offer=None, budget=None):
        estimate = campaign["estimate"]
        return self.evaluate(estimate["store_id"], estimate["product_id"], estimate["segment"],
                             offer or estimate["offer"], estimate["budget"] if budget is None else budget,
                             campaigns=state["campaigns"], ignore=campaign["id"],
                             stock_confirmations=state.get("stock_confirmations", {}))

    def _reset(self, campaign, state, offer=None, budget=None):
        changed, audience = self._refresh(campaign, state, offer, budget)
        campaign.update({"estimate": changed, "audience": audience, "reviews": {},
                         "revision": campaign["revision"] + 1, "status": "Draft"})

    def review(self, campaign_id, team, decision, comment="", offer=None, budget=None, revision=None):
        marketing_actions = {"Submitted", "Modified"}
        reviewer_actions = {"Approved", "Changes requested", "Rejected"}
        if ((team == TEAMS[0] and decision not in marketing_actions)
                or (team in TEAMS[1:] and decision not in reviewer_actions)
                or team not in TEAMS):
            raise ValueError("This action is unavailable to your team.")
        if decision in {"Modified", "Changes requested", "Rejected"} and not comment.strip():
            raise ValueError("Add a comment for this action.")
        with LOCK:
            state = read_state(self.path)
            campaign = next(item for item in state["campaigns"] if item["id"] == campaign_id)
            if revision is not None and revision != campaign["revision"]:
                raise ValueError("Campaign changed. Review the current revision.")
            if campaign["status"] == "Simulated":
                raise ValueError("Completed campaigns cannot be changed.")
            if decision == "Modified":
                if offer is not None and (offer not in OFFERS or offer == "none"):
                    raise ValueError("Choose a promotional offer.")
                self._reset(campaign, state, offer, budget)
            elif decision == "Submitted":
                if campaign["status"] != "Draft":
                    raise ValueError("Only drafts can be submitted.")
                estimate, audience = self._refresh(campaign, state)
                campaign.update({"estimate": estimate, "audience": audience})
                self._submission(campaign, comment)
                write_state(self.path, state)
                return campaign
            elif campaign["status"] != "Pending":
                raise ValueError("Marketing must submit this revision first.")
            elif (reviewer := next_reviewer(campaign)) != team:
                if reviewer:
                    raise ValueError(f"This campaign is waiting for {reviewer}.")
                raise ValueError("This campaign has no open review.")
            elif decision == "Approved":
                changed, audience = self._refresh(campaign, state)
                require_ready(changed, team, comment)
                if changed != campaign["estimate"] or audience != campaign["audience"]:
                    raise ValueError("Availability changed. Marketing must modify to refresh and reset approvals.")
                campaign["reviews"][team] = {"decision": decision, "comment": comment.strip()}
                if approval_ready(campaign):
                    campaign["status"] = "Approved"
            else:
                campaign["reviews"][team] = {"decision": decision, "comment": comment.strip()}
                campaign["status"] = decision
            log_action(campaign, team, decision, comment)
            write_state(self.path, state)
            return campaign

    def confirm_stock(self, campaign_id, team, quantity, comment, revision=None):
        if team != "Store operations":
            raise ValueError("Only Store operations can confirm missing stock.")
        if not np.isfinite(quantity) or quantity < 0 or int(quantity) != quantity or not comment.strip():
            raise ValueError("Enter a whole, nonnegative stock count and a comment.")
        with LOCK:
            state = read_state(self.path)
            campaign = next(item for item in state["campaigns"] if item["id"] == campaign_id)
            estimate = campaign["estimate"]
            if revision is not None and revision != campaign["revision"]:
                raise ValueError("Campaign changed. Review the current revision.")
            key = (estimate["store_id"], estimate["product_id"])
            overrides = state.setdefault("stock_confirmations", {})
            compound = f"{key[0]}:{key[1]}"
            if not pd.isna(self.inventory.loc[key, "stock"]) or compound in overrides:
                raise ValueError("Stock is already known.")
            overrides[compound] = {"quantity": int(quantity), "at": now(), "by": team, "comment": comment.strip()}
            for item in state["campaigns"]:
                other = item["estimate"]
                if (other["store_id"], other["product_id"]) == key:
                    self._reset(item, state)
                    log_action(item, team, "Stock confirmed", f"{int(quantity)} units. {comment.strip()}")
            write_state(self.path, state)
            return campaign

    def simulate(self, campaign_id):
        from data import simulated_units

        with LOCK:
            state = read_state(self.path)
            campaign = next(item for item in state["campaigns"] if item["id"] == campaign_id)
            if campaign["status"] == "Simulated":
                return campaign
            estimate = campaign["estimate"]
            if campaign["status"] != "Approved" or not approval_ready(campaign):
                raise ValueError("All three teams must approve first.")
            n = len(campaign["audience"])
            if n < 2:
                raise ValueError("Two or more eligible shoppers are required for a control group.")
            seed_key = json.dumps([estimate[field] for field in ("store_id", "product_id", "segment", "offer")]
                                  + [campaign["revision"]])
            seed = SEED + int(hashlib.sha256(seed_key.encode()).hexdigest()[:8], 16)
            rng = np.random.default_rng(seed)
            order = rng.permutation(campaign["audience"])
            n_control = min(n - 1, max(1, round(n * .1)))
            n_treat = n - n_control
            key = (estimate["store_id"], estimate["product_id"], estimate["segment"])
            rows = self.predictors[key]
            outputs = []
            for step, source in enumerate(rows.to_dict("records")):
                units = []
                for offer, size in [(estimate["offer"], n_treat), ("none", n_control)]:
                    units.append(simulated_units(rng, size, key[2], key[1], key[0], WEEKS + step, offer,
                                                 source["web_signal"], source["festival"]))
                aggregate = np.concatenate(units)
                # Cap against the committed allocation. Demand above allocation is censored for retraining.
                available = int(campaign["estimate"]["sold_by_week"][step])
                random_order = rng.permutation(n)
                demands = aggregate[random_order]
                observed = np.zeros(n, dtype=int)
                remaining = available
                for shopper, demand in zip(random_order, demands, strict=True):
                    minimum = OFFERS[estimate["offer"]].bundle if shopper < n_treat else 1
                    purchased = min(int(demand), remaining)
                    observed[shopper] = purchased - purchased % minimum
                    remaining -= observed[shopper]
                for arm, size, selection, projected in [
                    (estimate["offer"], n_treat, observed[:n_treat], estimate["rates"][step]),
                    ("none", n_control, observed[n_treat:], estimate["control_rates"][step]),
                ]:
                    outputs.append({"source": {field: source[field] for field in [
                        "week", "store_id", "product_id", "segment", "category", "festival",
                        "lag4", "lag12", "web_signal", "affinity"]},
                        "offer": arm, "audience": size, "units": int(selection.sum()),
                        "predicted_units": round(size * projected, 2), "stockout": bool(aggregate.sum() > available)})
            treatment = sum(item["units"] for item in outputs if item["offer"] != "none")
            control = sum(item["units"] for item in outputs if item["offer"] == "none")
            margin = estimate["price"] - estimate["cost"]
            cost_control = float(self.products.loc[key[1], "price"]) - estimate["cost"]
            profit = treatment * (margin - (POINT_COST if OFFERS[estimate["offer"]].points else 0)) - n_treat * CONTACT_COST
            incremental = float(profit - control / n_control * n_treat * cost_control)
            campaign.update({"status": "Simulated", "result": {"rows": outputs,
                             "treatment": n_treat, "control": n_control,
                             "incremental_profit": round(incremental, 2),
                             "units_per_treated": treatment / n_treat, "units_per_control": control / n_control}})
            campaign["log"].append({"at": now(), "action": "Simulated", "team": "Marketing",
                                    "comment": f"{n_control} shoppers held out at full price."})
            write_state(self.path, state)
            return campaign
