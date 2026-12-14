import json
import shutil

import pandas as pd
import pytest

from config import DATA, OFFERS, TEAMS, WEEKS
from data import generate
from engine import Planner, cap_demand, contact_eligible, net_unit_price, projected_profit, readiness, unit_margin
from models import predict, retrain_candidate, split_cohorts, train
from preprocess import fit_segments, lag_features, preprocess, read


@pytest.fixture(scope="session")
def artifacts(tmp_path_factory):
    if (DATA / "models.joblib").exists():
        return DATA
    output = tmp_path_factory.mktemp("artifacts")
    generate(output)
    preprocess(output)
    train(output)
    return output


@pytest.fixture(scope="session")
def planner(artifacts):
    return Planner(artifacts)


@pytest.fixture
def isolated(tmp_path, artifacts):
    (tmp_path / "raw").mkdir()
    for filename in ["products.csv", "stores.csv"]:
        shutil.copyfile(artifacts / "raw" / filename, tmp_path / "raw" / filename)
    for filename in ["inventory.csv", "forecast.csv", "profiles.csv.gz", "contacts.csv", "repeat.csv",
                     "models.joblib", "panel.csv.gz", "quality.json"]:
        shutil.copyfile(artifacts / filename, tmp_path / filename)
    return Planner(tmp_path)


def test_formulas_and_future_stock_reservation():
    assert net_unit_price(1000, "off20") == 800
    assert unit_margin(800, 600) == .25
    assert projected_profit(80, 800, 600, 50, 100) - projected_profit(55, 1000, 600) == -6150
    sold, _ = cap_demand([90, 90], 60, [0, 50], [20, 30])
    assert sold == [40, 20]
    assert cap_demand([50, 0], 50, [0, 0], [0, 50])[0] == [0, 0]
    assert cap_demand([20, 20], -5, [0, 20], [0, 0])[0] == [0, 15]


def test_rolling_contact_windows():
    contacts = {"two": [WEEKS * 7 - 3, WEEKS * 7 + 1], "outside": [WEEKS * 7 - 14, WEEKS * 7 - 2]}
    assert not contact_eligible("two", contacts, WEEKS * 7)
    assert contact_eligible("outside", contacts, WEEKS * 7)
    assert contact_eligible("new", contacts, WEEKS * 7)


def test_randomized_assignments_and_observed_zero_sales(artifacts):
    first = next(read(artifacts / "raw", "offer_assignments", chunksize=20000))
    has_receipt = read(artifacts / "raw", "transactions", usecols=["assignment_id"], nrows=20000)
    receipts = read(artifacts / "raw", "transactions", usecols=["offer", "units"], nrows=20000)
    assert receipts.loc[receipts.offer.eq("bundle"), "units"].mod(2).eq(0).all()
    assert (~first.eligible).any()
    assert not first.duplicated(["week", "store_id", "product_id", "customer_id"]).any()
    assert (~first.assignment_id.isin(has_receipt.assignment_id) & first.eligible).any()
    offers = read(artifacts / "raw", "promotions")
    assert not offers.duplicated(["week", "store_id", "product_id", "historical_segment"]).any()
    assert ((offers.control - .1 * offers.eligible).abs() <= .5).all()
    panel = read(artifacts, "panel")
    assert set(panel.week) == set(range(WEEKS))
    assert panel.groupby(["segment", "store_id", "product_id", "week"]).units.sum().groupby(
        level=[0, 1, 2]).mean().min() >= 10
    assert panel.units.eq(0).any()
    assert not {"customer_id", "synthetic_name", "synthetic_email"}.intersection(panel.columns)


def test_no_time_leakage(artifacts):
    panel = read(artifacts, "panel")
    train_rows, validation, test = split_cohorts(panel)
    assert train_rows.week.max() < validation.week.min() <= validation.week.max() < test.week.min()
    assert not train_rows.stockout.any()
    s = pd.DataFrame({"store_id": 0, "product_id": 0, "segment": "x", "week": range(6), "hist_rate": range(6)})
    changed = s.copy()
    changed.loc[5, "hist_rate"] = 10000
    pd.testing.assert_series_equal(lag_features(s).lag4, lag_features(changed).lag4)
    forecast = read(artifacts, "forecast")
    stable = ["lag4", "lag12", "web_signal", "affinity"]
    for col in stable:
        assert forecast.groupby(["store_id", "product_id", "segment"])[col].nunique(dropna=False).max() == 1
    with pytest.raises(ValueError, match="precede"):
        fit_segments(pd.DataFrame({"customer_id": [1]}), pd.DataFrame({"week": [5]}))


def test_monotonic_discount_and_metrics(artifacts, planner):
    features = planner.features.sample(30, random_state=42)
    previous = predict(planner.bundle, features, "none")
    for offer in ["off10", "off20", "off30"]:
        current = predict(planner.bundle, features, offer)
        assert (current + 1e-10 >= previous).all()
        previous = current
    metrics = json.loads((artifacts / "quality.json").read_text())
    totals = [metrics["scores"][model]["overall"]["rows"] for model in ["adaptive", "history_only", "last_4_weeks"]]
    assert len(set(totals)) == 1 and totals[0] > 0


def test_low_stock_and_missing_stock(planner):
    offer, _ = planner.evaluate(0, 0, "Value seekers", "off10", campaigns=[])
    assert offer["demand"] > 200 and offer["shortfall"] > 0
    assert not offer["eligible_to_approve"] and any("Stockout" in flag for flag in offer["flags"])
    missing, _ = planner.evaluate(3, 4, "Value seekers", "off10", campaigns=[])
    assert missing["stock"] is None and "Verify missing stock" in missing["flags"]
    assert not missing["eligible_to_approve"]


def test_overstock_clearance_and_budget_margin(planner):
    offers = planner.rank(1, 1, "Value seekers", goal="Clear stock", campaigns=[])
    best = offers[0]
    assert best["stock"] > 1400 and best["eligible_to_approve"]
    assert best["extra_units"] > 0 and best["extra_profit"] > 0
    no_budget, _ = planner.evaluate(1, 1, "Value seekers", best["offer"], budget=0, campaigns=[])
    assert "Budget exceeded" in no_budget["flags"]
    low_margin, _ = planner.evaluate(3, 4, "Value seekers", "off30", campaigns=[])
    assert low_margin["margin"] < .15
    assert any("Margin" in flag for flag in low_margin["flags"])


def test_regional_spike_recommends_smaller_discount(planner):
    rows = [planner.rank(2, 32, "Value seekers", goal="Clear stock", mode=mode, campaigns=[])
            for mode in ["adaptive", "history_only"]]
    best, historical = [next(row for row in ranked if row["eligible_to_approve"]) for ranked in rows]
    assert best["regional_spike"]
    assert 0 < OFFERS[best["offer"]].discount < OFFERS[historical["offer"]].discount


def test_full_price_shoppers_are_excluded_before_forecast(planner):
    row, audience = planner.evaluate(1, 1, "Premium loyalists", "off10", campaigns=[])
    premium = planner.audiences[(1, "Footwear", "Premium loyalists")]
    protected = set(premium[premium.full_price_buyer].customer)
    assert protected and protected.isdisjoint(audience)
    assert row["full_price"] == len(protected) and row["organic_reserved"] > 0
    assert row["demand"] == pytest.approx(sum(row["rates"]) * len(audience))


@pytest.mark.parametrize("uplift,margin,ratio,expected", [
    (.10, .20, .799, ("Green", "Green", "Green")),
    (.099, .199, .80, ("Amber", "Amber", "Amber")),
    (.001, .15, 1.0, ("Amber", "Amber", "Amber")),
    (0, .149, 1.001, ("Red", "Red", "Red")),
    (None, .20, None, ("Red", "Green", "Red")),
])
def test_readiness_boundaries(uplift, margin, ratio, expected):
    assert tuple(readiness(uplift, margin, ratio).values()) == expected


def test_workflow_modify_reject_approve_reserve_and_simulate(isolated):
    isolated.inventory.loc[(1, 1), "stock"] = 1450
    with pytest.raises(ValueError, match="amber"):
        isolated.submit(1, 1, "Value seekers", "off10")
    campaign = isolated.submit(1, 1, "Value seekers", "off10", comment="Small uplift supports clearance")
    identifier = campaign["id"]
    assert campaign["reviews"]["Marketing"]["decision"] == "Approved"
    with pytest.raises(ValueError, match="unavailable"):
        isolated.review(identifier, TEAMS[0], "Approved")
    for decision in ("Approved", "Changes requested", "Rejected"):
        with pytest.raises(ValueError, match="waiting for Merchandising"):
            isolated.review(identifier, TEAMS[2], decision, "Stock checked early")
    isolated.review(identifier, TEAMS[1], "Approved", "Margin verified")
    with pytest.raises(ValueError, match="waiting for Store operations"):
        isolated.review(identifier, TEAMS[1], "Rejected", "Already reviewed")
    requested = isolated.review(identifier, TEAMS[2], "Changes requested", "Increase budget headroom")
    assert requested["status"] == "Changes requested"
    with pytest.raises(ValueError, match="unavailable"):
        isolated.review(identifier, TEAMS[2], "Modified", "Budget edit", budget=3000)
    modified = isolated.review(identifier, TEAMS[0], "Modified", "Added headroom", budget=3000)
    assert modified["revision"] == 2 and not modified["reviews"] and modified["status"] == "Draft"
    with pytest.raises(ValueError, match="changed"):
        isolated.review(identifier, TEAMS[1], "Approved", "Stale decision", revision=1)
    with pytest.raises(ValueError, match="submit"):
        isolated.review(identifier, TEAMS[1], "Approved", "No submission")
    isolated.review(identifier, TEAMS[0], "Submitted", "Proceed with clearance", revision=2)
    partial = isolated.review(identifier, TEAMS[1], "Approved", revision=2)
    assert partial["status"] == "Pending"
    assert partial["estimate"]["readiness"][TEAMS[2]] == "Amber"
    with pytest.raises(ValueError, match="amber"):
        isolated.review(identifier, TEAMS[2], "Approved", revision=2)
    result = isolated.review(identifier, TEAMS[2], "Approved", "Stock watch agreed", revision=2)
    assert result["status"] == "Approved"
    competing = isolated.evaluate(1, 1, "Value seekers", "off10")[0]
    assert competing["eligible"] < modified["estimate"]["eligible"]
    before, _ = isolated.evaluate(1, 1, "Regular shoppers", "off10", campaigns=[])
    after, _ = isolated.evaluate(1, 1, "Regular shoppers", "off10")
    assert after["demand"] == before["demand"]
    assert after["sold"] < before["sold"]
    assert "Stockout risk: forecast exceeds available stock" in after["flags"]
    simulated = isolated.simulate(identifier)
    assert simulated["status"] == "Simulated"
    assert simulated["result"]["control"] == round(len(modified["audience"]) * .1)
    assert len(simulated["result"]["rows"]) == 4
    assert isolated.simulate(identifier)["result"] == simulated["result"]
    assert [row["action"] for row in isolated.campaigns()[0]["log"]] == [
        "Created", "Submitted and approved", "Approved", "Changes requested", "Modified",
        "Submitted and approved", "Approved", "Approved", "Simulated",
    ]
    assert retrain_candidate(isolated.path, [simulated])["new_cohorts"] > 0
    second = isolated.submit(2, 32, "Value seekers", "off10", comment="Stock coverage checked")
    isolated.review(second["id"], TEAMS[1], "Approved", "Margin verified")
    rejected = isolated.review(second["id"], TEAMS[2], "Rejected", "Campaign timing")
    assert rejected["status"] == "Rejected"
    with pytest.raises(ValueError, match="approve"):
        isolated.simulate(second["id"])


def test_missing_stock_must_be_verified_by_operations(isolated):
    draft = isolated.create(3, 4, "Value seekers", "off10")
    identifier = draft["id"]
    assert draft["estimate"]["readiness"][TEAMS[2]] == "Red"
    with pytest.raises(ValueError, match="Verify missing stock"):
        isolated.review(identifier, TEAMS[0], "Submitted", "Proceed")
    with pytest.raises(ValueError, match="Only Store operations"):
        isolated.confirm_stock(identifier, TEAMS[1], 1100, "Counted")
    confirmed = isolated.confirm_stock(identifier, TEAMS[2], 2300, "Counted floor and backroom")
    assert confirmed["estimate"]["stock"] == 2300
    assert confirmed["revision"] == 2 and confirmed["status"] == "Draft"
    assert "Verify missing stock" not in confirmed["estimate"]["flags"]
    assert confirmed["log"][-1]["action"] == "Stock confirmed"


def test_streamlit_pages(artifacts, monkeypatch):
    from streamlit.testing.v1 import AppTest
    import config

    monkeypatch.setattr(config, "DATA", artifacts)
    app = AppTest.from_file("app.py", default_timeout=45).run()
    assert not app.exception
    assert app.header[0].value == "Promotion planner"
    for label in ["Overview", "Campaign status", "Merchandising", "Store operations", "Campaign calendar", "Learning", "Model quality"]:
        app.sidebar.radio[0].set_value(label).run()
        assert not app.exception, label


def test_streamlit_submission_and_learning(isolated, monkeypatch):
    from streamlit.testing.v1 import AppTest
    import config

    monkeypatch.setattr(config, "DATA", isolated.path)
    app = AppTest.from_file("app.py", default_timeout=45).run()
    assert not app.exception
    marketing_note = next(widget for widget in app.text_input if widget.label == "Marketing submission comment")
    marketing_note.set_value("Positive clearance and available stock").run()
    next(widget for widget in app.button if widget.label == "Submit as Marketing").click().run()
    assert not app.exception
    assert app.sidebar.radio[0].value == "Campaign status"
    assert app.header[0].value == "Campaign status"
    app.sidebar.radio[0].set_value("Store operations").run()
    assert not app.exception
    assert not app.selectbox
    assert not any(widget.label == "Approve" for widget in app.button)

    app.sidebar.radio[0].set_value("Merchandising").run()
    next(widget for widget in app.text_area if widget.label == "Review comment").set_value("Please revise the plan.")
    next(widget for widget in app.button if widget.label == "Request changes").click().run()
    assert isolated.campaigns()[0]["status"] == "Changes requested"
    app.sidebar.radio[0].set_value("Campaign status").run()
    assert any("Please revise the plan." in warning.value for warning in app.warning)
    next(widget for widget in app.text_area if widget.label == "Reason for the change").set_value("Reviewed budget")
    next(widget for widget in app.button if widget.label == "Save revised draft").click().run()
    assert isolated.campaigns()[0]["revision"] == 2
    next(widget for widget in app.text_area if widget.label == "Marketing comment").set_value("Resubmitting for review")
    next(widget for widget in app.button if widget.label == "Submit draft").click().run()

    for team in TEAMS[1:]:
        app.sidebar.radio[0].set_value(team).run()
        assert not app.exception
        assert not app.selectbox
        next(widget for widget in app.text_area if widget.label == "Review comment").set_value("Team checks met")
        next(widget for widget in app.button if widget.label == "Approve").click().run()
        assert not app.exception
        assert not app.error
        assert not any(widget.label == "Approve" for widget in app.button)
    assert isolated.campaigns()[0]["status"] == "Approved"
    app.sidebar.radio[0].set_value("Learning").run()
    next(widget for widget in app.button if widget.label == "Simulate campaign").click().run()
    assert not app.exception
    assert isolated.campaigns()[0]["status"] == "Simulated"
    assert any(item.label == "Full-price control" for item in app.metric)

def test_streamlit_operations_verifies_draft_stock(isolated, monkeypatch):
    from streamlit.testing.v1 import AppTest
    import config

    draft = isolated.create(3, 4, "Value seekers", "off10")
    monkeypatch.setattr(config, "DATA", isolated.path)
    app = AppTest.from_file("app.py", default_timeout=45).run()
    app.sidebar.radio[0].set_value("Store operations").run()
    assert not app.exception
    assert not app.selectbox
    assert not any(widget.label == "Approve" for widget in app.button)
    next(widget for widget in app.number_input if widget.label == "Verified on-hand units").set_value(2300)
    next(widget for widget in app.text_area if widget.label == "Stock verification comment").set_value("Count verified")
    next(widget for widget in app.button if widget.label == "Confirm stock").click().run()
    assert not app.exception
    assert not app.error
    assert not any(widget.label == "Confirm stock" for widget in app.button)
    updated = isolated.campaigns()[0]
    assert updated["id"] == draft["id"] and updated["revision"] == 2
    assert updated["estimate"]["stock"] == 2300 and updated["status"] == "Draft"


def test_demo_button_loads_available_offer_after_clearance_approval(isolated, monkeypatch):
    from streamlit.testing.v1 import AppTest
    import config

    campaign = isolated.submit(1, 1, "Value seekers", "off10", comment="Clearance")
    for team in TEAMS[1:]:
        isolated.review(campaign["id"], team, "Approved", "Checks passed")
    monkeypatch.setattr(config, "DATA", isolated.path)
    app = AppTest.from_file("app.py", default_timeout=45).run()
    assert not app.exception
    assert any("already reserves this audience" in message.value for message in app.info)
    assert next(button for button in app.button if button.label == "Submit as Marketing").proto.disabled
    next(button for button in app.button if button.label == "Load an eligible demo offer").click().run()
    assert not app.exception
    assert next(field for field in app.selectbox if field.label == "Region").value == "Telangana"
    assert next(field for field in app.selectbox if field.label == "Store").value == 2
    assert next(field for field in app.selectbox if field.label == "Product").value == 32
    assert next(field for field in app.selectbox if field.label == "Inspect an offer").value == "off10"
    assert not next(button for button in app.button if button.label == "Submit as Marketing").proto.disabled
    assert any("Ready to submit with a Marketing comment" in message.value for message in app.info)
