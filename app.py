"""Run the local planner with: python -m streamlit run app.py."""
import json
import os

import pandas as pd
import plotly.express as px
import streamlit as st

from config import DATA, DEFAULT_BUDGET, OFFERS, SEGMENT_NAMES, TEAMS, WEEKS, week_date
from engine import Planner
from explain import explain, optional_summary
from models import retrain_candidate, substitutes

GOALS = ["Grow profit", "Clear stock", "Build loyalty"]
PAGES = ["Overview", "Planner", "Readiness & approval", "Campaign calendar", "Learning", "Model quality"]

st.set_page_config(page_title="PromoAlign | Promotion Planner", page_icon="🟩", layout="wide")


@st.cache_resource(show_spinner="Loading forecasts and scoring options")
def get_planner(path):
    return Planner(path)


def rupees(number):
    return f"₹{number:,.0f}"


def names(planner, campaign):
    estimate = campaign["estimate"]
    offer = OFFERS[estimate["offer"]].name
    product = planner.products.loc[estimate["product_id"], "product"]
    store = planner.stores.loc[estimate["store_id"], "store"]
    return f"{store} · {product} · {offer}"


def campaign_table(planner, campaigns):
    if not campaigns:
        st.info("No campaigns submitted. Choose an eligible offer in Planner.")
        return
    st.dataframe(pd.DataFrame([
        {"Campaign": names(planner, row), "Status": row["status"], "Start": row["start"],
         "End (exclusive)": row["end"], "Review decisions": len(row["reviews"])}
        for row in campaigns
    ]), hide_index=True, width="stretch")


def overview(planner, campaigns):
    st.header("Campaign overview")
    approved = [row for row in campaigns if row["status"] in {"Approved", "Simulated"}]
    columns = st.columns(4)
    columns[0].metric("Campaigns submitted", len(campaigns))
    columns[1].metric("Awaiting approval", sum(row["status"] == "Pending" for row in campaigns))
    columns[2].metric("Estimated incremental gross profit", rupees(sum(row["estimate"]["extra_profit"] for row in approved)))
    columns[3].metric("Simulated campaigns", sum(row["status"] == "Simulated" for row in campaigns))
    st.subheader("Campaign activity")
    campaign_table(planner, campaigns)


def offer_comparison(rows):
    table = pd.DataFrame([{
        "Offer": OFFERS[row["offer"]].name, "Forecast units": round(row["demand"]),
        "Fulfillable units": round(row["sold"]), "Incremental profit": round(row["extra_profit"]),
        "Margin": f"{row['margin']:.1%}", "60-day repeat estimate": f"{row['repeat']:.1%}",
        "Decision": "; ".join(row["flags"]) if row["flags"] else
        ("Full-price reference" if row["offer"] == "none" else "Eligible"),
    } for row in rows])
    st.dataframe(table, hide_index=True, width="stretch")
    plot = table.melt(id_vars="Offer", value_vars=["Forecast units", "Fulfillable units"],
                      var_name="Measure", value_name="Units")
    st.plotly_chart(px.bar(plot, x="Offer", y="Units", color="Measure", barmode="group",
                           color_discrete_sequence=["#286547", "#b9cdbe"]),
                    width="stretch", key="offer-volume")


def plan(planner, campaigns):
    st.header("Promotion planner")
    filters = st.columns(4)
    regions = planner.stores.region.unique().tolist()
    region = filters[0].selectbox("Region", regions)
    site = planner.stores[planner.stores.region.eq(region)]
    store = filters[1].selectbox("Store", site.index, index=min(1, len(site) - 1), format_func=site.store.get)
    category = filters[2].selectbox("Category", planner.products.category.unique().tolist())
    goal = filters[3].selectbox("Goal", GOALS)
    fields = st.columns(3)
    catalog = planner.products[planner.products.category.eq(category)]
    product_id = fields[0].selectbox("Product", catalog.index, index=min(1, len(catalog) - 1), format_func=catalog["product"].get)
    segment = fields[1].selectbox("Customer segment", SEGMENT_NAMES)
    budget = fields[2].number_input("Contact and reward budget (₹)", min_value=0.0, value=DEFAULT_BUDGET, step=100.0)
    rows = planner.rank(store, product_id, segment, budget, goal, campaigns=campaigns)
    adaptive = next((row for row in rows if row["eligible_to_approve"]), None)
    history = next((row for row in planner.rank(store, product_id, segment, budget, goal, "history_only", campaigns)
                    if row["eligible_to_approve"]), None)
    if not adaptive:
        st.warning("Hold campaign. Review the reasons in the offer table.")
    if rows[0]["regional_spike"]:
        st.info("Regional demand spike · adaptive planner: "
                + (OFFERS[adaptive["offer"]].name if adaptive else "hold")
                + " · history-only planner: " + (OFFERS[history["offer"]].name if history else "hold"))
    offer_comparison(rows)
    st.subheader("Offer detail")
    selected = st.selectbox("Inspect an offer", [row["offer"] for row in rows],
                            format_func=lambda offer: OFFERS[offer].name, key=f"inspect-{store}-{product_id}-{segment}-{goal}")
    estimate = next(row for row in rows if row["offer"] == selected)
    string = explain(estimate, rows, catalog.loc[product_id, "product"], site.loc[store, "store"])
    first, second, third = st.columns(3)
    first.metric("Eligible shoppers", estimate["eligible"])
    second.metric("Full-price buyers protected", estimate["full_price"])
    third.metric("Projected extra gross profit", rupees(estimate["extra_profit"]))
    st.markdown("**Why**")
    st.write(string["why"])
    st.markdown("**Expected impact**")
    st.write(string["impact"])
    st.markdown("**Readiness risks**")
    for risk in string["risks"]:
        st.write(f"• {risk}")
    st.markdown("**Next best option**")
    st.write(string["alternative"])
    related = substitutes(planner.bundle, product_id)
    if related:
        st.caption("Similar catalog items · " + ", ".join(planner.products.loc[related, "product"]))
    if os.environ.get("PROMOALIGN_LLM_KEY") and st.button("Summarize offer with AI"):
        wording = optional_summary(string)
        if wording:
            st.write(wording)
        else:
            st.info("Using the calculated explanation shown above.")
    if selected != "none":
        comment = st.text_input("Marketing submission comment", help="Required when Marketing readiness is amber.")
        draft_column, submit_column = st.columns(2)
        if draft_column.button("Save draft"):
            apply_action(lambda: planner.create(store, product_id, segment, selected, budget), "Draft saved.")
        if submit_column.button("Submit as Marketing", type="primary", disabled=not estimate["eligible_to_approve"]):
            apply_action(lambda: planner.submit(store, product_id, segment, selected, budget, comment),
                         "Marketing approved. Awaiting merchandising and store operations.")


def apply_action(call, message):
    try:
        call()
    except ValueError as error:
        st.error(str(error))
    else:
        st.session_state["notice"] = message
        st.rerun()


def reviews(planner, campaigns):
    st.header("Readiness and approval")
    if not campaigns:
        campaign_table(planner, campaigns)
        return
    lookup = {row["id"]: row for row in campaigns}
    selected = st.selectbox("Campaign", lookup, format_func=lambda key: names(planner, lookup[key]))
    campaign = lookup[selected]
    st.write(f"**{campaign['status']}** · Revision {campaign['revision']}")
    estimate = campaign["estimate"]
    st.caption(f"Forecast {estimate['demand']:.0f} units · sellable {estimate['sold']:.0f} · "
               f"margin {estimate['margin']:.1%} · extra gross profit {rupees(estimate['extra_profit'])}")
    uplift = estimate["uplift"]
    ratio = estimate["stock_ratio"]
    facts = {
        TEAMS[0]: "Uplift unavailable" if uplift is None else f"Gross profit uplift {uplift:.1%}",
        TEAMS[1]: f"Unit margin {estimate['margin']:.1%}",
        TEAMS[2]: "Stock requires verification" if estimate["stock"] is None else
                  "Insufficient stock" if ratio is None else f"Peak demand / available stock {ratio:.1%}",
    }
    for column, team in zip(st.columns(3), TEAMS, strict=True):
        with column:
            st.markdown(f"**{team}**")
            color = estimate["readiness"][team]
            render = {"Green": st.success, "Amber": st.warning, "Red": st.error}[color]
            render(f"{color} · {facts[team]}")
            review = campaign["reviews"].get(team)
            if review:
                st.write(f"Decision · {review['decision']}")
                if review["comment"]:
                    st.text(review["comment"])
            else:
                st.caption("Awaiting decision")
    for flag in estimate["flags"]:
        st.write(f"• {flag}")
    if campaign["status"] != "Simulated":
        team = st.selectbox("Act as team", TEAMS)
        actions = {
            "Submitted": "Submit as Marketing", "Approved": "Approve", "Rejected": "Reject",
            "Changes requested": "Request changes", "Modified": "Modify", "Stock confirmed": "Confirm missing stock",
        }
        if team == TEAMS[0]:
            choices = ["Submitted", "Modified"] if campaign["status"] == "Draft" else ["Modified"]
        else:
            choices = (["Approved", "Changes requested", "Rejected"] if campaign["status"] == "Pending" else [])
            if team == "Store operations" and estimate["stock"] is None:
                choices.append("Stock confirmed")
        if not choices:
            st.info("No review action is available for this team at the current stage.")
        else:
            decision = st.selectbox("Decision", choices, format_func=actions.get)
            with st.form(key=f"review-{selected}-{campaign['revision']}-{team}-{decision}"):
                comment = st.text_area("Comment", help="Required for amber approval, changes, rejection, or stock confirmation.")
                changed, revised_budget, quantity = None, None, None
                if decision == "Modified":
                    changed = st.selectbox("Revised offer", [offer for offer in OFFERS if offer != "none"],
                                           index=list(OFFERS).index(estimate["offer"]) - 1,
                                           format_func=lambda offer: OFFERS[offer].name)
                    revised_budget = st.number_input("Revised budget (₹)", min_value=0.0, value=float(estimate["budget"]))
                if decision == "Stock confirmed":
                    quantity = st.number_input("Verified on-hand units", min_value=0, step=1)
                if st.form_submit_button("Record decision", type="primary"):
                    if decision == "Stock confirmed":
                        apply_action(lambda: planner.confirm_stock(selected, team, quantity, comment, campaign["revision"]),
                                     "Stock confirmed. Affected drafts were recalculated and approvals reset.")
                    else:
                        apply_action(lambda: planner.review(selected, team, decision, comment, changed, revised_budget,
                                                            campaign["revision"]), "Campaign decision recorded.")
    st.subheader("Decision log")
    st.dataframe(pd.DataFrame(campaign["log"]), hide_index=True, width="stretch")


def calendar(planner, campaigns):
    st.header("Campaign calendar")
    if campaigns:
        dates = pd.DataFrame([{"Campaign": names(planner, item) + " · " + item["id"],
                               "Start": item["start"], "End": item["end"], "Status": item["status"]}
                              for item in campaigns])
        st.plotly_chart(px.timeline(dates, x_start="Start", x_end="End", y="Campaign", color="Status"),
                        width="stretch", key="campaign-calendar")
    campaign_table(planner, campaigns)


def learning(planner, campaigns):
    st.header("Campaign learning")
    ready = {row["id"]: row for row in campaigns if row["status"] in {"Approved", "Simulated"}}
    if not ready:
        st.info("An approved campaign is required to run the 10% control simulation.")
    else:
        key = st.selectbox("Approved campaign", ready, format_func=lambda item: names(planner, ready[item]))
        campaign = ready[key]
        if campaign["status"] == "Approved":
            if st.button("Simulate campaign", type="primary"):
                apply_action(lambda: planner.simulate(key), "Simulated campaign completed.")
        else:
            result = campaign["result"]
            first, second, third = st.columns(3)
            first.metric("Treatment shoppers", result["treatment"])
            second.metric("Full-price control", result["control"])
            third.metric("Simulated incremental profit", rupees(result["incremental_profit"]))
            st.write(f"Units per shopper · treatment **{result['units_per_treated']:.2f}** · control **{result['units_per_control']:.2f}**")
            rows = pd.DataFrame([{"Week": str(week_date(row["source"]["week"])), "Offer": OFFERS[row["offer"]].name,
                                  "Predicted": row["predicted_units"], "Observed sales": row["units"],
                                  "Stock constrained": row["stockout"]}
                                 for row in result["rows"]])
            st.dataframe(rows, hide_index=True, width="stretch")
            diagram = rows.assign(Arm=rows.Week + " · " + rows.Offer).melt(
                id_vars="Arm", value_vars=["Predicted", "Observed sales"], var_name="Measure", value_name="Units")
            st.plotly_chart(px.bar(diagram, x="Arm", y="Units", color="Measure", barmode="group"),
                            width="stretch", key="learning-chart")
    if any(row["status"] == "Simulated" for row in campaigns):
        if st.button("Retrain future model candidate"):
            with st.spinner("Training from historical and uncensored simulated cohorts"):
                apply_action(lambda: retrain_candidate(DATA, campaigns), "Future model candidate saved.")
    candidate = DATA / "learning_candidate.json"
    if candidate.is_file():
        row = json.loads(candidate.read_text(encoding="utf-8"))
        st.caption(f"Future candidate uses {row['new_cohorts']} new cohorts through week {row['trained_through_week']}. "
                   "The historical backtest and original launch forecasts remain fixed.")


def quality():
    st.header("Model quality")
    metrics = json.loads((DATA / "quality.json").read_text(encoding="utf-8"))
    st.write(f"Held-out weeks {metrics['test_weeks'][0]}–{metrics['test_weeks'][1]} · synthetic cohorts")
    measures = pd.DataFrame([{"Model": name.replace("_", " ").title(), "Slice": label.replace("_", " ").title(),
                              "MAE (units)": item["mae"], "WAPE": "N/A" if item["wape"] is None else f"{item['wape']:.2%}",
                              "Cohorts": item["rows"]}
                             for name, slices in metrics["scores"].items() for label, item in slices.items()])
    st.dataframe(measures, hide_index=True, width="stretch")
    weights = pd.DataFrame(metrics["importance"]).head(10).sort_values("weight")
    st.plotly_chart(px.bar(weights, x="weight", y="feature", orientation="h",
                           labels={"weight": "Increase in weighted rate MAE", "feature": "Feature"}),
                    width="stretch", key="importance")
    st.caption("Permutation importance measures predictive contribution on held-out cohorts.")


st.title("PromoAlign")
st.caption(f"Promotion planning, stock alignment and campaign review · Synthetic data · Launch {week_date(WEEKS)}")
if not (DATA / "models.joblib").exists():
    st.error("Prepare the local dataset and models before opening the planner.")
    st.code("python data.py\npython preprocess.py\npython models.py")
    st.stop()

planner = get_planner(DATA)
campaigns = planner.campaigns()
page = st.sidebar.radio("Workspace", PAGES, index=1)
if notice := st.session_state.pop("notice", None):
    st.success(notice)
handler = {
    "Overview": overview, "Planner": plan, "Readiness & approval": reviews,
    "Campaign calendar": calendar, "Learning": learning,
}
if page == "Model quality":
    quality()
else:
    handler[page](planner, campaigns)
