"""Run the local planner with: python -m streamlit run app.py."""
import json
import os
from html import escape
from pathlib import Path

import pandas as pd
import plotly.express as px
import streamlit as st

from config import DATA, DEFAULT_BUDGET, OFFERS, SEGMENT_NAMES, TEAMS, WEEKS, week_date
from engine import Planner
from explain import explain, optional_summary
from models import retrain_candidate, substitutes

GOALS = ["Grow profit", "Clear stock", "Build loyalty"]
PAGES = ["Overview", "Planner", "Readiness & approval", "Campaign calendar", "Learning", "Model quality"]

st.set_page_config(page_title="PromoAlign | Promotion Planner", page_icon="🟩", layout="wide",
                   initial_sidebar_state="expanded")


def page_heading(title, description):
    st.header(title)
    st.html(f'<p class="pa-page-description">{escape(description)}</p>')


def navigate(page):
    st.session_state["workspace_page"] = page


def navigation():
    with st.sidebar:
        st.html("""
        <div class="pa-brand">
          <span class="pa-brand-mark" aria-hidden="true">PA</span>
          <div><div class="pa-brand-name">PromoAlign</div><small>Retail promotion workspace</small></div>
        </div>
        """)
        st.caption("Workspace")
        page = st.radio("Workspace", PAGES, index=1, key="workspace_page", label_visibility="collapsed")
        st.html(f'<div class="pa-sidebar-meta">Synthetic data<br>Campaign starts {week_date(WEEKS):%d %b %Y}</div>')
    return page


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
        st.info("No campaigns yet. Open the planner to save a draft or submit an offer.")
        st.button("Open planner", on_click=navigate, args=("Planner",))
        return
    st.dataframe(pd.DataFrame([
        {"Campaign": names(planner, row), "Status": row["status"], "Start": row["start"],
         "End (exclusive)": row["end"], "Review decisions": len(row["reviews"])}
        for row in campaigns
    ]), hide_index=True, width="stretch")


def overview(planner, campaigns):
    page_heading("Campaign overview", "Track drafts, reviews and projected profit across your campaigns.")
    approved = [row for row in campaigns if row["status"] in {"Approved", "Simulated"}]
    columns = st.columns(4)
    columns[0].metric("Campaigns", len(campaigns))
    columns[1].metric("Awaiting approval", sum(row["status"] == "Pending" for row in campaigns))
    columns[2].metric("Projected extra gross profit", rupees(sum(row["estimate"]["extra_profit"] for row in approved)))
    columns[3].metric("Simulated campaigns", sum(row["status"] == "Simulated" for row in campaigns))
    st.subheader("Campaign activity")
    campaign_table(planner, campaigns)


def badge(label, color):
    return f'<span class="pa-badge pa-badge--{color}">{escape(label)}</span>'


def offer_summary(recommendation, product, store, segment):
    scope = escape(f"{product} · {store} · {segment}")
    if recommendation is None:
        st.html(f"""
        <div class="pa-recommendation pa-recommendation--hold">
          <div class="pa-recommendation-header"><h3>Hold this campaign</h3>{badge("No eligible offer", "amber")}</div>
          <p>{scope}</p><p>Compare the blocked offers below to see which checks failed.</p>
        </div>
        """)
        return
    offer_name = escape(OFFERS[recommendation["offer"]].name)
    profits = rupees(recommendation["extra_profit"])
    st.html(f"""
    <div class="pa-recommendation">
      <div class="pa-recommendation-header"><h3>{offer_name}</h3>{badge("Recommended offer", "green")}</div>
      <p>{scope}</p>
      <dl class="pa-stats">
        <div class="pa-stat"><dt>Extra gross profit</dt><dd>{profits}</dd></div>
        <div class="pa-stat"><dt>Units you can sell</dt><dd>{recommendation["sold"]:,.0f}</dd></div>
        <div class="pa-stat"><dt>Unit margin</dt><dd>{recommendation["margin"]:.1%}</dd></div>
      </dl>
    </div>
    """)


def offer_comparison(rows, recommendation):
    html_rows = []
    for row in rows:
        best = row is recommendation
        if row["offer"] == "none":
            status, color = "Full-price baseline", "neutral"
        elif best:
            status, color = "Recommended", "green"
        elif row["eligible_to_approve"]:
            status, color = "Eligible", "green"
        else:
            status, color = "Blocked", "red"
        reason = f'<small>{escape(row["flags"][0])}</small>' if row["flags"] else ""
        html_rows.append(f"""
        <tr class="{'pa-best-offer' if best else ''}">
          <th scope="row">{escape(OFFERS[row["offer"]].name)}</th>
          <td>{badge(status, color)}{reason}</td>
          <td class="pa-numeric">{row["demand"]:,.0f}</td>
          <td class="pa-numeric">{row["sold"]:,.0f}</td>
          <td class="pa-numeric">{rupees(row["extra_profit"])}</td>
        </tr>
        """)
    st.html(f"""
    <div class="pa-table-scroll" tabindex="0" role="region" aria-label="Offer comparison">
      <table class="pa-offers" aria-label="Offers and projected results">
        <thead><tr><th scope="col">Offer</th><th scope="col">Status</th>
        <th scope="col" class="pa-numeric">Demand</th><th scope="col" class="pa-numeric">Can sell</th>
        <th scope="col" class="pa-numeric">Extra profit</th></tr></thead>
        <tbody>{''.join(html_rows)}</tbody>
      </table>
    </div>
    """)
    with st.expander("Demand and stock chart"):
        plot = pd.DataFrame([
            {"Offer": OFFERS[row["offer"]].name, "Expected demand": row["demand"], "Units you can sell": row["sold"]}
            for row in rows
        ]).melt(id_vars="Offer", var_name="Measure", value_name="Units")
        chart = px.bar(plot, x="Offer", y="Units", color="Measure", barmode="group",
                       color_discrete_map={"Expected demand": "#185942", "Units you can sell": "#729e86"},
                       labels={"Offer": "", "Measure": ""})
        chart.update_layout(legend=dict(orientation="h", y=1.12), margin=dict(t=55, b=15))
        st.plotly_chart(chart, width="stretch", key="offer-volume")


def plan(planner, campaigns):
    page_heading("Promotion planner", "Find an offer that matches local demand, available stock, and your campaign goal.")
    with st.container(key="campaign_setup"):
        st.subheader("Campaign setup")
        region_field, store_field, category_field, goal_field = st.columns(4)
        regions = planner.stores.region.unique().tolist()
        region = region_field.selectbox("Region", regions)
        site = planner.stores[planner.stores.region.eq(region)]
        store = store_field.selectbox("Store", site.index, index=min(1, len(site) - 1), format_func=site.store.get)
        category = category_field.selectbox("Category", planner.products.category.unique().tolist())
        goal = goal_field.selectbox("Goal", GOALS)
        product_field, segment_field, budget_field = st.columns(3)
        catalog = planner.products[planner.products.category.eq(category)]
        product_id = product_field.selectbox("Product", catalog.index, index=min(1, len(catalog) - 1),
                                             format_func=catalog["product"].get)
        segment = segment_field.selectbox("Customer segment", SEGMENT_NAMES)
        budget = budget_field.number_input("Contact and reward budget (₹)", min_value=0.0, value=DEFAULT_BUDGET, step=100.0)

    rows = planner.rank(store, product_id, segment, budget, goal, campaigns=campaigns)
    recommended = next((row for row in rows if row["eligible_to_approve"]), None)
    product, store_name = catalog.loc[product_id, "product"], site.loc[store, "store"]
    offer_summary(recommended, product, store_name, segment)
    if rows[0]["regional_spike"]:
        history = next((row for row in planner.rank(store, product_id, segment, budget, goal, "history_only", campaigns)
                        if row["eligible_to_approve"]), None)
        current_label = OFFERS[recommended["offer"]].name if recommended else "hold"
        historical_label = OFFERS[history["offer"]].name if history else "hold"
        st.info(f"Local demand spike · With recent shopper signals: **{current_label}**. History alone: **{historical_label}**.")

    comparison, details = st.columns([1.25, 1], gap="medium")
    with comparison, st.container(key="offer_comparison"):
        st.subheader("Compare offers")
        st.caption("Extra profit is measured against selling at full price.")
        offer_comparison(rows, recommended)
    with details, st.container(key="offer_details"):
        st.subheader("Offer detail")
        selected = st.selectbox("Inspect an offer", [row["offer"] for row in rows],
                                format_func=lambda offer: OFFERS[offer].name,
                                key=f"inspect-{store}-{product_id}-{segment}-{goal}")
        estimate = next(row for row in rows if row["offer"] == selected)
        display_offer(planner, rows, estimate, product, store_name, budget)


def display_offer(planner, rows, estimate, product, store, budget):
    facts = explain(estimate, rows, product, store)
    audience, protected, profit = st.columns(3)
    audience.metric("Eligible shoppers", estimate["eligible"])
    protected.metric("Buyers protected", estimate["full_price"], help="Shoppers likely to purchase at full price.")
    profit.metric("Extra gross profit", rupees(estimate["extra_profit"]))
    st.markdown("**Why this offer**")
    st.write(facts["why"])
    if estimate["flags"]:
        st.warning("**Readiness risks**\n\n" + "\n".join(f"- {flag}" for flag in facts["risks"]))
    else:
        st.success("Stock, margin, and budget checks passed.")
    with st.expander("Impact, alternatives and similar products"):
        st.write(facts["impact"])
        st.caption(f"60-day repeat purchase estimate · {estimate['repeat']:.1%}")
        st.write(facts["alternative"])
        similar = substitutes(planner.bundle, estimate["product_id"])
        if similar:
            st.caption("Similar products · " + ", ".join(planner.products.loc[similar, "product"]))
        if os.environ.get("PROMOALIGN_LLM_KEY") and st.button("Summarize offer with AI"):
            wording = optional_summary(facts)
            if wording:
                st.write(wording)
            else:
                st.info("Using the calculated explanation shown above.")

    selected = estimate["offer"]
    if selected == "none":
        st.caption("Choose a promotional offer to save or submit a campaign.")
        return
    comment = st.text_input("Marketing submission comment", help="Required when Marketing readiness is amber.")
    draft_column, submit_column = st.columns(2)
    arguments = (estimate["store_id"], estimate["product_id"], estimate["segment"], selected, budget)
    if draft_column.button("Save draft", width="stretch"):
        apply_action(lambda: planner.create(*arguments), "Draft saved.", next_page="Readiness & approval")
    if submit_column.button("Submit as Marketing", type="primary", disabled=not estimate["eligible_to_approve"],
                            width="stretch"):
        apply_action(lambda: planner.submit(*arguments, comment), "Marketing approved. Awaiting merchandising and store operations.",
                     next_page="Readiness & approval")


def apply_action(call, message, next_page=None):
    try:
        call()
    except ValueError as error:
        st.error(str(error))
    else:
        st.session_state["notice"] = message
        if next_page:
            st.session_state["notice_destination"] = next_page
        st.rerun()


def reviews(planner, campaigns):
    page_heading("Readiness and approval", "Check the campaign and record each team’s decision before launch.")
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
        st.subheader("Record a review decision")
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
    page_heading("Campaign calendar", "See when campaigns are planned and track their status.")
    if campaigns:
        dates = pd.DataFrame([{"Campaign": names(planner, item) + " · " + item["id"],
                               "Start": item["start"], "End": item["end"], "Status": item["status"]}
                              for item in campaigns])
        st.plotly_chart(px.timeline(dates, x_start="Start", x_end="End", y="Campaign", color="Status"),
                        width="stretch", key="campaign-calendar")
    campaign_table(planner, campaigns)


def learning(planner, campaigns):
    page_heading("Campaign learning", "Run a simulated campaign and compare results with a full-price control group.")
    ready = {row["id"]: row for row in campaigns if row["status"] in {"Approved", "Simulated"}}
    if not ready:
        st.info("An approved campaign is required to run the 10% control simulation.")
        st.button("Open approvals", on_click=navigate, args=("Readiness & approval",))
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
    page_heading("Model quality", "Compare forecast accuracy on synthetic data the models did not train on.")
    metrics = json.loads((DATA / "quality.json").read_text(encoding="utf-8"))
    st.write(f"Held-out weeks {metrics['test_weeks'][0]}–{metrics['test_weeks'][1]} · synthetic cohorts")
    measures = pd.DataFrame([{"Model": name.replace("_", " ").title(), "Slice": label.replace("_", " ").title(),
                              "MAE (units)": item["mae"], "WAPE": "N/A" if item["wape"] is None else f"{item['wape']:.2%}",
                              "Cohorts": item["rows"]}
                             for name, slices in metrics["scores"].items() for label, item in slices.items()])
    st.caption("MAE is the average error in units. WAPE is the error relative to observed units. Lower is better for both.")
    st.dataframe(measures, hide_index=True, width="stretch")
    weights = pd.DataFrame(metrics["importance"]).head(10).sort_values("weight")
    st.plotly_chart(px.bar(weights, x="weight", y="feature", orientation="h",
                           labels={"weight": "Increase in weighted rate MAE", "feature": "Feature"}),
                    width="stretch", key="importance")
    st.caption("Permutation importance measures predictive contribution on held-out cohorts.")


st.html(f"<style>{Path(__file__).with_name('styles.css').read_text(encoding='utf-8')}</style>")
if not (DATA / "models.joblib").exists():
    st.error("Prepare the local dataset and models before opening the planner.")
    st.code("python data.py\npython preprocess.py\npython models.py")
    st.stop()

planner = get_planner(DATA)
campaigns = planner.campaigns()
page = navigation()
if notice := st.session_state.pop("notice", None):
    st.success(notice)
    if next_page := st.session_state.pop("notice_destination", None):
        st.button("Open readiness and approval", on_click=navigate, args=(next_page,))
handler = {
    "Overview": overview, "Planner": plan, "Readiness & approval": reviews,
    "Campaign calendar": calendar, "Learning": learning,
}
if page == "Model quality":
    quality()
else:
    handler[page](planner, campaigns)
