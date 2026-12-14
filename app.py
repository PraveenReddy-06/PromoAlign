"""Run the local planner with: python -m streamlit run app.py."""
import json
import logging
import os
import subprocess
from html import escape
from pathlib import Path

import pandas as pd
import plotly.express as px
import streamlit as st

from bootstrap import prepare_demo
from config import DATA, DEFAULT_BUDGET, OFFERS, SEGMENT_NAMES, TEAMS, WEEKS, week_date
from engine import Planner, next_reviewer
from explain import explain, optional_summary
from models import retrain_candidate, substitutes

GOALS = ["Grow profit", "Clear stock", "Build loyalty"]
MARKETING_PAGE = "Marketing planner"
STATUS_PAGE = "Campaign status"
PAGES = ["Overview", MARKETING_PAGE, STATUS_PAGE, *TEAMS[1:], "Campaign calendar", "Learning", "Model quality"]
READINESS_COLOR = {"Green": "green", "Amber": "amber", "Red": "red"}

st.set_page_config(page_title="PromoAlign | Promotion Planner", page_icon="🟩", layout="wide",
                   initial_sidebar_state="expanded")


def page_heading(title, description):
    st.header(title)
    st.html(f'<p class="pa-page-description">{escape(description)}</p>')


def navigate(page, campaign_id=None):
    st.session_state["workspace_page"] = page
    if campaign_id:
        st.session_state["focus_campaign"] = campaign_id


def navigation():
    with st.sidebar:
        st.html("""
        <div class="pa-brand">
          <span class="pa-brand-mark" aria-hidden="true">PA</span>
          <div><div class="pa-brand-name">PromoAlign</div><small>Retail promotion workspace</small></div>
        </div>
        """)
        st.caption("Workspace")
        if destination := st.session_state.pop("next_workspace", None):
            navigate(destination)
        if st.session_state.get("workspace_page") not in PAGES:
            navigate(MARKETING_PAGE)
        page = st.radio("Workspace", PAGES, key="workspace_page", label_visibility="collapsed")
        st.html(f'<div class="pa-sidebar-meta">Synthetic data<br>Campaign starts {week_date(WEEKS):%d %b %Y}</div>')
    return page


@st.cache_resource(show_spinner="Preparing forecasts. The first launch can take a few minutes.")
def get_planner(path):
    prepare_demo(path)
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
        st.button("Open planner", on_click=navigate, args=(MARKETING_PAGE,))
        return
    st.dataframe(pd.DataFrame([
        {"Campaign": names(planner, row), "Status": workflow_status(row), "Start": row["start"],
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


def load_demo_offer(planner, campaigns):
    segment, goal = "Value seekers", "Clear stock"
    for store_id, product_id in ((1, 1), (2, 32)):
        offers = planner.rank(store_id, product_id, segment, DEFAULT_BUDGET, goal, campaigns=campaigns)
        offer = next((row for row in offers if row["eligible_to_approve"]), None)
        if offer:
            st.session_state.update({
                "plan_region": planner.stores.loc[store_id, "region"],
                "plan_store": store_id,
                "plan_category": planner.products.loc[product_id, "category"],
                "plan_goal": goal,
                "plan_product": product_id,
                "plan_segment": segment,
                "plan_budget": DEFAULT_BUDGET,
                f"inspect-{store_id}-{product_id}-{segment}-{goal}": offer["offer"],
            })
            return
    st.session_state["notice"] = (
        "error", "Both demo offers are currently blocked. Open Campaign status to review existing campaigns."
    )


def plan(planner, campaigns):
    page_heading("Promotion planner", "Find an offer that matches local demand, available stock, and your campaign goal.")
    with st.container(key="campaign_setup"):
        st.subheader("Campaign setup")
        st.button("Load an eligible demo offer", on_click=load_demo_offer, args=(planner, campaigns))
        region_field, store_field, category_field, goal_field = st.columns(4)
        regions = planner.stores.region.unique().tolist()
        region = region_field.selectbox("Region", regions, key="plan_region")
        site = planner.stores[planner.stores.region.eq(region)]
        if st.session_state.get("plan_store") not in site.index:
            st.session_state["plan_store"] = site.index[min(1, len(site) - 1)]
        store = store_field.selectbox("Store", site.index, format_func=site.store.get, key="plan_store")
        category = category_field.selectbox("Category", planner.products.category.unique().tolist(), key="plan_category")
        goal = goal_field.selectbox("Goal", GOALS, key="plan_goal")
        product_field, segment_field, budget_field = st.columns(3)
        catalog = planner.products[planner.products.category.eq(category)]
        if st.session_state.get("plan_product") not in catalog.index:
            st.session_state["plan_product"] = catalog.index[min(1, len(catalog) - 1)]
        product_id = product_field.selectbox("Product", catalog.index, format_func=catalog["product"].get,
                                             key="plan_product")
        segment = segment_field.selectbox("Customer segment", SEGMENT_NAMES, key="plan_segment")
        if "plan_budget" not in st.session_state:
            st.session_state["plan_budget"] = DEFAULT_BUDGET
        budget = budget_field.number_input("Contact and reward budget (₹)", min_value=0.0,
                                           step=100.0, key="plan_budget")

    rows = planner.rank(store, product_id, segment, budget, goal, campaigns=campaigns)
    recommended = next((row for row in rows if row["eligible_to_approve"]), None)
    product, store_name = catalog.loc[product_id, "product"], site.loc[store, "store"]
    offer_summary(recommended, product, store_name, segment)
    if recommended is None:
        existing = next((row for row in planner.active(campaigns)
                         if (row["estimate"]["store_id"], row["estimate"]["product_id"], row["estimate"]["segment"])
                         == (store, product_id, segment)), None)
        if existing:
            st.info("An existing campaign already reserves this audience and stock for the current planning window.")
            st.button("Open existing campaign", on_click=navigate, args=(STATUS_PAGE, existing["id"]))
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
        st.info("Full price is the comparison baseline. Choose a promotional offer to submit a campaign.")
        st.button("Submit as Marketing", disabled=True, width="stretch")
        return
    readiness_badges = " ".join(badge(f"{team} · {color}", READINESS_COLOR[color])
                                for team, color in estimate["readiness"].items())
    st.html(f'<div aria-label="Team readiness">{readiness_badges}</div>')
    if not estimate["eligible_to_approve"]:
        st.caption("Submission is blocked by the readiness checks above. You can save a draft.")
    elif estimate["readiness"][TEAMS[0]] == "Amber":
        st.info("Ready to submit with a Marketing comment. Amber requires a reason to proceed.")
    comment = st.text_input("Marketing submission comment", help="Required when Marketing readiness is amber.")
    draft_column, submit_column = st.columns(2)
    arguments = (estimate["store_id"], estimate["product_id"], estimate["segment"], selected, budget)
    if draft_column.button("Save draft", width="stretch"):
        message = ("Draft sent to Store operations for a stock count."
                   if estimate["stock"] is None else "Draft saved.")
        apply_action(lambda: planner.create(*arguments), message, next_page=STATUS_PAGE)
    if submit_column.button("Submit as Marketing", type="primary", disabled=not estimate["eligible_to_approve"],
                            width="stretch"):
        apply_action(lambda: planner.submit(*arguments, comment), "Submitted to Merchandising for review.",
                     next_page=STATUS_PAGE)


def record_action(call, message, next_page=None):
    try:
        result = call()
    except ValueError as error:
        st.session_state["notice"] = ("error", str(error))
    else:
        st.session_state["notice"] = ("success", message)
        if next_page:
            st.session_state["next_workspace"] = next_page
            st.session_state["focus_campaign"] = result["id"]


def apply_action(call, message, next_page=None):
    record_action(call, message, next_page)
    st.rerun()


def workflow_status(campaign):
    if reviewer := next_reviewer(campaign):
        return f"Waiting for {reviewer}"
    if campaign["status"] == "Draft" and campaign["estimate"]["stock"] is None:
        return "Store operations verifying stock"
    return campaign["status"]


def handoff_steps(campaign):
    waiting = next_reviewer(campaign)
    steps = []
    for team in TEAMS:
        review = campaign["reviews"].get(team)
        if campaign["status"] == "Changes requested" and team == TEAMS[0]:
            state, color = "Revision needed", "amber"
        elif review:
            state = review["decision"]
            color = {"Approved": "green", "Rejected": "red", "Changes requested": "amber"}[state]
        elif team == waiting:
            state, color = "Ready to review", "amber"
        elif campaign["status"] == "Draft" and team == TEAMS[0]:
            state, color = "Draft", "neutral"
        elif campaign["status"] == "Rejected":
            state, color = "Review closed", "neutral"
        else:
            state, color = "Awaiting handoff", "neutral"
        steps.append(f'<li><strong>{escape(team)}</strong>{badge(state, color)}</li>')
    st.html(f'<ol class="pa-handoff" aria-label="Campaign handoff stages">{"".join(steps)}</ol>')


def campaign_context(campaign):
    estimate = campaign["estimate"]
    st.caption(f"{estimate['segment']} · {campaign['start']} to {campaign['end']} (end exclusive) · "
               f"Revision {campaign['revision']}")


def status_page(planner, campaigns):
    page_heading(STATUS_PAGE, "Track where each campaign is in the handoff and respond to feedback.")
    if not campaigns:
        campaign_table(planner, campaigns)
        return
    lookup = {row["id"]: row for row in campaigns}
    if (focus := st.session_state.pop("focus_campaign", None)) in lookup:
        st.session_state["campaign_status_id"] = focus
    campaign_id = st.selectbox("Campaign", lookup, format_func=lambda key: names(planner, lookup[key]),
                               key="campaign_status_id")
    campaign = lookup[campaign_id]
    estimate = campaign["estimate"]
    st.write(f"**{workflow_status(campaign)}**")
    campaign_context(campaign)
    handoff_steps(campaign)
    for team, review in campaign["reviews"].items():
        if review["decision"] in {"Changes requested", "Rejected"}:
            st.warning(f"**{team} · {review['decision']}**\n\n{review['comment']}")
    if estimate["flags"]:
        st.warning("**Readiness checks**\n\n" + "\n".join(f"- {flag}" for flag in estimate["flags"]))
    if campaign["status"] != "Simulated":
        marketing_actions(planner, campaign)
    if campaign["status"] in {"Approved", "Simulated"}:
        st.button("Open learning", on_click=navigate, args=("Learning",))
    st.subheader("Decision log")
    st.dataframe(pd.DataFrame(campaign["log"]), hide_index=True, width="stretch")


def marketing_actions(planner, campaign):
    estimate = campaign["estimate"]
    campaign_id, revision = campaign["id"], campaign["revision"]
    if campaign["status"] == "Draft" and estimate["eligible_to_approve"]:
        with st.form(f"marketing-submit-{campaign_id}-{revision}"):
            st.subheader("Submit draft to Merchandising")
            comment = st.text_area("Marketing comment", help="Required when Marketing readiness is amber.")
            if st.form_submit_button("Submit draft", type="primary"):
                apply_action(lambda: planner.review(campaign_id, TEAMS[0], "Submitted", comment, revision=revision),
                             "Submitted to Merchandising for review.", next_page=STATUS_PAGE)
    if campaign["status"] == "Draft" and estimate["stock"] is None:
        st.info("Store operations must confirm stock before Marketing can submit this draft.")
    with st.expander("Edit as Marketing", expanded=campaign["status"] == "Changes requested"):
        with st.form(f"marketing-edit-{campaign_id}-{revision}"):
            offer = st.selectbox("Revised offer", [key for key in OFFERS if key != "none"],
                                 index=list(OFFERS).index(estimate["offer"]) - 1,
                                 format_func=lambda key: OFFERS[key].name)
            budget = st.number_input("Revised budget (₹)", min_value=0.0, value=float(estimate["budget"]))
            note = st.text_area("Reason for the change")
            st.caption("Saving opens a new draft revision and clears approvals.")
            if st.form_submit_button("Save revised draft"):
                apply_action(lambda: planner.review(campaign_id, TEAMS[0], "Modified", note,
                                                    offer=offer, budget=budget, revision=revision),
                             "Draft updated. Submit it when it is ready.", next_page=STATUS_PAGE)


def reviewer_metrics(estimate, team):
    if team == TEAMS[1]:
        metrics = [
            ("Unit margin", f"{estimate['margin']:.1%}"),
            ("Gross profit at full price", rupees(estimate["baseline_profit"])),
            ("Extra gross profit", rupees(estimate["extra_profit"])),
        ]
    else:
        metrics = [
            ("Expected demand", f"{estimate['demand']:,.0f}"),
            ("Units you can sell", f"{estimate['sold']:,.0f}"),
            ("Safety stock", f"{estimate['safety']:,.0f}"),
        ]
    for column, (label, value) in zip(st.columns(3), metrics, strict=True):
        column.metric(label, value)
    if team == TEAMS[2]:
        text = f"On hand: {estimate['stock']:,.0f} units."
        if estimate["incoming"]:
            text += f" Incoming: {estimate['incoming']:,.0f} units on {estimate['arrival']}."
        st.caption(text)


def review_form(planner, campaign, team):
    campaign_id, revision = campaign["id"], campaign["revision"]
    estimate = campaign["estimate"]
    color = estimate["readiness"][team]
    comment_key = f"review-comment-{team}-{campaign_id}-{revision}"
    already_checked_by_operations = campaign["reviews"].get(TEAMS[2], {}).get("decision") == "Approved"
    sends_to_operations = team == TEAMS[1] and not already_checked_by_operations
    messages = {
        "Approved": ("Approved and sent to Store operations." if sends_to_operations
                     else "Campaign approved and ready to simulate in Learning."),
        "Changes requested": "Sent back to Marketing with your feedback.",
        "Rejected": "Campaign rejected. Marketing can see your reason.",
    }

    def decide(decision):
        record_action(lambda: planner.review(campaign_id, team, decision, st.session_state[comment_key],
                                             revision=revision), messages[decision])

    with st.form(f"review-{team}-{campaign_id}-{revision}"):
        st.text_area("Review comment", key=comment_key,
                     help="Required for an amber approval, a change request, or a rejection.")
        approve, request, reject = st.columns(3)
        approve.form_submit_button("Approve", type="primary", on_click=decide, args=("Approved",),
                                   disabled=color == "Red" or not estimate["eligible_to_approve"], width="stretch")
        request.form_submit_button("Request changes", on_click=decide, args=("Changes requested",), width="stretch")
        reject.form_submit_button("Reject", on_click=decide, args=("Rejected",), width="stretch")


def verify_stock_queue(planner, campaigns):
    verification = [row for row in campaigns
                    if row["status"] == "Draft" and row["estimate"]["stock"] is None]
    if not verification:
        return
    st.subheader("Stock counts requested")
    st.caption("Confirm the on-hand count so Marketing can send the revised draft for review.")
    for campaign in verification:
        campaign_id, revision = campaign["id"], campaign["revision"]
        quantity_key, note_key = f"stock-count-{campaign_id}-{revision}", f"stock-note-{campaign_id}-{revision}"

        def confirm(identifier=campaign_id, current_revision=revision, count=quantity_key, note=note_key):
            record_action(lambda: planner.confirm_stock(identifier, TEAMS[2], st.session_state[count],
                                                         st.session_state[note], revision=current_revision),
                          "Stock confirmed. Marketing can review the recalculated draft.")

        with st.form(f"stock-verify-{campaign_id}-{revision}", clear_on_submit=False):
            st.write(f"**{names(planner, campaign)}**")
            st.number_input("Verified on-hand units", min_value=0, step=1, key=quantity_key)
            st.text_area("Stock verification comment", key=note_key)
            st.form_submit_button("Confirm stock", type="primary", on_click=confirm)


def review_queue(planner, campaigns, team):
    description = ("Review campaign margin and profit before sending it to Store operations." if team == TEAMS[1]
                   else "Review demand and stock for campaigns already approved by Merchandising.")
    page_heading(team, description)
    queue = [row for row in campaigns if next_reviewer(row) == team]
    st.subheader("Campaigns to review")
    if not queue:
        st.info("No campaigns are waiting for your review.")
    for campaign in queue:
        estimate = campaign["estimate"]
        with st.container(border=True):
            st.subheader(names(planner, campaign))
            campaign_context(campaign)
            handoff_steps(campaign)
            reviewer_metrics(estimate, team)
            color = estimate["readiness"][team]
            st.html(badge(f"{color} readiness", READINESS_COLOR[color]))
            if estimate["flags"]:
                st.warning("\n".join(f"- {flag}" for flag in estimate["flags"]))
            review_form(planner, campaign, team)
    if team == TEAMS[2]:
        verify_stock_queue(planner, campaigns)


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
        st.button("Open approvals", on_click=navigate, args=(STATUS_PAGE,))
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
try:
    planner = get_planner(DATA)
except (OSError, subprocess.CalledProcessError, RuntimeError):
    logging.exception("PromoAlign could not prepare its demo on startup")
    st.error("PromoAlign could not prepare its demo. Check the server logs and retry.")
    if st.button("Retry startup"):
        st.rerun()
    st.stop()
campaigns = planner.campaigns()
page = navigation()
if notice := st.session_state.pop("notice", None):
    level, message = notice
    (st.success if level == "success" else st.error)(message)
handler = {
    "Overview": overview, MARKETING_PAGE: plan, STATUS_PAGE: status_page,
    "Campaign calendar": calendar, "Learning": learning,
}
if page == "Model quality":
    quality()
elif page in TEAMS[1:]:
    review_queue(planner, campaigns, page)
else:
    handler[page](planner, campaigns)
