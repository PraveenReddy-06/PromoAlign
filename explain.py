"""Render checked numerical facts and optionally add qualitative LLM wording."""
import json
import os
import urllib.error
import urllib.request

from config import OFFERS


def explain(offer, alternatives, product, store):
    choice = next((row for row in alternatives if row["eligible_to_approve"] and row["offer"] != offer["offer"]), None)
    why = (f"{offer['segment']} at {store} have {offer['affinity']:.2f}× affinity for this category. "
           f"The model forecasts {offer['demand']:.0f} units with {OFFERS[offer['offer']].name.lower()} "
           f"and {offer['no_offer_demand']:.0f} at full price for the same {offer['eligible']:,} eligible shoppers.")
    if offer["regional_spike"]:
        why += " Recent local browsing and cart activity indicate a regional demand spike."
    impact = (f"Projected gross profit changes by ₹{offer['extra_profit']:,.0f} after outreach and rewards. "
              f"The plan fulfills {offer['sold']:.0f} units with a {offer['margin']:.1%} unit margin. "
              f"{offer['full_price']:,} full-price shoppers and {offer['contact_limited']:,} contact-limited shoppers "
              "are excluded by the applicable rules.")
    risks = (offer["flags"] or ["The candidate meets the modeled stock, margin and budget checks."])
    alternate = (f"{OFFERS[choice['offer']].name} for {product} is the next eligible offer."
                 if choice else "Keep full price or compare another product or store.")
    return {"why": why, "impact": impact, "risks": risks, "alternative": alternate}


def optional_summary(explanation):
    """Let an LLM choose an emphasis while rendering only a calculated fact."""
    key = os.environ.get("PROMOALIGN_LLM_KEY")
    if not key:
        return None
    facts = {name: explanation[name] for name in ("why", "impact", "alternative")}
    payload = json.dumps({
        "model": os.environ.get("PROMOALIGN_LLM_MODEL", "gpt-4o-mini"),
        "messages": [{"role": "system", "content": "Select the most decision-relevant fact. Reply with exactly one key: why, impact, alternative."},
                     {"role": "user", "content": json.dumps(facts)}],
        "max_tokens": 12,
    }).encode()
    request = urllib.request.Request(
        "https://api.openai.com/v1/chat/completions", data=payload,
        headers={"Authorization": f"Bearer {key}", "Content-Type": "application/json"}, method="POST")
    try:
        with urllib.request.urlopen(request, timeout=5) as response:
            selected = json.load(response)["choices"][0]["message"]["content"].strip()
            return facts.get(selected)
    except (urllib.error.URLError, TimeoutError, ValueError, KeyError, IndexError):
        return None
