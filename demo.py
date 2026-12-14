"""Run the four planted scenarios and approval loop without editing app campaigns."""
import shutil
from pathlib import Path
from tempfile import TemporaryDirectory

from config import DATA, OFFERS, TEAMS
from engine import Planner
from models import retrain_candidate


def main():
    with TemporaryDirectory(prefix="promoalign-demo-") as directory:
        path = Path(directory)
        (path / "raw").mkdir()
        for filename in ("products.csv", "stores.csv"):
            shutil.copyfile(DATA / "raw" / filename, path / "raw" / filename)
        for filename in ("inventory.csv", "forecast.csv", "profiles.csv.gz", "contacts.csv",
                         "repeat.csv", "models.joblib", "panel.csv.gz"):
            shutil.copyfile(DATA / filename, path / filename)
        planner = Planner(path)
        low, _ = planner.evaluate(0, 0, "Value seekers", "off10")
        clear = planner.rank(1, 1, "Value seekers", goal="Clear stock")[0]
        spike = planner.rank(2, 32, "Value seekers", goal="Clear stock")[0]
        history = planner.rank(2, 32, "Value seekers", goal="Clear stock", mode="history_only")[0]
        loyal, _ = planner.evaluate(1, 1, "Premium loyalists", "off10")
        print(f"Low stock: {low['demand']:.0f} forecast units, {low['sold']:.0f} fulfillable. {low['flags'][0]}.")
        print(f"Clearance: {OFFERS[clear['offer']].name}, {clear['extra_units']:.0f} extra units.")
        print(f"Regional spike: {OFFERS[spike['offer']].name} adaptive, {OFFERS[history['offer']].name} history-only.")
        print(f"Full-price protection: {loyal['full_price']} discount exclusions.")
        campaign = planner.submit(1, 1, "Value seekers", clear["offer"], comment="Positive clearance impact.")
        for team in TEAMS[1:]:
            campaign = planner.review(campaign["id"], team, "Approved", "Campaign checks reviewed.")
        simulated = planner.simulate(campaign["id"])
        result = simulated["result"]
        print(f"Simulated: {result['treatment']} treatment, {result['control']} full-price control.")
        candidate = retrain_candidate(path, planner.campaigns())
        print(f"Future candidate retrained with {candidate['new_cohorts']} uncensored simulated cohorts.")


if __name__ == "__main__":
    main()
