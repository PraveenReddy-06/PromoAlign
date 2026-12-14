from dataclasses import dataclass
from datetime import date, timedelta
from pathlib import Path

SEED = 42
ROOT = Path(__file__).resolve().parent
DATA = ROOT / "workspace"
START = date(2024, 1, 1)
WEEKS = 104
CATEGORIES = ("Footwear", "Electronics", "Grocery", "Home", "Fitness")
REGIONS = ("Coastal Andhra", "Telangana", "Rayalaseema")
TEAMS = ("Marketing", "Merchandising", "Store operations")
MIN_MARGIN = 0.15
CONTACT_COST = 0.40
POINT_COST = 7.0
DEFAULT_BUDGET = 2500.0
SEGMENT_NAMES = ("Value seekers", "Occasional shoppers", "Regular shoppers", "Premium loyalists")


@dataclass(frozen=True)
class Offer:
    name: str
    discount: float = 0
    bundle: int = 1
    points: bool = False


OFFERS = {
    "none": Offer("Full price"),
    "off10": Offer("10% off", .10),
    "off20": Offer("20% off", .20),
    "off30": Offer("30% off", .30),
    "bundle": Offer("Buy 2, get 15% off", .15, 2),
    "points": Offer("Loyalty points", points=True),
}
TREATMENTS = tuple(key for key in OFFERS if key != "none")


def week_date(week):
    return START + timedelta(weeks=int(week))


def week_of(day):
    return (day - START).days // 7
