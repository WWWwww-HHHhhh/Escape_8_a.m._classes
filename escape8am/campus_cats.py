# WuJietao DSC2509043
from dataclasses import dataclass
# WuJietao DSC2509043
@dataclass(frozen=True)
class CampusCat:
    # WuJietao DSC2509043
    key: str
    name: str


# WuJietao DSC2509043
CAMPUS_CATS = (
    CampusCat("nai-te", "Milk"),
    CampusCat("mooncake", "Mooncake"),
    CampusCat("suger", "suger"),
    CampusCat("tumi", "Tumi"),
    CampusCat("nori", "Nori"),
    CampusCat("egg-yolk-pastry", "egg yolk pastry"),
    CampusCat("wei-wei", "Wei Wei"),
    CampusCat("bell", "bell"),
)
CAT_VIEWS = ("front", "back", "left", "right")
