"""Install the bounding sites the pinned GR1 loader expects in aigen MJCF."""

import sys
from pathlib import Path
from xml.etree import ElementTree as ET

CATEGORIES = ("apricot", "artichoke", "beet", "lobster", "pomegranate", "radish")


def add_bounding_sites(path):
    tree = ET.parse(path)
    body = tree.find("./worldbody/body")
    if body.find("site[@name='bottom_site']") is not None:
        return

    obj = body.find("body")
    bounds = obj.find("geom[@name='reg_bbox']")
    x, y, z = map(float, bounds.attrib["pos"].split())
    rx, ry, rz = map(float, bounds.attrib["size"].split())
    for name, pos in (
        ("bottom_site", (x, y, z - rz)),
        ("top_site", (x, y, z + rz)),
        ("horizontal_radius_site", (rx, ry, z)),
    ):
        ET.SubElement(
            body, "site", name=name, pos=" ".join(map(str, pos)), size="0.005", rgba="0 0 0 0"
        )
    obj.remove(bounds)
    temporary = path.with_suffix(".xml.gr1-tmp")
    tree.write(temporary, encoding="unicode")
    temporary.replace(path)


def main():
    root = Path(sys.argv[1])
    for category in CATEGORIES:
        paths = sorted((root / category).glob("*/model.xml"))
        if not paths:
            raise FileNotFoundError(f"Missing generated models for {category} in {root}")
        for path in paths:
            add_bounding_sites(path)


if __name__ == "__main__":
    main()
