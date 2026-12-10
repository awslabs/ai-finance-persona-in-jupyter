"""Price the study's four standard options with the coggit.com calculators.

Each calculator is a server-side form (https://www.coggit.com/freetools). This
script fills in the same inputs a person would type, submits the form, and
writes the prices coggit returns to `coggit_values.json`, which
`../references.ipynb` reads. Percentages are entered as fractions (0.05 is
5%), as the form expects.

    python fetch_coggit.py
"""

from __future__ import annotations

import datetime as dt
import html
import json
import re
import urllib.parse
import urllib.request
from pathlib import Path

URL = "https://www.coggit.com/coggit_inst.php"
HERE = Path(__file__).resolve().parent

# name: (tool id, page, {field: value}, field holding the price we compare)
OPTIONS = {
    "European call": (
        63, "European Option Pricing",
        {"Stock Price": ("e_1_1", 100), "Strike Price": ("e_1_2", 105), "Term (years)": ("e_1_3", 1),
         "Interest Rate": ("e_1_4", 0.05), "Dividend Yield": ("e_1_5", 0.02), "Volatility": ("e_1_6", 0.25)},
        "e_1_7",  # Call Price
    ),
    "American put": (
        83, "American Option Pricing",
        {"Stock Price": ("e_1_1", 100), "Strike Price": ("e_1_2", 105), "Term (years)": ("e_1_3", 1),
         "Interest Rate": ("e_1_4", 0.05), "Dividend Yield": ("e_1_5", 0), "Volatility": ("e_1_6", 0.25)},
        "e_1_8",  # Put Price
    ),
    "Down-and-out call": (
        85, "Barrier Option Pricing",
        {"Stock Price": ("e_1_1", 100), "Strike Price": ("e_1_2", 100), "Term (years)": ("e_1_3", 1),
         "Interest Rate": ("e_1_4", 0.05), "Dividend Yield": ("e_1_5", 0), "Volatility": ("e_1_6", 0.25),
         "Barrier": ("e_1_7", 90), "Rebate": ("e_1_8", 0)},
        "e_1_9",  # Down-and-out, Call Price
    ),
    "Geometric Asian call": (
        81, "Geometric Asian Option Prices",
        {"Stock Price": ("e_1_1", 100), "Strike Price": ("e_1_2", 100), "Term (years)": ("e_1_3", 1),
         "Time between Averaging Points": ("e_1_4", 1 / 12), "Number of Averaging Points": ("e_1_5", 12),
         "First Averaging Point": ("e_1_6", 1 / 12), "Interest Rate": ("e_1_8", 0.05),
         "Dividend Yield": ("e_1_9", 0), "Volatility": ("e_1_10", 0.25)},
        "e_1_11",  # Call on Average
    ),
}


def _request(data: bytes | None = None, query: str = "", cookie: str = "") -> tuple[str, list[str]]:
    headers = {"User-Agent": "Mozilla/5.0", **({"Cookie": cookie} if cookie else {})}
    req = urllib.request.Request(URL + query, data=data, headers=headers)
    with urllib.request.urlopen(req, timeout=30) as r:
        return r.read().decode("utf-8", "replace"), r.headers.get_all("Set-Cookie") or []


def _form_fields(page: str) -> dict[str, str]:
    """The form's fields and their current values, as a browser would submit them."""
    out: dict[str, str] = {}
    for tag in re.findall(r"<input[^>]*>", page):
        name, kind = re.search(r'name="([^"]+)"', tag), re.search(r'type="([^"]+)"', tag)
        if name and not (kind and kind.group(1) in ("submit", "image")):
            value = re.search(r'value="([^"]*)"', tag)
            out[name.group(1)] = html.unescape(value.group(1)) if value else ""
    for name, options in re.findall(r'<select[^>]*name="([^"]+)"[^>]*>(.*?)</select>', page, re.S):
        chosen = re.search(r'value="([^"]*)"[^>]*selected', options) or re.search(r'value="([^"]*)"', options)
        out[name] = chosen.group(1) if chosen else ""
    return out


def price(tool: int, inputs: dict[str, tuple[str, float]], output: str) -> float:
    page, cookies = _request(query=f"?toolid={tool}")
    form = _form_fields(page)
    for field, value in inputs.values():
        form.update({field: str(value), f"{field}_val": str(value), f"{field}_changed": "Y"})
    form["enter_submit"] = ""
    cookie = "; ".join(c.split(";")[0] for c in cookies)
    page, _ = _request(urllib.parse.urlencode(form).encode(), cookie=cookie)
    return float(_form_fields(page)[f"{output}_val"])


def main() -> None:
    values = {
        name: {
            "coggit_page": page,
            "inputs": {label: value for label, (_, value) in inputs.items()},
            "price": price(tool, inputs, output),
        }
        for name, (tool, page, inputs, output) in OPTIONS.items()
    }
    record = {"fetched": dt.date.today().isoformat(), "source": "https://www.coggit.com/freetools", "options": values}
    (HERE / "coggit_values.json").write_text(json.dumps(record, indent=2) + "\n")
    for name, v in values.items():
        print(f"{name:<22} {v['price']:.10f}")


if __name__ == "__main__":
    main()
