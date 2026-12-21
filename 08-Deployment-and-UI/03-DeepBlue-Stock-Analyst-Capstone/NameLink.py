"""Returns a web page about a company for aim.py to load with WebBaseLoader.

The original NameLink module was never committed to this repo. This stand-in
returns the company's Wikipedia page; swap in your own source (company site,
news page and so on) by editing COMPANY_LINKS.
"""

COMPANY_LINKS = {
    "Mastek": "https://en.wikipedia.org/wiki/Mastek",
}


def LinkReturn(company: str) -> str:
    return COMPANY_LINKS.get(company, f"https://en.wikipedia.org/wiki/{company.replace(' ', '_')}")
