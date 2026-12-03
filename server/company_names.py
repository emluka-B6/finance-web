import re


# Add Polish company-name phrases here, longest first. Patterns can accept
# both accented and unaccented spellings from the quote provider.
POLISH_COMPANY_SHORT_NAMES = (
    (r"Powszechna\s+Kasa\s+Oszcz[eę]dno[sś]ci", "PKO"),
    (r"Polska\s+Kasa\s+Opieki", "PKO"),
    (r"Polska Grupa Energetyczna" , "PGE"),
    (r"Powszechny\s+Zak[lł]ad\s+Ubezpiecze[nń]", "PZU"),
    (r"Kombinat\s+G[oó]rniczo[-\s]+Hutniczy\s+Mied[zź]", "KGHM"),
)


def company_display_name(name, symbol):
    """Shorten Warsaw-listed company labels without changing stored names."""
    if not symbol.upper().endswith(".WA"):
        return name

    for phrase, short in POLISH_COMPANY_SHORT_NAMES:
        name = re.sub(rf"\b(?:{phrase})\b", short, name, flags=re.IGNORECASE)
        abbreviation = re.escape(short)
        name = re.sub(
            rf"\b{abbreviation}(?:\s+{abbreviation})+\b",
            short,
            name,
            flags=re.IGNORECASE,
        )
    return name