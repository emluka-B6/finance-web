import pytest

from server.company_names import company_display_name


@pytest.mark.parametrize(
    ('name', 'symbol', 'expected'),
    [
        ('PKO Powszechna Kasa Oszczednosci S.A.', 'PKO.WA', 'PKO S.A.'),
        ('Powszechna Kasa Oszczędności Bank Polski PKO S.A.', 'pko.wa', 'PKO S.A.'),
        ('PKO PKO S.A.', 'PKO.WA', 'PKO S.A.'),
        ('Powszechny Zakład Ubezpieczeń S.A.', 'PZU.WA', 'PZU S.A.'),
        ('KGHM Polska Miedź S.A.', 'KGH.WA', 'KGHM Polska Miedź S.A.'),
        ('PKO PKO S.A.', 'PKO', 'PKO PKO S.A.'),
    ],
)
def test_company_display_name(name, symbol, expected):
    assert company_display_name(name, symbol) == expected