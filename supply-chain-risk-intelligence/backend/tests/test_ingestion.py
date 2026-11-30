"""Parser tests use small FORMAT fixtures mirroring each API's documented response schema (not real observations)."""
from scrip.ingestion import gdelt, geo, noaa
from scrip.ingestion.country_codes import DATACO_ES_TO_ISO3, to_iso3


def test_locode_coordinates():
    assert geo.parse_locode_coords("5155N 00430E") == (51 + 55 / 60, 4 + 30 / 60)
    lat, lon = geo.parse_locode_coords("3346S 07040W")
    assert lat < 0 and lon < 0
    assert geo.parse_locode_coords("") is None


def test_noaa_parser():
    payload = {"features": [{"id": "x1", "geometry": {"type": "Polygon", "coordinates": [[[-80, 25], [-80, 27], [-82, 27], [-80, 25]]]},
                             "properties": {"id": "x1", "event": "Hurricane Warning", "severity": "Extreme", "certainty": "Likely",
                                            "urgency": "Immediate", "areaDesc": "Miami-Dade", "headline": "Hurricane Warning issued",
                                            "onset": "2026-09-01T10:00:00-04:00", "expires": "2026-09-02T10:00:00-04:00"}}]}
    df = noaa.parse(payload)
    assert len(df) == 1 and df.event.iat[0] == "Hurricane Warning"
    assert 25 <= df.lat.iat[0] <= 27 and -82 <= df.lon.iat[0] <= -80


def test_gdelt_parser():
    payload = {"articles": [{"url": "https://example.org/a", "title": "Port strike ", "seendate": "20261128T101500Z",
                             "domain": "example.org", "language": "English", "sourcecountry": "Belgium"}]}
    df = gdelt.parse(payload, "labor")
    assert df.title.iat[0] == "Port strike" and df.published_at.iat[0].year == 2026


def test_dataco_country_mapping_complete():
    assert to_iso3("Alemania") == "DEU" and to_iso3("EE. UU.") == "USA" and to_iso3("Nowhere") is None
    assert len(set(DATACO_ES_TO_ISO3.values())) > 160


def test_haversine():
    km = geo.haversine_km(51.92, 4.48, 1.29, 103.85)  # Rotterdam - Singapore
    assert 10_400 < km < 10_600
