from scrip.models import nlp_risk as n


def test_negation_and_deescalation():
    ex = n.RuleExtractor()
    assert not any(e.category == "labor" and e.severity > 0.6 for e in ex.extract("No strike expected at Antwerp port"))
    hot = max(e.severity for e in ex.extract("Dockworkers strike shuts Port of Rotterdam"))
    cool = max(e.severity for e in ex.extract("Strike ends at Port of Rotterdam as deal reached"))
    assert cool < hot


def test_entities_and_chokepoints():
    ex = n.RuleExtractor()
    got = ex.extract("Houthi attacks in the Red Sea force carriers to reroute around Africa")
    assert got and got[0].chokepoint == "Suez Canal / Red Sea"
    got = ex.extract("Typhoon shuts Kaohsiung port")
    assert got[0].iso3 == "TWN" and got[0].port_locode == "TWKHH"
    assert ex.extract("Chef shares recipe for perfect summer salad") == []


def test_fixture_regression():
    r = n.evaluate()
    assert r["category_micro_f1"] >= 0.85 and r["risk_detection"]["accuracy"] >= 0.9


def test_country_intensity_decay():
    import pandas as pd
    now = pd.Timestamp("2026-11-30", tz="UTC")
    sig = pd.DataFrame({"iso3": ["CHN", "CHN", "USA"], "severity": [0.9, 0.9, 0.9], "confidence": [1, 1, 1],
                        "published_at": [now, now - pd.Timedelta(days=60), now], "source_kind": ["news"] * 3})
    out = n.country_intensity(sig, now=now.to_pydatetime()).set_index("iso3")
    assert 0 < out.loc["USA", "news_intensity"] < out.loc["CHN", "news_intensity"] < 1
