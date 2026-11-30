"""Country name normalisation.

DataCo stores destination countries in Spanish. This hand-built mapping converts them to
ISO 3166-1 alpha-3 so they can be joined with World Bank indicators and geography.
Territories without their own World Bank series (Guadeloupe, Martinique, French Guiana,
Western Sahara) map to their own ISO code; joins then simply yield missing macro values.
"""
from __future__ import annotations

DATACO_ES_TO_ISO3: dict[str, str] = {
    "Afganistán": "AFG", "Albania": "ALB", "Alemania": "DEU", "Angola": "AGO", "Arabia Saudí": "SAU",
    "Argelia": "DZA", "Argentina": "ARG", "Armenia": "ARM", "Australia": "AUS", "Austria": "AUT",
    "Azerbaiyán": "AZE", "Bangladés": "BGD", "Barbados": "BRB", "Baréin": "BHR", "Belice": "BLZ",
    "Benín": "BEN", "Bielorrusia": "BLR", "Bolivia": "BOL", "Bosnia y Herzegovina": "BIH", "Botsuana": "BWA",
    "Brasil": "BRA", "Bulgaria": "BGR", "Burkina Faso": "BFA", "Burundi": "BDI", "Bután": "BTN",
    "Bélgica": "BEL", "Camboya": "KHM", "Camerún": "CMR", "Canada": "CAN", "Chad": "TCD", "Chile": "CHL",
    "China": "CHN", "Chipre": "CYP", "Colombia": "COL", "Corea del Sur": "KOR", "Costa Rica": "CRI",
    "Costa de Marfil": "CIV", "Croacia": "HRV", "Cuba": "CUB", "Dinamarca": "DNK", "Ecuador": "ECU",
    "Egipto": "EGY", "El Salvador": "SLV", "Emiratos Árabes Unidos": "ARE", "Eritrea": "ERI",
    "Eslovaquia": "SVK", "Eslovenia": "SVN", "España": "ESP", "Estados Unidos": "USA", "EE. UU.": "USA",
    "Estonia": "EST", "Etiopía": "ETH", "Filipinas": "PHL", "Finlandia": "FIN", "Francia": "FRA",
    "Gabón": "GAB", "Georgia": "GEO", "Ghana": "GHA", "Grecia": "GRC", "Guadalupe": "GLP",
    "Guatemala": "GTM", "Guayana Francesa": "GUF", "Guinea": "GIN", "Guinea Ecuatorial": "GNQ",
    "Guinea-Bissau": "GNB", "Guyana": "GUY", "Haití": "HTI", "Honduras": "HND", "Hong Kong": "HKG",
    "Hungría": "HUN", "India": "IND", "Indonesia": "IDN", "Irak": "IRQ", "Irlanda": "IRL", "Irán": "IRN",
    "Israel": "ISR", "Italia": "ITA", "Jamaica": "JAM", "Japón": "JPN", "Jordania": "JOR",
    "Kazajistán": "KAZ", "Kenia": "KEN", "Kirguistán": "KGZ", "Kuwait": "KWT", "Laos": "LAO",
    "Lesoto": "LSO", "Liberia": "LBR", "Libia": "LBY", "Lituania": "LTU", "Luxemburgo": "LUX",
    "Líbano": "LBN", "Macedonia": "MKD", "Madagascar": "MDG", "Malasia": "MYS", "Mali": "MLI",
    "Marruecos": "MAR", "Martinica": "MTQ", "Mauritania": "MRT", "Moldavia": "MDA", "Mongolia": "MNG",
    "Montenegro": "MNE", "Mozambique": "MOZ", "Myanmar (Birmania)": "MMR", "México": "MEX",
    "Namibia": "NAM", "Nepal": "NPL", "Nicaragua": "NIC", "Nigeria": "NGA", "Noruega": "NOR",
    "Nueva Zelanda": "NZL", "Níger": "NER", "Omán": "OMN", "Pakistán": "PAK", "Panamá": "PAN",
    "Papúa Nueva Guinea": "PNG", "Paraguay": "PRY", "Países Bajos": "NLD", "Perú": "PER",
    "Polonia": "POL", "Portugal": "PRT", "Qatar": "QAT", "Reino Unido": "GBR",
    "República Centroafricana": "CAF", "República Checa": "CZE", "República Democrática del Congo": "COD",
    "República Dominicana": "DOM", "República de Gambia": "GMB", "República del Congo": "COG",
    "Ruanda": "RWA", "Rumania": "ROU", "Rusia": "RUS", "Senegal": "SEN", "Serbia": "SRB",
    "Sierra Leona": "SLE", "Singapur": "SGP", "Siria": "SYR", "Somalia": "SOM", "Sri Lanka": "LKA",
    "Suazilandia": "SWZ", "SudAfrica": "ZAF", "Sudán": "SDN", "Sudán del Sur": "SSD", "Suecia": "SWE",
    "Suiza": "CHE", "Surinam": "SUR", "Sáhara Occidental": "ESH", "Tailandia": "THA", "Taiwán": "TWN",
    "Tanzania": "TZA", "Tayikistán": "TJK", "Togo": "TGO", "Trinidad y Tobago": "TTO",
    "Turkmenistán": "TKM", "Turquía": "TUR", "Túnez": "TUN", "Ucrania": "UKR", "Uganda": "UGA",
    "Uruguay": "URY", "Uzbekistán": "UZB", "Venezuela": "VEN", "Vietnam": "VNM", "Yemen": "YEM",
    "Yibuti": "DJI", "Zambia": "ZMB", "Zimbabue": "ZWE", "Puerto Rico": "PRI",
}

# ISO2 -> ISO3 for the countries we use in geography joins (UN/LOCODE & centroids are ISO2).
ISO2_TO_ISO3: dict[str, str] = {
    "AF": "AFG", "AL": "ALB", "DE": "DEU", "AO": "AGO", "SA": "SAU", "DZ": "DZA", "AR": "ARG", "AM": "ARM",
    "AU": "AUS", "AT": "AUT", "AZ": "AZE", "BD": "BGD", "BB": "BRB", "BH": "BHR", "BZ": "BLZ", "BJ": "BEN",
    "BY": "BLR", "BO": "BOL", "BA": "BIH", "BW": "BWA", "BR": "BRA", "BG": "BGR", "BF": "BFA", "BI": "BDI",
    "BT": "BTN", "BE": "BEL", "KH": "KHM", "CM": "CMR", "CA": "CAN", "TD": "TCD", "CL": "CHL", "CN": "CHN",
    "CY": "CYP", "CO": "COL", "KR": "KOR", "CR": "CRI", "CI": "CIV", "HR": "HRV", "CU": "CUB", "DK": "DNK",
    "EC": "ECU", "EG": "EGY", "SV": "SLV", "AE": "ARE", "ER": "ERI", "SK": "SVK", "SI": "SVN", "ES": "ESP",
    "US": "USA", "EE": "EST", "ET": "ETH", "PH": "PHL", "FI": "FIN", "FR": "FRA", "GA": "GAB", "GE": "GEO",
    "GH": "GHA", "GR": "GRC", "GP": "GLP", "GT": "GTM", "GF": "GUF", "GN": "GIN", "GQ": "GNQ", "GW": "GNB",
    "GY": "GUY", "HT": "HTI", "HN": "HND", "HK": "HKG", "HU": "HUN", "IN": "IND", "ID": "IDN", "IQ": "IRQ",
    "IE": "IRL", "IR": "IRN", "IL": "ISR", "IT": "ITA", "JM": "JAM", "JP": "JPN", "JO": "JOR", "KZ": "KAZ",
    "KE": "KEN", "KG": "KGZ", "KW": "KWT", "LA": "LAO", "LS": "LSO", "LR": "LBR", "LY": "LBY", "LT": "LTU",
    "LU": "LUX", "LB": "LBN", "MK": "MKD", "MG": "MDG", "MY": "MYS", "ML": "MLI", "MA": "MAR", "MQ": "MTQ",
    "MR": "MRT", "MD": "MDA", "MN": "MNG", "ME": "MNE", "MZ": "MOZ", "MM": "MMR", "MX": "MEX", "NA": "NAM",
    "NP": "NPL", "NI": "NIC", "NG": "NGA", "NO": "NOR", "NZ": "NZL", "NE": "NER", "OM": "OMN", "PK": "PAK",
    "PA": "PAN", "PG": "PNG", "PY": "PRY", "NL": "NLD", "PE": "PER", "PL": "POL", "PT": "PRT", "QA": "QAT",
    "GB": "GBR", "CF": "CAF", "CZ": "CZE", "CD": "COD", "DO": "DOM", "GM": "GMB", "CG": "COG", "RW": "RWA",
    "RO": "ROU", "RU": "RUS", "SN": "SEN", "RS": "SRB", "SL": "SLE", "SG": "SGP", "SY": "SYR", "SO": "SOM",
    "LK": "LKA", "SZ": "SWZ", "ZA": "ZAF", "SD": "SDN", "SS": "SSD", "SE": "SWE", "CH": "CHE", "SR": "SUR",
    "EH": "ESH", "TH": "THA", "TW": "TWN", "TZ": "TZA", "TJ": "TJK", "TG": "TGO", "TT": "TTO", "TM": "TKM",
    "TR": "TUR", "TN": "TUN", "UA": "UKR", "UG": "UGA", "UY": "URY", "UZ": "UZB", "VE": "VEN", "VN": "VNM",
    "YE": "YEM", "DJ": "DJI", "ZM": "ZMB", "ZW": "ZWE", "PR": "PRI", "MT": "MLT", "IS": "ISL", "LV": "LVA",
    "TL": "TLS", "BN": "BRN", "KP": "PRK", "MU": "MUS", "MV": "MDV", "FJ": "FJI", "PS": "PSE", "BS": "BHS",
}
ISO3_TO_ISO2 = {v: k for k, v in ISO2_TO_ISO3.items()}


def to_iso3(name: str | None) -> str | None:
    if name is None:
        return None
    return DATACO_ES_TO_ISO3.get(str(name).strip())
