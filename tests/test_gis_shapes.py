from src.gis_shapes import district_lookup_key, fix_district_display_name, load_oblast_districts

def test_region_filter_only_omsk_oblast():
    gdf = load_oblast_districts()
    regions = set(gdf["region_name"].astype(str).unique())
    assert regions == {"Омская область"}
    assert len(gdf) == 37

def test_omsk_city_maps_to_omsky_rayon():
    assert district_lookup_key("Омск") == district_lookup_key("Омский район")

def test_fix_district_display_name_homoglyph():
    assert fix_district_display_name("Усt.-Ишимский") == "Усть-Ишимский"
