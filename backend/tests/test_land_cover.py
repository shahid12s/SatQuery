"""
Tests for POST /api/v1/land-cover
"""
from fastapi import status


def test_land_cover_geotiff_success(client, sample_geotiff_raster_bytes):
    files = {"image": ("classification_mask.tif", sample_geotiff_raster_bytes, "image/tiff")}

    response = client.post("/api/v1/land-cover", files=files)
    assert response.status_code == status.HTTP_200_OK

    result = response.json()
    assert result["success"] is True
    assert result["source_type"] == "raster_ground_truth"
    assert result["total_pixels"] == 10000
    assert result["classified_pixels"] == 10000

    pcts = result["class_percentages"]
    # Check that our created classes exist: Forest (1), Croplands (6), Water Bodies (10)
    assert "Forest" in pcts
    assert pcts["Forest"] == 50.0
    assert "Croplands" in pcts
    assert pcts["Croplands"] == 30.0
    assert "Water Bodies" in pcts
    assert pcts["Water Bodies"] == 20.0
    assert "Forest (50.0%)" in result["scene_description"]


def test_land_cover_rejects_non_geotiff(client, sample_png_bytes):
    # Uploading a standard PNG instead of a GeoTIFF raster mask
    files = {"image": ("photo.png", sample_png_bytes, "image/png")}
    response = client.post("/api/v1/land-cover", files=files)
    assert response.status_code == status.HTTP_400_BAD_REQUEST
    data = response.json()
    assert "GeoTIFF" in data["error"] or "geotiff" in data["error"].lower()
