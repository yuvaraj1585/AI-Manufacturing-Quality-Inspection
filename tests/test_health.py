def test_health_check(client):
    response = client.get("/api/health")
    assert response.status_code == 200
    body = response.json()
    assert body["status"] == "ok" and body["database"] == "ok"


def test_info_endpoint_is_honest_about_unbuilt_features(client):
    body = client.get("/api/info").json()
    assert body["upload"]["allowed_extensions"] == [".jpg", ".jpeg", ".png", ".webp"]
    assert body["features"]["training"] == "available"
    assert body["features"]["model_management"] == "available"
    assert body["features"]["image_inspection"] == "available"
    assert body["features"]["image_upload"] == "available"
    assert body["features"]["live_camera_inspection"] == "not_implemented"
    assert "OK (Good) or NG (Defective)" in body["objective"]


def test_swagger_docs_available(client):
    assert client.get("/docs").status_code == 200
    assert client.get("/openapi.json").status_code == 200


def test_unknown_route_uses_standard_error_shape(client):
    response = client.get("/api/does-not-exist")
    assert response.status_code == 404
    assert response.json()["error"]["code"] == "not_found"
