from backend import jobs
from tests.test_api import client, register  # noqa: F401


def test_team_rollout_feedback(client, monkeypatch):  # noqa: F811
    c = client
    reviewer = register(c, "qa@example.com")
    dest = c.get("/api/team").json()["workspace"]
    owner = register(c, "release@example.com")
    p = c.post("/api/projects", json={"name": "flowers"}).json()
    version = c.post(f"/api/projects/{p}/samples/iris").json()
    monkeypatch.setattr(jobs, "dispatch", jobs.execute.run)
    a, b = [
        c.post(
            "/api/runs",
            json={
                "version": version,
                "target": "species",
                "trials": 1,
                "algorithms": ["tree"],
                "seed": seed,
            },
        ).json()
        for seed in [1, 2]
    ]
    path = f"/api/runs/{a}"
    token = c.post(path + "/deploy", json={"active": True}).json()["token"]
    headers = {"X-API-Key": token}
    contract = c.get(f"/api/v1/models/{a}/metadata", headers=headers).json()
    record = {"records": [{col["name"]: col["example"] for col in contract["schema"]}]}
    url = f"/api/v1/models/{a}/predict"
    promote = {"model": b, "revision": 0}
    assert c.post(path + "/releases", json=promote).is_success
    assert c.post(path + "/releases", json=promote).status_code == 409
    response = c.post(url, headers=headers, json=record)
    assert response.headers["X-Model-Version"] == b
    event = response.headers["X-Prediction-ID"]
    assert c.get(f"/api/runs/{b}/performance").json()["observed"] is None
    outcome = {"label": response.json()[0]["prediction"]}
    feedback = f"/api/runs/{b}/feedback/{event}"
    assert c.post(feedback, json=outcome).is_success
    assert c.post(feedback, json=outcome).status_code == 409
    assert c.get(f"/api/runs/{b}/performance").json()["observed"] == 1
    assert c.post(path + "/releases", json={"model": a, "revision": 1}).is_success
    assert c.post(url, headers=headers, json=record).headers["X-Model-Version"] == a
    for role in ["viewer", "reviewer", "remove"]:
        c.post("/api/auth/login", json=owner)
        share = f"/api/projects/{p}/members"
        grant = {"role": role, "workspace": dest}
        assert c.post(share, json=grant).is_success
        c.post("/api/auth/login", json=reviewer)
        assert c.post(share, json=grant).status_code == 404
        assert c.get("/api/files/" + version).status_code == 404
        assert c.get(path + "/releases").status_code == 404
        assert c.post(feedback, json=outcome).status_code == 404
        assert bool(c.get("/api/team").json()["shared"]) == (role != "remove")
        assert c.post(f"/api/shared/{a}/predict", json=record).is_success == (
            role == "reviewer"
        )
