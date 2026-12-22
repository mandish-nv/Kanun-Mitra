import uuid

from qdrant_client import QdrantClient, models

from kanun_mitra.cli import migrate_org_points
from kanun_mitra.ingestion.pipeline import ensure_payload_indexes


def test_migrate_org_points_tags_untagged_and_is_idempotent(capsys):
    client = QdrantClient(":memory:")
    client.create_collection("org", vectors_config=models.VectorParams(size=2, distance=models.Distance.COSINE))
    client.upsert("org", points=[
        models.PointStruct(id=1, vector=[1, 0], payload={"chunk": "old"}),
        models.PointStruct(id=2, vector=[0, 1], payload={"chunk": "old2"}),
        models.PointStruct(id=3, vector=[1, 1], payload={"chunk": "new", "organization_id": "keep"}),
    ])
    org_id = str(uuid.uuid4())
    assert migrate_org_points(client, "org", org_id, "Default", ensure_indexes=ensure_payload_indexes) == 0
    assert migrate_org_points(client, "org", org_id, "Default") == 0  # second run: nothing left
    payloads = {p.id: p.payload for p in client.scroll("org", limit=10)[0]}
    assert payloads[1]["organization_id"] == org_id and payloads[2]["organization_id"] == org_id
    assert payloads[3]["organization_id"] == "keep"
    out = capsys.readouterr().out
    assert "Tagged 2 point(s)" in out and "Tagged 0 point(s)" in out


def test_migrate_missing_collection():
    assert migrate_org_points(QdrantClient(":memory:"), "missing", "x") == 0
