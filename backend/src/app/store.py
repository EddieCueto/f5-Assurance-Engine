"""Qdrant vector store: named dense + sparse vectors, payload indexes for time/intensity/entity filters."""

from __future__ import annotations

import os
import uuid
from typing import Any

from qdrant_client import QdrantClient, models

from .config import QDRANT_URL

COLLECTION = os.environ.get("QDRANT_COLLECTION", "documents")
KEYWORD_INDEXES = [
    "source_file",
    "source_type",
    "doc_kind",
    "record_type",
    "time_confidence",
    "dq_codes",
    "entities.service",
    "entities.control",
    "entities.clause",
    "entities.policy",
    "entities.depends_on",
    "entities.mentions",
    "policy_meta.doc_id",
    "policy_meta.version",
    "doc_id",
]
FLOAT_INDEXES = ["intensity", "event_ts", "valid_from_ts", "valid_to_ts"]
BOOL_INDEXES = ["needs_review"]

_client: QdrantClient | None = None


def client() -> QdrantClient:
    global _client
    if _client is None:
        _client = QdrantClient(url=QDRANT_URL, timeout=60)
    return _client


def point_id(doc_id: str) -> str:
    return str(uuid.uuid5(uuid.NAMESPACE_URL, doc_id))


def ensure_collection(dim: int) -> None:
    c = client()
    if not c.collection_exists(COLLECTION):
        c.create_collection(
            COLLECTION,
            vectors_config={"dense": models.VectorParams(size=dim, distance=models.Distance.COSINE)},
            sparse_vectors_config={"sparse": models.SparseVectorParams(modifier=models.Modifier.IDF)},
        )
        for f in KEYWORD_INDEXES:
            c.create_payload_index(COLLECTION, f, field_schema=models.PayloadSchemaType.KEYWORD)
        for f in FLOAT_INDEXES:
            c.create_payload_index(COLLECTION, f, field_schema=models.PayloadSchemaType.FLOAT)
        for f in BOOL_INDEXES:
            c.create_payload_index(COLLECTION, f, field_schema=models.PayloadSchemaType.BOOL)


def drop_collection() -> None:
    c = client()
    if c.collection_exists(COLLECTION):
        c.delete_collection(COLLECTION)


def delete_source(source_file: str) -> None:
    c = client()
    if c.collection_exists(COLLECTION):
        c.delete(
            COLLECTION,
            points_selector=models.FilterSelector(
                filter=models.Filter(must=[models.FieldCondition(key="source_file", match=models.MatchValue(value=source_file))])
            ),
        )


def upsert(payloads: list[dict], dense: list[list[float]], sparse: list[tuple[list[int], list[float]]], batch: int = 256) -> None:
    c = client()
    for i in range(0, len(payloads), batch):
        pts = [
            models.PointStruct(
                id=point_id(p["doc_id"]), vector={"dense": d, "sparse": models.SparseVector(indices=s[0], values=s[1])}, payload=p
            )
            for p, d, s in zip(payloads[i : i + batch], dense[i : i + batch], sparse[i : i + batch])
        ]
        c.upsert(COLLECTION, points=pts, wait=True)


def count(flt: models.Filter | None = None) -> int:
    c = client()
    if not c.collection_exists(COLLECTION):
        return 0
    return c.count(COLLECTION, count_filter=flt, exact=True).count


def get(doc_id: str) -> dict | None:
    c = client()
    for pid in (doc_id, point_id(doc_id)):
        try:
            res = c.retrieve(COLLECTION, ids=[pid], with_payload=True)
        except Exception:
            continue
        if res:
            return {"point_id": str(res[0].id), **res[0].payload}
    return None


def scroll(flt: models.Filter | None = None, limit: int = 10_000) -> list[dict]:
    c = client()
    out, offset = [], None
    while True:
        pts, offset = c.scroll(COLLECTION, scroll_filter=flt, limit=min(1000, limit), offset=offset, with_payload=True)
        out.extend({"point_id": str(p.id), **p.payload} for p in pts)
        if offset is None or len(out) >= limit:
            return out


def set_payload(values: dict[str, Any], flt: models.Filter) -> None:
    client().set_payload(COLLECTION, payload=values, points=models.FilterSelector(filter=flt), wait=True)


def build_filter(f: dict[str, Any]) -> models.Filter | None:
    must: list[Any] = []
    if f.get("doc_kind"):
        must.append(models.FieldCondition(key="doc_kind", match=models.MatchAny(any=list(f["doc_kind"]))))
    if f.get("source_file"):
        must.append(models.FieldCondition(key="source_file", match=models.MatchAny(any=list(f["source_file"]))))
    if f.get("record_type"):
        must.append(models.FieldCondition(key="record_type", match=models.MatchAny(any=list(f["record_type"]))))
    for etype, ids in (f.get("entities") or {}).items():
        must.append(models.FieldCondition(key=f"entities.{etype}", match=models.MatchAny(any=list(ids))))
    if f.get("dq_codes"):
        must.append(models.FieldCondition(key="dq_codes", match=models.MatchAny(any=list(f["dq_codes"]))))
    if f.get("policy_doc_id"):
        must.append(models.FieldCondition(key="policy_meta.doc_id", match=models.MatchValue(value=f["policy_doc_id"])))
    if f.get("policy_version"):
        must.append(models.FieldCondition(key="policy_meta.version", match=models.MatchValue(value=f["policy_version"])))
    if f.get("needs_review") is not None:
        must.append(models.FieldCondition(key="needs_review", match=models.MatchValue(value=bool(f["needs_review"]))))
    if f.get("min_intensity") is not None:
        must.append(models.FieldCondition(key="intensity", range=models.Range(gte=f["min_intensity"])))
    if f.get("time_from_ts") is not None or f.get("time_to_ts") is not None:
        must.append(models.FieldCondition(key="event_ts", range=models.Range(gte=f.get("time_from_ts"), lte=f.get("time_to_ts"))))
    if f.get("valid_at_ts") is not None:
        t = f["valid_at_ts"]
        must.append(
            models.Filter(
                should=[
                    models.FieldCondition(key="valid_from_ts", range=models.Range(lte=t)),
                    models.IsEmptyCondition(is_empty=models.PayloadField(key="valid_from_ts")),
                ]
            )
        )
        must.append(
            models.Filter(
                should=[
                    models.FieldCondition(key="valid_to_ts", range=models.Range(gte=t)),
                    models.IsEmptyCondition(is_empty=models.PayloadField(key="valid_to_ts")),
                ]
            )
        )
    return models.Filter(must=must) if must else None


def hybrid_query(
    dense: list[float], sparse: tuple[list[int], list[float]], flt: models.Filter | None, limit: int, mention_ids: list[str] | None = None
):
    prefetch = [
        models.Prefetch(query=dense, using="dense", limit=limit, filter=flt),
        models.Prefetch(query=models.SparseVector(indices=sparse[0], values=sparse[1]), using="sparse", limit=limit, filter=flt),
    ]
    if mention_ids:  # identifiers typed in the query get their own exact-match candidate list
        id_cond = models.FieldCondition(key="entities.mentions", match=models.MatchAny(any=mention_ids))
        id_flt = models.Filter(must=[id_cond] + ([flt] if flt else []))
        prefetch.append(models.Prefetch(query=dense, using="dense", limit=limit, filter=id_flt))
    return (
        client()
        .query_points(
            COLLECTION,
            prefetch=prefetch,
            query=models.FusionQuery(fusion=models.Fusion.RRF),
            limit=limit,
            with_payload=True,
        )
        .points
    )
