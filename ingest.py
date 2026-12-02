import hashlib, re, uuid
from pathlib import Path
from pypdf import PdfReader
from sentence_transformers import SentenceTransformer
from qdrant_client import QdrantClient
from qdrant_client.models import (
    VectorParams, Distance, PointStruct,
    Filter, FieldCondition, MatchValue,
)

DOCS = Path("docs")
COLLECTION = "my_docs"

model = SentenceTransformer("all-MiniLM-L6-v2")
client = QdrantClient(path="qdrant_data")

if not client.collection_exists(COLLECTION):
    client.create_collection(
        COLLECTION,
        vectors_config=VectorParams(size=384, distance=Distance.COSINE),
    )

# 2. Extract
def extract(path):
    if path.suffix == ".pdf":
        pages = PdfReader(path).pages
        return [(i + 1, p.extract_text() or "") for i, p in enumerate(pages)]
    return [(1, path.read_text(encoding="utf-8"))]

# 3. Clean
def clean(t):
    return re.sub(r"\s+", " ", t).strip()

# 4. Chunk
def chunk(text, size=500, overlap=100):
    out, i = [], 0
    while i < len(text):
        out.append(text[i:i + size])
        i += size - overlap
    return out

def file_hash(p):
    return hashlib.md5(p.read_bytes()).hexdigest()

def src_filter(name):
    return Filter(must=[FieldCondition(key="source", match=MatchValue(value=name))])

def indexed_sources():
    found, offset = {}, None
    while True:
        pts, offset = client.scroll(COLLECTION, limit=200, offset=offset, with_payload=True)
        for p in pts:
            found[p.payload["source"]] = p.payload["hash"]
        if offset is None:
            break
    return found

# 1. Collect
files = [p for p in DOCS.iterdir() if p.suffix in (".pdf", ".txt")]
current = {p.name: p for p in files}
indexed = indexed_sources()

# 8a. Remove deleted documents
for name in indexed:
    if name not in current:
        client.delete(COLLECTION, points_selector=src_filter(name))
        print("removed:", name)

# Ingest new / changed documents
for name, path in current.items():
    h = file_hash(path)
    if indexed.get(name) == h:
        print("skipped (no change):", name)
        continue
    if name in indexed:  # 8b. changed file -> delete old chunks
        client.delete(COLLECTION, points_selector=src_filter(name))

    texts, metas = [], []
    for page, raw in extract(path):
        for n, c in enumerate(chunk(clean(raw))):
            texts.append(c)
            # 5. Metadata
            metas.append({"source": name, "page": page, "chunk": n, "hash": h, "text": c})

    if not texts:
        continue
    vectors = model.encode(texts)  # 6. Embeddings
    points = [
        PointStruct(
            id=str(uuid.uuid5(uuid.NAMESPACE_URL, f"{m['source']}-{m['page']}-{m['chunk']}")),
            vector=v.tolist(),
            payload=m,
        )
        for v, m in zip(vectors, metas)
    ]
    client.upsert(COLLECTION, points=points)  # 7. Store
    print("indexed:", name, len(points), "chunks")

print("\nINGESTION COMPLETED SUCCESSFULLY!")
print("Total chunks stored:", client.count(COLLECTION).count)

# Test search
question = "What is a vector database?"
print("\nQuestion:", question)
q = model.encode(question).tolist()
for r in client.query_points(COLLECTION, query=q, limit=3).points:
    print("\nSource:", r.payload["source"])
    print("Page:", r.payload["page"])
    print("Similarity Score:", round(r.score, 3))
    print("Text:", r.payload["text"][:200])

client.close()