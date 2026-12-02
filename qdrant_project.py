from sentence_transformers import SentenceTransformer
from qdrant_client import QdrantClient
from qdrant_client.models import VectorParams, Distance, PointStruct

model = SentenceTransformer("./my_embedding_model")
client = QdrantClient(path="./qdrant_data")

name = "my_collection"
if not client.collection_exists(name):
    client.create_collection(
        collection_name=name,
        vectors_config=VectorParams(size=384, distance=Distance.COSINE),
    )

sentences = [
    "I love programming",
    "I enjoy coding",
    "I like drawing",
    "The weather is hot",
    "Python is a programming language",
]

points = [
    PointStruct(id=i, vector=model.encode(s).tolist(), payload={"text": s})
    for i, s in enumerate(sentences)
]
client.upsert(collection_name=name, points=points)
print("Vectors Qdrant-ல store ஆயிடுச்சு!")

text = input("Text type பண்ணுங்க: ")
print("You typed:", text)
vector = model.encode(text)
print("Vector Dimension:", vector.shape[0])

result = client.query_points(
    collection_name=name,
    query=vector.tolist(),
    limit=3,
    with_payload=True,
).points

print("\nSimilarity Search Results:")
for p in result:
    print(f"{p.score:.4f}  ->  {p.payload['text']}")

client.close()