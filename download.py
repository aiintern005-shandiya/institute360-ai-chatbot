from sentence_transformers import SentenceTransformer

model = SentenceTransformer("all-MiniLM-L6-v2")
model.save("./my_embedding_model")

print(model.encode("vanakkam").shape)