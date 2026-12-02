from sentence_transformers import SentenceTransformer

model = SentenceTransformer("./my_embedding_model")

with open("vector.txt", "r", encoding="utf-8") as f:
    sentence = f.read().strip()

vector = model.encode(sentence)

print("Sentence:", sentence)
print("Vector size:", vector.shape)
print(vector)