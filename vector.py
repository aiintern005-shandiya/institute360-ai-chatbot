from sentence_transformers import SentenceTransformer

model = SentenceTransformer("./my_embedding_model")

sentence = input("Sentence type பண்ணுங்க: ")
vector = model.encode(sentence)

print("Vector size:", vector.shape)
print("Vector:")
print(vector)