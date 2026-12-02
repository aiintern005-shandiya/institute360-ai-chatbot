from sentence_transformers import SentenceTransformer, util

model = SentenceTransformer("./my_embedding_model")

database = [
    "I love programming",
    "I enjoy coding",
    "I like drawing",
    "The weather is hot",
    "Python is a programming language",
]

db_vectors = model.encode(database)

text = input("Text type பண்ணுங்க: ")
print("You typed:", text)
vector = model.encode(text)

print("\nVector Dimension:", vector.shape[0])
print("First 5 values:", vector[:5])

scores = util.cos_sim(vector, db_vectors)[0]

print("\nSimilarity Scores:")
for sentence, score in zip(database, scores):
    print(f"{score:.4f}  ->  {sentence}")

best = scores.argmax()
print("\nBest Match:", database[best])
print("Best Score:", f"{scores[best]:.4f}")