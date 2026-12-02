from sentence_transformers import SentenceTransformer, util

model = SentenceTransformer("./my_embedding_model")

a = model.encode("I love programming")
b = model.encode("I enjoy coding")
c = model.encode("The weather is hot")

print(util.cos_sim(a, b))
print(util.cos_sim(a, c))