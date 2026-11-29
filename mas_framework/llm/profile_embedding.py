from sentence_transformers import SentenceTransformer

_MODEL = None


def get_sentence_embedding(sentence):
    global _MODEL
    if _MODEL is None:
        _MODEL = SentenceTransformer('sentence-transformers/all-MiniLM-L6-v2')
    embeddings = _MODEL.encode(sentence)
    return embeddings
