import hashlib
import math

VECTOR_SIZE = 384

def create_embedding(text: str):
    values = []
    seed = text.encode("utf-8")

    for i in range(VECTOR_SIZE):
        digest = hashlib.sha256(seed + str(i).encode()).digest()
        number = int.from_bytes(digest[:4], "big")
        values.append((number % 2000 - 1000) / 1000.0)

    norm = math.sqrt(sum(v * v for v in values)) or 1.0
    return [v / norm for v in values]
