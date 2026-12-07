import numpy as np

def top1_doc_index(query_vec, doc_vecs) -> int:
    """Return index of the document with highest cosine similarity to query_vec."""
    #compute cosine similarities and return argmax index
    
    max_dist = -2
    index = -1
    for i in range(len(doc_vecs)) :
        doc = doc_vecs[i]
        doc_norm = np.linalg.norm(doc)
        query_norm = np.linalg.norm(query_vec)

        if doc_norm == 0 or query_norm == 0:
            dist = 0
        else :
            dist = np.dot(doc,query_vec) / (doc_norm * query_norm)

        if dist > max_dist :
            index = i
            max_dist = dist
    return index
