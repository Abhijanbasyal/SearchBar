from flask import Flask, request, jsonify
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity
import numpy as np
from flask_cors import CORS

app = Flask(__name__)
CORS(app)

@app.route('/recommend', methods=['POST'])
def recommend():
    data = request.json
    past_queries = data.get('past_queries', [])
    candidates = data.get('candidates', [])  # list of {'id': str, 'title': str}

    if not candidates:
        return jsonify({'recommended': []})

    # Combine past queries into one document if any
    past_text = ' '.join(past_queries) if past_queries else ''

    # Texts to vectorize: past + candidate titles
    texts = [past_text] + [c['title'] for c in candidates]

    # TF-IDF vectorization
    vectorizer = TfidfVectorizer()
    tfidf_matrix = vectorizer.fit_transform(texts)

    if past_text:
        # Cosine similarity between past (first vector) and candidates
        past_vector = tfidf_matrix[0]
        candidate_vectors = tfidf_matrix[1:]
        similarities = cosine_similarity(past_vector, candidate_vectors).flatten()

        # Sort candidates by similarity score descending
        sorted_indices = np.argsort(-similarities)
        recommended = [candidates[i] for i in sorted_indices]
    else:
        # No history: return candidates as is
        recommended = candidates

    return jsonify({'recommended': recommended})

if __name__ == '__main__':
    app.run(port=5000, debug=True)