import json
import os
from flask import Flask, request, jsonify
from .pipeline import SemanticSearchPipeline

app = Flask(__name__)
_pipeline = None


def get_pipeline():
    global _pipeline
    if _pipeline is None:
        index_path = os.environ.get('INDEX_PATH', 'index_store')
        if os.path.exists(index_path):
            print('[SemanticSearch] Loading index from', index_path)
            _pipeline = SemanticSearchPipeline.load(index_path)
        else:
            print('[SemanticSearch] No index found at', index_path)
            print('[SemanticSearch] POST /index to build one')
    return _pipeline


@app.route('/health')
def health():
    p = get_pipeline()
    return jsonify({
        'status': 'ok',
        'index_size': p.index_size if p else 0,
        'ready': p is not None and p.index_size > 0,
    })


@app.route('/search', methods=['POST'])
def search():
    data = request.get_json(force=True)
    if not data or 'query' not in data:
        return jsonify({'error': 'Missing query field'}), 400

    query = data['query']
    k = int(data.get('k', 5))
    min_score = float(data.get('min_score', 0.25))

    p = get_pipeline()
    if p is None or p.index_size == 0:
        return jsonify({'error': 'Index not ready. POST /index first.'}), 503

    p.k = k
    p.min_score = min_score

    try:
        response = p.search(query)
        return jsonify(response.to_dict())
    except ValueError as e:
        return jsonify({'error': str(e)}), 400


@app.route('/index', methods=['POST'])
def build_index():
    data = request.get_json(force=True)
    if not data or 'documents' not in data:
        return jsonify({'error': 'Missing documents field'}), 400

    docs = data['documents']
    if not isinstance(docs, list):
        return jsonify({'error': 'documents must be a list of {text, source} objects'}), 400

    global _pipeline
    _pipeline = SemanticSearchPipeline()
    try:
        tuples = [(d['text'], d.get('source', 'unknown')) for d in docs]
        _pipeline.build(tuples)
        index_path = os.environ.get('INDEX_PATH', 'index_store')
        _pipeline.save(index_path)
        return jsonify({
            'status': 'built',
            'chunks': _pipeline.index_size,
            'saved_to': index_path,
        })
    except Exception as e:
        return jsonify({'error': str(e)}), 500


if __name__ == '__main__':
    app.run(host='0.0.0.0', port=5000, debug=False)
