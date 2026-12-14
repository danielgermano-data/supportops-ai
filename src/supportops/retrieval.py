import hashlib
import json

import numpy as np
from sklearn.feature_extraction.text import ENGLISH_STOP_WORDS, TfidfVectorizer

from .classifier import NON_SUPPORT, validate_text
from .llm import Ollama
from .paths import DATA, ARTIFACTS


STOP_WORDS = sorted(ENGLISH_STOP_WORDS | set(
    'a ao aos as ate com como da das de do dos e ele ela em essa esse esta estava eu foi '
    'ha isso ja la mas me meu meus minha minhas na nas nem no nos o os ou para pela pelo '
    'por pra qual que se sem seu sua um uma'.split()
))


class Retriever:
    def __init__(self, semantic=False):
        self.docs = json.loads((DATA / 'knowledge.json').read_text(encoding='utf-8'))
        self.by_id = {d['id']: d for d in self.docs}
        self.semantic = semantic
        self.texts = [d['title'] + '\n' + d['text'] for d in self.docs]
        self.vectorizer = TfidfVectorizer(ngram_range=(1, 2), strip_accents='unicode',
                                          stop_words=STOP_WORDS, sublinear_tf=True)
        labels = [d['title'] + ' ' + ' '.join(d['intents']).replace('_', ' ') for d in self.docs]
        self.lexical = self.vectorizer.fit_transform([text + ' ' + label for text, label in zip(self.texts, labels)])
        self.label_vectors = self.vectorizer.transform(labels)
        if semantic:
            path = ARTIFACTS / 'knowledge_embeddings.npy'
            manifest_path = ARTIFACTS / 'index_manifest.json'
            if not path.exists() or not manifest_path.exists():
                raise ValueError('Execute python scripts/build_index.py antes da recuperação semântica.')
            manifest = json.loads(manifest_path.read_text(encoding='utf-8'))
            digest = hashlib.sha256((DATA / 'knowledge.json').read_bytes()).hexdigest()
            if manifest['knowledge_sha256'] != digest or manifest['embedding_model'] != Ollama().embed_model:
                raise ValueError('Índice desatualizado; reconstrua com scripts/build_index.py.')
            self.vectors = np.load(path, allow_pickle=False)
            self.vectors /= np.linalg.norm(self.vectors, axis=1, keepdims=True)
            if self.vectors.shape[0] != len(self.docs):
                raise ValueError('Invalid index shape')

    def search(self, query, top_k=3):
        query = validate_text(query)
        if not isinstance(top_k, int) or not 1 <= top_k <= 5:
            raise ValueError('top_k deve estar entre 1 e 5')
        if self.semantic:
            q = np.array(Ollama().embed(['task: search result | query: ' + query])[0])
            q /= np.linalg.norm(q)
            scores = self.vectors @ q
        else:
            if NON_SUPPORT.search(query):
                return []
            terms = self.vectorizer.transform([query]).T
            scores = ((self.lexical @ terms) + 0.5 * (self.label_vectors @ terms)).toarray().ravel() / 1.5
        # Semantic matches alone do not prove the question is answerable.
        order = scores.argsort()[::-1][:top_k]
        return [{'id': self.docs[i]['id'], 'title': self.docs[i]['title'], 'text': self.docs[i]['text'], 'score': round(float(scores[i]), 6), 'retrieval': 'semantic' if self.semantic else 'lexical'} for i in order if scores[i] > 0]


def search_candidates(query):
    documents = Retriever().search(query)
    return {'documents': documents, 'retrieval': 'lexical', 'status': 'needs_review',
            'reason': 'verify_relevance' if documents else 'no_matching_procedure'}
