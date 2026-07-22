"""
qdrant_search.py — живой поиск похожих уравнений в векторной базе (Qdrant, embedded).

Пути к базе и векторизатору берутся относительно этого файла, поэтому модуль
работает и как импорт из ноутбука, и как CLI из любой директории.

Импорт:
  from qdrant_search import search, eval_recall
  hits = search(r'2\\sin^2 x - 5\\sin x + 2 = 0', top_k=3)
  eval_recall()   # {'N', 'recall@1', 'recall@5'}

CLI:
  python qdrant_search.py                      # статус базы + Recall + демо
  python qdrant_search.py '<уравнение LaTeX>'  # поиск по своему уравнению
"""

import os
import re
import sys
import warnings
warnings.filterwarnings('ignore')

import joblib
from qdrant_client import QdrantClient

HERE = os.path.dirname(os.path.abspath(__file__))
QDRANT_PATH = os.path.join(HERE, 'qdrant_db')
VECTORIZER_PATH = os.path.join(HERE, 'models', 'equation_vectorizer.joblib')
COLLECTION = 'equations'

_vec = None
_cli = None


def _load():
    """Ленивая загрузка векторизатора и клиента (по одному разу на процесс)."""
    global _vec, _cli
    if _vec is None:
        _vec = joblib.load(VECTORIZER_PATH)
    if _cli is None:
        _cli = QdrantClient(path=QDRANT_PATH)
    return _vec, _cli


def normalize_equation(eq: str) -> str:
    s = str(eq).strip()
    s = re.sub(r'\\left|\\right', '', s)
    s = re.sub(r'\s+', '', s)
    return s


def search(equation_latex: str, top_k: int = 3) -> list:
    """Похожие задачи с решениями: [{'score', 'equation', 'category', 'solution', ...}]."""
    vec, cli = _load()
    q = vec.transform([normalize_equation(equation_latex)])[0].tolist()
    hits = cli.query_points(collection_name=COLLECTION, query=q, limit=top_k).points
    return [{'score': round(h.score, 4), **h.payload} for h in hits]


def count() -> int:
    _, cli = _load()
    return cli.count(COLLECTION).count


def eval_recall(top_k: int = 5) -> dict:
    """Recall@1/@k по эталонным спискам задач-аналогов (хранятся в самой базе)."""
    _, cli = _load()
    pts, off = [], None
    while True:
        chunk, off = cli.scroll(COLLECTION, limit=500, offset=off, with_payload=True)
        pts += chunk
        if off is None:
            break
    ids = {p.payload['problem_id'] for p in pts}
    h1 = hk = total = 0
    for p in pts:
        analogs = [a for a in p.payload.get('analogs', []) if a in ids]
        if not analogs:
            continue
        res = search(p.payload['equation'], top_k=top_k + 1)
        found = [r['problem_id'] for r in res
                 if r['problem_id'] != p.payload['problem_id']][:top_k]
        total += 1
        if found and found[0] in analogs:
            h1 += 1
        if any(f in analogs for f in found):
            hk += 1
    return {'N': total, 'recall@1': round(h1 / total, 3), f'recall@{top_k}': round(hk / total, 3)}


def main():
    print(f'Коллекция "{COLLECTION}": {count()} уравнений с решениями\n')
    if len(sys.argv) > 1:
        for q in sys.argv[1:]:
            print(f'Запрос: {q}')
            for h in search(q, 3):
                print(f"   {h['score']:.3f}  [{str(h.get('category',''))[:32]:32s}] {h.get('equation','')[:52]}")
            print()
        return
    r = eval_recall()
    print(f"Качество поиска (эталон — списки аналогов, N={r['N']}): "
          f"Recall@1={r['recall@1']:.3f}, Recall@5={r['recall@5']:.3f}\n")
    for q in [r'2\sin^2 x - 5\sin x + 2 = 0',
              r'2\log_{2}^{2}(2\cos x) - 9\log_{2}(2\cos x) + 4 = 0']:
        print(f'Запрос: {q}')
        for h in search(q, 3):
            print(f"   {h['score']:.3f}  [{str(h.get('category',''))[:32]:32s}] {h.get('equation','')[:52]}")
        print()


if __name__ == '__main__':
    main()
