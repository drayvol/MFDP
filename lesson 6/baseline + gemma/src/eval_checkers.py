"""
eval_checkers.py — прогоняет baseline (checker_v1) и финальный чекер (checker_v2)
по распознанным решениям из results_edited.csv.

Выход:
  results_checker_v1.csv    — вердикты baseline
  results_checker_final.csv — вердикты финального чекера (sympy + Wolfram
                              с логрег-маршрутизацией mixed-уравнений)

Запуск:  WOLFRAM_API_KEY=... python eval_checkers.py
"""

import json
import warnings
warnings.filterwarnings('ignore')

import pandas as pd

import checker_v1
import checker_v2
from evaluate_sympy import normalize_latex, normalize_steps
from pipeline import _repair_json


def load_steps(raw):
    if not isinstance(raw, str):
        return []
    try:
        return json.loads(raw)
    except Exception:
        try:
            return json.loads(_repair_json(raw))
        except Exception:
            return []


def run(checker_fn, name, out_csv, df):
    rows = []
    for i, (_, r) in enumerate(df.iterrows(), 1):
        steps = normalize_steps(load_steps(r['latex_ocr']))
        eq = normalize_latex(str(r['equation'] or ''))
        ans = normalize_latex(str(r['answer'] or ''))
        try:
            res = checker_fn(eq, steps, ans)
            score = res['score'] if res['score'] is not None else -1
            method = res['solver_method']
        except Exception:
            score, method = -1, 'error'
        rows.append({'image': r['image'], 'gt': int(r['ground_truth']),
                     'score': score, 'method': method})
        if i % 50 == 0:
            print(f'  [{name}] {i}/{len(df)}', flush=True)
    pd.DataFrame(rows).to_csv(out_csv, index=False)
    print(f'  {name} → {out_csv}')


def main():
    df = pd.read_csv('results_edited.csv', encoding='utf-8-sig')
    df = df[~df['image'].astype(str).str.startswith('---')]
    df = df[df['ground_truth'].notna()].copy()
    print(f'Решений: {len(df)}')

    run(checker_v1.check_solution, 'baseline v1', 'results_checker_v1.csv', df)
    run(lambda eq, s, a: checker_v2.check_solution(eq, s, a, use_wolfram=True),
        'final v2', 'results_checker_final.csv', df)


if __name__ == '__main__':
    main()
