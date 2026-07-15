"""
holdout_run.py — честный прогон holdout-сета через новый гибрид:
  OCR (дословная транскрипция) → чекер (sympy+Wolfram+логрег)
  → чекер=1 → балл без LLM; иначе → Gemma с фото + отчётом чекера.

Никаких ручных правок данных. Крашсейф + resume.

Запуск:
  GOOGLE_API_KEY=... WOLFRAM_API_KEY=... python holdout_run.py [N]
  N — обработать только первые N изображений (по умолчанию все).
"""

import os
import sys
import json
import time
import warnings
warnings.filterwarnings('ignore')

from pathlib import Path

import pandas as pd
from google import genai
from google.genai import types as genai_types
from sklearn.metrics import classification_report, f1_score

from checker_v2 import check_solution_recovered
from pipeline import ocr_image, build_checker_report, formal_verification
from evaluate import extract_score_from_verification
from evaluate_sympy import normalize_latex, normalize_steps

SET_CSV    = Path('holdout/set.csv')
IMAGES_DIR = Path('holdout/images')
OUT_CSV    = Path('holdout/results.csv')
LIMIT      = int(sys.argv[1]) if len(sys.argv) > 1 else None


def with_retries(fn, tries=4, base_wait=20):
    for attempt in range(tries):
        try:
            return fn()
        except Exception as e:
            wait = base_wait * (attempt + 1)
            print(f'    ошибка (попытка {attempt+1}/{tries}): {str(e)[:70]} — ждём {wait}с',
                  flush=True)
            time.sleep(wait)
    return None


def main():
    client = genai.Client(
        api_key=os.environ['GOOGLE_API_KEY'],
        http_options=genai_types.HttpOptions(timeout=180_000),
    )

    gt = pd.read_csv(SET_CSV, encoding='utf-8-sig')
    if LIMIT:
        gt = gt.head(LIMIT)

    rows, done = [], set()
    if OUT_CSV.exists():
        prev = pd.read_csv(OUT_CSV, encoding='utf-8-sig')
        prev = prev[pd.to_numeric(prev['final_score'], errors='coerce').fillna(-1) != -1]
        rows = prev.to_dict('records')
        done = set(prev['image'])
        print(f'Resume: готово {len(done)}')

    for i, (_, g) in enumerate(gt.iterrows(), 1):
        img = g['image']
        if img in done:
            continue
        print(f'[{i}/{len(gt)}] {img}', flush=True)

        row = {'image': img, 'gt': int(g['ground_truth']),
               'equation': '', 'answer': '', 'latex_ocr': '',
               'checker_score': -1, 'solver_method': '', 'recovered': '',
               'gemma_score': None, 'final_score': -1, 'llm_comment': ''}

        # 1. OCR
        ocr = with_retries(lambda: ocr_image(str(IMAGES_DIR / img), client))
        time.sleep(6)
        if ocr is None:
            print('    OCR не удался — сразу в Gemma без отчёта', flush=True)
            steps, eq, ans = [], '', ''
        else:
            steps = normalize_steps(ocr.get('steps', []))
            eq = normalize_latex(str(ocr.get('equation', '') or ''))
            ans = normalize_latex(str(ocr.get('answer', '') or ''))
            row['equation'], row['answer'] = ocr.get('equation', ''), ocr.get('answer', '')
            row['latex_ocr'] = json.dumps(ocr.get('steps', []), ensure_ascii=False)

        # 2. Чекер (с восстановлением условия по шагам)
        try:
            res = check_solution_recovered(eq, steps, ans, use_wolfram=True)
        except Exception as e:
            print(f'    чекер упал: {e}', flush=True)
            res = {'score': None, 'solver_method': 'error', 'step_results': [],
                   'correct_roots': None, 'answer_check': None}
        checker_score = res['score'] if res['score'] is not None else -1
        row['checker_score'] = checker_score
        row['solver_method'] = res['solver_method']
        if res.get('condition_recovered'):
            row['recovered'] = res['condition_recovered']['used_step']
            print('    условие противоречит шагам — восстановлено по шагу '
                  f"{res['condition_recovered']['step_index'] + 1}", flush=True)

        # 3. Вердикт
        if checker_score == 1:
            row['final_score'] = 1
            print('    чекер=1, LLM не нужна', flush=True)
        else:
            report = build_checker_report(res, eq, ans)
            verif = with_retries(lambda: formal_verification(
                str(IMAGES_DIR / img), client, checker_report=report))
            time.sleep(6)
            score = extract_score_from_verification(verif or '')
            row['gemma_score'] = score if score is not None else -1
            row['final_score'] = score if score is not None else -1
            row['llm_comment'] = verif or ''
            print(f'    чекер={checker_score} → Gemma={row["gemma_score"]} (gt={row["gt"]})',
                  flush=True)

        rows.append(row)
        pd.DataFrame(rows).to_csv(OUT_CSV, index=False, encoding='utf-8-sig')

    # Метрики
    df = pd.DataFrame(rows)
    df['final_score'] = pd.to_numeric(df['final_score'], errors='coerce').fillna(-1).astype(int)
    v = df[df['final_score'] != -1]
    print(f'\n{"=" * 55}')
    print(f'Holdout: N={len(v)}/{len(df)}')
    acc = (v['gt'] == v['final_score']).mean()
    print(f'Accuracy: {acc:.3f}')
    if v['gt'].nunique() > 1:
        print(classification_report(v['gt'], v['final_score'],
                                    target_names=['0', '1'], digits=3, zero_division=0))
    else:
        rec = (v['final_score'] == 1).mean() if v['gt'].iloc[0] == 1 else (v['final_score'] == 0).mean()
        print(f'(в сете только класс {v["gt"].iloc[0]}) recall: {rec:.3f}')
    print(f'Результаты: {OUT_CSV}')


if __name__ == '__main__':
    main()
