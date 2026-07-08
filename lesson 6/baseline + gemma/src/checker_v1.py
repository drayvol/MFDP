"""
checker_v1.py — BASELINE: первая версия формального чекера.

Использует общий LaTeX-парсер и решатели из checker_v2, но старую,
строгую логику проверки. Отличия от финальной версии:

  - НЕТ поддержки замен переменных: шаги "замена", "вычисление" и
    уравнения в t/y просто пропускаются;
  - НЕТ разбора случаев: преобразование верно, только если ВСЕ эталонные
    корни ему удовлетворяют (легитимная ветвь факторизации = "ошибка");
  - НЕТ дополнения эталонных корней кандидатами ученика;
  - НЕТ Wolfram Alpha и логрег-маршрутизации — только sympy;
  - строгий критерий: балл ставится, только если проверен каждый
    содержательный шаг (преобразование/уравнение/тригонометрия).
"""

import re

from sympy.abc import x

import checker_v2 as _core
from checker_v2 import (latex_to_str, parse_expr, parse_equation,  # noqa: F401
                        compare_roots, _check_partial_equation,
                        _check_trig_formula)


def get_correct_roots(equation_latex: str) -> dict:
    """Только sympy: символьный решатель, затем численный. Без Wolfram."""
    return _core.get_correct_roots(equation_latex, use_wolfram=False)


def _check_transformation_strict(latex: str, correct_roots: list) -> dict:
    """Строгое правило v1: ВСЕ эталонные корни удовлетворяют шагу."""
    expr = parse_equation(latex)
    if expr is None:
        return {'checked': False, 'ok': None, 'reason': 'не удалось распарсить LaTeX'}
    for r in correct_roots:
        try:
            if abs(float(expr.subs(x, r))) > 1e-4:
                return {'checked': True, 'ok': False,
                        'reason': f'корень x={r:.4f} не удовлетворяет шагу'}
        except Exception:
            return {'checked': False, 'ok': None, 'reason': 'ошибка при подстановке'}
    return {'checked': True, 'ok': True, 'reason': 'все корни удовлетворяют шагу'}


def _check_step_by_type(step: dict, correct_roots: list) -> dict:
    step_type = step.get('type', '')
    latex = step.get('latex', '')
    if not correct_roots:
        return {'checked': False, 'ok': None,
                'reason': 'нет эталонных корней — передаём в LLM'}
    if step_type == 'преобразование':
        return _check_transformation_strict(latex, correct_roots)
    if step_type == 'вычисление':
        return {'checked': False, 'ok': None, 'reason': "тип 'вычисление' — пропускаем"}
    if step_type == 'уравнение':
        non_x = re.findall(r'\b([tywuvsqrghj])\b', latex)
        if non_x:
            return {'checked': False, 'ok': None,
                    'reason': f"уравнение в переменной '{non_x[0]}' — пропускаем"}
        return _check_partial_equation(latex, correct_roots)
    if step_type == 'тригонометрия':
        return _check_trig_formula(latex, correct_roots)
    return {'checked': False, 'ok': None, 'reason': f"тип '{step_type}' — передаём в LLM"}


def check_solution(equation_latex: str, steps: list, student_answer: str) -> dict:
    """Строгая логика v1: балл только если все содержательные шаги проверены."""
    root_info = get_correct_roots(equation_latex)
    correct_roots = root_info.get('roots')

    step_results, unchecked, has_error = [], [], False
    for i, step in enumerate(steps):
        check = _check_step_by_type(step, correct_roots or [])
        step_results.append({'index': i, 'type': step.get('type', ''),
                             'latex': step.get('latex', ''), **check})
        step_type = step.get('type', '')
        if not check['checked']:
            skip_types = ('замена', 'ОДЗ', 'ответ', 'вычисление')
            is_subst_eq = (step_type == 'уравнение'
                           and 'переменной' in check.get('reason', ''))
            if step_type not in skip_types and not is_subst_eq:
                unchecked.append(i)
        elif check['ok'] is False:
            has_error = True

    answer_check = compare_roots(student_answer, correct_roots) if correct_roots else None

    needs_llm = (root_info['method'] == 'failed'
                 or len(unchecked) > 0
                 or answer_check is None)
    if needs_llm:
        score = None
    elif has_error:
        score = 0
    else:
        score = 1 if answer_check['is_correct'] else 0

    return {'score': score, 'solver_method': root_info['method'],
            'correct_roots': correct_roots, 'step_results': step_results,
            'answer_check': answer_check, 'needs_llm': needs_llm,
            'unchecked_steps': unchecked}
