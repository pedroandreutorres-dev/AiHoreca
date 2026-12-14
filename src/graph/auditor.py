"""Auditor determinista en CPU (Nodo 5) para verificación numérica, AST, pagas, tablas y citas."""

from __future__ import annotations

import ast
import bisect
import itertools
import re
from typing import Any, Optional

from src.config import MASSIVE_COMPARISON_BATCH_THRESHOLD
from src.domain.territories import (
    ALL_TERRITORIES_SENTINEL,
    AUTONOMOUS_COMMUNITY_EXPANSION,
    canonicalize_territory,
    normalize_text,
)
from src.graph.state import AuditReport, LegalSynthesisSchema
from src.retrieval.schemas import RetrievedDocument

_SAFE_AST_BINOPS: dict[type[ast.operator], Any] = {
    ast.Add: lambda a, b: a + b,
    ast.Sub: lambda a, b: a - b,
    ast.Mult: lambda a, b: a * b,
    ast.Div: lambda a, b: a / b,
}


_CARDINAL_WORD_VALUES: dict[str, int] = {
    # Castellano
    "un": 1, "uno": 1, "una": 1, "dos": 2, "tres": 3, "cuatro": 4, "cinco": 5,
    "seis": 6, "siete": 7, "ocho": 8, "nueve": 9, "diez": 10, "once": 11,
    "doce": 12, "trece": 13, "catorce": 14, "quince": 15, "dieciseis": 16,
    "diecisiete": 17, "dieciocho": 18, "diecinueve": 19, "veinte": 20,
    "veintiun": 21, "veintiuno": 21, "veintiuna": 21, "veintidos": 22,
    "veintitres": 23, "veinticuatro": 24, "veinticinco": 25, "veintiseis": 26,
    "veintisiete": 27, "veintiocho": 28, "veintinueve": 29,
    "treinta": 30, "cuarenta": 40, "cincuenta": 50, "sesenta": 60,
    "setenta": 70, "ochenta": 80, "noventa": 90,
    "cien": 100, "ciento": 100, "doscientos": 200, "doscientas": 200,
    "trescientos": 300, "trescientas": 300, "cuatrocientos": 400, "cuatrocientas": 400,
    "quinientos": 500, "quinientas": 500, "seiscientos": 600, "seiscientas": 600,
    "setecientos": 700, "setecientas": 700, "ochocientos": 800, "ochocientas": 800,
    "novecientos": 900, "novecientas": 900,
    # Catalán / Valenciano / Balear
    "dues": 2, "quatre": 4, "cinc": 5, "sis": 6, "set": 7, "vuit": 8, "huit": 8,
    "nou": 9, "deu": 10, "onze": 11, "dotze": 12, "tretze": 13, "catorze": 14,
    "quinze": 15, "setze": 16, "disset": 17, "divuit": 18, "dihuit": 18, "dinou": 19,
    "vint": 20, "trenta": 30, "quaranta": 40, "cinquanta": 50, "seixanta": 60,
    "setanta": 70, "vuitanta": 80, "huitanta": 80, "noranta": 90,
    "cent": 100, "cents": 100, "centes": 100,
    # Gallego
    "unha": 1, "dous": 2, "duas": 2, "catro": 4, "sete": 7, "oito": 8, "nove": 9,
    "dez": 10, "dezaseis": 16, "dezasete": 17, "dezaoito": 18, "dezanove": 19,
    "vinte": 20, "trinta": 30, "corenta": 40, "oitenta": 80, "cen": 100, "cento": 100,
    # Euskera
    "bat": 1, "bi": 2, "hiru": 3, "lau": 4, "bost": 5, "sei": 6, "zazpi": 7,
    "zortzi": 8, "bederatzi": 9, "hamar": 10, "hamaika": 11, "hamabi": 12,
    "hamahiru": 13, "hamalau": 14, "hamabost": 15, "hamasei": 16, "hamazazpi": 17,
    "hemezortzi": 18, "hemeretzi": 19, "hogei": 20, "hogeita": 20,
    "berrogei": 40, "berrogeita": 40, "hirurogei": 60, "hirurogeita": 60,
    "laurogei": 80, "laurogeita": 80, "ehun": 100,
}

_CARDINAL_WORD_TOKEN_RE = "|".join(sorted(_CARDINAL_WORD_VALUES.keys(), key=len, reverse=True))
_UNIT_PATTERN = (
    r"d[ií]as?|dies|egun(?:ak|etan|eko)?|semanas?|setman(?:a|es)|aste(?:ak|bete|etan)?|"
    r"mes(?:es|os)?|hilabete(?:ak|etan)?|a[ñn]os?|anys?|anos?|urte(?:ak|bete|etan)?"
)
_DIGIT_DURATION_RE = re.compile(rf"\b(\d{{1,4}})\s+({_UNIT_PATTERN})\b", flags=re.IGNORECASE)
_WORD_DURATION_RE = re.compile(
    rf"\b((?:(?:{_CARDINAL_WORD_TOKEN_RE})(?:(?:\s+(?:y|i|e|eta)\s+|\s*-\s*(?:i\s*-\s*)?|\s+)(?:{_CARDINAL_WORD_TOKEN_RE}))*))\s+({_UNIT_PATTERN})\b",
    flags=re.IGNORECASE,
)


def _words_to_int(raw_words: str) -> Optional[int]:
    """Convierte numerales cardinales escritos (ES/CA/GL/EU, 1..999) a entero; None si no es válido."""
    cleaned = (raw_words or "").replace("-", " ")
    tokens = [t for t in normalize_text(cleaned).split() if t and t not in ("y", "i", "e", "eta")]
    if not tokens:
        return None
    total = 0
    for tok in tokens:
        val = _CARDINAL_WORD_VALUES.get(tok)
        if val is None:
            return None
        total += val
    return total if total > 0 else None


def _normalize_duration_unit(raw_unit: str) -> str:
    u = normalize_text(raw_unit).strip()
    if u.startswith(("dia", "die", "egun")):
        return "dia"
    if u.startswith(("semana", "setman", "aste")):
        return "semana"
    if u.startswith(("mes", "hilabete")):
        return "mes"
    return "ano"


def _extract_duration_claims(text: str) -> list[tuple[int, str, str]]:
    """Extrae pares (valor_entero, unidad_canonica, texto_literal) de plazos en cifra o letra."""
    claims: list[tuple[int, str, str]] = []
    src = text or ""
    for m in _DIGIT_DURATION_RE.finditer(src):
        try:
            val = int(m.group(1))
        except ValueError:
            continue
        if val > 0:
            claims.append((val, _normalize_duration_unit(m.group(2)), m.group(0).strip()))
    for m in _WORD_DURATION_RE.finditer(src):
        val = _words_to_int(m.group(1))
        if val is not None and val > 0:
            claims.append((val, _normalize_duration_unit(m.group(2)), m.group(0).strip()))
    return claims


def normalize_number_token(num_str: str) -> str:
    """Normaliza representaciones numéricas españolas ('1.267,69' -> '1267.69') para verificación literal."""
    s = num_str.strip()
    if "," in s and "." in s:
        s = s.replace(".", "").replace(",", ".")
    elif "," in s:
        s = s.replace(",", ".")
    return s


def format_es_number(val: float) -> str:
    """Formatea un float en convención española ('1.234,56') para mensajes del auditor."""
    formatted = f"{val:,.2f}"
    return formatted.replace(",", "_").replace(".", ",").replace("_", ".")


def _eval_ast_node(node: ast.AST) -> float:
    """Evalúa exclusivamente un AST aritmético puro sin llamadas ni variables."""
    if isinstance(node, ast.Expression):
        return _eval_ast_node(node.body)
    if isinstance(node, ast.Constant) and isinstance(node.value, (int, float)) and not isinstance(node.value, bool):
        return float(node.value)
    if isinstance(node, ast.UnaryOp) and isinstance(node.op, (ast.UAdd, ast.USub)):
        operand = _eval_ast_node(node.operand)
        return operand if isinstance(node.op, ast.UAdd) else -operand
    if isinstance(node, ast.BinOp) and type(node.op) in _SAFE_AST_BINOPS:
        left = _eval_ast_node(node.left)
        right = _eval_ast_node(node.right)
        return float(_SAFE_AST_BINOPS[type(node.op)](left, right))
    raise ValueError("Nodo AST no permitido en fórmula aritmética")


def safe_eval_arithmetic_expr(formula: str) -> Optional[float]:
    """Evalúa de forma determinista y segura fórmulas aritméticas de `calculos_derivados`; devuelve None si no es pura."""
    raw = (formula or "").strip()
    if not raw:
        return None
    lhs = raw.split("=", 1)[0].strip() if "=" in raw else raw
    if not lhs or len(lhs) > 220:
        return None

    expr = (
        lhs.replace("×", "*")
        .replace("·", "*")
        .replace("÷", "/")
        .replace("−", "-")
        .replace("–", "-")
        .replace("[", "(")
        .replace("]", ")")
    )
    expr = re.sub(r"(?<=[\d\)])\s*[xX]\s*(?=[\d\(])", " * ", expr)
    expr = re.sub(
        r"(?i)€\s*/\s*(?:mes|a[ñn]o|hora|h|d[ií]a)|euros?\s*/\s*(?:mes|a[ñn]o|hora|h|d[ií]a)",
        " ",
        expr,
    )
    expr = re.sub(
        r"(?i)€|\b(?:euros?|eur|mes(?:es)?|a[ñn]o(?:s)?|pagas?|horas?|h|d[ií]as?|brutos?|netos?|aprox\.?)\b",
        " ",
        expr,
    )
    expr = re.sub(
        r"\b\d{1,3}(?:\.\d{3})+,\d+\b|\b\d+,\d+\b",
        lambda m: normalize_number_token(m.group(0)),
        expr,
    )
    if re.search(r"(?<!1)\s*[+\-]\s*\d+(?:\.\d+)?\s*%", expr):
        return None
    expr = re.sub(r"(\d+(?:\.\d+)?)\s*%", lambda m: f"({m.group(1)}/100)", expr)
    expr = re.sub(r"\s+", " ", expr).strip()
    if not expr or re.search(r"[^0-9\.\+\-\*\/\(\)\s]", expr):
        return None
    try:
        tree = ast.parse(expr, mode="eval")
        val = _eval_ast_node(tree)
        if val != val or val in (float("inf"), float("-inf")):
            return None
        return val
    except (SyntaxError, ValueError, ZeroDivisionError, OverflowError):
        return None


def extract_declared_result_float(text: str) -> Optional[float]:
    """Extrae el valor numérico principal declarado en `resultado_formateado`."""
    s = (text or "").strip()
    if not s:
        return None
    unit_m = re.search(
        r"(-?\d{1,3}(?:\.\d{3})*(?:,\d+)?|-?\d+(?:[.,]\d+)?)\s*(?:€|euros?|%|h(?:oras?)?|d[ií]as?)",
        s,
        flags=re.IGNORECASE,
    )
    raw_tok = unit_m.group(1) if unit_m else None
    if raw_tok is None:
        any_m = re.search(r"-?\d{1,3}(?:\.\d{3})*(?:,\d+)?|-?\d+(?:[.,]\d+)?", s)
        raw_tok = any_m.group(0) if any_m else None
    if raw_tok is None:
        return None
    try:
        return float(normalize_number_token(raw_tok))
    except ValueError:
        return None


def parse_markdown_tables(text: str) -> list[tuple[list[str], list[list[str]]]]:
    """Extrae tablas Markdown válidas como lista de (cabeceras, filas)."""
    tables: list[tuple[list[str], list[list[str]]]] = []
    lines = (text or "").splitlines()
    sep_re = re.compile(r"^\s*\|?(?:\s*:?-{2,}:?\s*\|)+\s*:?-{2,}:?\s*\|?\s*$")

    def _split_row(line: str) -> list[str]:
        stripped = line.strip()
        if stripped.startswith("|"):
            stripped = stripped[1:]
        if stripped.endswith("|"):
            stripped = stripped[:-1]
        return [c.strip() for c in stripped.split("|")]

    i = 0
    while i + 1 < len(lines):
        if "|" in lines[i] and sep_re.match(lines[i + 1]):
            headers = _split_row(lines[i])
            rows: list[list[str]] = []
            j = i + 2
            while j < len(lines) and "|" in lines[j] and not sep_re.match(lines[j]):
                row_cells = _split_row(lines[j])
                if len(row_cells) >= 2:
                    rows.append(row_cells)
                j += 1
            if len(headers) >= 2 and rows:
                tables.append((headers, rows))
            i = j
        else:
            i += 1
    return tables


def extract_primary_euro_float(cell: str) -> Optional[float]:
    """Extrae el importe monetario en € de una celda de tabla si existe."""
    m = re.search(
        r"(\d{1,3}(?:\.\d{3})*(?:,\d+)?|\d+(?:[.,]\d+)?)\s*(?:€|\beuros?\b)",
        cell or "",
        flags=re.IGNORECASE,
    )
    if not m:
        return None
    try:
        return float(normalize_number_token(m.group(1)))
    except ValueError:
        return None


def audit_table_and_pay_consistency(markdown_text: str) -> list[str]:
    """#7 Chequeo CPU de coherencia interna en desgloses de pagas (M+K==N) y tablas mensuales vs anuales."""
    warnings: list[str] = []
    text = markdown_text or ""

    pay_pat_a = re.compile(
        r"(?i)\b(\d{1,2})\s+pagas?(?:\s+(?:al\s+a[ñn]o|anuales))?\s*\(\s*(\d{1,2})\s+"
        r"(?:mensualidades?|pagas?\s+ordinarias?|ordinarias?)\s*\+\s*(\d{1,2})\s+(?:pagas?\s+)?extra"
    )
    for m in pay_pat_a.finditer(text):
        n_tot, m_ord, k_ext = int(m.group(1)), int(m.group(2)), int(m.group(3))
        if 10 <= n_tot <= 18 and (m_ord != 12 or m_ord + k_ext != n_tot):
            warnings.append(
                f"Inconsistencia en desglose de pagas ('{m.group(0)}'): "
                f"las mensualidades ordinarias son 12 al año y {m_ord} + {k_ext} debe sumar {n_tot}."
            )

    for headers, rows in parse_markdown_tables(text):
        norm_headers = [normalize_text(h) for h in headers]
        monthly_cols = [
            idx
            for idx, h in enumerate(norm_headers)
            if re.search(r"\bmensual\b|€/mes|/mes|\bal mes\b", h)
            and not re.search(r"\banual\b|/a[ñn]o", h)
        ]
        annual_cols = [
            idx
            for idx, h in enumerate(norm_headers)
            if re.search(r"\banual\b|€/ano|/ano|\bal ano\b", h)
            and not re.search(r"\bmensual\b|/mes", h)
        ]
        if not monthly_cols or not annual_cols:
            continue

        for m_idx in monthly_cols:
            mh = norm_headers[m_idx]
            for a_idx in annual_cols:
                ah = norm_headers[a_idx]
                if ("parcial" in mh) != ("parcial" in ah) or ("nocturn" in mh) != ("nocturn" in ah):
                    continue
                pagas_m = re.search(r"\b(1[2-6])\s+pagas?\b", mh)
                inferred_pagas: Optional[int] = int(pagas_m.group(1)) if pagas_m else None
                if inferred_pagas is None and "prorratead" in mh and "sin prorratear" not in mh:
                    inferred_pagas = 12
                has_extra_scope_diff = any(
                    tok in f"{mh} {ah}"
                    for tok in ("plus", "complemento", "extrasalarial", "sin extras", "con extras")
                )

                for row in rows:
                    if m_idx >= len(row) or a_idx >= len(row):
                        continue
                    m_val = extract_primary_euro_float(row[m_idx])
                    a_val = extract_primary_euro_float(row[a_idx])
                    if m_val is None or a_val is None or m_val < 400.0 or a_val < 400.0:
                        continue
                    row_label = row[0] if row else ""
                    if a_val < m_val * 11.0:
                        warnings.append(
                            f"Inconsistencia interna en tabla ({row_label}): el importe anual ({format_es_number(a_val)} €) "
                            f"no puede ser inferior a 11 veces el mensual ({format_es_number(m_val)} €)."
                        )
                    elif inferred_pagas is not None and not has_extra_scope_diff:
                        expected_a = round(m_val * inferred_pagas, 2)
                        tol = max(2.5, expected_a * 0.0025)
                        if abs(expected_a - a_val) > tol:
                            warnings.append(
                                f"Inconsistencia interna en tabla ({row_label}): {format_es_number(m_val)} € × "
                                f"{inferred_pagas} pagas = {format_es_number(expected_a)} €, pero la columna anual declara {format_es_number(a_val)} €."
                            )
    return warnings


def headers_contrast_scenarios(h_i: str, h_j: str) -> tuple[bool, bool]:
    """Devuelve (contrastan_escenarios, ambos_son_anuales) para dos cabeceras normalizadas."""
    if re.search(r"\b20\d{2}\b", h_i) and re.search(r"\b20\d{2}\b", h_j):
        return False, False
    if re.search(r"\b(?:nivel|grupo|categoria)\b", h_i) or re.search(r"\b(?:nivel|grupo|categoria)\b", h_j):
        return False, False
    both_annual = bool(re.search(r"\banual\b|/ano", h_i) and re.search(r"\banual\b|/ano", h_j))

    is_prorr_i = "prorratead" in h_i and "sin prorratear" not in h_i
    is_sin_prorr_i = "sin prorratear" in h_i
    is_prorr_j = "prorratead" in h_j and "sin prorratear" not in h_j
    is_sin_prorr_j = "sin prorratear" in h_j
    if (is_prorr_i and is_sin_prorr_j) or (is_sin_prorr_i and is_prorr_j):
        return (not both_annual), both_annual

    pag_i = re.search(r"\b(1[2-6])\s+pagas?\b", h_i)
    pag_j = re.search(r"\b(1[2-6])\s+pagas?\b", h_j)
    if pag_i and pag_j and pag_i.group(1) != pag_j.group(1):
        return (not both_annual), both_annual

    contrast_pairs = (
        ("escenario a", "escenario b"),
        ("opcion a", "opcion b"),
        ("jornada completa", "jornada parcial"),
        ("completa", "parcial"),
        ("diurn", "nocturn"),
        ("bruto", "neto"),
    )
    for left_k, right_k in contrast_pairs:
        if (left_k in h_i and right_k in h_j) or (right_k in h_i and left_k in h_j):
            return True, both_annual
    return False, both_annual


def audit_collapsed_comparative_tables(markdown_text: str) -> list[str]:
    """#12 Detector CPU de columnas comparativas colapsadas (valores idénticos para escenarios distintos)."""
    warnings: list[str] = []
    for headers, rows in parse_markdown_tables(markdown_text or ""):
        if len(headers) < 2:
            continue
        norm_headers = [normalize_text(h) for h in headers]
        for i in range(len(headers)):
            for j in range(i + 1, len(headers)):
                contrasts, _ = headers_contrast_scenarios(norm_headers[i], norm_headers[j])
                if not contrasts:
                    continue
                comparable_pairs: list[tuple[float, float]] = []
                for row in rows:
                    if i >= len(row) or j >= len(row):
                        continue
                    row_label = normalize_text(row[0])
                    if "anual" in row_label:
                        continue
                    v_i = extract_primary_euro_float(row[i])
                    v_j = extract_primary_euro_float(row[j])
                    if v_i is not None and v_j is not None and v_i > 0 and v_j > 0:
                        comparable_pairs.append((v_i, v_j))
                if comparable_pairs and all(abs(a - b) <= 0.01 for a, b in comparable_pairs):
                    warnings.append(
                        f"Columnas comparativas colapsadas en tabla Markdown: '{headers[i]}' y '{headers[j]}' "
                        f"muestran importes idénticos pese a corresponder a escenarios distintos."
                    )
    return warnings


def _has_close_float(sorted_vals: list[float], target: float, tol: float = 0.02) -> bool:
    """Comprueba en O(log N) si existe algún float en `sorted_vals` dentro de `tol` respecto a `target`."""
    if not sorted_vals:
        return False
    idx = bisect.bisect_left(sorted_vals, target)
    if idx < len(sorted_vals) and abs(sorted_vals[idx] - target) <= tol:
        return True
    if idx > 0 and abs(sorted_vals[idx - 1] - target) <= tol:
        return True
    return False


def _extract_numbers_and_products(
    text: str,
) -> tuple[set[str], list[float], set[float], set[float]]:
    """Extrae tokens numéricos normalizados, floats positivos, productos inline y cuantías en euros."""
    norm_numbers = {
        normalize_number_token(m.group(0))
        for m in re.finditer(r"\b\d{1,3}(?:\.\d{3})+(?:,\d+)?\b|\b\d+(?:[.,]\d+)?\b", text)
    }
    for tm in re.finditer(r"\b([1-9]\d{0,2})\.(\d{3})\b(?!,\d)", text):
        int_val = int(tm.group(1) + tm.group(2))
        if not (2000 <= int_val <= 2035):
            norm_numbers.add(str(int_val))

    inline_products: set[float] = set()
    for pm in re.finditer(
        r"\b(\d+(?:[.,]\d+)?)\s*[x×\*]\s*(\d+(?:[.,]\d+)?)\b", text, flags=re.IGNORECASE
    ):
        try:
            p_a = float(normalize_number_token(pm.group(1)))
            p_b = float(normalize_number_token(pm.group(2)))
            if p_a > 0 and p_b > 0:
                prod_val = round(p_a * p_b, 4)
                inline_products.add(prod_val)
                norm_numbers.add(
                    str(int(round(prod_val)))
                    if abs(prod_val - round(prod_val)) < 1e-6
                    else f"{prod_val:g}"
                )
        except ValueError:
            pass

    floats_out: list[float] = []
    for n_str in norm_numbers:
        try:
            val = float(n_str)
            if val > 0:
                floats_out.append(val)
        except ValueError:
            pass

    euro_floats: set[float] = set()
    for em in re.finditer(
        r"\b(\d{1,3}(?:\.\d{3})*(?:,\d+)?|\d+(?:[.,]\d+)?)\s*(?:€|euros?)",
        text,
        flags=re.IGNORECASE,
    ):
        try:
            euro_floats.add(float(normalize_number_token(em.group(1))))
        except ValueError:
            pass

    return norm_numbers, floats_out, inline_products, euro_floats


def _collect_group_auto_derived(
    group_docs: list[RetrievedDocument],
    query_floats: list[float],
    standard_constants: set[str],
    is_massive_group: bool,
) -> set[float]:
    """Calcula cifras derivables acotadas por grupo territorial evitando explosiones combinatorias."""
    group_text = "\n".join(d.text for d in group_docs)
    _, group_floats, group_inline_products, euro_group_floats = _extract_numbers_and_products(
        group_text
    )

    surcharge_multipliers: set[float] = {1.0}
    pct_values: list[float] = []
    seen_pct: set[float] = set()
    for pm in re.finditer(
        r"\b(\d+(?:[.,]\d+)?)\s*(?:%|por\s+ciento\b)",
        group_text,
        flags=re.IGNORECASE,
    ):
        try:
            p_val = float(normalize_number_token(pm.group(1)))
        except ValueError:
            continue
        if 1.0 <= p_val <= 100.0 and p_val not in seen_pct:
            seen_pct.add(p_val)
            pct_values.append(p_val)
            if len(pct_values) >= 30:
                break

    for p_val in pct_values:
        dec_factor = round(p_val / 100.0, 4)
        mult_factor = round(1.0 + (p_val / 100.0), 4)
        standard_constants.add(f"{dec_factor:g}")
        standard_constants.add(f"{mult_factor:g}")
        surcharge_multipliers.add(mult_factor)
        surcharge_multipliers.add(dec_factor)

    revision_multipliers = {1.0} | {m for m in surcharge_multipliers if 1.0 < m <= 1.25}
    ratios_jornada = [1.0] + [h_val / 40.0 for h_val in query_floats]

    annual_hours_matched: list[float] = []
    seen_hours: set[float] = set()
    for hm in re.finditer(
        r"(?i)(?:\b(1\.?[2-9]\d{2}|2\.?[0-2]\d{2})(?:,\d+)?\s*(?:horas?(?:\s+anuales)?|hores(?:\s+anuals)?|ordu(?:ak)?|h\b)"
        r"|(?:jornada|xornada|lanaldia|anual|anuals|urtek[oa]|divisor)[^\n]{0,30}\b(1\.?[2-9]\d{2}|2\.?[0-2]\d{2})(?:,\d+)?\b)",
        group_text,
    ):
        raw_tok = hm.group(1) or hm.group(2) or ""
        try:
            h_val = float(raw_tok.replace(".", "").replace(",", "."))
        except ValueError:
            continue
        if 1200.0 <= h_val <= 2200.0 and h_val not in seen_hours:
            seen_hours.add(h_val)
            annual_hours_matched.append(h_val)
            if len(annual_hours_matched) >= 8:
                break

    if annual_hours_matched:
        annual_hours_in_corpus = annual_hours_matched[:8]
    else:
        annual_hours_in_corpus = sorted(
            {
                v
                for v in group_floats
                if 1200.0 <= v <= 2200.0
                and abs(v - round(v)) < 1e-6
                and v not in euro_group_floats
            }
        )[:8]

    monthly_divisors_in_corpus = sorted(
        {
            v
            for v in (set(group_floats) | group_inline_products)
            if 100.0 <= v <= 250.0 and v not in euro_group_floats
        }
    )[:10]

    detected_pagas: set[float] = {12.0, 14.0, 15.0}
    for pm in re.finditer(
        r"(?i)\b(1[2-8](?:[.,]5)?)\s*(?:pagas?|mensualidades?|mensualitats?|paga\s+anual)\b",
        group_text,
    ):
        try:
            p_cnt = float(normalize_number_token(pm.group(1)))
            if 12.0 <= p_cnt <= 18.0:
                detected_pagas.add(p_cnt)
        except ValueError:
            continue
    for xm in re.finditer(
        r"(?i)\b([1-6]|una|unha|dos|dues|dous|tres|hiru|cuatro|quatre|catro|lau|cinco|cinc|bost|seis|sis)\s+"
        r"(?:pagas?\s+extra|gratificaciones?\s+extraordinarias?|gratificacions?\s+extraordin[aà]ries|aparteko\s+ordainsari)",
        group_text,
    ):
        raw_k = xm.group(1)
        k_val = int(raw_k) if raw_k.isdigit() else (_words_to_int(raw_k) or 0)
        if 1 <= k_val <= 6:
            detected_pagas.add(float(12 + k_val))
    for p_cnt in detected_pagas:
        standard_constants.add(f"{p_cnt:g}")

    daily_multipliers: set[float] = {7.0, 11.0, 12.0, 14.0, 20.0, 21.0, 22.0, 24.0, 30.0, 31.0}
    for d_val, _d_unit, _ in _extract_duration_claims(group_text):
        if 2 <= d_val <= 31:
            daily_multipliers.add(float(d_val))

    group_derived: set[float] = set()
    for c_val in group_floats:
        if 0.5 <= c_val < 500.0:
            for rev_mult in revision_multipliers:
                group_derived.add(round(c_val * rev_mult, 2))
            for mult in daily_multipliers:
                group_derived.add(round(c_val * mult, 2))
        if c_val >= 500.0:
            for r_jor in ratios_jornada:
                scaled_val = c_val * r_jor
                for rev_mult in revision_multipliers:
                    rev_val = scaled_val * rev_mult
                    group_derived.add(round(rev_val, 2))
                    for pagas in detected_pagas:
                        group_derived.add(round(rev_val / pagas, 2))
                        group_derived.add(round(rev_val * pagas, 2))
                        group_derived.add(round(rev_val * (pagas / 12.0), 2))
            for div_val in annual_hours_in_corpus:
                for pagas in detected_pagas:
                    base_hour = (c_val * pagas) / div_val
                    group_derived.add(round(base_hour, 2))
                    for rec in surcharge_multipliers:
                        group_derived.add(round(base_hour * rec, 2))
                if c_val >= 8000.0:
                    base_hour_direct = c_val / div_val
                    group_derived.add(round(base_hour_direct, 2))
                    for rec in surcharge_multipliers:
                        group_derived.add(round(base_hour_direct * rec, 2))
            for m_div in monthly_divisors_in_corpus:
                base_month_hour = c_val / m_div
                group_derived.add(round(base_month_hour, 2))
                for rec in surcharge_multipliers:
                    group_derived.add(round(base_month_hour * rec, 2))

    monetary_pluses = (
        {v for v in euro_group_floats if 1.0 <= v <= 500.0}
        | {v for v in group_floats if 1.0 <= v <= 500.0 and abs(v - round(v)) > 1e-6}
    )
    candidate_pluses = sorted(monetary_pluses)[:10]
    raw_bases = [v for v in dict.fromkeys(group_floats) if 400.0 <= v <= 4500.0]
    if is_massive_group:
        candidate_bases = raw_bases[:40]
        max_k = 3
    else:
        derived_bases = [v for v in group_derived if 400.0 <= v <= 4500.0]
        candidate_bases = list(dict.fromkeys(raw_bases + derived_bases))[:120]
        max_k = 5

    for base_val in candidate_bases:
        for k_terms in range(1, min(len(candidate_pluses) + 1, max_k)):
            for comb in itertools.combinations(candidate_pluses, k_terms):
                group_derived.add(round(base_val + sum(comb), 2))

    return group_derived


def _verify_declared_calculations_fixed_point(
    raw_calcs: list[Any],
    norm_corpus_numbers: set[str],
    norm_query_numbers: set[str],
    standard_constants: set[str],
    standard_constant_floats: set[float],
    verified_derived_norms: set[str],
    verified_derived_floats: set[float],
) -> tuple[list[str], list[str], list[float]]:
    """Verifica por punto fijo transitivo las fórmulas derivadas declaradas por el LLM."""
    sorted_verified_floats = sorted(verified_derived_floats)
    derived_display_list: list[str] = []
    arithmetic_warnings: list[str] = []

    def _is_corpus_or_derived_grounded(norm_op: str) -> bool:
        if (
            norm_op in norm_corpus_numbers
            or norm_op in norm_query_numbers
            or norm_op in verified_derived_norms
        ):
            return True
        try:
            op_f = float(norm_op)
            g_str = f"{op_f:g}"
            if g_str in norm_corpus_numbers or g_str in norm_query_numbers:
                return True
            return (
                f"{op_f:.2f}" in verified_derived_norms
                or _has_close_float(sorted_verified_floats, op_f, 0.02)
            )
        except ValueError:
            return False

    def _is_operand_grounded(norm_op: str) -> bool:
        if _is_corpus_or_derived_grounded(norm_op) or norm_op in standard_constants:
            return True
        try:
            op_f = float(norm_op)
            g_str = f"{op_f:g}"
            return g_str in standard_constants or any(abs(op_f - scf) <= 1e-4 for scf in standard_constant_floats)
        except ValueError:
            return False

    calc_status: list[str] = ["pending"] * len(raw_calcs)
    for _ in range(max(1, len(raw_calcs))):
        changed = False
        for idx, calc in enumerate(raw_calcs):
            if calc_status[idx] != "pending":
                continue
            ops_valid = True
            has_real_anchor = False
            op_sources = list(calc.operandos_base_del_corpus or []) or [calc.formula_aplicada or ""]
            for op in op_sources:
                for op_m in re.finditer(r"\b\d{1,3}(?:\.\d{3})+(?:,\d+)?\b|\b\d+(?:[.,]\d+)?\b", str(op or "")):
                    norm_op = normalize_number_token(op_m.group(0))
                    if not _is_operand_grounded(norm_op):
                        ops_valid = False
                        break
                    if norm_op != "1" and _is_corpus_or_derived_grounded(norm_op):
                        has_real_anchor = True
                if not ops_valid:
                    break
            if not ops_valid or not has_real_anchor:
                continue

            declared_val = extract_declared_result_float(calc.resultado_formateado)
            computed_val = safe_eval_arithmetic_expr(calc.formula_aplicada)
            math_ok = True
            if computed_val is not None and declared_val is not None:
                tol = 0.05
                if abs(computed_val - declared_val) > tol:
                    alt_formula = re.sub(
                        r"\b([1-9]\d{0,2})\.(\d{3})\b",
                        r"\1\2",
                        calc.formula_aplicada or "",
                    )
                    alt_computed = (
                        safe_eval_arithmetic_expr(alt_formula)
                        if alt_formula != (calc.formula_aplicada or "")
                        else None
                    )
                    if alt_computed is not None and abs(alt_computed - declared_val) <= tol:
                        computed_val = alt_computed
                    else:
                        math_ok = False
                        arithmetic_warnings.append(
                            f"Error aritmético en cálculo declarado '{calc.concepto}': "
                            f"la fórmula '{calc.formula_aplicada}' da {format_es_number(computed_val)}, "
                            f"pero se declaró '{calc.resultado_formateado}'."
                        )

            if not math_ok:
                calc_status[idx] = "failed_math"
                continue

            calc_status[idx] = "verified"
            changed = True
            for src_text in (calc.resultado_formateado, calc.formula_aplicada):
                for res_m in re.finditer(
                    r"\b\d{1,3}(?:\.\d{3})+(?:,\d+)?\b|\b\d+(?:[.,]\d+)?\b",
                    src_text,
                ):
                    norm_res = normalize_number_token(res_m.group(0))
                    verified_derived_norms.add(norm_res)
                    try:
                        verified_derived_floats.add(float(norm_res))
                    except ValueError:
                        pass
            if computed_val is not None:
                verified_derived_norms.add(f"{computed_val:.2f}")
                verified_derived_floats.add(round(computed_val, 2))
            sorted_verified_floats = sorted(verified_derived_floats)
            for res_m in re.finditer(
                r"\b\d{1,3}(?:\.\d{3})+(?:,\d+)?\b|\b\d+(?:[.,]\d+)?\b",
                calc.resultado_formateado,
            ):
                raw_res = res_m.group(0)
                if raw_res not in derived_display_list:
                    derived_display_list.append(raw_res)
        if not changed:
            break

    return derived_display_list, arithmetic_warnings, sorted_verified_floats


def _build_grounded_corpus_durations(combined_corpus: str, user_query: str) -> set[tuple[int, str]]:
    """Extrae duraciones literales del corpus y sus equivalencias algebraicas de calendario."""
    corpus_durations: set[tuple[int, str]] = {(12, "mes")}
    for c_val, c_unit, _ in _extract_duration_claims(f"{combined_corpus}\n{user_query}"):
        corpus_durations.add((c_val, c_unit))
    for c_val, c_unit in list(corpus_durations):
        if c_unit == "ano" and 1 <= c_val <= 50:
            corpus_durations.add((c_val * 12, "mes"))
            corpus_durations.add((c_val * 365, "dia"))
        elif c_unit == "mes" and 1 <= c_val <= 120:
            corpus_durations.add((c_val * 30, "dia"))
            if c_val % 12 == 0:
                corpus_durations.add((c_val // 12, "ano"))
        elif c_unit == "semana" and 1 <= c_val <= 104:
            corpus_durations.add((c_val * 7, "dia"))
        elif c_unit == "dia" and 1 <= c_val <= 3650:
            if c_val % 7 == 0:
                corpus_durations.add((c_val // 7, "semana"))
            if c_val % 30 == 0:
                corpus_durations.add((c_val // 30, "mes"))
            if c_val in (365, 366):
                corpus_durations.add((1, "ano"))
    return corpus_durations


def _classify_response_numbers_and_durations(
    markdown_text: str,
    combined_corpus: str,
    norm_corpus_numbers: set[str],
    norm_query_numbers: set[str],
    verified_derived_norms: set[str],
    sorted_verified_floats: list[float],
    corpus_durations: set[tuple[int, str]],
    initial_derived: list[str],
) -> tuple[list[str], list[str], list[str]]:
    """Clasifica cifras monetarias, porcentajes y duraciones en verificadas, derivadas o no verificadas."""
    extracted_tokens = re.findall(
        r"\b(\d{1,3}(?:\.\d{3})*(?:,\d+)?|\d+(?:[.,]\d+)?)\s*(?:€|euros?|%)",
        markdown_text,
        flags=re.IGNORECASE,
    )
    verified: list[str] = []
    derived: list[str] = list(initial_derived)
    unverified: list[str] = []
    for raw_num in extracted_tokens:
        norm_num = normalize_number_token(raw_num)
        is_derived_match = norm_num in verified_derived_norms
        if not is_derived_match:
            try:
                f_val = float(norm_num)
                is_derived_match = f"{f_val:.2f}" in verified_derived_norms or _has_close_float(
                    sorted_verified_floats, f_val, 0.02
                )
            except ValueError:
                is_derived_match = False

        if norm_num in norm_corpus_numbers or raw_num in combined_corpus:
            if raw_num not in verified:
                verified.append(raw_num)
        elif is_derived_match:
            if raw_num not in derived:
                derived.append(raw_num)
        else:
            if raw_num not in unverified:
                unverified.append(raw_num)

    for d_val, d_unit, d_span in _extract_duration_claims(markdown_text):
        if d_val <= 1:
            continue
        is_grounded_duration = (
            (d_val, d_unit) in corpus_durations
            or str(d_val) in norm_corpus_numbers
            or str(d_val) in norm_query_numbers
            or _has_close_float(sorted_verified_floats, float(d_val), 0.02)
        )
        if not is_grounded_duration and d_span not in unverified:
            unverified.append(d_span)
    return verified, derived, unverified


def _check_territory_consistency(
    docs: list[RetrievedDocument],
    expected_territorio: Optional[str],
) -> tuple[bool, Optional[str]]:
    """Verifica que los fragmentos provinciales recuperados correspondan al territorio esperado."""
    if not expected_territorio or expected_territorio == ALL_TERRITORIES_SENTINEL:
        return True, None
    raw_exp_tokens = [
        canonicalize_territory(t.strip(" _").replace("_", " "))
        for t in re.split(r"[,/|]|\s+y\s+", expected_territorio)
        if t.strip(" _")
    ]
    valid_terrs = {t for t in raw_exp_tokens if t}
    for t in list(valid_terrs):
        for comm, provs in AUTONOMOUS_COMMUNITY_EXPANSION.items():
            if t in provs or t == comm:
                valid_terrs.add(comm)
                valid_terrs.update(provs)
    mismatched_terrs = {
        d.territorio
        for d in docs
        if d.capa_normativa == "convenio_provincial"
        and d.territorio
        and normalize_text(d.territorio) not in valid_terrs
    }
    if mismatched_terrs:
        return (
            False,
            f"Incoherencia territorial detectada: se recuperaron fragmentos de {mismatched_terrs} para una consulta de '{expected_territorio}'.",
        )
    return True, None


def audit_numerical_and_citation_fidelity(
    synthesis: LegalSynthesisSchema,
    docs: list[RetrievedDocument],
    user_query: str = "",
    expected_territorio: Optional[str] = None,
) -> AuditReport:
    """Nodo 5 (Guardrail Determinista de Salida): verifica citas explícitas, coherencia territorial, cifras literales y cálculos derivados."""
    combined_corpus = "\n".join(d.text for d in docs)
    norm_corpus_numbers, _, _, _ = _extract_numbers_and_products(combined_corpus)
    norm_query_numbers = {
        normalize_number_token(m.group(0))
        for m in re.finditer(r"\b\d{1,3}(?:\.\d{3})+(?:,\d+)?\b|\b\d+(?:[.,]\d+)?\b", user_query)
    }
    standard_constants = {"1", "7", "11", "12", "14", "15", "24", "30", "40", "60", "100", "365"}

    query_floats: list[float] = []
    for q_str in norm_query_numbers:
        try:
            q_val = float(q_str)
            if 1.0 <= q_val <= 40.0:
                query_floats.append(q_val)
                standard_constants.add(f"{round(q_val / 40.0, 4):g}")
        except ValueError:
            pass

    state_docs = [d for d in docs if d.capa_normativa in ("estatuto_trabajadores", "aleh_estatal")]
    prov_groups: dict[str, list[RetrievedDocument]] = {}
    for d in docs:
        if d.capa_normativa in ("estatuto_trabajadores", "aleh_estatal"):
            continue
        t_key = (d.matched_territorio or d.territorio or "general").strip().lower()
        prov_groups.setdefault(t_key, []).append(d)

    if len(prov_groups) <= 1:
        auto_derived_floats = _collect_group_auto_derived(
            docs, query_floats, standard_constants, is_massive_group=False
        )
    else:
        is_massive = len(prov_groups) > MASSIVE_COMPARISON_BATCH_THRESHOLD
        auto_derived_floats = set()
        for t_docs in prov_groups.values():
            auto_derived_floats.update(
                _collect_group_auto_derived(
                    t_docs + state_docs,
                    query_floats,
                    standard_constants,
                    is_massive_group=is_massive,
                )
            )

    verified_derived_norms: set[str] = {f"{v:.2f}" for v in auto_derived_floats}
    verified_derived_floats: set[float] = set(auto_derived_floats)
    standard_constant_floats: set[float] = set()
    for sc in standard_constants:
        try:
            standard_constant_floats.add(float(sc))
        except ValueError:
            pass

    derived_display_list, arithmetic_warnings, sorted_verified_floats = (
        _verify_declared_calculations_fixed_point(
            list(getattr(synthesis, "calculos_derivados", []) or []),
            norm_corpus_numbers,
            norm_query_numbers,
            standard_constants,
            standard_constant_floats,
            verified_derived_norms,
            verified_derived_floats,
        )
    )

    has_citations = len(synthesis.citas_normativas) > 0 and bool(
        re.search(
            r"(?i)\b(?:art[íi]culos?|artigos?|articles?|arts?\.(?=\s|\d|$)|arts?\s+\d|anexos?\b|tablas?\b|t[áa]boas?\b|disposici[óo]n(?:es|s)?\b)",
            synthesis.respuesta_final_markdown,
        )
    )
    corpus_durations = _build_grounded_corpus_durations(combined_corpus, user_query)
    verified, derived, unverified = _classify_response_numbers_and_durations(
        synthesis.respuesta_final_markdown,
        combined_corpus,
        norm_corpus_numbers,
        norm_query_numbers,
        verified_derived_norms,
        sorted_verified_floats,
        corpus_durations,
        derived_display_list,
    )

    warnings: list[str] = []
    territory_consistent, terr_warning = _check_territory_consistency(docs, expected_territorio)
    if terr_warning:
        warnings.append(terr_warning)

    consistency_warnings = audit_table_and_pay_consistency(synthesis.respuesta_final_markdown)
    collapsed_warnings = audit_collapsed_comparative_tables(synthesis.respuesta_final_markdown)
    warnings.extend(arithmetic_warnings)
    warnings.extend(consistency_warnings)
    warnings.extend(collapsed_warnings)

    if not has_citations:
        warnings.append("La respuesta no contiene citas explícitas a artículos o anexos normativos.")
    if unverified:
        warnings.append(
            f"Se detectaron cifras monetarias/porcentuales no localizadas en los chunks ni en cálculos trazables: {unverified}"
        )

    passed = (
        has_citations
        and len(unverified) == 0
        and territory_consistent
        and not arithmetic_warnings
        and not consistency_warnings
        and not collapsed_warnings
    )
    return AuditReport(
        passed=passed,
        has_explicit_citations=has_citations,
        verified_numbers=verified,
        derived_numbers=derived,
        unverified_numbers=unverified,
        warnings=warnings,
    )
