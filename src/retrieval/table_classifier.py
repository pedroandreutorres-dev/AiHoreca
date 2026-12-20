"""Clasificadores puros de CPU para tablas salariales, vigencia temporal, áreas ALEH, puestos y subsectores."""

from __future__ import annotations

from dataclasses import dataclass
from datetime import date
from difflib import SequenceMatcher
import re
from statistics import median
from typing import Optional
import unicodedata

from src.domain.dates import extract_date_spans
from src.retrieval.schemas import LegalChunk, RetrievedDocument, TableKind

_SUBORDINATE_ROLE_RE = re.compile(
    r"(?i)\b(?:ayudante(?:/a)?|axudante(?:/a)?|ajudant|auxiliar|aprendiz|segundo|segunda|2\.?[ºª]|subgobernante|subgob\.?/a|subdirector|sub)\b"
)
_SUBORDINATE_STEMS = ("ayudant", "axudant", "ajudant", "auxiliar", "aprendiz", "segund", "pinch")

@dataclass(frozen=True)
class SubsectorSpec:
    """Especificación declarativa única por subsector de hostelería para consulta, tabla y convenio dual."""

    key: str
    agreement_group: Optional[str]
    query_pattern: str
    doc_include_pattern: str
    agreement_extra_est_pattern: str = ""
    agreement_role_pattern: str = ""
    use_query_in_agreement: bool = True


SUBSECTOR_SPECS: tuple[SubsectorSpec, ...] = (
    SubsectorSpec(
        key="hospedaje",
        agreement_group="alojamiento",
        query_pattern=r"(?i)\b(?:hotel(?:es)?|hostal(?:es)?|pensi[óo]n(?:es)?|parador(?:es)?|balneario|hospedaje|alojamiento(?:s)?)\b",
        doc_include_pattern=r"\b(?:hote(?:is|l(?:es|er[oa]s)?)|hosta(?:is|l(?:es)?)|pensi[óo]n(?:es|s)?|pousadas?|hospedaje|alojamiento|h\s*[1-5]\*|[1-5]\s+estrellas?)\b",
        agreement_extra_est_pattern=r"\b(?:casa\s+rural|agroturismo|albergue(?:s)?)\b",
        agreement_role_pattern=r"(?i)\b(?:camarer[oa]s?\s+de\s+pisos?|gobernant[ae]s?|botones|conserje(?:s)?\s+de\s+noche|recepcionista(?:s)?)\b",
    ),
    SubsectorSpec(
        key="apartamentos",
        agreement_group="alojamiento",
        query_pattern=r"(?i)\b(?:apartamento(?:s)?|apartahotel(?:es)?|aparthotel(?:es)?|camping(?:s)?|vivienda(?:s)?\s+(?:vacacional(?:es)?|(?:de\s+(?:alquiler|uso)\s+)?tur[íi]stic[ao]s?)|vivendas?\s+de\s+aluguer\s+tur[íi]stico)\b",
        doc_include_pattern=r"\b(?:apartamento(?:s)?|aptos?|camping(?:s)?|vivienda\s+vacacional|hoteis\s+apartamentos)\b",
        agreement_extra_est_pattern=r"\bapartamentos?\s+tur[íi]sticos?\b",
    ),
    SubsectorSpec(
        key="colectividades",
        agreement_group="restauracion",
        query_pattern=r"(?i)\b(?:catering|colectividades|comedor(?:es)?\s+(?:escolar(?:es)?|hospital|empresa)|club(?:es)?\s+privado|cafeter[íi]a\s+(?:de\s+(?:un\s+)?)?hospital|cafeter[íi]a\s+hospitalaria)\b",
        doc_include_pattern=r"\b(?:colectividades|catering|club(?:es)?\s+privado)\b",
    ),
    SubsectorSpec(
        key="lujo_ocio_especial",
        agreement_group="restauracion",
        query_pattern=r"(?i)\b(?:casino(?:s)?|campo(?:s)?\s+de\s+golf|sal[óo]n(?:es)?\s+de\s+juegos?|bingo|sala(?:s)?\s+de\s+fiestas?|lujo|5\s+tenedores|barra\s+americana)\b",
        doc_include_pattern=r"\b(?:campos?\s+(?:de\s+)?golf|casinos?|salas?\s+(?:de\s+)?fiestas?|salas?\s+de\s+festa|barras?\s+americanas?|bares?\s+lujo|lujo)\b",
        agreement_extra_est_pattern=r"\bsalas?\s+de\s+fiestas?\b",
        use_query_in_agreement=False,
    ),
    SubsectorSpec(
        key="restauracion",
        agreement_group="restauracion",
        query_pattern=r"(?i)\b(?:restaurante(?:s)?|bar(?:es)?|cafeter[íi]a(?:s)?|taberna(?:s)?|tasca|mes[óo]n(?:es)?|chiringuito(?:s)?|pizzer[íi]a(?:s)?|hamburgueser[íi]a(?:s)?|helader[íi]a(?:s)?|churrer[íi]a(?:s)?|pub(?:s)?|discoteca(?:s)?|ocio\s+nocturno|restauraci[óo]n)\b",
        doc_include_pattern=r"\b(?:restauraci[óo]n(?:\s+y\s+ocio)?|restaurantes?|rtes\b|casas?\s+de\s+comidas|bares?\b|cafet(?:ar[íi]as?|er[íi]as?|\.)?|tabernas?|chiringuitos?|ocio\s+nocturno)\b",
        agreement_extra_est_pattern=r"\b(?:sidrer[íi]a(?:s)?|asador(?:es)?|fast\s+food|comida\s+r[áa]pida)\b",
        agreement_role_pattern=r"(?i)\b(?:riders?|repartidor(?:es|as)?(?:\s+de\s+comida)?)\b",
    ),
)

QUERY_SUBSECTOR_PATTERNS: tuple[tuple[str, re.Pattern[str]], ...] = tuple(
    (spec.key, re.compile(spec.query_pattern)) for spec in SUBSECTOR_SPECS
)

DOC_SUBSECTOR_INCLUDE: dict[str, re.Pattern[str]] = {
    spec.key: re.compile(spec.doc_include_pattern) for spec in SUBSECTOR_SPECS
}

_DOC_RESTAURACION_EXCLUDE_RE = re.compile(
    r"\b(?:campos?\s+(?:de\s+)?golf|casinos?|salas?\s+(?:de\s+)?fiestas?|salas?\s+de\s+festa|barras?\s+americanas?|bares?\s+lujo|hoteles?\s+y\s+pensiones|(?:bares?|tabernas?)\s+que\s+(?:no|non)\s+(?:sirven|serven)\s+comidas|apartamentos)\b"
)
_DOC_RESTAURACION_SECONDARY_EXCLUDE_RE = re.compile(r"\b(?:colectividades|catering)\b")


def _compile_agreement_patterns(group_name: str) -> tuple[re.Pattern[str], re.Pattern[str]]:
    est_parts: list[str] = []
    role_parts: list[str] = []
    for spec in SUBSECTOR_SPECS:
        if spec.agreement_group != group_name:
            continue
        if spec.use_query_in_agreement and spec.query_pattern:
            est_parts.append(re.sub(r"^\(\?[aiLmsux]+\)", "", spec.query_pattern))
        if spec.agreement_extra_est_pattern:
            est_parts.append(re.sub(r"^\(\?[aiLmsux]+\)", "", spec.agreement_extra_est_pattern))
        if spec.agreement_role_pattern:
            role_parts.append(re.sub(r"^\(\?[aiLmsux]+\)", "", spec.agreement_role_pattern))
    est_rx = re.compile(rf"(?i)(?:{'|'.join(est_parts)})") if est_parts else re.compile(r"(?!)")
    role_rx = re.compile(rf"(?i)(?:{'|'.join(role_parts)})") if role_parts else re.compile(r"(?!)")
    return est_rx, role_rx


_AGREEMENT_ALOJAMIENTO_EST_RE, _AGREEMENT_ALOJAMIENTO_ROLE_RE = _compile_agreement_patterns("alojamiento")
_AGREEMENT_RESTAURACION_EST_RE, _AGREEMENT_RESTAURACION_ROLE_RE = _compile_agreement_patterns("restauracion")


def extract_chunk_year(doc: RetrievedDocument) -> int:
    """Extrae el año específico de una tabla salarial descartando rangos generales de anexo (ej. '2023-2025') e importes en euros."""
    parent_vigencia_m = re.search(
        r"(?i)\bvigencia(?:\s+(?:para\s+(?:el\s+)?)?a[ñn]o)?\s+(20[2-9]\d)\b",
        doc.titulo_o_capitulo or "",
    )
    header_surface = f"{doc.titulo_o_capitulo} | {doc.articulo}"
    cleaned = re.sub(r"\b2\.?0[2-9]\d\s*[-–—/]\s*2\.?0[2-9]\d\b(?!,\d)", "", header_surface)
    years: list[int] = []
    for m in re.finditer(r"\b2\.?0([2-9]\d)\b(?!,\d)", cleaned):
        years.append(2000 + int(m.group(1)))
    if years:
        if parent_vigencia_m:
            parent_yr = int(parent_vigencia_m.group(1))
            if years[-1] < parent_yr:
                return parent_yr
        return years[-1]
    body = doc.text.split("\n\n", 1)[-1]
    cleaned_body = re.sub(r"\b2\.?0[2-9]\d\s*[-–—/]\s*2\.?0[2-9]\d\b(?!,\d)", "", body)
    for m in re.finditer(r"\b2\.?0([2-9]\d)\b(?!,\d)", cleaned_body):
        years.append(2000 + int(m.group(1)))
    return max(years) if years else 0


def extract_chunk_date_span(doc: RetrievedDocument) -> Optional[tuple[date, date]]:
    """Resuelve el rango exacto de fechas de vigencia [inicio, fin] de una tabla o fragmento."""
    header_surface = f"{doc.titulo_o_capitulo} | {doc.articulo}"
    body = doc.text.split("\n\n", 1)[-1] if "\n\n" in doc.text else doc.text

    ranges = extract_date_spans(header_surface) or extract_date_spans(body)
    if ranges:
        return min(r[0] for r in ranges), max(r[1] for r in ranges)

    pipe_lines = [line for line in body.splitlines() if "|" in line]
    pipe_header_years: list[int] = []
    for line in pipe_lines[:3]:
        for ym in re.finditer(r"(?<!\d)(2\.?0[2-9]\d)(?!\d|,\d)", line):
            pipe_header_years.append(int(ym.group(1).replace(".", "")))
    header_single_year = bool(
        re.search(r"(?<!\d)2\.?0[2-9]\d(?!\d|,\d)", header_surface)
    )
    if not header_single_year:
        for line in pipe_lines:
            if re.match(r"(?i)^\|\s*(?:a[ñn]os?\s*)?20[1-9]\d\b", line.strip()):
                for ym in re.finditer(r"(?<!\d)(2\.?0[2-9]\d)(?!\d|,\d)", line):
                    pipe_header_years.append(int(ym.group(1).replace(".", "")))
    if len(set(pipe_header_years)) >= 2:
        return date(min(pipe_header_years), 1, 1), date(max(pipe_header_years), 12, 31)

    yr = extract_chunk_year(doc)
    if yr > 0:
        return date(yr, 1, 1), date(yr, 12, 31)

    year_range = re.search(
        r"\b(20[2-9]\d)\s*[-–—/]\s*(20[2-9]\d)\b",
        f"{header_surface}\n{body[:350]}",
    )
    if year_range:
        y1, y2 = int(year_range.group(1)), int(year_range.group(2))
        if y1 <= y2:
            return date(y1, 1, 1), date(y2, 12, 31)
    return None


_DECIMAL_AMOUNT_RE = re.compile(r"\b(?:\d{1,3}(?:\.\s?\d{3})+|\d+),\d{2}\b")


def _parse_table_floats(text: str) -> list[float]:
    """Extrae importes decimales españoles descartando duraciones horarias (`XX,XX h`)."""
    text_no_hours = re.sub(
        r"\b\d{1,2},\d{2}\s*h(?:oras?|rs?)?(?=\b|\.)",
        "",
        text,
        flags=re.IGNORECASE,
    )
    values: list[float] = []
    for raw in _DECIMAL_AMOUNT_RE.findall(text_no_hours):
        try:
            values.append(float(raw.replace(" ", "").replace(".", "").replace(",", ".")))
        except ValueError:
            continue
    return values


_CLS_TRIAL_EXCLUDE_RE = re.compile(
    r"(?i)\b(?:per[íi]od[eo]s?\s+de\s+(?:prueba|prova)|per[íi]odo\s+de\s+probas?|proba[- ]aldi\w*)\b"
)
_CLS_HEADING_RE = re.compile(
    r"(?i)\b(?:"
    r"anexos?|annex(?:os)?|eranskin\w*|"
    r"nivell?(?:s|es)?|maila\w*|"
    r"categor[íi][ae]s?|kategoria\w*|"
    r"clasificaci[óo]n?|classificaci[óo]|sailkapen\w*|"
    r"grupos?\s+(?:profesional(?:es)?|salarial(?:es)?|de\s+(?:establecimientos|empresas))|"
    r"grups?\s+(?:professionals?|salarials?|d['’]establiments)|"
    r"talde\s+(?:profesional\w*|soldata\w*)|"
    r"adscripci[óo]n|correspondencia|equivalencias?|encuadramiento|"
    r"(?:puestos?|ocupaciones)\s+de\s+trabajo|llocs?\s+de\s+treball|lanpostu\w*|"
    r"personal\s+de|langile\w*|establecimientos|establiments|establecementos|estatu\w*"
    r")\b"
)
_CLS_SCALE_CODE_RE = re.compile(
    r"(?i)(?:\b(?:grupo|grup|talde\w*|nivell?|maila\w*|categor[íi]a|kategoria|clase|tipo|secci[óo]n?|calificaci[óo]n?|clasificaci[óo]n?|classificaci[óo]|escala|[áa]rea\s+funcional)\s+"
    r"(?:[ivx]{1,4}\b|\d{1,2}\.?[º°ªa]?\b|[a-e]\b|primer[oa]?|segund[oa]?|tercer[oa]?|cuart[oa]?|quint[oa]?|sext[oa]?|s[ée]ptim[oa]?|octav[oa]?|segon\w*|quart\w*|cinqu[èe]|sis[èe]|lehen\w*|bigarren\w*|especial|general)"
    r"|\bcolumna\s+[«\"']?[a-e][»\"']?\b)"
)
_CLS_LIST_ITEM_RE = re.compile(r"^\s*(?:[-—*•]|\d{1,2}[º°.)\-]|[a-zA-Z]\))\s+\S+")


def _has_structural_scale_geometry(body_text: str) -> bool:
    """Detecta geometría tabular/enumerada de clasificación sin listas cerradas de establecimientos."""
    lines = [ln for ln in body_text.splitlines() if ln.strip()]
    pipe_rows = sum(1 for ln in lines if ln.strip().startswith("|") and ln.count("|") >= 2)
    if pipe_rows >= 2 or "|" in body_text:
        return True
    scale_matches = {m.group(0).strip().lower() for m in _CLS_SCALE_CODE_RE.finditer(body_text)}
    if len(scale_matches) >= 2:
        return True
    bullet_rows = sum(1 for ln in lines if _CLS_LIST_ITEM_RE.match(ln))
    return bullet_rows >= 3 and (
        bool(scale_matches) or bool(re.search(r"(?i)\b(?:establecimientos|establiments|personal|puestos)\b", body_text[:400]))
    )


def _classify_classification_kind(doc: RetrievedDocument | LegalChunk) -> Optional[TableKind]:
    """Clasifica fragmentos provinciales no monetarios por geometría estructural y escalas ES/CA/GL/EU."""
    if doc.capa_normativa != "convenio_provincial" or is_monetary_table(doc):
        return None
    surface = f"{doc.titulo_o_capitulo} {doc.articulo}"
    if _CLS_TRIAL_EXCLUDE_RE.search(surface):
        return None
    body_text = doc.text.split("\n\n", 1)[-1]
    body_head = body_text[:350]
    is_cls = False
    if doc.tipo_contenido == "tabla_salarial":
        is_cls = bool(_CLS_HEADING_RE.search(surface))
    elif doc.tipo_contenido == "articulo":
        is_cls = bool(
            re.search(
                r"(?i)\b(?:(?:categor[íi]as?|categories|clasificaci[óo]n|classificaci[óo]|sailkapen\w*)\s+(?:d['’]?(?:e\s+)?(?:los\s+)?(?:establecimientos|establiments|establecementos)|del\s+personal|langileen)|nivell?s?\s+(?:salarial(?:es|s)?|retributivos?)|soldata[- ]maila\w*)\b",
                doc.articulo,
            )
        ) and _has_structural_scale_geometry(body_text)
    elif doc.tipo_contenido == "anexo_o_disposicion":
        has_head_scale = bool(re.search(r"(?i)\b(?:anexo|annex|eranskin\w*)\b", doc.titulo_o_capitulo)) and bool(
            _CLS_SCALE_CODE_RE.search(body_head)
        )
        if _has_structural_scale_geometry(body_text) or has_head_scale:
            is_cls = bool(
                re.search(
                    r"(?i)\b(?:puestos?\s+de\s+trabajo|ocupaciones\s+y\s+puestos|lanpostu\w*|grupos?\s+(?:salarial(?:es)?|de\s+establecimientos)|nivell?s?\s+(?:salarial(?:es|s)?|retributivos?)|adscripci[óo]n|tablas?\s+de\s+(?:correspondencia|clasificaci[óo]n)|equivalencias?\s+de\s+clasificaci|(?:categor[íi]as?|categories|clasificaci[óo]n|classificaci[óo]|sailkapen\w*|descripci[óo]n|grupos?)\s+(?:profesional|del\s+personal|d['’]?(?:e\s+)?(?:los\s+)?(?:establecimientos|establiments)|de\s+(?:las\s+)?empresas|por\s+escalas)|relaci[óo]n\s+de\s+categor[íi]as|categor[íi]as?\s+o\s+niveles\s+del\s+personal)\b",
                    f"{surface} {body_head}",
                )
                or has_head_scale
            )
    if not is_cls:
        return None
    is_sen = any(
        k in surface.lower()
        for k in ("antigüedad", "antiguedad", "antiguitat", "antigüidade", "antzinatasun")
    )
    return "seniority_classification" if is_sen else "classification"


def _classify_monetary_table_kind(doc: RetrievedDocument | LegalChunk) -> TableKind:
    """Distingue estructuralmente entre matriz salarial base y tabla de conceptos accesorios."""
    body_text = doc.text.split("\n\n", 1)[-1]
    surface = f"{doc.titulo_o_capitulo} {doc.articulo}"
    pipe_lines = [ln.strip() for ln in body_text.splitlines() if ln.strip().startswith("|")]
    table_head_lines = "\n".join(pipe_lines[:3])[:600]
    subheadings = "\n".join(ln.strip() for ln in body_text.splitlines() if ln.strip().startswith("#"))

    if re.search(
        r"(?i)\b(?:salarios?|sueldos?|sou)\s+(?:base|mensuales?|anuales?|hora|diarios?)\b|\|\s*(?:total\s+mensual|total\s+anual|salarios?\s+mensuales?)\s*\|",
        f"{doc.articulo}\n{subheadings}\n{table_head_lines}",
    ) or re.search(
        r"(?i)(?:^|\n)\s*(?:#{1,4}\s*)?(?:[A-Z]\.\d+\s+)?(?:tablas?\s+de\s+salarios?|taules?\s+salarials?|t[áa]boas?\s+salaria(?:is|les)|salarios?\s+(?:mes|hora))\b",
        f"{doc.articulo}\n{body_text}",
    ):
        if not re.search(
            r"(?i)\b(?:tabla\s+de\s+pluses|cuant[íi]a\s+de\s+los\s+pluses|horas?\s+extras?(?:ordinarias)?|nocturnidad(?:e)?|nocturnitat|otros\s+(?:conceptos|complementos)|complementos\s+salariales\s+y\s+extrasalariales)\b",
            doc.articulo,
        ):
            return "salary_matrix"

    if re.search(
        r"(?i)\b(?:otros\s+(?:conceptos|complementos)|outros\s+conceptos|conceptos?\s+(?:econ[óo]micos?|no\s+salariales|retributivos|extrasalariales)|complementos?(?:\s+(?:salariales|extrasalariales|personales?))?|pluses?\b|plus\b|horas?\s+extras?(?:ordinarias)?|servi[cz]i?os?\s+extra(?:s|ordinarios)?|serveis\s+extraordinaris|antiguo\s+nivel|ajuste\s+de\s+niveles|trienios?|antig[üu]edad|antiguitat|nocturnidad(?:e)?|nocturnitat|indemnizaci[óo]n(?:es)?)\b",
        doc.articulo,
    ):
        return "auxiliary_concepts"

    has_occupational_scale = bool(
        re.search(
            r"(?i)\b(?:(?:salarios?|sueldos?)\s+base|grupo\s+(?:profesional\s+)?(?:[ivx]+|[1-6])|nivell?(?:es|s)?\s*(?:[ivx]+|[1-9]|salarial|retributiv)|categor[íi]as?\s+profesionales?)\b",
            f"{doc.articulo}\n{table_head_lines}",
        )
    )
    if re.match(r"(?i)^(?:art[íi]culo|artigo|article|art\.)\s*\d+", doc.articulo.strip()) and not has_occupational_scale:
        return "auxiliary_concepts"

    pipe_floats = [v for v in _parse_table_floats("\n".join(pipe_lines)) if v > 0]
    if pipe_floats:
        med_val = median(pipe_floats)
        in_base_band = sum(1 for v in pipe_floats if (340.0 <= v <= 6500.0) or (9000.0 <= v <= 85000.0))
        if med_val < 330.0 and (in_base_band / len(pipe_floats)) < 0.30:
            if not re.search(
                r"(?i)\b(?:salarios?\s+diarios?|euros?\s*/\s*d[íi]a|\|\s*d[íi]a\s*\|)\b",
                f"{surface}\n{table_head_lines}",
            ):
                return "auxiliary_concepts"
        data_rows = [ln for ln in pipe_lines[2:] if not re.match(r"^\|[\s:\-|]+\|$", ln)]
        if len(data_rows) <= 4 and all(v >= 6500.0 or v < 330.0 for v in pipe_floats):
            return "auxiliary_concepts"

    return "salary_matrix"


def classify_table_kind(doc: RetrievedDocument | LegalChunk) -> Optional[TableKind]:
    """Determina el `table_kind` estructural de un chunk o documento recuperado."""
    cls_kind = _classify_classification_kind(doc)
    if cls_kind is not None:
        return cls_kind
    if doc.tipo_contenido != "tabla_salarial":
        return None
    if not is_monetary_table(doc):
        return "other_table"
    return _classify_monetary_table_kind(doc)


def is_monetary_table(doc: RetrievedDocument | LegalChunk) -> bool:
    """Determina si un fragmento contiene importes salariales/económicos (con '€'/'euros' o >=4 importes decimales XX,XX)."""
    if "€" in doc.text or "euros" in doc.text.lower():
        return True
    return len(_parse_table_floats(doc.text)) >= 4


def is_auxiliary_concepts_table(doc: RetrievedDocument | LegalChunk) -> bool:
    """Identifica sub-tablas secundarias de pluses/conceptos retributivos o horas extras (sin escala de salario base)."""
    tk = getattr(doc, "table_kind", None) or classify_table_kind(doc)
    return tk == "auxiliary_concepts"


def is_classification_level_table(
    doc: RetrievedDocument | LegalChunk,
    include_seniority_tables: bool = False,
) -> bool:
    """Identifica tablas o anexos de encuadramiento/niveles y categorías sin importes monetarios."""
    tk = getattr(doc, "table_kind", None) or classify_table_kind(doc)
    if include_seniority_tables:
        return tk in ("classification", "seniority_classification")
    return tk == "classification"


def select_preferred_monetary_tables(
    docs: list[RetrievedDocument],
    explicit_years: list[int],
    reference_date: Optional[date] = None,
) -> set[str]:
    """Selecciona los IDs de tablas monetarias preferentes separando tablas base de conceptos auxiliares."""
    if not docs:
        return set()
    today = reference_date or date.today()

    def _select_group(group_docs: list[RetrievedDocument]) -> set[str]:
        if not group_docs:
            return set()
        raw_spans = [(d, extract_chunk_date_span(d)) for d in group_docs]

        spans: list[tuple[RetrievedDocument, Optional[tuple[date, date]]]] = []
        for d, sp in raw_spans:
            if (
                sp is not None
                and sp[0] == date(sp[0].year, 1, 1)
                and sp[1] == date(sp[0].year, 1, 31)
                and not any(
                    other_sp is not None
                    and other_sp[0].year == sp[0].year
                    and other_sp[0] > sp[1]
                    for _, other_sp in raw_spans
                )
            ):
                spans.append((d, (sp[0], date(sp[0].year, 12, 31))))
            else:
                spans.append((d, sp))

        def _refine_definitive_winners(win_docs: list[RetrievedDocument]) -> set[str]:
            if len(win_docs) > 1:
                dedicated_tables = [
                    d
                    for d in win_docs
                    if re.search(r"(?i)(?:_tablas|_revision)", d.source_file or "")
                ]
                if 0 < len(dedicated_tables) < len(win_docs):
                    win_docs = dedicated_tables
            if len(win_docs) > 1:
                def _pick_definitive(group: list[RetrievedDocument]) -> list[RetrievedDocument]:
                    if len(group) <= 1:
                        return group
                    definitive = [
                        d
                        for d in group
                        if re.search(
                            r"(?i)\bdefinitiv[ao]s\b",
                            f"{d.titulo_o_capitulo} {d.articulo} {d.text[:300]}",
                        )
                    ]
                    return definitive if 0 < len(definitive) < len(group) else group

                aux_w = [d for d in win_docs if is_auxiliary_concepts_table(d)]
                base_w = [d for d in win_docs if not is_auxiliary_concepts_table(d)]
                win_docs = _pick_definitive(base_w) + _pick_definitive(aux_w)
            return {d.chunk_id for d in win_docs}

        if not explicit_years:
            active_today = [
                d
                for d, sp in spans
                if sp is not None and sp[0] <= today <= sp[1]
            ]
            if active_today:
                return _refine_definitive_winners(active_today)

            past_spans = [
                (d, sp)
                for d, sp in spans
                if sp is not None and sp[0].year <= today.year
            ]
            if past_spans:
                max_end = max(sp[1] for _, sp in past_spans)
                return _refine_definitive_winners(
                    [d for d, sp in past_spans if sp[1].year == max_end.year]
                )

            max_yr = max((extract_chunk_year(d) for d in group_docs), default=0)
            return (
                _refine_definitive_winners(
                    [d for d in group_docs if extract_chunk_year(d) == max_yr]
                )
                if max_yr > 0
                else set()
            )

        req_years = set(explicit_years)
        matching = [
            (d, sp)
            for d, sp in spans
            if sp is not None
            and any(
                sp[0] <= date(y, 12, 31) and sp[1] >= date(y, 1, 1)
                for y in req_years
            )
        ]
        if not matching:
            if max(req_years) >= today.year:
                past_spans = [
                    (d, sp)
                    for d, sp in spans
                    if sp is not None and sp[0].year <= today.year
                ]
                if past_spans:
                    max_end = max(sp[1] for _, sp in past_spans)
                    return _refine_definitive_winners(
                        [d for d, sp in past_spans if sp[1].year == max_end.year]
                    )
            return set()
        if today.year in req_years and len(req_years) == 1:
            active_in_req = [
                d
                for d, sp in matching
                if sp[0] <= today <= sp[1]
            ]
            if active_in_req:
                return _refine_definitive_winners(active_in_req)
        return _refine_definitive_winners([d for d, _ in matching])

    base_docs = [d for d in docs if not is_auxiliary_concepts_table(d)]
    aux_docs = [d for d in docs if is_auxiliary_concepts_table(d)]
    if base_docs and aux_docs:
        base_sel = _select_group(base_docs)
        if not explicit_years and base_sel:
            max_base_yr = max(
                (extract_chunk_year(d) for d in base_docs if d.chunk_id in base_sel),
                default=today.year,
            )
            max_allowed_aux_yr = max(today.year, max_base_yr)
            aux_docs = [
                d
                for d in aux_docs
                if extract_chunk_year(d) == 0 or extract_chunk_year(d) <= max_allowed_aux_yr
            ]
        return base_sel | (_select_group(aux_docs) if aux_docs else set())
    return _select_group(docs)


def extract_aleh_area_pattern(role_context: Optional[str]) -> Optional[re.Pattern]:
    """Extrae un patrón regex general para el Área Funcional oficial del VI ALEH (1ª a 6ª) si consta en role_context."""
    if not role_context:
        return None
    area_map = {
        "1": r"1\.?[ªa]?|primera",
        "primera": r"1\.?[ªa]?|primera",
        "2": r"2\.?[ªa]?|segunda",
        "segunda": r"2\.?[ªa]?|segunda",
        "3": r"3\.?[ªa]?|tercera",
        "tercera": r"3\.?[ªa]?|tercera",
        "4": r"4\.?[ªa]?|cuarta",
        "cuarta": r"4\.?[ªa]?|cuarta",
        "5": r"5\.?[ªa]?|quinta",
        "quinta": r"5\.?[ªa]?|quinta",
        "6": r"6\.?[ªa]?|sexta",
        "sexta": r"6\.?[ªa]?|sexta",
    }
    m = re.search(
        r"(?i)(?:[áa]rea\s+funcional\s+|(?:\b|^))([1-6])(?:\.?[ªa]|\b)|(?:\b)(primera|segunda|tercera|cuarta|quinta|sexta)(?:\b)",
        role_context,
    )
    if not m:
        return None
    key = (m.group(1) or m.group(2) or "").lower()
    if key not in area_map:
        return None
    return re.compile(rf"(?i)(?:[áa]rea\s+funcional|A\.?F\.?)\s+(?:{area_map[key]})\b")


def doc_matches_area(doc: RetrievedDocument, area_pattern: Optional[re.Pattern]) -> bool:
    """Comprueba si el encabezado o referencia propia del chunk pertenece al Área Funcional buscada."""
    if not area_pattern:
        return False
    body_head = doc.text.split("\n\n", 1)[-1][:250]
    surface = f"{doc.articulo} | {body_head}"
    return bool(area_pattern.search(surface))


def build_search_query(query: str, role_context: Optional[str]) -> str:
    """Combina la consulta técnica con el contexto del oficio/categoría si aún no figura en ella."""
    return (
        f"{query} ({role_context})"
        if role_context and role_context.lower() not in query.lower()
        else query
    )


def is_remuneration_query(query: str) -> bool:
    """Respaldo multilingüe (ES/CA/GL/EU) cuando `requiere_tablas_salariales` es None."""
    return bool(
        re.search(
            r"(?i)\b(?:sueldos?|salarios?|sous?|salarial(?:s|es)?|soldata\w*|ordainsari\w*|"
            r"tablas?|taul[ae]s?|t[áa]boas?|taula\w*|cobrar|cobro|n[óo]minas?|"
            r"retribuci[óo]n?(?:s|es)?|pag[au]e?s?|extra(?:ordin[àa]ri[ae]s?|ordinarias?)?|"
            r"(?:horas?|hores?)\s+extr\w*|aparteko\s+ordu\w*|nocturn\w*|gau[- ]?lan\w*|"
            r"plus(?:os|es)?|osagarri\w*|finiquit\w*|liquidaci[óo]\w*|indemnizaci[óo]\w*|"
            r"antig[üu]edad|antiguitat|antzinatasun\w*|trien\w*|cuatrien\w*|quinquen\w*|bien\w*|"
            r"manutenci[óo]\w*|diet[ae]s?)\b",
            query,
        )
    )


def clean_intent_query(
    query: str,
    rerank_query: Optional[str] = None,
    role_context: Optional[str] = None,
) -> str:
    """Devuelve la consulta limpia del turno (sin la etiqueta automática de role_context ni el keyword-stuffing)."""
    target = (rerank_query or query or "").strip()
    if role_context:
        target = target.replace(f"({role_context})", "").replace(role_context, "").strip()
    return target


def needs_table_retrieval(
    query: str,
    rerank_query: Optional[str] = None,
    role_context: Optional[str] = None,
) -> bool:
    """Respaldo estructural multilingüe cuando el router LLM no especifica `requiere_tablas_salariales`."""
    clean_target = clean_intent_query(query, rerank_query, role_context)
    if is_remuneration_query(clean_target):
        return True
    return bool(
        re.search(
            r"(?i)\b(?:tablas?|taul[ae]s?|t[áa]boas?|taula\w*|nivell?s?\s+(?:salarial|retributiv)|maila\w*|"
            r"encuadramiento|enquadrament|clasificaci[óo]n?|classificaci[óo]|sailkapen\w*|"
            r"[áa]reas?\s+funcional(?:s|es)?|categor[íi][ae]s?\s+(?:d['’]?\s*(?:e\s+)?(?:los\s+)?)?(?:establecimientos|establiments)|kategoria\w*)\b",
            clean_target,
        )
    )


def score_table_candidate(
    doc: RetrievedDocument,
    *,
    slot_kind: str = "salary_matrix",
    base_score: Optional[float] = None,
    preferred_euro_ids: Optional[set[str]] = None,
    stale_euro_ids: Optional[set[str]] = None,
    target_subsector: Optional[str] = None,
    target_tier: Optional[tuple[str, int]] = None,
    area_pattern: Optional[re.Pattern[str]] = None,
    role_stems: Optional[list[str]] = None,
    aux_match_count: int = 0,
    has_explicit_level_scale: bool = False,
    is_estab_cls: bool = False,
    include_seniority_tables: bool = False,
) -> float:
    """Puntuación aditiva continua única para alinear tablas/anexos por vigencia, tipo, subsector, área y puesto."""
    score = float(
        base_score
        if base_score is not None
        else (doc.rerank_score if doc.rerank_score is not None else (doc.score or 0.0))
    )

    if stale_euro_ids and doc.chunk_id in stale_euro_ids:
        score -= 120.0
    if preferred_euro_ids and slot_kind != "classification":
        score += 40.0 if doc.chunk_id in preferred_euro_ids else -80.0

    is_mon = is_monetary_table(doc)
    is_aux = is_auxiliary_concepts_table(doc)
    if slot_kind == "salary_matrix":
        if doc.tipo_contenido == "tabla_salarial" and is_mon and not is_aux:
            score += 20.0
        elif doc.tipo_contenido == "tabla_salarial" and is_mon:
            score += 2.0
        else:
            score -= 50.0
    elif slot_kind == "classification":
        if is_classification_level_table(doc, include_seniority_tables):
            score += 20.0
        if has_explicit_level_scale:
            score += 8.0
        if is_estab_cls:
            score += 4.0
    elif slot_kind in ("auxiliary_concepts", "hours_extra", "extra_pay"):
        if doc.tipo_contenido == "tabla_salarial" and is_mon:
            score += 18.0 if is_aux else 8.0
        else:
            score -= 50.0
        if slot_kind == "auxiliary_concepts":
            score += 10.0 * float(aux_match_count)

    if target_subsector:
        if doc_matches_establishment_subsector(doc, target_subsector):
            score += 16.0
        elif any(
            doc_matches_establishment_subsector(doc, other)
            for other in DOC_SUBSECTOR_INCLUDE
            if other != target_subsector
        ):
            score -= 8.0

    if target_tier is not None:
        if doc_matches_establishment_tier(doc, target_tier[0], target_tier[1]):
            score += 12.0
        elif doc_declares_conflicting_establishment_tier(doc, target_tier[0], target_tier[1]):
            score -= 10.0

    if area_pattern is not None:
        if doc_matches_area(doc, area_pattern):
            score += 14.0
        elif area_pattern.search(doc.text or ""):
            score += 9.0

    if role_stems:
        if matches_primary_role_stem(doc, role_stems):
            score += 10.0
        elif matches_role_stem(doc, role_stems):
            score += 5.0

    return score


def _fold_iberian(word: str) -> str:
    """Normaliza fonología ibero-romance (ES/CA/GL) antes de eliminar desinencias vocálicas."""
    s = word.lower().replace("ç", "z").replace("ñ", "n")
    s = unicodedata.normalize("NFKD", s)
    w = "".join(c for c in s if not unicodedata.combining(c))
    w = re.sub(r"n[yh]", "n", w)
    w = w.replace("v", "b")
    w = re.sub(r"^(?:x|j)", "j", w)
    w = re.sub(r"(?<=[aeiou])(?:y|x|j|g(?=[ei]))", "j", w)
    w = re.sub(r"(?<=[rn])(?:j|x|g(?=[ei]))", "j", w)
    if len(w) >= 5:
        w = re.sub(r"(?:es|os|as|o|a|e|s)$", "", w)
    w = w.replace("mbr", "mar").replace("rr", "r").replace("ll", "l")
    w = re.sub(r"ie|ei", "e", w)
    w = re.sub(r"iu$", "ib", w)
    w = re.sub(r"t$", "d", w)
    return w


def _consonant_skeleton(folded: str) -> str:
    """Extrae el esqueleto consonántico de una raíz fonéticamente plegada."""
    return re.sub(r"[aeiou]+", "", folded)


def token_matches_iberian_stem(surface_token: str, stem: str) -> bool:
    """Determina coincidencia cognada ES/CA/GL entre un token de texto y una raíz sin diccionarios."""
    low_tok = surface_token.lower()
    low_stem = stem.lower()
    if low_tok.startswith(low_stem):
        return True
    ft, fs = _fold_iberian(low_tok), _fold_iberian(low_stem)
    if not ft or not fs:
        return False
    if ft.startswith(fs) and (len(ft) - len(fs)) <= 3:
        return True
    kt, ks = _consonant_skeleton(ft), _consonant_skeleton(fs)
    if len(ks) >= 3 and kt == ks and abs(len(ft) - len(fs)) <= 3:
        return True
    return (
        len(ft) >= 5
        and len(fs) >= 5
        and ft[0] == fs[0]
        and len(kt) >= 2
        and len(ks) >= 2
        and kt[-2:] == ks[-2:]
        and abs(len(kt) - len(ks)) <= 1
        and SequenceMatcher(None, ft, fs).ratio() >= 0.74
    )


def build_role_stems(role_context: Optional[str]) -> list[str]:
    """Extrae raíces léxicas morfológicas (eliminando solo sufijo de género/número) del puesto detectado."""
    raw_role = role_context.split("|")[0].strip().lower() if role_context else ""
    cleaned_role = re.sub(r"\([^)]*\)", " ", raw_role).strip() or raw_role
    stems: list[str] = []
    for w in re.findall(r"[a-záéíóúüñ]{4,}", cleaned_role):
        stem = re.sub(r"[oa]s?$", "", w)
        stems.append(stem if len(stem) >= 4 else w)
    return stems


def line_matches_all_stems(surface: str, role_stems: list[str]) -> bool:
    """Comprueba si cada raíz léxica aparece literal o como cognado ibero-romance en la cadena."""
    low_surface = surface.lower()
    tokens = re.findall(r"[a-záéíóúàèìòùüñç]{3,}", low_surface)
    return all(
        (stem in low_surface) or any(token_matches_iberian_stem(tok, stem) for tok in tokens)
        for stem in role_stems
    )


def matches_role_stem(doc: RetrievedDocument, role_stems: list[str]) -> bool:
    """Comprueba si todas las raíces léxicas del oficio coexisten en una misma línea del fragmento."""
    if not role_stems:
        return False
    return any(
        line_matches_all_stems(line, role_stems)
        for line in doc.text.lower().splitlines()
    )


def resolve_role_stems_for_docs(
    role_context: Optional[str],
    docs: list[RetrievedDocument],
) -> list[str]:
    """Devuelve raíces del oficio detectado, con respaldo automático al término ALEH si el coloquial no aparece en las tablas."""
    primary = build_role_stems(role_context)
    if not role_context or "|" not in role_context:
        return primary
    if primary and any(matches_role_stem(d, primary) for d in docs):
        return primary
    aleh_seg = role_context.split("|")[1].strip()
    aleh_head = re.split(r"[/,\-\(]", aleh_seg, maxsplit=1)[0].strip()
    aleh_stems = build_role_stems(aleh_head) if aleh_head else []
    if aleh_stems and any(matches_role_stem(d, aleh_stems) for d in docs):
        return aleh_stems
    return primary or aleh_stems


def matches_primary_role_stem(doc: RetrievedDocument, role_stems: list[str]) -> bool:
    """Comprueba coincidencia del puesto principal evitando falsos positivos en filas subordinadas o de pisos."""
    if not role_stems:
        return False
    allow_subordinate = any(
        s.startswith(_SUBORDINATE_STEMS) for s in role_stems
    )
    asks_pisos = any(s.startswith("pis") for s in role_stems)
    for raw_line in doc.text.lower().splitlines():
        if not line_matches_all_stems(raw_line, role_stems):
            continue
        cells = (
            [c.strip() for c in raw_line.strip("|").split("|")]
            if "|" in raw_line
            else [raw_line]
        )
        matching_cells = [
            c for c in cells if line_matches_all_stems(c, role_stems)
        ]
        targets = matching_cells or [raw_line]
        for target in targets:
            sub_items = [
                p.strip()
                for p in re.split(r"[,;]", target)
                if p.strip() and line_matches_all_stems(p, role_stems)
            ] or [target]
            for item in sub_items:
                if not allow_subordinate and _SUBORDINATE_ROLE_RE.search(item):
                    continue
                if not asks_pisos and re.search(r"(?i)\bde\s+pisos?\b", item):
                    continue
                return True
    return False


def extract_query_agreement_subsector(
    clean_query: str,
    role_context: Optional[str] = None,
) -> Optional[str]:
    """Resuelve el convenio subsectorial aplicable cuando una provincia divide Alojamiento y Restauración."""
    surface = (clean_query or "").strip()
    has_aloj = bool(_AGREEMENT_ALOJAMIENTO_EST_RE.search(surface))
    has_rest = bool(_AGREEMENT_RESTAURACION_EST_RE.search(surface))
    if has_aloj and not has_rest:
        return "alojamiento"
    if has_rest and not has_aloj:
        return "restauracion"
    if has_aloj and has_rest:
        return None
    role_surface = f"{surface} {role_context or ''}".strip()
    has_aloj_role = bool(_AGREEMENT_ALOJAMIENTO_ROLE_RE.search(role_surface))
    has_rest_role = bool(_AGREEMENT_RESTAURACION_ROLE_RE.search(role_surface))
    if has_aloj_role and not has_rest_role:
        return "alojamiento"
    if has_rest_role and not has_aloj_role:
        return "restauracion"
    return None


def extract_query_establishment_subsector(clean_query: str) -> Optional[str]:
    """Detecta el subsector de establecimiento en la consulta limpia (sin role_context)."""
    for subsector, pat in QUERY_SUBSECTOR_PATTERNS:
        if pat.search(clean_query):
            return subsector
    return None


def doc_matches_establishment_subsector(
    doc: RetrievedDocument,
    subsector: Optional[str],
) -> bool:
    """Comprueba si una tabla salarial corresponde al subsector del establecimiento consultado."""
    if not subsector or subsector not in DOC_SUBSECTOR_INCLUDE:
        return False
    header_cols = ""
    for ln in doc.text.splitlines():
        s = ln.strip()
        if s.startswith("|") and s.endswith("|"):
            parts = [p.strip() for p in s.strip("|").split("|")]
            header_cols = " | ".join(parts[1:]) if len(parts) > 1 else s
            break
    body_after_norm = doc.text.split("\n\n", 1)[-1]
    pre_table_intro = body_after_norm.split("\n|", 1)[0]
    intro_lines = [
        ln.strip()
        for ln in (
            doc.text.splitlines()
            if "|" in body_after_norm
            else []
        )
        if ln.strip().startswith(("##", "###"))
        or re.match(r"(?i)^(?:[IVXLCDM]{1,5}\s*[.\-–—]+|\d+\s*[.\-–—)])\s+", ln.strip())
    ]
    surface = f"{doc.titulo_o_capitulo} | {doc.articulo} | {header_cols}".lower()
    if not DOC_SUBSECTOR_INCLUDE[subsector].search(surface):
        extra_parts: list[str] = list(intro_lines)
        if re.search(
            r"(?i)\b(?:aplicaci[óo]n\s+(?:exclusiva\s+)?(?:a|para)\s+(?:las?\s+)?empresas|empresas?\s+hoteler[oa]s?|establecimientos?\s+(?:de\s+)?hospedaje|subsector\s+(?:de\s+)?alojamiento)\b",
            pre_table_intro[:350],
        ):
            extra_parts.append(pre_table_intro[:350])
        if extra_parts:
            surface = f"{surface} | {' | '.join(extra_parts)}".lower()
    if not DOC_SUBSECTOR_INCLUDE[subsector].search(surface):
        return False
    if subsector == "restauracion":
        base_surface = f"{doc.titulo_o_capitulo} | {doc.articulo} | {header_cols}".lower()
        has_rest_intro = any(re.search(r"(?i)\b(?:restaurantes?|cafeter[íi]as?|bares?|tenedores?)\b", ln) for ln in intro_lines)
        if _DOC_RESTAURACION_EXCLUDE_RE.search(base_surface):
            return False
        if _DOC_RESTAURACION_EXCLUDE_RE.search(surface) and not has_rest_intro:
            return False
        if _DOC_RESTAURACION_SECONDARY_EXCLUDE_RE.search(surface) and not re.search(
            r"(?i)\b(?:restaurantes?|tenedores?)\b",
            surface,
        ):
            return False
    return True


def extract_query_establishment_tier(clean_query: str) -> Optional[tuple[str, int]]:
    """Detecta la categoría numérica del establecimiento en la consulta (ej. '4 estrellas', '2 tenedores')."""
    m_fork = re.search(r"(?i)\b([1-5])\s+tenedores?\b", clean_query or "")
    if m_fork:
        return ("tenedores", int(m_fork.group(1)))
    m_star = re.search(r"(?i)\b([1-5])\s*(?:\*(?!\w)|\s+estrellas?\b)", clean_query or "")
    if m_star:
        return ("estrellas", int(m_star.group(1)))
    return None


def doc_establishment_tier_clauses(
    doc: RetrievedDocument,
    tier_kind: Optional[str],
) -> list[set[int]]:
    """Extrae los conjuntos de estrellas/tenedores declarados en cabeceras de tabla."""
    if not tier_kind:
        return []
    heading_lines = [
        ln.strip()
        for ln in doc.text.splitlines()
        if ln.strip().startswith(("##", "###"))
        or re.match(r"(?i)^(?:[IVXLCDM]{1,5}\s*[.\-–—]+|\d+\s*[.\-–—)])\s+", ln.strip())
    ]
    surface = " | ".join([doc.titulo_o_capitulo or "", doc.articulo or "", *heading_lines]).lower()
    word_num_map = {"un": 1, "una": 1, "uno": 1, "dos": 2, "tres": 3, "cuatro": 4, "cinco": 5}
    clause_re = re.compile(
        r"(?i)\b((?:[1-5]|un[oa]?|dos|tres|cuatro|cinco)(?:\s*(?:,|y|o|a|[-–—/])\s*(?:[1-5]|un[oa]?|dos|tres|cuatro|cinco))*)\s*(?:\*\s*)?(estrellas?|tenedores?)\b"
    )
    matched_kind_clauses: list[set[int]] = []
    for nums_raw, unit_raw in clause_re.findall(surface):
        unit = "estrellas" if unit_raw.lower().startswith("estrell") else "tenedores"
        if unit != tier_kind:
            continue
        nums = {
            int(tok) if tok.isdigit() else word_num_map[tok.lower()]
            for tok in re.findall(r"(?i)\b(?:[1-5]|un[oa]?|dos|tres|cuatro|cinco)\b", nums_raw)
        }
        if nums and len(nums) == 2 and re.search(r"\b[1-5]\s*(?:[-–—]|a)\s*[1-5]\b", nums_raw):
            nums = set(range(min(nums), max(nums) + 1))
        if nums:
            matched_kind_clauses.append(nums)
    return matched_kind_clauses


def doc_matches_establishment_tier(
    doc: RetrievedDocument,
    tier_kind: Optional[str],
    tier_num: Optional[int],
) -> bool:
    """Comprueba si los encabezados de una tabla salarial contemplan la categoría (estrellas/tenedores) consultada."""
    if not tier_kind or tier_num is None:
        return False
    matched_kind_clauses = doc_establishment_tier_clauses(doc, tier_kind)
    if not matched_kind_clauses:
        return False
    return any(tier_num in nums for nums in matched_kind_clauses)


def doc_declares_conflicting_establishment_tier(
    doc: RetrievedDocument,
    tier_kind: Optional[str],
    tier_num: Optional[int],
) -> bool:
    """True si la tabla declara explícitamente estrellas/tenedores del mismo tipo pero no incluye tier_num."""
    if not tier_kind or tier_num is None:
        return False
    matched_kind_clauses = doc_establishment_tier_clauses(doc, tier_kind)
    return bool(matched_kind_clauses) and not any(tier_num in nums for nums in matched_kind_clauses)
