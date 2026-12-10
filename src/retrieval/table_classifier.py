"""Clasificadores puros de CPU para tablas salariales, vigencia temporal, áreas ALEH, puestos y subsectores."""

from __future__ import annotations

from datetime import date
import re
from typing import Optional

from src.retrieval.schemas import RetrievedDocument

SPANISH_MONTHS: dict[str, int] = {
    "ene": 1, "enero": 1, "xaneiro": 1,
    "feb": 2, "febrero": 2, "febreiro": 2,
    "mar": 3, "marzo": 3,
    "abr": 4, "abril": 4,
    "may": 5, "mayo": 5, "maio": 5,
    "jun": 6, "junio": 6, "xuño": 6, "xuno": 6,
    "jul": 7, "julio": 7, "xullo": 7,
    "ago": 8, "agosto": 8,
    "sep": 9, "sept": 9, "septiembre": 9, "setiembre": 9, "setembro": 9,
    "oct": 10, "octubre": 10, "outubro": 10,
    "nov": 11, "noviembre": 11, "novembro": 11,
    "dic": 12, "diciembre": 12, "decembro": 12,
}

COOFFICIAL_STEM_EQUIVALENTS: dict[str, tuple[str, ...]] = {
    "cociner": ("cociner", "cociñeir", "cuiner"),
    "cociñeir": ("cociñeir", "cociner", "cuiner"),
    "cuiner": ("cuiner", "cociner", "cociñeir"),
    "cocin": ("cocin", "cociñ", "cuin"),
    "cociñ": ("cociñ", "cocin", "cuin"),
    "camarer": ("camarer", "camareir", "cambrer"),
    "camareir": ("camareir", "camarer", "cambrer"),
    "cambrer": ("cambrer", "camarer", "camareir"),
    "ayudant": ("ayudant", "axudant", "ajudant"),
    "axudant": ("axudant", "ayudant", "ajudant"),
    "ajudant": ("ajudant", "ayudant", "axudant"),
    "jef": ("jef", "xef"),
    "xef": ("xef", "jef"),
    "conserj": ("conserj", "conserx", "conserg"),
    "conserx": ("conserx", "conserj", "conserg"),
    "reposter": ("reposter", "reposteir"),
    "reposteir": ("reposteir", "reposter"),
    "limpiez": ("limpiez", "limpez", "netej"),
    "limpez": ("limpez", "limpiez", "netej"),
    "mantenimient": ("mantenimient", "mantement", "manteniment"),
    "mantement": ("mantement", "mantenimient", "manteniment"),
    "encargad": ("encargad", "encarregat"),
}

_SUBORDINATE_ROLE_RE = re.compile(
    r"(?i)\b(?:ayudante(?:/a)?|axudante(?:/a)?|ajudant|auxiliar|aprendiz|segundo|segunda|2\.?[ºª]|subgobernante|subgob\.?/a|subdirector|sub)\b"
)
_SUBORDINATE_STEMS = ("ayudant", "axudant", "ajudant", "auxiliar", "aprendiz", "segund", "pinch")

QUERY_SUBSECTOR_PATTERNS: tuple[tuple[str, re.Pattern[str]], ...] = (
    (
        "hospedaje",
        re.compile(
            r"(?i)\b(?:hotel(?:es)?|hostal(?:es)?|pensi[óo]n(?:es)?|parador(?:es)?|balneario|hospedaje|alojamiento)\b"
        ),
    ),
    (
        "apartamentos",
        re.compile(
            r"(?i)\b(?:apartamento(?:s)?|aparthotel|camping(?:s)?|vivienda(?:s)?\s+(?:vacacional(?:es)?|(?:de\s+(?:alquiler|uso)\s+)?tur[íi]stic[ao]s?)|vivendas?\s+de\s+aluguer\s+tur[íi]stico)\b"
        ),
    ),
    (
        "colectividades",
        re.compile(
            r"(?i)\b(?:catering|colectividades|comedor(?:es)?\s+(?:escolar(?:es)?|hospital|empresa)|club(?:es)?\s+privado|cafeter[íi]a\s+(?:de\s+(?:un\s+)?)?hospital|cafeter[íi]a\s+hospitalaria)\b"
        ),
    ),
    (
        "lujo_ocio_especial",
        re.compile(
            r"(?i)\b(?:casino(?:s)?|campo(?:s)?\s+de\s+golf|sal[óo]n(?:es)?\s+de\s+juegos?|bingo|sala(?:s)?\s+de\s+fiestas?|lujo|5\s+tenedores|barra\s+americana)\b"
        ),
    ),
    (
        "restauracion",
        re.compile(
            r"(?i)\b(?:restaurante(?:s)?|bar(?:es)?|cafeter[íi]a(?:s)?|taberna|tasca|mes[óo]n|chiringuito|pizzer[íi]a|hamburgueser[íi]a|helader[íi]a|churrer[íi]a|pub|discoteca|ocio\s+nocturno|restauraci[óo]n)\b"
        ),
    ),
)

DOC_SUBSECTOR_INCLUDE: dict[str, re.Pattern[str]] = {
    "hospedaje": re.compile(
        r"\b(?:hote(?:is|l(?:es|er[oa]s)?)|hosta(?:is|l(?:es)?)|pensi[óo]n(?:es|s)?|pousadas?|hospedaje|alojamiento|h\s*[1-5]\*|[1-5]\s+estrellas?)\b"
    ),
    "apartamentos": re.compile(
        r"\b(?:apartamento(?:s)?|aptos?|camping(?:s)?|vivienda\s+vacacional|hoteis\s+apartamentos)\b"
    ),
    "colectividades": re.compile(
        r"\b(?:colectividades|catering|club(?:es)?\s+privado)\b"
    ),
    "lujo_ocio_especial": re.compile(
        r"\b(?:campos?\s+(?:de\s+)?golf|casinos?|salas?\s+(?:de\s+)?fiestas?|salas?\s+de\s+festa|barras?\s+americanas?|bares?\s+lujo|lujo)\b"
    ),
    "restauracion": re.compile(
        r"\b(?:restauraci[óo]n(?:\s+y\s+ocio)?|restaurantes?|rtes\b|casas?\s+de\s+comidas|bares?\b|cafet(?:ar[íi]as?|er[íi]as?|\.)?|tabernas?|chiringuitos?|ocio\s+nocturno)\b"
    ),
}

_DOC_RESTAURACION_EXCLUDE_RE = re.compile(
    r"\b(?:campos?\s+(?:de\s+)?golf|casinos?|salas?\s+(?:de\s+)?fiestas?|salas?\s+de\s+festa|barras?\s+americanas?|bares?\s+lujo|hoteles?\s+y\s+pensiones|(?:bares?|tabernas?)\s+que\s+(?:no|non)\s+(?:sirven|serven)\s+comidas|apartamentos)\b"
)
_DOC_RESTAURACION_SECONDARY_EXCLUDE_RE = re.compile(r"\b(?:colectividades|catering)\b")

_AGREEMENT_ALOJAMIENTO_EST_RE = re.compile(
    r"(?i)\b(?:hotel(?:es)?|hostal(?:es)?|pensi[óo]n(?:es)?|parador(?:es)?|balneario|hospedaje|alojamiento(?:s)?|apartahotel(?:es)?|aparthotel(?:es)?|apartamentos?\s+tur[íi]sticos?|campings?|casa\s+rural|agroturismo|albergue(?:s)?)\b"
)
_AGREEMENT_RESTAURACION_EST_RE = re.compile(
    r"(?i)\b(?:restaurante(?:s)?|bar(?:es)?|cafeter[íi]a(?:s)?|taberna(?:s)?|tasca|sidrer[íi]a(?:s)?|asador(?:es)?|mes[óo]n(?:es)?|chiringuito(?:s)?|pizzer[íi]a(?:s)?|hamburgueser[íi]a(?:s)?|helader[íi]a(?:s)?|churrer[íi]a(?:s)?|pub(?:s)?|discoteca(?:s)?|salas?\s+de\s+fiestas?|catering|colectividades|comedor(?:es)?\s+escolares?|restauraci[óo]n|fast\s+food|comida\s+r[áa]pida)\b"
)
_AGREEMENT_ALOJAMIENTO_ROLE_RE = re.compile(
    r"(?i)\b(?:camarer[oa]s?\s+de\s+pisos?|gobernant[ae]s?|botones|conserje(?:s)?\s+de\s+noche|recepcionista(?:s)?)\b"
)
_AGREEMENT_RESTAURACION_ROLE_RE = re.compile(
    r"(?i)\b(?:riders?|repartidor(?:es|as)?(?:\s+de\s+comida)?)\b"
)

# Catálogo único de materias laborales (query_pattern, article_pattern, bm25_terms, include_in_rerank_articles)
LABOR_TOPIC_SPECS: tuple[tuple[str, str, str, str, bool], ...] = (
    (
        "pagas_extra",
        r"(?i)pagas?\s+extra|gratificaci[óo][ns]",
        r"(?i)gratificaci[óo]n(?:es|s)?\s+extraordinarias?|pagas?\s+extra(?:ordinaria)?s?",
        "pagas extraordinarias gratificaciones extraordinarias gratificacións extraordinarias",
        False,
    ),
    (
        "horas_extra",
        r"(?i)horas?\s+extra(?:ordinaria)?s?|divisor\s+anual",
        r"(?i)horas?\s+extra(?:ordinaria)?s?",
        "horas extraordinarias hora extraordinaria horas extras valor hora ordinaria recargo divisor anual",
        True,
    ),
    (
        "nocturnidad",
        r"(?i)nocturn(?:idad(?:e)?)?|(?:jornada|xornada)\s+nocturna|horas?\s+nocturnas|(?:traba[jl]{1,2}os?|complemento|plus)\s+nocturn[oa]s?|\b(?:da|de\s+la)\s+noite\b",
        r"(?i)nocturn(?:idad(?:e)?)?|(?:jornada|xornada)\s+nocturna|horas?\s+nocturnas|(?:traba[jl]{1,2}os?|complemento|plus)\s+nocturn[oa]s?|\b(?:da|de\s+la)\s+noite\b",
        "nocturnidad nocturnidade jornada nocturna xornada nocturna horas nocturnas trabajo nocturno traballo nocturno complemento nocturno recargo",
        True,
    ),
    (
        "vacaciones",
        r"(?i)vacaci[óo]n(?:es|s)",
        r"(?i)vacaci[óo]n(?:es|s)",
        "vacaciones vacacións anuales días naturales periodo disfrute desfrute",
        True,
    ),
    (
        "jornada",
        r"(?i)(?:jornada|xornada)\s+(?:ordinaria|de\s+traba(?:jo|llo)|laboral|anual|semanal|m[áa]xima)|horas?\s+(?:anua(?:les|is)|semanales)",
        r"(?i)^(?!.*(?:fraccionamiento|reducci[óo]n|adaptaci[óo]n|registro|parcial|irregular)).*\b(?:jornada|xornada)\b",
        "jornada de trabajo jornada laboral xornada laboral xornada de traballo jornada máxima anual horas anuales 40 horas semanales",
        True,
    ),
    (
        "tiempo_parcial",
        r"(?i)tiemp[oa]\s+parcial|tempo\s+parcial",
        r"(?i)tiemp[oa]\s+parcial|tempo\s+parcial",
        "",
        True,
    ),
    (
        "descanso_semanal",
        r"(?i)descansos?\s+semanal(?:es)?",
        r"(?i)descansos?\s+semanal(?:es)?",
        "descanso semanal descansos semanales días consecutivos fin de semana libranza",
        True,
    ),
    (
        "ipc",
        r"(?i)\bipc\b|revisi[óo]n\s+salarial|paritaria|paga\s+[úu]nica|plus\s+(?:de\s+)?transporte",
        "",
        "revisión salarial ipc comisión paritaria cláusula garantía paga única plus transporte",
        False,
    ),
    (
        "economato",
        r"(?i)economato",
        r"(?i)economato|cooperativas?\s+de\s+consumo",
        "economato cooperativas de consumo ayuda economato extrasalarial",
        True,
    ),
    (
        "manutencion",
        r"(?i)\bmanutenci[óo]n\b",
        r"(?i)manutenci[óo]n",
        "complemento por manutención manutencion comidas cenas especie alojamiento",
        True,
    ),
    (
        "alojamiento",
        r"(?i)(?:manutenci[óo]n\s+y\s+alojamiento|(?:plus|complemento|suplemento|importe|compensaci[óo]n|por)\s+(?:de\s+|sustitutorio\s+de\s+)?alojamiento)",
        r"(?i)\balojamiento\b",
        "",
        True,
    ),
    (
        "formacion",
        r"(?i)(?:plus|complemento)(?:\s+\w+){0,2}\s+formaci[óo]n",
        r"(?i)formaci[óo]n",
        "plus compensatorio de formación complemento por formación planes de formación",
        True,
    ),
    (
        "ropa_trabajo",
        r"(?i)ropa\s+de\s+trabajo|uniform(?:e|idad)",
        r"(?i)ropa\s+de\s+trabajo|uniform(?:e|idad)",
        "ropa de trabajo uniforme compensación vestuario",
        True,
    ),
    (
        "comision_paritaria",
        r"(?i)comisi[óo]n\s+(?:mixta\s+|mista\s+)?paritaria",
        r"(?i)comisi[óo]n\s+(?:mixta\s+|mista\s+)?paritaria",
        "",
        True,
    ),
    (
        "paga_unica",
        r"(?i)paga\s+[úu]nica",
        r"(?i)paga\s+[úu]nica",
        "",
        True,
    ),
    (
        "plus_transporte",
        r"(?i)plus\s+(?:de\s+)?transporte",
        r"(?i)plus\s+(?:de\s+)?transporte",
        "",
        True,
    ),
    (
        "asuntos_propios",
        r"(?i)asuntos?\s+propios?",
        r"(?i)asuntos?\s+propios?",
        "días por asuntos propios asuntos propios permiso licencia retribuida",
        True,
    ),
    (
        "festivos",
        r"(?i)\b(?:d[íi]as?\s+)?festiv[oa]s?\b|fiestas?\s+abonables|domingos?\s+y\s+festivos?",
        r"(?i)domingos?\s+y\s+festivos?|fiestas?\s+abonables|festivos?",
        "fiestas abonables y no recuperables día festivo trabajado compensación en metálico",
        True,
    ),
    (
        "domingos_festivos",
        r"(?i)\bdomingos?\b|domingos?\s+y\s+festivos?|plus(?:es)?\s+(?:de\s+|salarial\s+de\s+)?(?:domingos?|festivos?|puntualidad|productividad|asistencia)",
        r"(?i)plus\s+(?:de\s+)?compensaci[óo]n|domingos?\s+trabajados?|domingos?\s+y\s+festivos?",
        "plus salarial de domingos plus salarial de festivos plus salarial de productividad asistencia puntualidad domingos y festivos",
        True,
    ),
    (
        "lgtbi",
        r"(?i)\blgtbi\+?\b|rd\s*1026/2024|diversidad\s+sexogen[ée]rica|igualdad\s+y\s+no\s+discriminaci[óo]n",
        r"(?i)\blgtbi\+?\b|rd\s*1026/2024|diversidad\s+sexogen[ée]rica",
        "medidas para la igualdad y no discriminación personas LGTBI protocolo acoso RD 1026/2024",
        True,
    ),
    (
        "bocadillo",
        r"(?i)\bbocadillo\b|pausa\s+(?:en\s+|de\s+)?(?:la\s+)?jornada",
        r"(?i)distribuci[óo]n\s+(?:diaria|de\s+la\s+jornada)|\bbocadillo\b",
        "descanso de bocadillo veinte minutos trabajo efectivo distribución diaria jornada",
        True,
    ),
    (
        "desplazamiento",
        r"(?i)plus\s+(?:de\s+)?(?:desplazamiento|distancia)",
        r"(?i)desplazamiento|distancia",
        "plus de desplazamiento plus de distancia límites urbanos medio de transporte locomoción",
        True,
    ),
    (
        "herramientas",
        r"(?i)(?:desgaste\s+de\s+)?herramientas|[úu]tiles\s+y\s+herramientas",
        r"(?i)herramientas|[úu]tiles\s+y\s+herramientas",
        "desgaste de herramientas utiles y herramientas utensilios particulares cuchillos personal de cocina",
        True,
    ),
    (
        "plus_convenio",
        r"(?i)plus\s+(?:de\s+)?convenio",
        r"(?i)plus\s+(?:de\s+)?convenio",
        "",
        True,
    ),
    (
        "pluses_asistencia",
        r"(?i)plus(?:es)?(?:\s+\w+){0,2}\s+(?:asistencia|puntualidad|productividad|domingos?)",
        r"(?i)domingos?|puntualidad|productividad|asistencia",
        "",
        True,
    ),
    (
        "paga_sector",
        r"(?i)paga\s+(?:del\s+sector|de\s+beneficios|de\s+octubre|de\s+septiembre)",
        r"(?i)paga\s+(?:del\s+sector|de\s+beneficios|de\s+octubre|de\s+septiembre)",
        "",
        True,
    ),
    (
        "locomocion",
        r"(?i)(?:gastos?\s+de\s+|plus\s+(?:de\s+)?)?locomoci[óo]n|kilometraje",
        r"(?i)locomoci[óo]n|kilometraje",
        "",
        True,
    ),
    (
        "antiguedad",
        r"(?i)antig[üu]edad|trienios?|cuatrienios?|quinquenios?|bienios?",
        r"(?i)antig[üu]edad|trienios?|cuatrienios?|quinquenios?|bienios?",
        "",
        True,
    ),
    (
        "extrasalarial",
        r"(?i)plus(?:es)?\s+(?:[úu]nico\s+)?extrasalarial(?:es)?",
        r"(?i)plus(?:\s+[úu]nico)?\s+extrasalarial|percepciones?\s+extrasalariales?",
        "",
        True,
    ),
    (
        "movilidad_sostenible",
        r"(?i)movilidad\s+sostenible|ley\s+9/2025",
        r"(?i)movilidad\s+sostenible",
        "",
        True,
    ),
    (
        "smi",
        r"(?i)\bsmi\b|salario\s+m[íi]nimo\s+interprofesional",
        r"(?i)\bsmi\b|salario\s+m[íi]nimo|garant[íi]a\s+smi",
        "",
        True,
    ),
    (
        "residencia",
        r"(?i)(?:plus|complemento|indemnizaci[óo]n)(?:es)?\s+(?:de\s+|por\s+)?residencia|\bresidencia\b",
        r"(?i)(?:plus|complemento)\s+(?:de\s+|por\s+)?residencia",
        "plus de residencia complemento residencia indemnizacion por residencia cuantia mensual porcentaje salario base",
        True,
    ),
    (
        "vinculacion",
        r"(?i)(?:plus(?:es)?|complemento|premio|compensaci[óo]n)\s+(?:de\s+|por\s+)?vinculaci[óo]n|(?<!\bno\s)\bvinculaci[óo]n(?:\s+(?:a\s+la\s+empresa|en\s+el\s+servicio))?\b",
        r"(?i)(?:plus|complemento|premio|compensaci[óo]n)\s+(?:de\s+|por\s+)?vinculaci[óo]n|(?<!\bno\s)\bvinculaci[óo]n\b",
        "plus de vinculacion premio vinculacion compensacion por vinculacion antiguedad consolidada trienios cuatrienios",
        True,
    ),
    (
        "garantizado",
        r"(?i)(?:complemento|salario)\s+garantizado|garant[íi]a\s+m[íi]nima|\bplus\s+smi\b",
        r"(?i)(?:complemento|salario)\s+garantizado|garant[íi]a\s+m[íi]nima",
        "salario garantizado complemento garantizado garantia minima salario minimo interprofesional smi",
        True,
    ),
    (
        "bolsa_vacaciones",
        r"(?i)bolsa\s+de\s+vacaciones",
        r"(?i)bolsa\s+de\s+vacaciones",
        "bolsa de vacaciones cuantia anual vacaciones retribuidas",
        True,
    ),
    (
        "servicios_extras",
        r"(?i)servicios?\s+extras?(?:ordinarios)?",
        r"(?i)servicios?\s+extras?|servicios?\s+extraordinarios?",
        "servicios extras servicios extraordinarios banquetes comuniones bautizos bodas",
        True,
    ),
    (
        "conceptos_no_salariales",
        r"(?i)conceptos?\s+no\s+salariales?|concepto\s+econ[óo]mico",
        r"(?i)conceptos?\s+no\s+salariales?|concepto\s+econ[óo]mico",
        "conceptos no salariales concepto economico vestuario calzado mantenimiento ropa",
        True,
    ),
)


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
    month_alts = "|".join(sorted(SPANISH_MONTHS.keys(), key=len, reverse=True))
    month_range_re = re.compile(
        rf"(?i)\b(\d{{1,2}})\s*(?:de\s+)?({month_alts})\b(?:\s*(?:de\s+)?(20[2-9]\d|[2-9]\d))?"
        rf"\s*(?:[-–—]|\b(?:al?|hasta(?:\s+el)?)\b)\s*"
        rf"(?:el\s+)?(\d{{1,2}})\s*(?:de\s+)?({month_alts})\b\s+(?:de\s+)?(20[2-9]\d|[2-9]\d)\b"
    )
    num_range_re = re.compile(
        r"(?i)\b(\d{1,2})[/.-](\d{1,2})[/.-](20[2-9]\d|[2-9]\d)\b"
        r"\s*(?:[-–—]|\b(?:al?|hasta(?:\s+el)?)\b)\s*"
        r"(?:el\s+)?(\d{1,2})[/.-](\d{1,2})[/.-](20[2-9]\d|[2-9]\d)\b"
    )

    def _norm_year(raw_y: str) -> int:
        y = int(raw_y)
        return y + 2000 if y < 100 else y

    def _collect_ranges(surface: str) -> list[tuple[date, date]]:
        found: list[tuple[date, date]] = []
        for m in month_range_re.finditer(surface):
            d1, m1_s, y1_s, d2, m2_s, y2_s = m.groups()
            m1 = SPANISH_MONTHS.get(m1_s.lower(), 0)
            m2 = SPANISH_MONTHS.get(m2_s.lower(), 0)
            y2 = _norm_year(y2_s)
            y1 = _norm_year(y1_s) if y1_s else (y2 - 1 if m1 > m2 else y2)
            try:
                dt1, dt2 = date(y1, m1, int(d1)), date(y2, m2, int(d2))
                if dt1 <= dt2:
                    found.append((dt1, dt2))
            except ValueError:
                continue
        for m in num_range_re.finditer(surface):
            d1, m1_s, y1_s, d2, m2_s, y2_s = m.groups()
            try:
                dt1 = date(_norm_year(y1_s), int(m1_s), int(d1))
                dt2 = date(_norm_year(y2_s), int(m2_s), int(d2))
                if dt1 <= dt2:
                    found.append((dt1, dt2))
            except ValueError:
                continue
        return found

    header_surface = f"{doc.titulo_o_capitulo} | {doc.articulo}"
    body = doc.text.split("\n\n", 1)[-1] if "\n\n" in doc.text else doc.text

    ranges = _collect_ranges(header_surface) or _collect_ranges(body)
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


def is_monetary_table(doc: RetrievedDocument) -> bool:
    """Determina si un fragmento contiene importes salariales/económicos (con '€'/'euros' o >=4 importes decimales XX,XX)."""
    if "€" in doc.text or "euros" in doc.text.lower():
        return True
    text_no_hours = re.sub(
        r"\b\d{1,2},\d{2}\s*h(?:oras?|rs?)?(?=\b|\.)",
        "",
        doc.text,
        flags=re.IGNORECASE,
    )
    return len(re.findall(r"\b(?:\d{1,3}(?:\.\s?\d{3})+|\d+),\d{2}\b", text_no_hours)) >= 4


def is_auxiliary_concepts_table(doc: RetrievedDocument) -> bool:
    """Identifica sub-tablas secundarias de pluses/conceptos retributivos o horas extras (sin escala de salario base)."""
    if doc.tipo_contenido != "tabla_salarial":
        return False
    body_text = doc.text.split("\n\n", 1)[-1]
    body_head = body_text[:260]
    table_head_lines = "\n".join(
        ln for ln in body_text.splitlines() if ln.strip().startswith("|")
    )[:600]
    if re.search(
        r"(?i)\b(?:salarios?|sueldos?)\s+base\b|\|\s*(?:total\s+mensual|total\s+anual|salarios?\s+mensuales?)\s*\|",
        f"{doc.articulo} {table_head_lines}",
    ) or re.search(
        r"(?i)(?:^|\n)\s*(?:#{1,4}\s*)?(?:[A-Z]\.\d+\s+)?(?:tabla\s+de\s+salarios?|taules?\s+salarials?)\b",
        body_text,
    ):
        return False
    surface = f"{doc.titulo_o_capitulo} {doc.articulo} {body_head}"
    if re.search(
        r"(?i)\b(?:otros\s+conceptos|otros\s+complementos|outros\s+conceptos|conceptos?\s+econ[óo]micos?(?:\s+(?:no\s+incluidos|adicionales))?|conceptos\s+no\s+salariales|complementos\s+salariales\s+y\s+extrasalariales|pluses\s+salariales\s+y\s+extrasalariales|plus\s+(?:de\s+)?(?:distancia(?:\s+y\s+transporte)?|transporte|desplazamiento|quebranto|peligrosidad|toxicidad|penosidad|turnicidad|asistencia|puntualidad)|plus\s+(?:nocturnitat|festes\s+no\s+recuperables|transport)|serveis\s+extraordinaris|roba\s+de\s+treball|allotjament|tabla\s+de\s+pluses|complemento\s+personal|antiguo\s+nivel|ajuste\s+de\s+niveles|pluses\s+y\s+complementos|horas?\s+extras?\b|tabla\s+(?:de\s+)?nocturnidad|valor\s+del?\s+trienio|valor\s+d[íi]a\s+festivo|servi[cz]i?os?\s+extras?(?:ordinarios)?|d[íi]as?\s+24\s+y\s+31\s+de\s+diciembre|ropa\s+de\s+trabajo|[úu]tiles\s+y\s+herramientas|bolsa\s+de\s+vacaciones|vestuario|manutenci[óo]n?|seguro\s+colectivo|matrimonio|natalidad|nacimiento|nupcialidad|defunci[óo]n|jubilaci[óo]n|invalidez|indemnizaci[óo]n(?:es)?|ayuda\s+(?:escolar|familiar|social)|dietas?|kilometraje|quebranto\s+de\s+moneda|premio\s+de\s+vinculaci[óo]n)\b",
        surface,
    ):
        return True
    if re.match(r"(?i)^(?:art[íi]culo|article)\s+\d+", doc.articulo.strip()):
        has_base_scale = bool(
            re.search(
                r"(?i)\b(?:(?:salarios?|sueldos?)\s+base|grupo\s+(?:[ivx]+|[1-6])|nivell?(?:es|s)?\b|categor[íi]as?\s+profesionales?|cociner[oa]?s?|cuiner[oa]?s?|camarer[oa]?s?|cambrer[oa]?s?|recepcionist[as]?)\b",
                f"{doc.articulo} {body_text}",
            )
        )
        if not has_base_scale:
            return True
    return False


def is_classification_level_table(
    doc: RetrievedDocument,
    include_seniority_tables: bool = False,
) -> bool:
    """Identifica tablas o anexos de encuadramiento/niveles y categorías sin importes monetarios."""
    if doc.capa_normativa != "convenio_provincial":
        return False
    if is_monetary_table(doc):
        return False
    surface = f"{doc.titulo_o_capitulo} {doc.articulo}"
    if not include_seniority_tables and any(
        k in surface.lower() for k in ("antigüedad", "antiguedad", "antiguitat")
    ):
        return False
    if re.search(r"(?i)\b(?:per[íi]odos?\s+de\s+prueba|per[íi]odes?\s+de\s+prova)\b", surface):
        return False
    if doc.tipo_contenido == "tabla_salarial":
        return bool(
            re.search(
                r"(?i)\b(?:anexo|annex|nivell?s?|categor[íi]a|categories|clasificaci[óo]n|classificaci[óo]|grupos?\s+profesionales|grups?\s+professionals|personal\s+de|establecimientos|establiments)\b",
                surface,
            )
        )
    if doc.tipo_contenido == "articulo":
        return bool(
            re.search(
                r"(?i)\b(?:(?:categor[íi]as?|categories|clasificaci[óo]n|classificaci[óo])\s+(?:d['’]?(?:e\s+)?(?:los\s+)?(?:establecimientos|establiments)|del\s+personal)|nivell?s?\s+(?:salarial(?:es|s)?|retributivos?))\b",
                doc.articulo,
            )
        ) and bool(
            re.search(
                r"(?i)\b(?:estrellas?|estrelles|tenedores?|forquilles|categor[íi]a\s+[a-d]|clase\s+[a-d]|tipo\s+[a-d]|grupo\s+[a-d]|nivell?\s+(?:[1-6]|[ivx]+)|camarer|cambrer|cociner|cuiner|secci[óo]n\s+(?:primera|segunda|[1-4][ªº]?)|hoteles?\s+de\s+[1-5])\b",
                doc.text,
            )
        )
    if doc.tipo_contenido == "anexo_o_disposicion":
        body_text = doc.text.split("\n\n", 1)[-1]
        body_head = body_text[:350]
        has_cls_items = "|" in body_text or bool(
            re.search(
                r"(?i)\b(?:cociner|cuiner|camarer|cambrer|recepcionist|ayudante|ajudant|gobernant|estrellas?|estrelles|tenedores?|forquilles|llaves?|claus|campings?|c[àa]mpings?|hostales?|hostals?|pensiones?|pensions?|casas\s+rurales|cases\s+rurals|grupo\s+(?:[ivx]+|primero|segundo|tercero|cuarto|quinto|sexto|[a-d])|nivell?\s+(?:[ivx]+|[1-6])|calificaci[óo]n\s+(?:primera|segunda|tercera|cuarta|quinta|especial))\b",
                body_text,
            )
        )
        if not has_cls_items:
            return False
        return bool(
            re.search(
                r"(?i)\b(?:puestos?\s+de\s+trabajo|ocupaciones\s+y\s+puestos\s+de\s+trabajo|grupos?\s+salarial(?:es)?|nivell?s?\s+(?:salarial(?:es|s)?|retributivos?)|adscripci[óo]n\s+de\s+las\s+categor[íi]as|tablas?\s+de\s+correspondencia|(?:categor[íi]as?|categories|clasificaci[óo]n|classificaci[óo]|descripci[óo]n|grupos?)\s+(?:profesional|del\s+personal|d['’]?(?:e\s+)?(?:los\s+)?(?:establecimientos|establiments)|de\s+(?:las\s+)?empresas)|clasificaci[óo]n\s+del\s+personal\s+por\s+escalas|tablas?\s+de\s+clasificaci[óo]n\s+del\s+personal(?:\s+a\s+efectos\s+retributivos)?|relaci[óo]n\s+de\s+categor[íi]as|categor[íi]as?\s+o\s+niveles\s+del\s+personal|equivalencias?\s+de\s+clasificaci)\b",
                f"{surface} {body_head}",
            )
            or (
                ("anexo" in doc.titulo_o_capitulo.lower() or "annex" in doc.titulo_o_capitulo.lower())
                and re.search(
                    r"(?i)\b(?:GRUPO\s+(?:[IVX]+|PRIMERO|SEGUNDO|TERCERO|CUARTO|QUINTO|SEXTO|S[ÉE]PTIMO|OCTAVO|[A-C]\b)|NIVELL?\s+(?:[IVX]+|[1-6]\.?[º°]?)|CATEGOR[ÍI]A\s+[A-D]\b|CLASIFICACI[ÓO]N\s+(?:PRIMERA|SEGUNDA|TERCERA|CUARTA|QUINTA)|CALIFICACI[ÓO]N\s+(?:PRIMERA|SEGUNDA|TERCERA|CUARTA|QUINTA|ESPECIAL))\b",
                    body_head,
                )
            )
        )
    return False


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
        return _select_group(base_docs) | _select_group(aux_docs)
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
    """Detecta si la consulta involucra retribución, salarios, tablas, pagas extras, pluses o liquidaciones."""
    return bool(
        re.search(
            r"(?i)\b(?:sueldos?|salarios?|salarial(?:es)?|tablas?|cobrar|cobro|n[óo]minas?|retribuci[óo]n(?:es)?|pagas?|horas?\s+extras?|extraordinarias?|nocturnidad|plus(?:es)?|finiquitos?|liquidaci[óo]n|indemnizaci[óo]n|antig[üu]edad|trienios?|manutenci[óo]n|dietas?)\b",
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
    """Determina de forma generalista si la consulta requiere tablas salariales o anexos de encuadramiento/niveles."""
    clean_target = clean_intent_query(query, rerank_query, role_context)
    if is_remuneration_query(clean_target):
        return True
    return bool(
        re.search(
            r"(?i)\b(?:tablas?|nivel(?:es)?\s+(?:salarial|retributivo)|encuadramiento|clasificaci[óo]n\s+en\s+grupos|[áa]reas?\s+funcional(?:es)?|categor[íi]as?\s+del?\s+establecimiento)\b",
            clean_target,
        )
    )


def stem_variants(stem: str) -> tuple[str, ...]:
    """Devuelve variantes morfológicas equivalentes en lenguas cooficiales para una raíz léxica."""
    for pref, variants in COOFFICIAL_STEM_EQUIVALENTS.items():
        if stem.startswith(pref):
            return variants
    return (stem,)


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
    """Comprueba si cada raíz léxica (o su equivalente cooficial) aparece en la cadena."""
    return all(
        any(var in surface for var in stem_variants(stem))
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
