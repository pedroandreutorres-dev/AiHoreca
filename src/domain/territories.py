"""Fuente Única de Verdad territorial para AiHoreca (`src/domain/territories.py`).

Centraliza alias municipales/comarcales/cooficiales, expansiones autonómicas,
etiquetas legibles para UI y utilidades de normalización y colapso territorial,
evitando divergencias entre `chunker.py`, `vector_store.py` y `nodes.py`.
"""

from __future__ import annotations

import json
import logging
from pathlib import Path
import re
from typing import Optional
import unicodedata

from src.config import PROCESSED_DATA_DIR

logger = logging.getLogger(__name__)

ALL_TERRITORIES_SENTINEL = "todas_las_provincias"

_DATA_PATH = Path(__file__).resolve().with_name("territories_data.json")
_RAW_DATA: dict = json.loads(_DATA_PATH.read_text(encoding="utf-8"))

CANONICAL_TERRITORY_MAP: dict[str, str] = dict(_RAW_DATA["canonical_territory_map"])
AUTONOMOUS_COMMUNITY_EXPANSION: dict[str, list[str]] = {
    k: list(v) for k, v in _RAW_DATA["autonomous_community_expansion"].items()
}
CATALUNYA_SIBLING_PROVINCES: frozenset[str] = frozenset(
    p
    for p in AUTONOMOUS_COMMUNITY_EXPANSION.get("catalunya", [])
    if p != "catalunya"
)
OFFICIAL_NORMA_TITLES: dict[str, str] = dict(_RAW_DATA.get("official_norma_titles", {}))
PRETTY_TERRITORY_LABELS: dict[str, str] = dict(_RAW_DATA["pretty_territory_labels"])
PRETTY_TERRITORY_TITLES: dict[str, str] = dict(_RAW_DATA["pretty_territory_titles"])
INSULAR_SUBTERRITORIES: dict[str, str] = dict(_RAW_DATA["insular_subterritories"])


def get_parent_community(territory: str) -> Optional[str]:
    """Devuelve la clave del convenio multiprovincial padre si el territorio es una subprovincia."""
    key = (territory or "").lower().strip()
    if not key:
        return None
    for comm, members in AUTONOMOUS_COMMUNITY_EXPANSION.items():
        if key in members and key != comm:
            return comm
    return None


def get_sibling_provinces(territory: str) -> frozenset[str]:
    """Devuelve las demás subprovincias hermanas dentro del mismo convenio multiprovincial."""
    key = (territory or "").lower().strip()
    if not key:
        return frozenset()
    for comm, members in AUTONOMOUS_COMMUNITY_EXPANSION.items():
        if key in members:
            return frozenset(m for m in members if m != key and m != comm)
    return frozenset()


def get_known_territory_display_names() -> tuple[str, ...]:
    """Devuelve nombres legibles de todos los territorios conocidos para heurísticas agnósticas."""
    names: set[str] = set()
    for mapping in (PRETTY_TERRITORY_LABELS, PRETTY_TERRITORY_TITLES):
        for k, v in mapping.items():
            names.add(k.replace("_", " ").strip())
            names.add(v.strip())
    for comm, members in AUTONOMOUS_COMMUNITY_EXPANSION.items():
        names.add(comm.replace("_", " ").strip())
        for m in members:
            names.add(m.replace("_", " ").strip())
    for val in CANONICAL_TERRITORY_MAP.values():
        names.add(val.replace("_", " ").strip())
    return tuple(sorted((n for n in names if n), key=len, reverse=True))


def normalize_text(text: str) -> str:
    """Elimina tildes y pasa a minúsculas para comparaciones deterministas."""
    nfkd = unicodedata.normalize("NFKD", text.lower())
    return "".join(c for c in nfkd if not unicodedata.combining(c))


def canonicalize_territory(raw_terr: Optional[str]) -> Optional[str]:
    """Normaliza cualquier topónimo o provincia al identificador canónico usado en Qdrant y el router."""
    if not raw_terr:
        return None
    cleaned = normalize_text(raw_terr.replace("_", " ")).strip()
    cleaned = re.sub(r"^(?:provincia\s+de\s+|comunidad\s+de\s+)", "", cleaned).strip()
    if not cleaned or cleaned in ("null", "none", "n/a", "ninguna", "estatal"):
        return None
    if cleaned in CANONICAL_TERRITORY_MAP:
        return CANONICAL_TERRITORY_MAP[cleaned]
    return cleaned.replace(" ", "_")


def canonicalize_territory_strict(raw_terr: str) -> str:
    """Variante no nula para normalización de metadatos durante el chunking."""
    nfkd = unicodedata.normalize("NFKD", raw_terr.lower().replace("_", " "))
    cleaned = "".join(c for c in nfkd if not unicodedata.combining(c)).strip()
    cleaned = re.sub(r"^(?:provincia\s+de\s+|comunidad\s+de\s+)", "", cleaned).strip()
    if cleaned in CANONICAL_TERRITORY_MAP:
        return CANONICAL_TERRITORY_MAP[cleaned]
    return cleaned.replace(" ", "_")


def get_indexed_territories() -> set[str]:
    """Descubre dinámicamente qué provincias/territorios están indexados en el corpus procesado."""
    indexed: set[str] = set()
    cache_path = PROCESSED_DATA_DIR / "boundaries_cache.json"
    if cache_path.exists():
        try:
            data = json.loads(cache_path.read_text(encoding="utf-8"))
            for info in data.values():
                terr = canonicalize_territory(str(info.get("territorio", "")).strip())
                if terr:
                    indexed.add(terr)
                    if terr in AUTONOMOUS_COMMUNITY_EXPANSION:
                        indexed.update(AUTONOMOUS_COMMUNITY_EXPANSION[terr])
        except Exception as exc:
            logger.warning("No se pudo leer boundaries_cache.json: %s", exc)

    if not indexed:
        for md_file in PROCESSED_DATA_DIR.glob("convenio_*.md"):
            stem = normalize_text(md_file.stem.replace("convenio_", "").replace("_texto", ""))
            terr = canonicalize_territory(stem) or stem
            indexed.add(terr)
            if terr in AUTONOMOUS_COMMUNITY_EXPANSION:
                indexed.update(AUTONOMOUS_COMMUNITY_EXPANSION[terr])
    return indexed


def pretty_territory_label(territory_id: str) -> str:
    """Convierte un identificador canónico de territorio (o ámbito múltiple) en etiqueta legible."""
    key = (territory_id or "").lower().strip()
    if not key:
        return ""
    if key == ALL_TERRITORIES_SENTINEL:
        return "todos los convenios indexados"
    if "," in key:
        parts = [p.strip(" _") for p in key.split(",") if p.strip(" _")]
        return format_territory_scope_label(territory_id, parts)
    if key in PRETTY_TERRITORY_LABELS:
        return PRETTY_TERRITORY_LABELS[key]
    return key.replace("_", " ").title()


def canonical_indexed_territories(indexed_territories: set[str]) -> list[str]:
    """Devuelve los identificadores canónicos de convenios indexados deduplicando autonomías multiprovinciales."""
    if not indexed_territories:
        return []
    subprovinces_covered: set[str] = set()
    canonical: list[str] = []
    for comm, provs in AUTONOMOUS_COMMUNITY_EXPANSION.items():
        if comm in indexed_territories:
            canonical.append(comm)
            subprovinces_covered.update(p for p in provs if p != comm)
    for terr in sorted(indexed_territories):
        if terr in AUTONOMOUS_COMMUNITY_EXPANSION or terr in subprovinces_covered:
            continue
        canonical.append(terr)
    return sorted(dict.fromkeys(canonical))


def collapse_multiprovincial_territories(
    provs: list[str],
    indexed_territories: Optional[set[str]] = None,
) -> list[str]:
    """Colapsa convenios autonómicos repetidos con sus subprovincias (o >=2 subprovincias del mismo convenio)."""
    if not provs:
        return []
    result = list(dict.fromkeys(p for p in provs if p))
    for comm, members in AUTONOMOUS_COMMUNITY_EXPANSION.items():
        if indexed_territories is not None and comm not in indexed_territories:
            continue
        subprovs = [m for m in members if m != comm]
        present_subs = [p for p in result if p in subprovs]
        has_comm = comm in result
        if (has_comm and present_subs) or len(present_subs) >= 2:
            collapsed: list[str] = []
            inserted = False
            member_set = set(members)
            for item in result:
                if item in member_set:
                    if not inserted:
                        collapsed.append(comm)
                        inserted = True
                else:
                    collapsed.append(item)
            result = collapsed
    return result


def format_territory_scope_label(
    territorio_norm: Optional[str],
    territorios_list: Optional[list[str]] = None,
    indexed_territories: Optional[set[str]] = None,
) -> str:
    """Formatea de forma compacta un territorio único, un subconjunto o la totalidad de convenios indexados."""
    terrs = [t for t in (territorios_list or []) if t]
    t_norm = (territorio_norm or "").strip().lower()
    canonical_count = len(canonical_indexed_territories(indexed_territories)) if indexed_territories else len(terrs)
    if t_norm == ALL_TERRITORIES_SENTINEL or (
        indexed_territories and terrs and set(canonical_indexed_territories(indexed_territories)).issubset(set(terrs))
    ):
        return (
            f"todos los convenios indexados ({canonical_count} convenios)"
            if canonical_count > 0
            else "todos los convenios indexados"
        )
    if not terrs and t_norm:
        terrs = [p.strip(" _") for p in t_norm.split(",") if p.strip(" _")]
    if not terrs:
        return "Ámbito estatal"
    if len(terrs) == 1:
        return pretty_territory_label(terrs[0])
    if len(terrs) <= 5:
        labels = [pretty_territory_label(t) for t in terrs]
        return ", ".join(labels[:-1]) + f" y {labels[-1]}"
    return f"{len(terrs)} territorios seleccionados"


def format_supported_territories_display(
    indexed_territories: set[str],
) -> tuple[str, list[str]]:
    """Formatea dinámicamente la lista de territorios indexados colapsando autonomías multiprovinciales."""
    subprovinces_covered: set[str] = set()
    entries: list[str] = []

    for comm, provs in AUTONOMOUS_COMMUNITY_EXPANSION.items():
        if comm in indexed_territories:
            subprovs = [p for p in provs if p != comm]
            subprovinces_covered.update(subprovs)
            sub_labels = ", ".join(pretty_territory_label(p) for p in subprovs)
            entries.append(
                f"{pretty_territory_label(comm)} ({sub_labels})"
                if sub_labels
                else pretty_territory_label(comm)
            )

    for terr in sorted(indexed_territories):
        if terr in AUTONOMOUS_COMMUNITY_EXPANSION or terr in subprovinces_covered:
            continue
        label = pretty_territory_label(terr)
        if terr in INSULAR_SUBTERRITORIES:
            label = f"{label} ({INSULAR_SUBTERRITORIES[terr]})"
        entries.append(label)

    if not entries:
        return "ningún convenio autonómico/provincial indexado", []
    entries.sort(key=normalize_text)
    if len(entries) == 1:
        inline = f"**{entries[0]}**"
    else:
        inline = ", ".join(f"**{e}**" for e in entries[:-1]) + f" y **{entries[-1]}**"
    bullets = [f"- **{e}**" for e in entries]
    return inline, bullets
