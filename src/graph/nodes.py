"""Nodos de la máquina de estados agéntica (LangGraph) para AiHoreca con soporte Multi-Sesión.

Implementa:
- Nodo 0 + 1 + 2 (`analyze_and_route_node`): Guardrail de Entrada + Gatekeeper Contextual + Resolución de
  Correferencia Multi-Turno + Traductor ALEH VI en una única llamada estructurada (`Pydantic v2`) sobre
  `gemini-3.1-flash-lite` (con failover multi-modelo), aplicando precedencia temporal estricta
  (`Turno Actual > Slots de Sesión Activa`) para impedir contaminación de estado (*State Poisoning*).
- Nodo Bloqueo (`block_out_of_scope_node`): Cortocircuito de coste 0 tokens para consultas fuera de dominio
  o de provincias aún no indexadas en el MVP.
- Nodo Clarificación (`ask_clarification_node`): Cortocircuito HITL cuando la consulta requiere convenio provincial
  pero ni el turno actual ni los slots de la sesión contienen la provincia.
- Nodo 3 (`parallel_retrieval_node`): Recuperación híbrida paralela en las 3 capas normativas
  (Estatuto de los Trabajadores + VI ALEH + Convenio Colectivo Provincial estratificado) y reranking neuronal
  (`Cohere rerank-multilingual-v3.0`) con selección por cuotas jerárquicas.
- Nodo 4 (`synthesize_response_node`): Síntesis jurídica con jerarquía normativa (`Art. 3.3 ET`).
- Nodo 5 (`audit_output_node`): Auditoría determinista en CPU de citas, territorio y fidelidad numérica con autocorrección (hasta 1 reintento).
"""

from __future__ import annotations

import ast
from concurrent.futures import ThreadPoolExecutor
from datetime import date
import json
import logging
import re
import time
import unicodedata
from typing import Any, Optional, Sequence, Type, TypeVar

from google.genai import types
from pydantic import BaseModel

from src.config import (
    GEMINI_AUDIT_RETRY_MODEL,
    GEMINI_FALLBACK_MODELS,
    GEMINI_LITE_MODEL,
    GEMINI_REASONING_MODEL,
    PROCESSED_DATA_DIR,
    RETRIEVAL_FINAL_TOP_K,
    RETRIEVAL_TOP_K_PER_LAYER,
    get_genai_client,
)
from src.graph.memory import SessionMemoryStore
from src.graph.state import (
    AuditReport,
    BatchComparisonExtractionSchema,
    DerivedCalculation,
    LegalCitation,
    LegalGraphState,
    LegalSynthesisSchema,
    QueryAnalysisSchema,
    RouteDecision,
    SessionContextSlots,
    TerritoryComparisonRow,
)
from src.retrieval.schemas import RetrievedDocument
from src.retrieval.vector_store import AiHorecaVectorStore

logger = logging.getLogger(__name__)

T = TypeVar("T", bound=BaseModel)

# Cooldown en memoria por modelo ante cuotas (429) vs saturación transitoria (503/504) vs modelo inexistente (404)
_MODEL_COOLDOWN_UNTIL: dict[str, float] = {}
_MODEL_QUOTA_COOLDOWN_UNTIL: dict[str, float] = {}
_COOLDOWN_SECONDS = 45.0
_QUOTA_COOLDOWN_SECONDS = 120.0
_NOT_FOUND_COOLDOWN_SECONDS = 86400.0  # 24h para modelos no existentes o retirados de la API
_TRANSIENT_RETRY_BACKOFFS: tuple[float, ...] = (8.0, 15.0, 25.0)

# Atajo determinista de CPU para saludos y despedidas conversacionales aislados (0 tokens, <1ms)
_GREETING_OR_FAREWELL_RE = re.compile(
    r"^[¡¿]*(?:hola(?:\s+qu[eé]\s+tal|\s+buenas(?:\s+tardes|\s+noches)?)?|buenos\s+d[ií]as|buenas\s+(?:tardes|noches)|buenas|qu[eé]\s+tal|saludos|adi[oó]s|hasta\s+luego|hasta\s+pronto|muchas\s+gracias|gracias)\b[!.? ]*$",
    re.IGNORECASE,
)

# Detección determinista de solicitudes de comparativa abierta/global o indiferencia provincial
_GLOBAL_COMPARISON_RE = re.compile(
    r"\b(?:cada|todas?\s+las)\s+provincias?|da\s+igual\s+(?:en\s+qu[eé]\s+)?provincia|en\s+ninguna\s+provincia|de\s+toda\s+espa[nñ]a|comparativa\s+general|ranking\s+de\s+provincias\b",
    re.IGNORECASE,
)

AUTONOMOUS_COMMUNITY_EXPANSION: dict[str, list[str]] = {
    "catalunya": ["barcelona", "girona", "tarragona", "catalunya"],
}

ALL_TERRITORIES_SENTINEL = "todas_las_provincias"
MASSIVE_COMPARISON_BATCH_THRESHOLD = 6
MASSIVE_COMPARISON_BATCH_SIZE = 5

# Normalización canónica de variantes ortográficas/cooficiales de nombres de provincia devueltos por el LLM
_CANONICAL_PROVINCE_MAP: dict[str, str] = {
    "la coruna": "a_coruna",
    "a coruna": "a_coruna",
    "coruna": "a_coruna",
    "santiago": "a_coruna",
    "santiago de compostela": "a_coruna",
    "compostela": "a_coruna",
    "ferrol": "a_coruna",
    "naron": "a_coruna",
    "carballo": "a_coruna",
    "oleiros": "a_coruna",
    "arteixo": "a_coruna",
    "culleredo": "a_coruna",
    "ames": "a_coruna",
    "ribeira": "a_coruna",
    "betanzos": "a_coruna",
    "cambre": "a_coruna",
    "boiro": "a_coruna",
    "noia": "a_coruna",
    "araba": "alava",
    "araba/alava": "alava",
    "araba / alava": "alava",
    "alava/araba": "alava",
    "vitoria": "alava",
    "vitoria-gasteiz": "alava",
    "vitoria gasteiz": "alava",
    "gasteiz": "alava",
    "llodio": "alava",
    "laudio": "alava",
    "amurrio": "alava",
    "alacant": "alicante",
    "roquetas de mar": "almeria",
    "roquetas": "almeria",
    "el ejido": "almeria",
    "ejido": "almeria",
    "nijar": "almeria",
    "vicar": "almeria",
    "adra": "almeria",
    "huercal-overa": "almeria",
    "huercal overa": "almeria",
    "huercal de almeria": "almeria",
    "vera": "almeria",
    "cuevas del almanzora": "almeria",
    "berja": "almeria",
    "garrucha": "almeria",
    "mojacar": "almeria",
    "carboneras": "almeria",
    "albox": "almeria",
    "pulpi": "almeria",
    "olula del rio": "almeria",
    "macael": "almeria",
    "tabernas": "almeria",
    "sorbas": "almeria",
    "finana": "almeria",
    "laujar de andarax": "almeria",
    "alhama de almeria": "almeria",
    "pechina": "almeria",
    "benahadux": "almeria",
    "gador": "almeria",
    "viator": "almeria",
    "almerimar": "almeria",
    "cabo de gata": "almeria",
    "retamar": "almeria",
    "san juan de los terreros": "almeria",
    "velez-rubio": "almeria",
    "velez rubio": "almeria",
    "velez-blanco": "almeria",
    "velez blanco": "almeria",
    "tijola": "almeria",
    "cantoria": "almeria",
    "arboleas": "almeria",
    "turre": "almeria",
    "antas": "almeria",
    "los gallardos": "almeria",
    "seron": "almeria",
    "purchena": "almeria",
    "dalias": "almeria",
    "illes balears": "baleares",
    "islas baleares": "baleares",
    "balears": "baleares",
    "mallorca": "baleares",
    "menorca": "baleares",
    "ibiza": "baleares",
    "eivissa": "baleares",
    "formentera": "baleares",
    "bcn": "barcelona",
    "burgales": "burgos",
    "miranda de ebro": "burgos",
    "aranda de duero": "burgos",
    "briviesca": "burgos",
    "medina de pomar": "burgos",
    "villarcayo": "burgos",
    "valle de mena": "burgos",
    "lerma": "burgos",
    "roa": "burgos",
    "roa de duero": "burgos",
    "salas de los infantes": "burgos",
    "belorado": "burgos",
    "espinosa de los monteros": "burgos",
    "melgar de fernamental": "burgos",
    "atapuerca": "burgos",
    "covarrubias": "burgos",
    "santo domingo de silos": "burgos",
    "frias": "burgos",
    "castrojeriz": "burgos",
    "sasamon": "burgos",
    "pradoluengo": "burgos",
    "quintanar de la sierra": "burgos",
    "villadiego": "burgos",
    "trespaderne": "burgos",
    "pancorbo": "burgos",
    "gumiel de izan": "burgos",
    "penaranda de duero": "burgos",
    "cardenajimeno": "burgos",
    "ibeas de juarros": "burgos",
    "alfoz de quintanaduenas": "burgos",
    "comunidad autonoma de cantabria": "cantabria",
    "santander": "cantabria",
    "torrelavega": "cantabria",
    "castro urdiales": "cantabria",
    "castro-urdiales": "cantabria",
    "camargo": "cantabria",
    "maliano": "cantabria",
    "pielagos": "cantabria",
    "el astillero": "cantabria",
    "astillero": "cantabria",
    "laredo": "cantabria",
    "santona": "cantabria",
    "los corrales de buelna": "cantabria",
    "corrales de buelna": "cantabria",
    "santa cruz de bezana": "cantabria",
    "bezana": "cantabria",
    "reinosa": "cantabria",
    "suances": "cantabria",
    "colindres": "cantabria",
    "cabezon de la sal": "cantabria",
    "santillana del mar": "cantabria",
    "san vicente de la barquera": "cantabria",
    "comillas": "cantabria",
    "potes": "cantabria",
    "noja": "cantabria",
    "isla": "cantabria",
    "arnuero": "cantabria",
    "medio cudeyo": "cantabria",
    "solares": "cantabria",
    "marina de cudeyo": "cantabria",
    "pedrena": "cantabria",
    "somo": "cantabria",
    "ribamontan al mar": "cantabria",
    "ampuero": "cantabria",
    "ramales de la victoria": "cantabria",
    "castello": "castellon",
    "castellon de la plana": "castellon",
    "castello de la plana": "castellon",
    "vila-real": "castellon",
    "vila real": "castellon",
    "villarreal": "castellon",
    "burriana": "castellon",
    "borriana": "castellon",
    "la vall d'uixo": "castellon",
    "la vall duixo": "castellon",
    "vall d'uixo": "castellon",
    "vall duixo": "castellon",
    "vinaros": "castellon",
    "benicarlo": "castellon",
    "almassora": "castellon",
    "almazora": "castellon",
    "onda": "castellon",
    "benicassim": "castellon",
    "benicasim": "castellon",
    "nules": "castellon",
    "l'alcora": "castellon",
    "alcora": "castellon",
    "oropesa del mar": "castellon",
    "orpesa": "castellon",
    "peniscola": "castellon",
    "segorbe": "castellon",
    "alcala de xivert": "castellon",
    "alcala de chisvert": "castellon",
    "alcossebre": "castellon",
    "alcoceber": "castellon",
    "moncofa": "castellon",
    "torreblanca": "castellon",
    "morella": "castellon",
    "borriol": "castellon",
    "betxi": "castellon",
    "vilafames": "castellon",
    "xilxes": "castellon",
    "chilches": "castellon",
    "jerica": "castellon",
    "montanejos": "castellon",
    "sant mateu": "castellon",
    "lucena del cid": "castellon",
    "ciudad real": "ciudad_real",
    "lucena": "cordoba",
    "puente genil": "cordoba",
    "montilla": "cordoba",
    "priego de cordoba": "cordoba",
    "cabra": "cordoba",
    "baena": "cordoba",
    "palma del rio": "cordoba",
    "pozoblanco": "cordoba",
    "aguilar de la frontera": "cordoba",
    "penarroya-pueblonuevo": "cordoba",
    "penarroya pueblonuevo": "cordoba",
    "rute": "cordoba",
    "fernan nunez": "cordoba",
    "fernan-nunez": "cordoba",
    "montoro": "cordoba",
    "villanueva de cordoba": "cordoba",
    "almodovar del rio": "cordoba",
    "la carlota": "cordoba",
    "bujalance": "cordoba",
    "castro del rio": "cordoba",
    "posadas": "cordoba",
    "hornachuelos": "cordoba",
    "hinojosa del duque": "cordoba",
    "nueva carteya": "cordoba",
    "la rambla": "cordoba",
    "espejo": "cordoba",
    "zuheros": "cordoba",
    "iznajar": "cordoba",
    "fuente palmera": "cordoba",
    "el carpio": "cordoba",
    "villa del rio": "cordoba",
    "belmez": "cordoba",
    "espiel": "cordoba",
    "santaella": "cordoba",
    "montemayor": "cordoba",
    "benameji": "cordoba",
    "adamuz": "cordoba",
    "villafranca de cordoba": "cordoba",
    "gerona": "girona",
    "gipuzkoa": "guipuzcoa",
    "donostia": "guipuzcoa",
    "san sebastian": "guipuzcoa",
    "donostia-san sebastian": "guipuzcoa",
    "donostia san sebastian": "guipuzcoa",
    "oscense": "huesca",
    "monzon": "huesca",
    "barbastro": "huesca",
    "fraga": "huesca",
    "jaca": "huesca",
    "sabinanigo": "huesca",
    "binefar": "huesca",
    "sarinena": "huesca",
    "graus": "huesca",
    "ainsa": "huesca",
    "ainsa sobrarbe": "huesca",
    "ainsa-sobrarbe": "huesca",
    "benasque": "huesca",
    "sallent de gallego": "huesca",
    "formigal": "huesca",
    "panticosa": "huesca",
    "candanchu": "huesca",
    "astun": "huesca",
    "cerler": "huesca",
    "torla": "huesca",
    "torla ordesa": "huesca",
    "torla-ordesa": "huesca",
    "broto": "huesca",
    "bielsa": "huesca",
    "boltana": "huesca",
    "tamarite de litera": "huesca",
    "almudevar": "huesca",
    "alcolea de cinca": "huesca",
    "zaidin": "huesca",
    "benabarre": "huesca",
    "biescas": "huesca",
    "canfranc": "huesca",
    "castejon de sos": "huesca",
    "villanua": "huesca",
    "valle de hecho": "huesca",
    "valle de tena": "huesca",
    "valle de benasque": "huesca",
    "alquezar": "huesca",
    "loarre": "huesca",
    "ayerbe": "huesca",
    "tardienta": "huesca",
    "la rioja": "la_rioja",
    "rioja": "la_rioja",
    "logrono": "la_rioja",
    "calahorra": "la_rioja",
    "arnedo": "la_rioja",
    "haro": "la_rioja",
    "alfaro": "la_rioja",
    "najera": "la_rioja",
    "lardero": "la_rioja",
    "villamediana de iregua": "la_rioja",
    "santo domingo de la calzada": "la_rioja",
    "autol": "la_rioja",
    "pradejon": "la_rioja",
    "ezcaray": "la_rioja",
    "fuenmayor": "la_rioja",
    "albelda de iregua": "la_rioja",
    "navarrete": "la_rioja",
    "alberite": "la_rioja",
    "cervera del rio alhama": "la_rioja",
    "rincon de soto": "la_rioja",
    "quel": "la_rioja",
    "cenicero": "la_rioja",
    "briones": "la_rioja",
    "anguiano": "la_rioja",
    "san millan de la cogolla": "la_rioja",
    "rioja alta": "la_rioja",
    "rioja baja": "la_rioja",
    "cameros": "la_rioja",
    "tierra de cameros": "la_rioja",
    "ciudad autonoma de ceuta": "ceuta",
    "benzu": "ceuta",
    "monte hacho": "ceuta",
    "puerto de ceuta": "ceuta",
    "playa de la ribera": "ceuta",
    "playa del chorrillo": "ceuta",
    "ciudad autonoma de melilla": "melilla",
    "melillense": "melilla",
    "melilla la vieja": "melilla",
    "puerto de melilla": "melilla",
    "playa de san lorenzo": "melilla",
    "rostrogordo": "melilla",
    "rostro gordo": "melilla",
    "las palmas": "las_palmas",
    "las palmas de gran canaria": "las_palmas",
    "gran canaria": "las_palmas",
    "lanzarote": "las_palmas",
    "fuerteventura": "las_palmas",
    "lerida": "lleida",
    "monforte de lemos": "lugo",
    "viveiro": "lugo",
    "vilalba": "lugo",
    "foz": "lugo",
    "ribadeo": "lugo",
    "burela": "lugo",
    "chantada": "lugo",
    "guitiriz": "lugo",
    "outeiro de rei": "lugo",
    "castro de rei": "lugo",
    "cospeito": "lugo",
    "o savinao": "lugo",
    "savinao": "lugo",
    "palas de rei": "lugo",
    "mondonedo": "lugo",
    "xove": "lugo",
    "barreiros": "lugo",
    "a fonsagrada": "lugo",
    "fonsagrada": "lugo",
    "becerrea": "lugo",
    "quiroga": "lugo",
    "taboada": "lugo",
    "monterroso": "lugo",
    "rabade": "lugo",
    "guntin": "lugo",
    "portomarin": "lugo",
    "o corgo": "lugo",
    "lancara": "lugo",
    "a pobra do brollon": "lugo",
    "pobra do brollon": "lugo",
    "puebla del brollon": "lugo",
    "pedrafita do cebreiro": "lugo",
    "o cebreiro": "lugo",
    "panton": "lugo",
    "carballedo": "lugo",
    "antas de ulla": "lugo",
    "abadin": "lugo",
    "o valadouro": "lugo",
    "valadouro": "lugo",
    "lourenza": "lugo",
    "trabada": "lugo",
    "a pontenova": "lugo",
    "pontenova": "lugo",
    "meira": "lugo",
    "castroverde": "lugo",
    "baralla": "lugo",
    "as nogais": "lugo",
    "triacastela": "lugo",
    "o incio": "lugo",
    "folgoso do courel": "lugo",
    "o courel": "lugo",
    "courel": "lugo",
    "a marina lucense": "lugo",
    "marina lucense": "lugo",
    "praia das catedrais": "lugo",
    "playa de las catedrales": "lugo",
    "comunidad de madrid": "madrid",
    "principado de asturias": "asturias",
    "oviedo": "asturias",
    "gijon": "asturias",
    "xixon": "asturias",
    "aviles": "asturias",
    "siero": "asturias",
    "pola de siero": "asturias",
    "langreo": "asturias",
    "la felguera": "asturias",
    "sama": "asturias",
    "mieres": "asturias",
    "castrillon": "asturias",
    "piedras blancas": "asturias",
    "san martin del rey aurelio": "asturias",
    "corvera": "asturias",
    "villaviciosa": "asturias",
    "llanes": "asturias",
    "cangas del narcea": "asturias",
    "cangas de onis": "asturias",
    "ribadesella": "asturias",
    "navia": "asturias",
    "luarca": "asturias",
    "valdes": "asturias",
    "grado": "asturias",
    "tineo": "asturias",
    "pravia": "asturias",
    "carreno": "asturias",
    "candas": "asturias",
    "gozon": "asturias",
    "luanco": "asturias",
    "laviana": "asturias",
    "lena": "asturias",
    "aller": "asturias",
    "cudillero": "asturias",
    "region de murcia": "murcia",
    "cartagena": "murcia",
    "lorca": "murcia",
    "molina de segura": "murcia",
    "alcantarilla": "murcia",
    "torre-pacheco": "murcia",
    "torre pacheco": "murcia",
    "aguilas": "murcia",
    "yecla": "murcia",
    "cieza": "murcia",
    "san javier": "murcia",
    "totana": "murcia",
    "mazarron": "murcia",
    "caravaca": "murcia",
    "caravaca de la cruz": "murcia",
    "jumilla": "murcia",
    "san pedro del pinatar": "murcia",
    "las torres de cotillas": "murcia",
    "alhama de murcia": "murcia",
    "la union": "murcia",
    "archena": "murcia",
    "mula": "murcia",
    "fuente alamo": "murcia",
    "santomera": "murcia",
    "los alcazares": "murcia",
    "puerto lumbreras": "murcia",
    "cehegin": "murcia",
    "bullas": "murcia",
    "beniel": "murcia",
    "fortuna": "murcia",
    "calasparra": "murcia",
    "moratalla": "murcia",
    "lorqui": "murcia",
    "abanilla": "murcia",
    "pliego": "murcia",
    "librilla": "murcia",
    "campos del rio": "murcia",
    "alguazas": "murcia",
    "mar menor": "murcia",
    "la manga": "murcia",
    "la manga del mar menor": "murcia",
    "cabo de palos": "murcia",
    "campo de cartagena": "murcia",
    "valle de ricote": "murcia",
    "nafarroa": "navarra",
    "comunidad foral de navarra": "navarra",
    "pamplona": "navarra",
    "iruna": "navarra",
    "tudela": "navarra",
    "baranain": "navarra",
    "valle de egues": "navarra",
    "egues": "navarra",
    "burlada": "navarra",
    "burlata": "navarra",
    "estella": "navarra",
    "estella-lizarra": "navarra",
    "estella lizarra": "navarra",
    "lizarra": "navarra",
    "zizur mayor": "navarra",
    "tafalla": "navarra",
    "ansoain": "navarra",
    "antsoain": "navarra",
    "villava": "navarra",
    "atarrabia": "navarra",
    "berriozar": "navarra",
    "aranguren": "navarra",
    "mutilva": "navarra",
    "noain": "navarra",
    "cintruenigo": "navarra",
    "baztan": "navarra",
    "elizondo": "navarra",
    "corella": "navarra",
    "alsasua": "navarra",
    "altsasu": "navarra",
    "sanguesa": "navarra",
    "olite": "navarra",
    "erriberri": "navarra",
    "lodosa": "navarra",
    "san adrian": "navarra",
    "berrioplano": "navarra",
    "cascante": "navarra",
    "mendavia": "navarra",
    "huarte": "navarra",
    "uharte": "navarra",
    "orense": "ourense",
    "barbadas": "ourense",
    "verin": "ourense",
    "o carballino": "ourense",
    "carballino": "ourense",
    "o barco de valdeorras": "ourense",
    "barco de valdeorras": "ourense",
    "xinzo de limia": "ourense",
    "xinzo": "ourense",
    "o pereiro de aguiar": "ourense",
    "pereiro de aguiar": "ourense",
    "allariz": "ourense",
    "celanova": "ourense",
    "ribadavia": "ourense",
    "san cibrao das vinas": "ourense",
    "viana do bolo": "ourense",
    "maceda": "ourense",
    "a pobra de trives": "ourense",
    "pobra de trives": "ourense",
    "trives": "ourense",
    "a rua de valdeorras": "ourense",
    "rua de valdeorras": "ourense",
    "castro caldelas": "ourense",
    "a gudina": "ourense",
    "gudina": "ourense",
    "manzaneda": "ourense",
    "cabeza de manzaneda": "ourense",
    "lobios": "ourense",
    "bande": "ourense",
    "leiro": "ourense",
    "entrimo": "ourense",
    "monterrei": "ourense",
    "maside": "ourense",
    "parada de sil": "ourense",
    "nogueira de ramuin": "ourense",
    "toen": "ourense",
    "taboadela": "ourense",
    "boboras": "ourense",
    "vigo": "pontevedra",
    "vilagarcia": "pontevedra",
    "vilagarcia de arousa": "pontevedra",
    "villagarcia": "pontevedra",
    "redondela": "pontevedra",
    "cangas": "pontevedra",
    "marin": "pontevedra",
    "ponteareas": "pontevedra",
    "a estrada": "pontevedra",
    "lalin": "pontevedra",
    "o porrino": "pontevedra",
    "porrino": "pontevedra",
    "sanxenxo": "pontevedra",
    "o grove": "pontevedra",
    "baiona": "pontevedra",
    "nigran": "pontevedra",
    "tui": "pontevedra",
    "cambados": "pontevedra",
    "poio": "pontevedra",
    "moana": "pontevedra",
    "bueu": "pontevedra",
    "caldas de reis": "pontevedra",
    "mos": "pontevedra",
    "gondomar": "pontevedra",
    "vilanova de arousa": "pontevedra",
    "a guarda": "pontevedra",
    "tomino": "pontevedra",
    "salmantino": "salamanca",
    "charro": "salamanca",
    "santa marta de tormes": "salamanca",
    "bejar": "salamanca",
    "ciudad rodrigo": "salamanca",
    "villamayor": "salamanca",
    "carbajosa de la sagrada": "salamanca",
    "penaranda de bracamonte": "salamanca",
    "guijuelo": "salamanca",
    "alba de tormes": "salamanca",
    "vitigudino": "salamanca",
    "ledesma": "salamanca",
    "la alberca": "salamanca",
    "candelario": "salamanca",
    "mogarraz": "salamanca",
    "tamames": "salamanca",
    "lumbrales": "salamanca",
    "macotera": "salamanca",
    "cantalapiedra": "salamanca",
    "villoria": "salamanca",
    "cabrerizos": "salamanca",
    "doninos de salamanca": "salamanca",
    "aldeadavila de la ribera": "salamanca",
    "sotoserrano": "salamanca",
    "sequeros": "salamanca",
    "villares de la reina": "salamanca",
    "pelabravo": "salamanca",
    "terradillos": "salamanca",
    "monterrubio de la armuna": "salamanca",
    "santa cruz de tenerife": "santa_cruz_tenerife",
    "tenerife": "santa_cruz_tenerife",
    "la palma": "santa_cruz_tenerife",
    "la gomera": "santa_cruz_tenerife",
    "el hierro": "santa_cruz_tenerife",
    "turolense": "teruel",
    "alcaniz": "teruel",
    "andorra teruel": "teruel",
    "calamocha": "teruel",
    "calanda": "teruel",
    "utrillas": "teruel",
    "cella": "teruel",
    "monreal del campo": "teruel",
    "alcorisa": "teruel",
    "valderrobres": "teruel",
    "mora de rubielos": "teruel",
    "rubielos de mora": "teruel",
    "albarracin": "teruel",
    "hijar": "teruel",
    "montalban": "teruel",
    "albalate del arzobispo": "teruel",
    "sarrion": "teruel",
    "calaceite": "teruel",
    "cantavieja": "teruel",
    "mas de las matas": "teruel",
    "valdelinares": "teruel",
    "javalambre": "teruel",
    "bronchales": "teruel",
    "arino": "teruel",
    "mosqueruela": "teruel",
    "camarena de la sierra": "teruel",
    "muniesa": "teruel",
    "alfambra": "teruel",
    "vallisoletano": "valladolid",
    "pucela": "valladolid",
    "laguna de duero": "valladolid",
    "arroyo de la encomienda": "valladolid",
    "medina del campo": "valladolid",
    "tordesillas": "valladolid",
    "tudela de duero": "valladolid",
    "la cisterniga": "valladolid",
    "cisterniga": "valladolid",
    "iscar": "valladolid",
    "penafiel": "valladolid",
    "olmedo": "valladolid",
    "simancas": "valladolid",
    "zaratan": "valladolid",
    "medina de rioseco": "valladolid",
    "boecillo": "valladolid",
    "renedo de esgueva": "valladolid",
    "aldeamayor de san martin": "valladolid",
    "santovenia de pisuerga": "valladolid",
    "cabezon de pisuerga": "valladolid",
    "cigales": "valladolid",
    "mojados": "valladolid",
    "portillo valladolid": "valladolid",
    "villanueva de duero": "valladolid",
    "pedrajas de san esteban": "valladolid",
    "valoria la buena": "valladolid",
    "fuensaldana": "valladolid",
    "mucientes": "valladolid",
    "viana de cega": "valladolid",
    "mayorga": "valladolid",
    "nava del rey": "valladolid",
    "alaejos": "valladolid",
    "bizkaia": "vizcaya",
    "bilbao": "vizcaya",
    "bilbo": "vizcaya",
    "barakaldo": "vizcaya",
    "getxo": "vizcaya",
    "guecho": "vizcaya",
    "portugalete": "vizcaya",
    "santurtzi": "vizcaya",
    "santurce": "vizcaya",
    "basauri": "vizcaya",
    "leioa": "vizcaya",
    "lejona": "vizcaya",
    "galdakao": "vizcaya",
    "galdacano": "vizcaya",
    "durango": "vizcaya",
    "erandio": "vizcaya",
    "sestao": "vizcaya",
    "amorebieta": "vizcaya",
    "amorebieta-etxano": "vizcaya",
    "mungia": "vizcaya",
    "munguia": "vizcaya",
    "bermeo": "vizcaya",
    "gernika": "vizcaya",
    "guernica": "vizcaya",
    "gernika-lumo": "vizcaya",
    "ermua": "vizcaya",
    "sopela": "vizcaya",
    "sopelana": "vizcaya",
    "arrigorriaga": "vizcaya",
    "valle de trapaga": "vizcaya",
    "trapagaran": "vizcaya",
    "etxebarri": "vizcaya",
    "abanto y ciervana": "vizcaya",
    "abanto zierbena": "vizcaya",
    "ortuella": "vizcaya",
    "muskiz": "vizcaya",
    "lekeitio": "vizcaya",
    "ondarroa": "vizcaya",
    "balmaseda": "vizcaya",
    "valmaseda": "vizcaya",
    "zalla": "vizcaya",
    "guenes": "vizcaya",
    "plentzia": "vizcaya",
    "gorliz": "vizcaya",
    "berango": "vizcaya",
    "derio": "vizcaya",
    "zamudio": "vizcaya",
    "sondika": "vizcaya",
    "loiu": "vizcaya",
    "markina": "vizcaya",
    "markina-xemein": "vizcaya",
    "elorrio": "vizcaya",
    "urduliz": "vizcaya",
    "bakio": "vizcaya",
    "mundaka": "vizcaya",
    "urdaibai": "vizcaya",
    "encartaciones": "vizcaya",
    "enkarterri": "vizcaya",
    "duranguesado": "vizcaya",
    "txorierri": "vizcaya",
    "gran bilbao": "vizcaya",
    "provincia de valencia": "valencia",
    "gandia": "valencia",
    "torrent": "valencia",
    "paterna": "valencia",
    "sagunto": "valencia",
    "sagunt": "valencia",
    "alzira": "valencia",
    "mislata": "valencia",
    "burjassot": "valencia",
    "ontinyent": "valencia",
    "aldaia": "valencia",
    "manises": "valencia",
    "xirivella": "valencia",
    "alaquas": "valencia",
    "xativa": "valencia",
    "sueca": "valencia",
    "cullera": "valencia",
    "catarroja": "valencia",
    "algemesi": "valencia",
    "quart de poblet": "valencia",
    "paiporta": "valencia",
    "oliva": "valencia",
    "lliria": "valencia",
    "requena": "valencia",
    "utiel": "valencia",
    "carcaixent": "valencia",
    "benetusser": "valencia",
    "alfafar": "valencia",
    "silla": "valencia",
    "moncada": "valencia",
    "picassent": "valencia",
    "betera": "valencia",
    "riba-roja de turia": "valencia",
    "pucol": "valencia",
    "el puig": "valencia",
    "alboraya": "valencia",
    "alboraia": "valencia",
    "chiva": "valencia",
    "cheste": "valencia",
    "carlet": "valencia",
    "tavernes de la valldigna": "valencia",
    "canals": "valencia",
    "l'eliana": "valencia",
    "la pobla de vallbona": "valencia",
    "massamagrell": "valencia",
    "sedavi": "valencia",
    "benifaio": "valencia",
    "albal": "valencia",
    "meliana": "valencia",
    "foios": "valencia",
    "la safor": "valencia",
    "l'horta": "valencia",
    "camp de turia": "valencia",
    "camp de morvedre": "valencia",
    "ribera alta": "valencia",
    "ribera baixa": "valencia",
    "vall d'albaida": "valencia",
    "calatayud": "zaragoza",
    "utebo": "zaragoza",
    "ejea de los caballeros": "zaragoza",
    "ejea": "zaragoza",
    "tarazona": "zaragoza",
    "caspe": "zaragoza",
    "la almunia de dona godina": "zaragoza",
    "la almunia": "zaragoza",
    "tauste": "zaragoza",
    "cuarte de huerva": "zaragoza",
    "zuera": "zaragoza",
    "alagon": "zaragoza",
    "la puebla de alfinden": "zaragoza",
    "borja": "zaragoza",
    "epila": "zaragoza",
    "fuentes de ebro": "zaragoza",
    "maria de huerva": "zaragoza",
    "villanueva de gallego": "zaragoza",
    "mallen": "zaragoza",
    "carinena": "zaragoza",
    "daroca": "zaragoza",
    "pedrola": "zaragoza",
    "pinseque": "zaragoza",
    "cadrete": "zaragoza",
    "figueruelas": "zaragoza",
    "pina de ebro": "zaragoza",
    "belchite": "zaragoza",
    "sos del rey catolico": "zaragoza",
    "alhama de aragon": "zaragoza",
    "jaraba": "zaragoza",
    "nuevalos": "zaragoza",
    "jaen": "jaen",
    "linares": "jaen",
    "andujar": "jaen",
    "ubeda": "jaen",
    "baeza": "jaen",
    "martos": "jaen",
    "alcala la real": "jaen",
    "bailen": "jaen",
    "torredelcampo": "jaen",
    "torredonjimeno": "jaen",
    "la carolina": "jaen",
    "jodar": "jaen",
    "mancha real": "jaen",
    "villacarrillo": "jaen",
    "alcaudete": "jaen",
    "mengibar": "jaen",
    "cazorla": "jaen",
    "villanueva del arzobispo": "jaen",
    "porcuna": "jaen",
    "arjona": "jaen",
    "arjonilla": "jaen",
    "marmolejo": "jaen",
    "navas de san juan": "jaen",
    "beas de segura": "jaen",
    "sabiote": "jaen",
    "torreperogil": "jaen",
    "peal de becerro": "jaen",
    "quesada": "jaen",
    "huelma": "jaen",
    "cambil": "jaen",
    "valdepenas de jaen": "jaen",
    "castillo de locubin": "jaen",
    "siles": "jaen",
    "orcera": "jaen",
    "segura de la sierra": "jaen",
    "guarroman": "jaen",
    "ibros": "jaen",
    "rus": "jaen",
    "canena": "jaen",
    "bedmar": "jaen",
    "lopera": "jaen",
    "villatorres": "jaen",
    "los villares": "jaen",
    "pegalajar": "jaen",
    "la guardia de jaen": "jaen",
    "santisteban del puerto": "jaen",
    "vilches": "jaen",
    "jabalquinto": "jaen",
    "campillo de arenas": "jaen",
    "puente de genave": "jaen",
    "la puerta de segura": "jaen",
    "arroyo del ojanco": "jaen",
    "pozo alcon": "jaen",
    "chilluevar": "jaen",
    "huelva": "huelva",
    "lepe": "huelva",
    "almonte": "huelva",
    "isla cristina": "huelva",
    "ayamonte": "huelva",
    "moguer": "huelva",
    "aljaraque": "huelva",
    "cartaya": "huelva",
    "punta umbria": "huelva",
    "bollullos par del condado": "huelva",
    "valverde del camino": "huelva",
    "gibraleon": "huelva",
    "palos de la frontera": "huelva",
    "la palma del condado": "huelva",
    "san juan del puerto": "huelva",
    "aracena": "huelva",
    "rociana del condado": "huelva",
    "trigueros": "huelva",
    "bonares": "huelva",
    "nerva": "huelva",
    "minas de riotinto": "huelva",
    "beas": "huelva",
    "cortegana": "huelva",
    "niebla": "huelva",
    "paterna del campo": "huelva",
    "hinojos": "huelva",
    "villalba del alcor": "huelva",
    "calanas": "huelva",
    "san bartolome de la torre": "huelva",
    "villablanca": "huelva",
    "el campillo": "huelva",
    "zalamea la real": "huelva",
    "escacena del campo": "huelva",
    "manzanilla": "huelva",
    "chucena": "huelva",
    "lucena del puerto": "huelva",
    "villarrasa": "huelva",
    "puebla de guzman": "huelva",
    "el cerro de andevalo": "huelva",
    "paymogo": "huelva",
    "tharsis": "huelva",
    "jabugo": "huelva",
    "mazagon": "huelva",
    "matalascanas": "huelva",
    "el rocio": "huelva",
    "islantilla": "huelva",
    "nuevo portil": "huelva",
    "el rompido": "huelva",
    "la antilla": "huelva",
    "punta del moral": "huelva",
    "isla canela": "huelva",
    "avila": "avila",
    "abulense": "avila",
    "arevalo": "avila",
    "arenas de san pedro": "avila",
    "las navas del marques": "avila",
    "candeleda": "avila",
    "sotillo de la adrada": "avila",
    "el tiemblo": "avila",
    "cebreros": "avila",
    "la adrada": "avila",
    "el barco de avila": "avila",
    "piedrahita": "avila",
    "el hoyo de pinares": "avila",
    "madrigal de las altas torres": "avila",
    "piedralaves": "avila",
    "navaluenga": "avila",
    "casavieja": "avila",
    "mombeltran": "avila",
    "el barraco": "avila",
    "fontiveros": "avila",
    "hoyos del espino": "avila",
    "navarredonda de gredos": "avila",
    "san esteban del valle": "avila",
    "guisando": "avila",
    "lanzahita": "avila",
    "pedro bernardo": "avila",
    "mijares": "avila",
    "mingorria": "avila",
    "solosancho": "avila",
    "segovia": "segovia",
    "segoviano": "segovia",
    "cuellar": "segovia",
    "el espinar": "segovia",
    "real sitio de san ildefonso": "segovia",
    "la granja de san ildefonso": "segovia",
    "palazuelos de eresma": "segovia",
    "cantalejo": "segovia",
    "nava de la asuncion": "segovia",
    "carbonero el mayor": "segovia",
    "riaza": "segovia",
    "sepulveda": "segovia",
    "pedraza": "segovia",
    "coca": "segovia",
    "turegano": "segovia",
    "ayllon": "segovia",
    "valverde del majano": "segovia",
    "san cristobal de segovia": "segovia",
    "hontanares de eresma": "segovia",
    "villacastin": "segovia",
    "boceguillas": "segovia",
    "navas de oro": "segovia",
    "cantimpalos": "segovia",
    "navalmanzano": "segovia",
    "santa maria la real de nieva": "segovia",
    "torrecaballeros": "segovia",
    "trescasas": "segovia",
    "pradena": "segovia",
    "otero de herreros": "segovia",
    "la lastrilla": "segovia",
    "aguilafuente": "segovia",
    "zamora": "zamora",
    "zamorano": "zamora",
    "benavente": "zamora",
    "morales del vino": "zamora",
    "villaralbo": "zamora",
    "villalpando": "zamora",
    "puebla de sanabria": "zamora",
    "galende": "zamora",
    "fermoselle": "zamora",
    "bermillo de sayago": "zamora",
    "alcanices": "zamora",
    "carbajales de alba": "zamora",
    "tabara": "zamora",
    "fuentesauco": "zamora",
    "fuentelapena": "zamora",
    "boveda de toro": "zamora",
    "coreses": "zamora",
    "monfarracinos": "zamora",
    "san cristobal de entrevinas": "zamora",
    "santa cristina de la polvorosa": "zamora",
    "camarzana de tera": "zamora",
    "santibanez de vidriales": "zamora",
    "roales": "zamora",
    "corrales del vino": "zamora",
    "venialbo": "zamora",
    "moraleja del vino": "zamora",
    "arcos de la polvorosa": "zamora",
    "lubian": "zamora",
    "manganeses de la polvorosa": "zamora",
    "villabuena del puente": "zamora",
    "casaseca de las chanas": "zamora",
    "palencia": "palencia",
    "palentino": "palencia",
    "aguilar de campoo": "palencia",
    "guardo": "palencia",
    "venta de banos": "palencia",
    "villamuriel de cerrato": "palencia",
    "saldana": "palencia",
    "carrion de los condes": "palencia",
    "cervera de pisuerga": "palencia",
    "herrera de pisuerga": "palencia",
    "grijota": "palencia",
    "paredes de nava": "palencia",
    "osorno la mayor": "palencia",
    "baltanas": "palencia",
    "magaz de pisuerga": "palencia",
    "torquemada": "palencia",
    "villalobon": "palencia",
    "fromista": "palencia",
    "velilla del rio carrion": "palencia",
    "barruelo de santullan": "palencia",
    "alar del rey": "palencia",
    "villada": "palencia",
    "ampudia": "palencia",
    "monzon de campos": "palencia",
    "becerril de campos": "palencia",
    "astudillo": "palencia",
    "cevico de la torre": "palencia",
    "tariego de cerrato": "palencia",
    "fuentes de nava": "palencia",
    "palenzuela": "palencia",
    "soria": "soria",
    "soriano": "soria",
    "almazan": "soria",
    "el burgo de osma": "soria",
    "burgo de osma": "soria",
    "olvega": "soria",
    "agreda": "soria",
    "san esteban de gormaz": "soria",
    "san leonardo de yague": "soria",
    "covaleda": "soria",
    "golmayo": "soria",
    "arcos de jalon": "soria",
    "berlanga de duero": "soria",
    "duruelo de la sierra": "soria",
    "vinuesa": "soria",
    "medinaceli": "soria",
    "navaleno": "soria",
    "langa de duero": "soria",
    "garray": "soria",
    "gomara": "soria",
    "deza": "soria",
    "abejar": "soria",
    "cabrejas del pinar": "soria",
    "salduero": "soria",
    "molinos de duero": "soria",
    "el royo": "soria",
    "santa maria de huerta": "soria",
    "almenar de soria": "soria",
    "almajano": "soria",
    "toledo": "toledo",
    "toledano": "toledo",
    "talavera de la reina": "toledo",
    "illescas": "toledo",
    "sesena": "toledo",
    "torrijos": "toledo",
    "ocana": "toledo",
    "fuensalida": "toledo",
    "sonseca": "toledo",
    "quintanar de la orden": "toledo",
    "bargas": "toledo",
    "yuncos": "toledo",
    "madridejos": "toledo",
    "consuegra": "toledo",
    "villacanas": "toledo",
    "la puebla de montalban": "toledo",
    "la puebla de almoradiel": "toledo",
    "puebla de almoradiel": "toledo",
    "corral de almaguer": "toledo",
    "los yebenes": "toledo",
    "olias del rey": "toledo",
    "arges": "toledo",
    "cobisa": "toledo",
    "esquivias": "toledo",
    "borox": "toledo",
    "numancia de la sagra": "toledo",
    "escalona": "toledo",
    "yepes": "toledo",
    "tembleque": "toledo",
    "orgaz": "toledo",
    "navahermosa": "toledo",
    "noblejas": "toledo",
    "mocejon": "toledo",
    # Ciudad Real (municipio / gentilicio / poblaciones inequivocas)
    "ciudad_real": "ciudad_real",
    "ciudadreal": "ciudad_real",
    "ciudadrealeno": "ciudad_real",
    "puertollano": "ciudad_real",
    "tomelloso": "ciudad_real",
    "alcazar de san juan": "ciudad_real",
    "valdepenas": "ciudad_real",
    "manzanares": "ciudad_real",
    "daimiel": "ciudad_real",
    "la solana": "ciudad_real",
    "miguelturra": "ciudad_real",
    "campo de criptana": "ciudad_real",
    "socuellamos": "ciudad_real",
    "bolanos de calatrava": "ciudad_real",
    "almagro": "ciudad_real",
    "herencia": "ciudad_real",
    "pedro munoz": "ciudad_real",
    "argamasilla de alba": "ciudad_real",
    "argamasilla de calatrava": "ciudad_real",
    "malagon": "ciudad_real",
    "moral de calatrava": "ciudad_real",
    "membrilla": "ciudad_real",
    "villanueva de los infantes": "ciudad_real",
    "almodovar del campo": "ciudad_real",
    "piedrabuena": "ciudad_real",
    "viso del marques": "ciudad_real",
    "almaden": "ciudad_real",
    "calzada de calatrava": "ciudad_real",
    "torralba de calatrava": "ciudad_real",
    "carrion de calatrava": "ciudad_real",
    "pozuelo de calatrava": "ciudad_real",
    "poblete": "ciudad_real",
    "villarrubia de los ojos": "ciudad_real",
    "torrenueva": "ciudad_real",
    # Albacete (provincia / gentilicio / poblaciones inequivocas)
    "albacete": "albacete",
    "albaceteno": "albacete",
    "hellin": "albacete",
    "villarrobledo": "albacete",
    "almansa": "albacete",
    "la roda": "albacete",
    "caudete": "albacete",
    "tobarra": "albacete",
    "tarazona de la mancha": "albacete",
    "madrigueras": "albacete",
    "casas-ibanez": "albacete",
    "casas ibanez": "albacete",
    "chinchilla de montearagon": "albacete",
    "elche de la sierra": "albacete",
    "villamalea": "albacete",
    "alcaraz": "albacete",
    "yeste": "albacete",
    "el bonillo": "albacete",
    "munera": "albacete",
    "balazote": "albacete",
    "aguas nuevas": "albacete",
    "ontur": "albacete",
    "pozohondo": "albacete",
    "higueruela": "albacete",
    "alpera": "albacete",
    "montealegre del castillo": "albacete",
    "bonete": "albacete",
    "pozo canada": "albacete",
    "barrax": "albacete",
    "la gineta": "albacete",
    "minaya": "albacete",
    "nerpio": "albacete",
    "letur": "albacete",
    "socovos": "albacete",
    "lietor": "albacete",
    "ossa de montiel": "albacete",
    "riopar": "albacete",
    "alcala del jucar": "albacete",
    "casas de juan nunez": "albacete",
    "cuenca": "cuenca",
    "conquense": "cuenca",
    "tarancon": "cuenca",
    "quintanar del rey": "cuenca",
    "las pedroneras": "cuenca",
    "san clemente": "cuenca",
    "mota del cuervo": "cuenca",
    "motilla del palancar": "cuenca",
    "iniesta": "cuenca",
    "horcajo de santiago": "cuenca",
    "casasimarro": "cuenca",
    "huete": "cuenca",
    "minglanilla": "cuenca",
    "villanueva de la jara": "cuenca",
    "sisante": "cuenca",
    "honrubia": "cuenca",
    "alarcon": "cuenca",
    "beteta": "cuenca",
    "landete": "cuenca",
    "el provencio": "cuenca",
    "villamayor de santiago": "cuenca",
    "fuente de pedro naharro": "cuenca",
    "campillo de altobuey": "cuenca",
    "villalba de la sierra": "cuenca",
    "ucles": "cuenca",
    "carboneras de guadazaon": "cuenca",
    "las majadas": "cuenca",
    "tragacete": "cuenca",
    "serrania de cuenca": "cuenca",
    "la manchuela conquense": "cuenca",
    "guadalajara": "guadalajara",
    "guadalajareno": "guadalajara",
    "arriacense": "guadalajara",
    "alcarreno": "guadalajara",
    "azuqueca de henares": "guadalajara",
    "azuqueca": "guadalajara",
    "alovera": "guadalajara",
    "el casar": "guadalajara",
    "cabanillas del campo": "guadalajara",
    "marchamalo": "guadalajara",
    "villanueva de la torre": "guadalajara",
    "siguenza": "guadalajara",
    "molina de aragon": "guadalajara",
    "torrejon del rey": "guadalajara",
    "yunquera de henares": "guadalajara",
    "brihuega": "guadalajara",
    "cifuentes": "guadalajara",
    "jadraque": "guadalajara",
    "mondejar": "guadalajara",
    "pastrana": "guadalajara",
    "sacedon": "guadalajara",
    "chiloeches": "guadalajara",
    "horche": "guadalajara",
    "pioz": "guadalajara",
    "yebes": "guadalajara",
    "valdeluz": "guadalajara",
    "trillo": "guadalajara",
    "cogolludo": "guadalajara",
    "espinosa de henares": "guadalajara",
    "fontanar": "guadalajara",
    "almoguera": "guadalajara",
    "tendilla": "guadalajara",
    "loranca de tajuna": "guadalajara",
    "hiendelaencina": "guadalajara",
    "la alcarria": "guadalajara",
    "senorio de molina": "guadalajara",
    "badajoz": "badajoz",
    "pacense": "badajoz",
    "merida": "badajoz",
    "emeritense": "badajoz",
    "don benito": "badajoz",
    "almendralejo": "badajoz",
    "villanueva de la serena": "badajoz",
    "zafra": "badajoz",
    "montijo": "badajoz",
    "villafranca de los barros": "badajoz",
    "olivenza": "badajoz",
    "jerez de los caballeros": "badajoz",
    "los santos de maimona": "badajoz",
    "azuaga": "badajoz",
    "guarena": "badajoz",
    "fuente del maestre": "badajoz",
    "calamonte": "badajoz",
    "castuera": "badajoz",
    "puebla de la calzada": "badajoz",
    "llerena": "badajoz",
    "san vicente de alcantara": "badajoz",
    "aceuchal": "badajoz",
    "talavera la real": "badajoz",
    "alburquerque": "badajoz",
    "cabeza del buey": "badajoz",
    "oliva de la frontera": "badajoz",
    "fregenal de la sierra": "badajoz",
    "campanario": "badajoz",
    "monesterio": "badajoz",
    "herrera del duque": "badajoz",
    "alange": "badajoz",
    "medellin": "badajoz",
    "tierra de barros": "badajoz",
    "la serena": "badajoz",
    "la siberia": "badajoz",
    "vegas altas": "badajoz",
    "vegas bajas": "badajoz",
    "caceres": "caceres",
    "cacereno": "caceres",
    "plasencia": "caceres",
    "placentino": "caceres",
    "navalmoral de la mata": "caceres",
    "navalmoral": "caceres",
    "miajadas": "caceres",
    "trujillo": "caceres",
    "talayuela": "caceres",
    "jaraiz de la vera": "caceres",
    "arroyo de la luz": "caceres",
    "montehermoso": "caceres",
    "valencia de alcantara": "caceres",
    "malpartida de plasencia": "caceres",
    "malpartida de caceres": "caceres",
    "casar de caceres": "caceres",
    "hervas": "caceres",
    "losar de la vera": "caceres",
    "jarandilla de la vera": "caceres",
    "guadalupe": "caceres",
    "alcantara": "caceres",
    "brozas": "caceres",
    "logrosan": "caceres",
    "madrigal de la vera": "caceres",
    "pinofranqueado": "caceres",
    "caminomorisco": "caceres",
    "montanchez": "caceres",
    "garrovillas de alconetar": "caceres",
    "torrejoncillo": "caceres",
    "valle del jerte": "caceres",
    "la vera": "caceres",
    "las hurdes": "caceres",
    "sierra de gata": "caceres",
    "valle del ambroz": "caceres",
    "campo aranuelo": "caceres",
    "monfrague": "caceres",
    "villuercas": "caceres",
    "cataluna": "catalunya",
}


def _normalize_text(text: str) -> str:
    """Elimina tildes y pasa a minúsculas para comparaciones deterministas."""
    nfkd = unicodedata.normalize("NFKD", text.lower())
    return "".join(c for c in nfkd if not unicodedata.combining(c))


def _canonicalize_llm_province(raw_prov: Optional[str]) -> Optional[str]:
    """Normaliza el nombre de provincia devuelto por el LLM al identificador canónico de Qdrant."""
    if not raw_prov:
        return None
    cleaned = _normalize_text(raw_prov).strip()
    cleaned = re.sub(r"^(?:provincia\s+de\s+|comunidad\s+de\s+)", "", cleaned).strip()
    if not cleaned or cleaned in ("null", "none", "n/a", "ninguna", "estatal"):
        return None
    if cleaned in _CANONICAL_PROVINCE_MAP:
        return _CANONICAL_PROVINCE_MAP[cleaned]
    return cleaned.replace(" ", "_")


def get_indexed_territories() -> set[str]:
    """Descubre dinámicamente qué provincias/territorios están indexados en el corpus procesado."""
    indexed: set[str] = set()
    cache_path = PROCESSED_DATA_DIR / "boundaries_cache.json"
    if cache_path.exists():
        try:
            data = json.loads(cache_path.read_text(encoding="utf-8"))
            for info in data.values():
                terr = _canonicalize_llm_province(str(info.get("territorio", "")).strip())
                if terr:
                    indexed.add(terr)
                    if terr in AUTONOMOUS_COMMUNITY_EXPANSION:
                        indexed.update(AUTONOMOUS_COMMUNITY_EXPANSION[terr])
        except Exception as exc:
            logger.warning("No se pudo leer boundaries_cache.json: %s", exc)

    if not indexed:
        for md_file in PROCESSED_DATA_DIR.glob("convenio_*.md"):
            stem = _normalize_text(md_file.stem.replace("convenio_", "").replace("_texto", ""))
            if "catalunya" in stem or "bcn" in stem:
                indexed.update(["catalunya", "barcelona", "girona", "tarragona"])
            else:
                indexed.add(stem)
    return indexed


_PRETTY_TERRITORY_LABELS: dict[str, str] = {
    "a_coruna": "A Coruña",
    "alava": "Álava",
    "almeria": "Almería",
    "avila": "Ávila",
    "baleares": "Islas Baleares",
    "caceres": "Cáceres",
    "cadiz": "Cádiz",
    "catalunya": "Cataluña",
    "castellon": "Castellón",
    "ciudad_real": "Ciudad Real",
    "cordoba": "Córdoba",
    "guipuzcoa": "Guipúzcoa",
    "jaen": "Jaén",
    "la_rioja": "La Rioja",
    "las_palmas": "Las Palmas",
    "leon": "León",
    "madrid": "Comunidad de Madrid",
    "malaga": "Málaga",
    "santa_cruz_tenerife": "Santa Cruz de Tenerife",
    "vizcaya": "Vizcaya",
}

_INSULAR_SUBTERRITORIES: dict[str, str] = {
    "baleares": "Mallorca, Menorca, Ibiza y Formentera",
    "las_palmas": "Gran Canaria, Lanzarote y Fuerteventura",
    "santa_cruz_tenerife": "Tenerife, La Palma, La Gomera y El Hierro",
}


def _pretty_territory_label(territory_id: str) -> str:
    """Convierte un identificador canónico de territorio (o ámbito múltiple) en etiqueta legible."""
    key = (territory_id or "").lower().strip()
    if not key:
        return ""
    if key == ALL_TERRITORIES_SENTINEL:
        return "todos los convenios indexados"
    if "," in key:
        parts = [p.strip(" _") for p in key.split(",") if p.strip(" _")]
        return _format_territory_scope_label(territory_id, parts)
    if key in _PRETTY_TERRITORY_LABELS:
        return _PRETTY_TERRITORY_LABELS[key]
    return key.replace("_", " ").title()


def _canonical_indexed_territories(indexed_territories: set[str]) -> list[str]:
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


def _collapse_multiprovincial_territories(
    provs: list[str],
    indexed_territories: Optional[set[str]] = None,
) -> list[str]:
    """Colapsa convenios autonómicos repetidos con sus subprovincias (o >=2 subprovincias del mismo convenio)."""
    if not provs:
        return []
    deduped = list(dict.fromkeys(p for p in provs if p))
    result = list(deduped)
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


def _format_territory_scope_label(
    territorio_norm: Optional[str],
    territorios_list: Optional[list[str]] = None,
    indexed_territories: Optional[set[str]] = None,
) -> str:
    """Formatea de forma compacta un territorio único, un subconjunto o la totalidad de convenios indexados."""
    terrs = [t for t in (territorios_list or []) if t]
    t_norm = (territorio_norm or "").strip().lower()
    canonical_count = len(_canonical_indexed_territories(indexed_territories)) if indexed_territories else len(terrs)
    if t_norm == ALL_TERRITORIES_SENTINEL or (
        indexed_territories and terrs and set(_canonical_indexed_territories(indexed_territories)).issubset(set(terrs))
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
        return _pretty_territory_label(terrs[0])
    if len(terrs) <= 5:
        labels = [_pretty_territory_label(t) for t in terrs]
        return ", ".join(labels[:-1]) + f" y {labels[-1]}"
    return f"{len(terrs)} territorios seleccionados"


def _format_supported_territories_display(
    indexed_territories: set[str],
) -> tuple[str, list[str]]:
    """Formatea dinámicamente la lista de territorios indexados colapsando autonomías multiprovinciales."""
    subprovinces_covered: set[str] = set()
    entries: list[str] = []

    for comm, provs in AUTONOMOUS_COMMUNITY_EXPANSION.items():
        if comm in indexed_territories:
            subprovs = [p for p in provs if p != comm]
            subprovinces_covered.update(subprovs)
            sub_labels = ", ".join(_pretty_territory_label(p) for p in subprovs)
            entries.append(
                f"{_pretty_territory_label(comm)} ({sub_labels})"
                if sub_labels
                else _pretty_territory_label(comm)
            )

    for terr in sorted(indexed_territories):
        if terr in AUTONOMOUS_COMMUNITY_EXPANSION or terr in subprovinces_covered:
            continue
        label = _pretty_territory_label(terr)
        if terr in _INSULAR_SUBTERRITORIES:
            label = f"{label} ({_INSULAR_SUBTERRITORIES[terr]})"
        entries.append(label)

    if not entries:
        return "ningún convenio autonómico/provincial indexado", []
    entries.sort(key=lambda s: _normalize_text(s))
    if len(entries) == 1:
        inline = f"**{entries[0]}**"
    else:
        inline = ", ".join(f"**{e}**" for e in entries[:-1]) + f" y **{entries[-1]}**"
    bullets = [f"- **{e}**" for e in entries]
    return inline, bullets


def _extract_genai_usage(response: Any) -> dict[str, int]:
    """Extrae contadores exactos de usage_metadata de una respuesta google-genai sin estimar ni calcular costes."""
    meta = getattr(response, "usage_metadata", None)
    if meta is None:
        return {
            "input_tokens": 0,
            "output_tokens": 0,
            "thoughts_tokens": 0,
            "cached_tokens": 0,
            "total_tokens": 0,
        }
    input_tok = int(getattr(meta, "prompt_token_count", 0) or 0)
    output_tok = int(getattr(meta, "candidates_token_count", 0) or 0)
    thoughts_tok = int(getattr(meta, "thoughts_token_count", 0) or 0)
    cached_tok = int(getattr(meta, "cached_content_token_count", 0) or 0)
    total_tok = int(getattr(meta, "total_token_count", 0) or 0)
    if total_tok <= 0 and (input_tok or output_tok or thoughts_tok):
        total_tok = input_tok + output_tok + thoughts_tok
    return {
        "input_tokens": input_tok,
        "output_tokens": output_tok,
        "thoughts_tokens": thoughts_tok,
        "cached_tokens": cached_tok,
        "total_tokens": total_tok,
    }


def _call_structured_llm(
    prompt: str,
    schema: Type[T],
    preferred_model: str,
    system_instruction: str,
    temperature: float = 0.0,
    usage_out: Optional[list[dict[str, Any]]] = None,
    step_name: str = "llm_call",
    timeout_ms: Optional[int] = None,
    thinking_level: Optional[str] = None,
    fallback_models: Optional[Sequence[str]] = None,
) -> tuple[T, str]:
    """Ejecuta una llamada estructurada (JSON Schema Pydantic) con failover multi-modelo, control de thoughts y reintento acotado ante 503/504."""
    client = get_genai_client()
    candidate_models: list[str] = [preferred_model]
    for m in (fallback_models if fallback_models is not None else GEMINI_FALLBACK_MODELS):
        if m not in candidate_models:
            candidate_models.append(m)

    now = time.time()
    fresh_models = [
        m
        for m in candidate_models
        if _MODEL_QUOTA_COOLDOWN_UNTIL.get(m, 0.0) <= now
        and _MODEL_COOLDOWN_UNTIL.get(m, 0.0) <= now
    ]
    transient_cooled_models = sorted(
        (
            m
            for m in candidate_models
            if m not in fresh_models
            and _MODEL_QUOTA_COOLDOWN_UNTIL.get(m, 0.0) <= now
            and _MODEL_COOLDOWN_UNTIL.get(m, 0.0) <= now + 3600.0
        ),
        key=lambda m: _MODEL_COOLDOWN_UNTIL.get(m, 0.0),
    )
    round_models: list[str] = fresh_models if fresh_models else transient_cooled_models
    if not round_models:
        round_models = [m for m in candidate_models if _MODEL_COOLDOWN_UNTIL.get(m, 0.0) <= now + 3600.0] or candidate_models

    last_error: Optional[Exception] = None
    max_rounds = 1 + len(_TRANSIENT_RETRY_BACKOFFS)
    attempt_idx = 0

    for round_idx in range(max_rounds):
        quota_failed_in_call: set[str] = set()
        transient_failed_in_call: set[str] = set()

        for model_name in round_models:
            attempt_idx += 1
            t_attempt = time.perf_counter()
            attempt_usage = {
                "input_tokens": 0,
                "output_tokens": 0,
                "thoughts_tokens": 0,
                "cached_tokens": 0,
                "total_tokens": 0,
            }
            try:
                gen_config_kwargs: dict[str, Any] = {
                    "system_instruction": system_instruction,
                    "temperature": temperature,
                    "response_mime_type": "application/json",
                    "response_schema": schema,
                }
                if timeout_ms is not None:
                    gen_config_kwargs["http_options"] = types.HttpOptions(timeout=timeout_ms)
                if thinking_level is not None:
                    gen_config_kwargs["thinking_config"] = types.ThinkingConfig(thinking_level=thinking_level)

                try:
                    response = client.models.generate_content(
                        model=model_name,
                        contents=prompt,
                        config=types.GenerateContentConfig(**gen_config_kwargs),
                    )
                except Exception as cfg_exc:
                    if "thinking" in str(cfg_exc).lower() and "thinking_config" in gen_config_kwargs:
                        fallback_kwargs = dict(gen_config_kwargs)
                        fallback_kwargs.pop("thinking_config", None)
                        response = client.models.generate_content(
                            model=model_name,
                            contents=prompt,
                            config=types.GenerateContentConfig(**fallback_kwargs),
                        )
                    else:
                        raise

                attempt_usage = _extract_genai_usage(response)
                if response.parsed is not None and isinstance(response.parsed, schema):
                    parsed_obj = response.parsed
                else:
                    raw_text = (response.text or "").strip()
                    parsed_obj = schema.model_validate_json(raw_text)

                # Verificación anti-truncamiento para respuestas largas de síntesis jurídica
                if hasattr(parsed_obj, "respuesta_final_markdown"):
                    md_body = getattr(parsed_obj, "respuesta_final_markdown", "").strip()
                    if len(md_body) < 300 or md_body.endswith("(") or md_body.endswith(":"):
                        raise ValueError(
                            f"Generación truncada prematuramente en {model_name} (len={len(md_body)})."
                        )
                elapsed_ms = round((time.perf_counter() - t_attempt) * 1000, 1)
                if usage_out is not None:
                    usage_out.append(
                        {
                            "step": step_name,
                            "provider": "gemini_llm",
                            "model": model_name,
                            "status": "ok",
                            "api_calls": 1,
                            "latency_ms": elapsed_ms,
                            "attempt": attempt_idx,
                            **attempt_usage,
                        }
                    )
                _MODEL_COOLDOWN_UNTIL.pop(model_name, None)
                return parsed_obj, model_name
            except Exception as exc:
                last_error = exc
                err_str = str(exc)
                elapsed_ms = round((time.perf_counter() - t_attempt) * 1000, 1)
                is_quota_err = any(code in err_str for code in ("429", "RESOURCE_EXHAUSTED"))
                is_transient_err = any(
                    code in err_str for code in ("503", "504", "UNAVAILABLE", "DEADLINE_EXCEEDED")
                )
                is_not_found_err = any(
                    code in err_str for code in ("404", "NOT_FOUND", "is not found", "not supported for generateContent")
                )
                is_truncated_err = "truncada prematuramente" in err_str.lower()
                fail_status = (
                    "failed_429"
                    if is_quota_err
                    else (
                        "failed_503_504"
                        if is_transient_err
                        else (
                            "failed_404"
                            if is_not_found_err
                            else ("failed_truncated" if is_truncated_err else "failed_other")
                        )
                    )
                )
                if usage_out is not None:
                    usage_out.append(
                        {
                            "step": step_name,
                            "provider": "gemini_llm",
                            "model": model_name,
                            "status": fail_status,
                            "api_calls": 1,
                            "latency_ms": elapsed_ms,
                            "attempt": attempt_idx,
                            "error_detail": err_str[:160],
                            **attempt_usage,
                        }
                    )
                if is_quota_err:
                    _MODEL_QUOTA_COOLDOWN_UNTIL[model_name] = time.time() + _QUOTA_COOLDOWN_SECONDS
                    quota_failed_in_call.add(model_name)
                    logger.warning(
                        "Modelo %s sin cuota (%s). Cooldown de %.0fs y rotando al siguiente modelo...",
                        model_name,
                        err_str[:120],
                        _QUOTA_COOLDOWN_SECONDS,
                    )
                    continue
                if is_not_found_err:
                    _MODEL_COOLDOWN_UNTIL[model_name] = time.time() + _NOT_FOUND_COOLDOWN_SECONDS
                    logger.warning(
                        "Modelo %s no encontrado/no soportado en la API (404: %s). Quarantined 24h y probando fallback...",
                        model_name,
                        err_str[:120],
                    )
                    continue
                if is_transient_err:
                    _MODEL_COOLDOWN_UNTIL[model_name] = time.time() + _COOLDOWN_SECONDS
                    transient_failed_in_call.add(model_name)
                    logger.warning(
                        "Modelo %s saturado/timeout (%s). Cooldown de %.0fs y rotando al siguiente modelo...",
                        model_name,
                        err_str[:120],
                        _COOLDOWN_SECONDS,
                    )
                    continue
                logger.warning("Error en modelo %s (%s). Probando fallback...", model_name, err_str[:120])
                continue

        if round_idx < len(_TRANSIENT_RETRY_BACKOFFS) and transient_failed_in_call:
            now_after = time.time()
            next_models = [
                m
                for m in candidate_models
                if m not in quota_failed_in_call
                and _MODEL_QUOTA_COOLDOWN_UNTIL.get(m, 0.0) <= now_after
                and _MODEL_COOLDOWN_UNTIL.get(m, 0.0) <= now_after + 3600.0
            ]
            if not next_models:
                break
            backoff_sec = _TRANSIENT_RETRY_BACKOFFS[round_idx]
            logger.warning(
                "Todos los modelos sufrieron fallos transitorios/cuota (ronda %d/%d). Esperando %.0fs para reintentar %s...",
                round_idx + 1,
                max_rounds,
                backoff_sec,
                next_models,
            )
            time.sleep(backoff_sec)
            round_models = next_models
        else:
            break

    raise RuntimeError(f"Todos los modelos de la cadena de failover fallaron. Último error: {last_error}")


class AiHorecaGraphNodes:
    """Contenedor de nodos del grafo agéntico con instancia compartida de Qdrant VectorStore."""

    def __init__(self, vector_store: Optional[AiHorecaVectorStore] = None) -> None:
        self.vector_store = vector_store or AiHorecaVectorStore()
        self.indexed_territories = get_indexed_territories()

    def analyze_and_route_node(self, state: LegalGraphState) -> LegalGraphState:
        """Nodo 0 + 1 + 2: Guardrail + Gatekeeper + Resolución de Correferencia Multi-Turno + Traductor ALEH VI."""
        t0 = time.perf_counter()
        query = state.get("query", "").strip()
        history = state.get("conversation_history") or []
        slots = SessionContextSlots.model_validate(state.get("session_slots") or {})

        # 0. Atajo determinista CPU para saludos y despedidas conversacionales aislados (0 tokens, latencia <1ms)
        if not slots.pending_clarification_query and _GREETING_OR_FAREWELL_RE.match(query):
            elapsed_ms = round((time.perf_counter() - t0) * 1000, 2)
            timings = dict(state.get("node_timings_ms") or {})
            timings["analyze_and_route"] = elapsed_ms
            models_used = dict(state.get("models_used") or {})
            models_used["analyze_and_route"] = "cpu_deterministic_shortcut"
            return {
                "effective_query": query,
                "intent": "HOSPITALITY_CORE",
                "motivo_clasificacion": "Saludo o cortesía inicial sin consulta jurídica (atajo determinista CPU)",
                "provincia_detectada": None,
                "territorio_normalizado": slots.active_territorio,
                "territorios_normalizados": [slots.active_territorio] if slots.active_territorio else [],
                "requiere_consulta_normativa_bbdd": False,
                "requiere_convenio_provincial": False,
                "requiere_puesto_o_categoria": False,
                "es_comparativa_global": False,
                "respuesta_conversacional_directa": None,
                "aviso_ambiguedad_geografica": None,
                "datos_completos": False,
                "route_decision": "ask_clarification",
                "oficio_coloquial_detectado": slots.active_oficio_coloquial,
                "categoria_profesional_aleh": slots.active_categoria_aleh,
                "area_funcional_aleh": slots.active_area_funcional_aleh,
                "query_busqueda_hibrida": query,
                "aspectos_a_resolver": [],
                "requiere_tablas_salariales": False,
                "condiciones_activas": dict(slots.active_condiciones or {}),
                "node_timings_ms": timings,
                "models_used": models_used,
            }

        supported_inline, _ = _format_supported_territories_display(self.indexed_territories)
        indexed_list_str = (
            f"{', '.join(sorted(self.indexed_territories))} "
            f"(cobertura legible: {supported_inline.replace('**', '')})"
        )

        system_instruction = (
            "Eres un Arquitecto Jurídico Laboral experto en el Sector de Hostelería y Turismo de España.\n"
            "Tu misión es ejecutar simultáneamente 4 tareas de alta precisión:\n"
            "1. RESOLUCIÓN DE CORREFERENCIA Y PROGRESIÓN CONVERSACIONAL (SIN RE-PREGUNTAR LO YA RESUELTO):\n"
            "   - CASO A (Desbloqueo de aclaración pendiente): Si en `SLOTS ACTIVOS DE LA SESIÓN` existe `pending_clarification_query` (una consulta previa que quedó "
            "detenida esperando provincia, puesto de trabajo o ambos) y el mensaje actual del usuario aporta el dato que faltaba (ej. 'Trabajo en Madrid', 'Es camarera', 'De cocinero en León'), "
            "clasifica como 'HOSPITALITY_CORE' (o 'UNSUPPORTED_PROVINCE' si la provincia no está soportada) y fusiona la pregunta pendiente "
            "con los datos conocidos de la sesión y el nuevo dato aportado en `consulta_autocontenida_resuelta`.\n"
            "   - CASO B (Repregunta, seguimiento, enmienda acumulativa o cambio de ámbito en conversación activa): Si `pending_clarification_query` es null y el usuario plantea una repregunta, "
            "seguimiento o cambio de ámbito geográfico, el `MENSAJE ACTUAL` prevalece sobre los slots previos. Distingue estrictamente dos subcasos:\n"
            "     * **B.1 Nueva pregunta o cambio de tema**: Si plantea una duda nueva e independiente, reescribe únicamente esa nueva duda heredando solo los datos persistentes no modificados (territorio, puesto y `active_condiciones`). NUNCA arrastres preguntas independientes ya respondidas en turnos anteriores.\n"
            "     * **B.2 Enmienda acumulativa / queja por omisión**: Si el usuario reclama un elemento omitido o pide completar/reformatear la respuesta inmediatamente anterior (ej. 'no me has puesto el nocturno', 'te faltó el plus X', 'hazlo también prorrateado y sin prorratear'), FUSIONA obligatoriamente en `consulta_autocontenida_resuelta` y en `aspectos_a_resolver` los puntos del turno previo junto con el elemento omitido para entregar la respuesta completa sin perder contexto.\n"
            "     * **REESCRITURA NEUTRA ANTE PREGUNTAS CERRADAS**: Cuando el usuario pregunte por un dato cerrado ('¿hasta qué día exacto?', '¿cuál es el importe exacto?'), redacta `consulta_autocontenida_resuelta` de forma neutra sin presuponer que la norma estatal contiene un día o valor fijo concreto (ej. 'si la normativa fija una fecha límite concreta y qué criterio legal aplica').\n"
            "     * Si el usuario menciona una nueva provincia o solicita comparar varias provincias (ej. '¿y en Madrid?', 'compara con Barcelona'), devuelve TODAS las provincias del turno actual en `provincias_detectadas_en_turno_actual`. Si aporta un parámetro cuantitativo, temporal o contractual en seguimiento a un derecho tratado en la sesión, formula `consulta_autocontenida_resuelta` exigiendo el cálculo numérico exacto resultante.\n\n"
            "2. GUARDRAIL DE DOMINIO Y DECISIÓN DE ACCESO A LA BASE DE DATOS NORMATIVA (`requiere_consulta_normativa_bbdd`):\n"
            "   - Clasifica como 'OUT_OF_SCOPE' cualquier consulta no legal o ajena al derecho laboral de hostelería/restauración/alojamiento/turismo "
            "(ej. temas generales no jurídicos, recetas, medicina, programación, o consultas legales de otras ramas como accidentes de tráfico, herencias, divorcios, o convenios de otros sectores como metal/construcción/comercio general) y marca `requiere_consulta_normativa_bbdd = False`.\n"
            f"   - Clasifica como 'UNSUPPORTED_PROVINCE' si la consulta es de hostelería pero el territorio aplicable es una provincia española "
            f"NO incluida en los territorios indexados actuales ({indexed_list_str}) y marca `requiere_consulta_normativa_bbdd = False`.\n"
            "   - Clasifica como 'HOSPITALITY_CORE' si el mensaje se enmarca en una conversación laboral de hostelería/turismo/catering/reparto de comida (incluyendo peticiones de formato o exportación como 'resúmemelo en PDF/Word/Excel' sobre lo ya hablado en la sesión):\n"
            "     * Marca `requiere_consulta_normativa_bbdd = True` SIEMPRE que exista una duda jurídico-laboral, una petición de comprobación en convenio/ET/ALEH o una **objeción que cuestione una regla legal, plazo, fecha, cálculo o contradicción entre turnos previos** (también cuando el mensaje actual aporte un dato para desbloquear `pending_clarification_query`).\n"
            "     * Marca `requiere_consulta_normativa_bbdd = False` ÚNICAMENTE cuando el mensaje sea puramente conversacional o de formato/exportación y NO requiera nueva búsqueda jurídica ni desbloquee una pregunta pendiente:\n"
            "       - En saludos iniciales, presentaciones personales sin pregunta, agradecimientos o despedidas puros: deja `respuesta_conversacional_directa = null`.\n"
            "       - En peticiones de exportación/formato (PDF, Word, Excel, correo) sobre una conversación activa: responde educadamente en `respuesta_conversacional_directa` explicando que AiHoreca no genera ficheros descargables directamente, pero ofreciendo redactar aquí un resumen estructurado en Markdown listo para copiar o imprimir como PDF (SIN inventar cifras).\n"
            "       - En aclaraciones estrictamente meta sobre **datos personales o contexto geográfico asumido del usuario** (ej. '¿por qué asumiste Ponferrada?', 'yo no trabajo en cocina, soy de sala'): rellena `respuesta_conversacional_directa` de forma breve (PROHIBIDO citar artículos, normas concretas, importes, porcentajes o plazos legales). Si cuestiona el contenido jurídico o una contradicción de plazos/reglas, marca `requiere_consulta_normativa_bbdd = True`.\n\n"
            "3. GATEKEEPER CONTEXTUAL GENERALISTA (PROVINCIA Y PUESTO/CATEGORÍA):\n"
            "   - `provincias_detectadas_en_turno_actual`: Identifica por contexto semántico TODAS las **provincias españolas donde se ubican físicamente el/los centro(s) de trabajo** mencionados en el `MENSAJE ACTUAL`, como lista en minúsculas y sin tildes (ej. `['madrid']`, o `['madrid', 'leon']` en comparativas).\n"
            "     * Si el usuario menciona uno o varios municipios, localidades o comarcas (incluso con errores tipográficos), resuelve y devuelve TODAS sus provincias administrativas oficiales dentro de la lista.\n"
            "     * **REGLA DE TOPÓNIMOS HOMÓNIMOS O INCOMPLETOS (DESAMBIGUACIÓN CONTEXTUAL):** Rellena `aviso_ambiguedad_geografica` **ÚNICAMENTE** cuando el `MENSAJE ACTUAL` mencione literalmente el nombre de un topónimo/localidad ambiguo o incompleto; si el usuario NO nombró ningún topónimo propio en este turno (ej. dice genéricamente 'mi localidad', 'mi pueblo', 'mi ciudad'), deja obligatoriamente `aviso_ambiguedad_geografica = null`.\n"
            "       - Si lo nombró y en `SLOTS ACTIVOS DE LA SESIÓN` existe un territorio compatible, mantén esa provincia y describe brevemente la asunción y 2–3 alternativas en `aviso_ambiguedad_geografica` (sin cifras ni porcentajes).\n"
            "       - Si lo nombró y NO hay territorio activo compatible, devuelve `provincias_detectadas_en_turno_actual = []` y pide aclaración en `aviso_ambiguedad_geografica`.\n"
            "     * **REGLA DE DESAMBIGUACIÓN ENTIDAD vs. JURISDICCIÓN**: Distingue siempre entre la ubicación geográfica real del centro de trabajo y los nombres comerciales de negocios, marcas, cadenas o calles que contengan topónimos. Si existe ambigüedad sobre la ubicación geográfica real o si no se menciona ubicación en este turno, devuelve `[]`.\n"
            "   - `requiere_convenio_provincial`: Marca `True` SIEMPRE que la consulta trate sobre salarios, tablas salariales, sueldos, pluses, "
            "nocturnidad, horas extra, vacaciones, jornada anual, descansos, licencias/permisos retribuidos, bajas médicas (complemento IT), "
            "categorías/clases de establecimientos del convenio o régimen concreto de un centro de trabajo. "
            "Marca `False` cuando la consulta verse exclusivamente sobre normativa estatal general (Estatuto de los Trabajadores o VI ALEH) sin depender de cuantías o reglas provinciales: en particular, **clasificación profesional/áreas funcionales, periodo de prueba estatal si no se piden mejoras locales y TODO el régimen disciplinario (faltas leves/graves/muy graves, impuntualidad, escala de sanciones, prescripción — Cap. VIII del VI ALEH)** son competencia reservada estatal (`requiere_convenio_provincial = False`, `requiere_puesto_o_categoria = False`).\n"
            "   - `requiere_puesto_o_categoria`: Marca `True` cuando para responder la pregunta con exactitud sea imprescindible saber el puesto o categoría profesional del trabajador "
            "(ej. consultar cuál es su sueldo/salario base, calcular el precio de su hora extra, nivel salarial o periodo de prueba según grupo profesional). "
            "Si la consulta incluye varias preguntas y al menos una de ellas depende del puesto (ej. pregunta por el sueldo Y por las pagas extras), marca `True`. "
            "Marca `False` cuando TODA la consulta sea general del convenio o estatuto y aplique igual a todos los puestos (ej. vacaciones anuales, pagas extras, jornada máxima anual, permisos generales) "
            "o cuando el usuario pida expresamente únicamente las **reglas, fórmulas o porcentajes generales** sin concretar importes por categoría.\n"
            "   - `es_comparativa_global`: Marca `True` si el usuario solicita una comparativa general o abierta entre todas las provincias "
            "('de cada provincia', 'todas las provincias', 'qué provincia paga más') o si indica explícitamente que no trabaja en una provincia concreta o que 'da igual la provincia'. "
            "En esos casos de solicitud abierta sobre todas las provincias (sin enumerar un subconjunto acotado), deja `provincias_detectadas_en_turno_actual = []` porque el sistema expandirá automáticamente todos los convenios indexados.\n\n"
            "4. TRADUCTOR DE OFICIOS COLOQUIALES AL VI ALEH (PROHIBIDO ADIVINAR EL PUESTO POR EL TIPO DE NEGOCIO):\n"
            "   - **REGLA ESTRICTA**: Si el usuario solo menciona el tipo de establecimiento ('trabaja en un bar', 'en un restaurante', 'en un hotel', 'en una cafetería') pero **NO especifica qué puesto u oficio desempeña** (ni consta en `SLOTS ACTIVOS DE LA SESIÓN`), DEBES dejar `oficio_coloquial_detectado = null` y `categoria_profesional_aleh = null`. Jamás des por hecho ni inventes un puesto.\n"
            "   - Cuando el usuario SÍ indique un puesto u oficio (en el turno actual o heredado de los slots de la sesión), mapéalo a su denominación técnica en el VI ALEH:\n"
            "     * 'friegaplatos' / 'office' / 'pica' -> 'Auxiliar de limpieza / Marmitón / Freganchín (Área Funcional 2ª Cocina o 3ª Restauración, Grupo Profesional III / Nivel salarial inferior)'\n"
            "     * 'pinche' / 'ayudante de cocina' -> 'Ayudante/a de cocina / Auxiliar de cocina (Área Funcional 2ª Cocina y Economato, Grupo Profesional II/III)'\n"
            "     * 'cocinero' -> 'Cocinero/a (Área Funcional 2ª Cocina y Economato, Grupo Profesional II)'\n"
            "     * 'chef' / 'jefe de cocina' / 'jefe de partida' -> 'Jefe/a de cocina / Segundo/a Jefe/a de cocina / Jefe/a de partida (Área Funcional 2ª Cocina y Economato, Grupos Profesionales I y II)'\n"
            "     * 'camarero' / 'camarera' / 'chico de barra' / 'mesero' -> 'Camarero/a, Sumiller, Barman o Ayudante/a de camarero/a (Área Funcional 3ª Restauración, Grupo Profesional II/III)'\n"
            "     * 'rider' / 'repartidor' / 'delivery' -> 'Repartidor/a de comida a domicilio (Área Funcional 3ª Restauración / Disposición Adicional ALEH y Convenio Provincial)'\n"
            "     * 'camarera de pisos' / 'kelly' / 'limpiadora de habitaciones' -> 'Camarero/a de pisos / Auxiliar de pisos y limpieza (Área Funcional 4ª Pisos y Limpieza, Grupos Profesionales II y III)'\n"
            "     * 'recepcionista' / 'botones' / 'conserje' -> 'Recepcionista / Conserje / Auxiliar de recepción y conserjería (Área Funcional 1ª Recepción, Conserjería, Relaciones Públicas, Administración y Gestión)'\n"
            "     * 'mantenimiento' / 'socorrista' / 'animador' -> 'Área Funcional 5ª (Mantenimiento y Servicios Auxiliares) o Área Funcional 6ª (Servicios Complementarios)'\n"
            "   - Construye `query_busqueda_hibrida` combinando los conceptos clave de `consulta_autocontenida_resuelta` (incluyendo siempre el tipo y categoría/estrellas/tenedores del establecimiento si se menciona), la categoría oficial del ALEH, el área funcional "
            "y el territorio aplicable (NOTA: incluye los términos 'tablas salariales salario base gratificaciones extraordinarias pagas extras' cuando el turno actual pregunte por sueldos, salarios, nómina, retribuciones o cálculo de horas extras).\n\n"
            "5. PLANIFICACIÓN ESTRUCTURADA, GATING DE TABLAS Y MEMORIA DE CONDICIONES:\n"
            "   - `aspectos_a_resolver`: enumera hasta 5 conceptos normativos concretos necesarios para resolver íntegramente este turno (incluyendo elementos estructuralmente inseparables como nº de pagas/prorrateo y pluses aplicables al caso cuando se pide retribución, o cada escenario de una comparativa `A vs B`).\n"
            "   - `requiere_tablas_salariales`: `True` si hace falta consultar cuantías o niveles de tablas salariales; `False` en dudas puramente conceptuales (ámbito de aplicación, vigencia, permisos, régimen disciplinario) aunque mencionen 'tablas' o 'salario'.\n"
            "   - `condiciones_activas_actualizadas`: mantén actualizadas de forma compacta las condiciones vigentes del caso (jornada, horario/nocturnidad, establecimiento, modalidad, antigüedad), conservando las previas de `active_condiciones` que sigan vigentes."
        )

        compact_history = SessionMemoryStore.compact_history_for_router(history)
        prompt = (
            f"SLOTS ACTIVOS DE LA SESIÓN (WORKING MEMORY): {json.dumps(slots.model_dump(), ensure_ascii=False)}\n"
            f"VENTANA COMPACTA DE TURNOS RECIENTES: {json.dumps(compact_history, ensure_ascii=False)}\n"
            f"MENSAJE ACTUAL DEL USUARIO: {query}\n"
            f"TERRITORIOS SOPORTADOS EN ÍNDICE QDRANT: {indexed_list_str}"
        )

        step_usage: list[dict[str, Any]] = []
        analysis, model_used = _call_structured_llm(
            prompt=prompt,
            schema=QueryAnalysisSchema,
            preferred_model=GEMINI_LITE_MODEL,
            system_instruction=system_instruction,
            temperature=0.0,
            usage_out=step_usage,
            step_name="analyze_and_route",
            timeout_ms=10000,
            thinking_level="minimal",
        )

        # 1. Resolución de Provincias (list[str]) con Precedencia Temporal Estricta (Turno Actual > Slots) y Comparativas Sin Tope:
        canonical_all = _canonical_indexed_territories(self.indexed_territories)

        def _parse_prov_items(raw_items: list[str]) -> list[str]:
            out_provs: list[str] = []
            seen_p: set[str] = set()
            for item in raw_items:
                item_norm = _normalize_text(str(item or "")).strip(" _")
                if item_norm == ALL_TERRITORIES_SENTINEL:
                    for c_terr in canonical_all:
                        if c_terr not in seen_p:
                            seen_p.add(c_terr)
                            out_provs.append(c_terr)
                    continue
                for tok in re.split(r"[,/|·;()]|\s+y\s+", str(item or "")):
                    canon = _canonicalize_llm_province(tok.strip(" _"))
                    if canon == ALL_TERRITORIES_SENTINEL:
                        for c_terr in canonical_all:
                            if c_terr not in seen_p:
                                seen_p.add(c_terr)
                                out_provs.append(c_terr)
                        continue
                    if canon and canon not in seen_p:
                        seen_p.add(canon)
                        out_provs.append(canon)
            return out_provs

        aviso_geo = (getattr(analysis, "aviso_ambiguedad_geografica", None) or "").strip() or None
        if aviso_geo and re.search(
            r"(?i)no\s+has\s+especificado|no\s+se\s+ha\s+indicado|falta\s+especificar",
            aviso_geo,
        ):
            aviso_geo = None

        current_turn_provs = _collapse_multiprovincial_territories(
            _parse_prov_items(list(analysis.provincias_detectadas_en_turno_actual or [])),
            self.indexed_territories,
        )
        is_global_request_in_turn = bool(
            getattr(analysis, "es_comparativa_global", False)
            or _GLOBAL_COMPARISON_RE.search(query)
        )
        is_all_indexed = False
        if current_turn_provs:
            if canonical_all and set(canonical_all).issubset(set(current_turn_provs)):
                candidate_provs = list(canonical_all)
                is_all_indexed = True
            else:
                candidate_provs = current_turn_provs
        elif is_global_request_in_turn and analysis.intent != "OUT_OF_SCOPE" and not aviso_geo:
            candidate_provs = list(canonical_all)
            is_all_indexed = bool(canonical_all)
        elif aviso_geo:
            # Topónimo homónimo sin coincidencia en el territorio activo: nunca heredar silenciosamente
            candidate_provs = []
        else:
            raw_slot_terr = (slots.active_territorio or "").strip()
            if raw_slot_terr.lower() == ALL_TERRITORIES_SENTINEL:
                candidate_provs = list(canonical_all)
                is_all_indexed = bool(canonical_all)
            else:
                candidate_provs = _collapse_multiprovincial_territories(
                    _parse_prov_items([raw_slot_terr] if raw_slot_terr else []),
                    self.indexed_territories,
                )
                if canonical_all and candidate_provs and set(canonical_all).issubset(set(candidate_provs)):
                    candidate_provs = list(canonical_all)
                    is_all_indexed = True

        raw_prov: Optional[str] = (
            None
            if not candidate_provs
            else (
                ALL_TERRITORIES_SENTINEL
                if is_all_indexed
                else (candidate_provs[0] if len(candidate_provs) == 1 else ",_".join(candidate_provs))
            )
        )

        intent = analysis.intent
        territorio_norm: Optional[str] = None
        territorios_norm_list: list[str] = []

        if intent != "OUT_OF_SCOPE" and candidate_provs:
            if all(c in self.indexed_territories for c in candidate_provs):
                intent = "HOSPITALITY_CORE"
                territorio_norm = raw_prov
                territorios_norm_list = candidate_provs
            else:
                intent = "UNSUPPORTED_PROVINCE"
                territorio_norm = raw_prov

        # 2. Resolución de Categoría Profesional ALEH (Turno actual vs Herencia de Slots)
        if analysis.cambio_de_puesto_en_turno_actual or not slots.active_categoria_aleh:
            oficio_resuelto = analysis.oficio_coloquial_detectado or slots.active_oficio_coloquial
            cat_aleh_resuelta = analysis.categoria_profesional_aleh or slots.active_categoria_aleh
            area_aleh_resuelta = analysis.area_funcional_aleh or slots.active_area_funcional_aleh
        else:
            oficio_resuelto = slots.active_oficio_coloquial or analysis.oficio_coloquial_detectado
            cat_aleh_resuelta = slots.active_categoria_aleh or analysis.categoria_profesional_aleh
            area_aleh_resuelta = slots.active_area_funcional_aleh or analysis.area_funcional_aleh

        # 3. Consulta autocontenida resuelta (fusión de pending_clarification_query o correferencia)
        effective_query = (analysis.consulta_autocontenida_resuelta or query).strip()
        if slots.pending_clarification_query and len(query.split()) <= 10:
            # Garantía determinista: si había una pregunta bloqueada y el usuario respondió con un dato corto
            # (ej. "En Madrid" o "De camarera"), aseguramos que la pregunta original no se pierda
            if slots.pending_clarification_query.lower()[:20] not in effective_query.lower():
                context_parts: list[str] = []
                if territorio_norm:
                    context_parts.append(f"Provincia: {territorio_norm}")
                if oficio_resuelto:
                    context_parts.append(f"Puesto: {oficio_resuelto}")
                suffix = f" ({', '.join(context_parts)})" if context_parts else f" ({query})"
                effective_query = f"{slots.pending_clarification_query}{suffix}"

        # 4. Decisión determinista de enrutamiento (Acceso a BBDD + Gatekeeper de Provincia y Puesto/Categoría)
        has_pending = bool(slots.pending_clarification_query)
        was_unsupported_reclassified = (
            analysis.intent == "UNSUPPORTED_PROVINCE" and intent == "HOSPITALITY_CORE"
        )
        requiere_bbdd = bool(
            analysis.requiere_consulta_normativa_bbdd
            or has_pending
            or was_unsupported_reclassified
        )
        missing_prov = bool(analysis.requiere_convenio_provincial and not territorio_norm)
        missing_role = bool(analysis.requiere_puesto_o_categoria and not cat_aleh_resuelta)
        is_global_comp = bool(is_all_indexed)

        if intent in ("OUT_OF_SCOPE", "UNSUPPORTED_PROVINCE"):
            requiere_bbdd = False
            datos_completos = False
            route_decision: RouteDecision = "block_out_of_scope"
        elif not requiere_bbdd or missing_prov or missing_role:
            datos_completos = False
            route_decision = "ask_clarification"
        else:
            datos_completos = True
            route_decision = "parallel_retrieve"

        elapsed_ms = round((time.perf_counter() - t0) * 1000, 1)
        timings = dict(state.get("node_timings_ms") or {})
        timings["analyze_and_route"] = elapsed_ms
        models_used = dict(state.get("models_used") or {})
        models_used["analyze_and_route"] = model_used

        direct_conv_reply = (
            (getattr(analysis, "respuesta_conversacional_directa", None) or "").strip() or None
            if (intent == "HOSPITALITY_CORE" and not requiere_bbdd)
            else None
        )
        if direct_conv_reply and re.search(
            r"(?i)"
            r"\bart(?:[íi]culo|\.)\s*\d+"
            r"|\b(?:estatuto\s+de\s+los\s+trabajadores|vi\s+aleh|\baleh\b|convenio\s+(?:colectivo\s+)?(?:provincial\s+)?de\s+[a-záéíóúñ]{3,})\b"
            r"|\b\d{1,2}\s+de\s+(?:enero|febrero|marzo|abril|mayo|junio|julio|agosto|septiembre|octubre|noviembre|diciembre)\b"
            r"|\b\d+(?:[.,]\d+)?\s*(?:€|euros?|%|por\s+ciento)\b"
            r"|\b(?:plazo|l[íi]mite)\s+m[áa]ximo\s+legal|inter[ée]s\s+por\s+mora\b",
            direct_conv_reply,
        ):
            logger.info(
                "Guarda CPU: anulado cortocircuito directo del router por contener contenido jurídico/cuantitativo verificable."
            )
            direct_conv_reply = None
            requiere_bbdd = True
            datos_completos = not (missing_prov or missing_role)
            route_decision = "ask_clarification" if (missing_prov or missing_role) else "parallel_retrieve"

        aspectos_resueltos: list[str] = []
        seen_asp: set[str] = set()
        for raw_asp in (getattr(analysis, "aspectos_a_resolver", None) or []):
            asp_clean = re.sub(r"\s+", " ", str(raw_asp or "")).strip()
            asp_key = _normalize_text(asp_clean)
            if asp_clean and asp_key not in seen_asp:
                seen_asp.add(asp_key)
                aspectos_resueltos.append(asp_clean)
                if len(aspectos_resueltos) >= 5:
                    break

        raw_cond_upd = getattr(analysis, "condiciones_activas_actualizadas", None)
        if isinstance(raw_cond_upd, list):
            condiciones_activas: dict[str, str] = {}
            for idx_c, entry in enumerate(raw_cond_upd, start=1):
                txt = str(entry or "").strip()
                if not txt:
                    continue
                if ":" in txt:
                    k_part, v_part = txt.split(":", 1)
                    k_clean, v_clean = k_part.strip(), v_part.strip()
                    if k_clean and v_clean:
                        condiciones_activas[k_clean] = v_clean
                else:
                    condiciones_activas[f"condicion_{idx_c}"] = txt
        elif isinstance(raw_cond_upd, dict):
            condiciones_activas = {
                str(k).strip(): str(v).strip()
                for k, v in raw_cond_upd.items()
                if str(k).strip() and str(v).strip()
            }
        else:
            condiciones_activas = dict(slots.active_condiciones or {})

        req_tablas = getattr(analysis, "requiere_tablas_salariales", None)

        return {
            "effective_query": effective_query,
            "intent": intent,
            "motivo_clasificacion": analysis.motivo_clasificacion,
            "provincia_detectada": raw_prov,
            "territorio_normalizado": territorio_norm,
            "territorios_normalizados": territorios_norm_list,
            "requiere_consulta_normativa_bbdd": requiere_bbdd,
            "requiere_convenio_provincial": analysis.requiere_convenio_provincial,
            "requiere_puesto_o_categoria": analysis.requiere_puesto_o_categoria,
            "es_comparativa_global": is_global_comp,
            "respuesta_conversacional_directa": direct_conv_reply,
            "aviso_ambiguedad_geografica": aviso_geo,
            "datos_completos": datos_completos,
            "route_decision": route_decision,
            "oficio_coloquial_detectado": oficio_resuelto,
            "categoria_profesional_aleh": cat_aleh_resuelta,
            "area_funcional_aleh": area_aleh_resuelta,
            "query_busqueda_hibrida": analysis.query_busqueda_hibrida or effective_query,
            "aspectos_a_resolver": aspectos_resueltos,
            "requiere_tablas_salariales": req_tablas,
            "condiciones_activas": condiciones_activas,
            "node_timings_ms": timings,
            "models_used": models_used,
            "usage_events": step_usage,
        }

    def block_out_of_scope_node(self, state: LegalGraphState) -> LegalGraphState:
        """Nodo de Bloqueo Determinista (0 tokens de generación): rechaza consultas ajenas o provincias no indexadas."""
        t0 = time.perf_counter()
        intent = state.get("intent", "OUT_OF_SCOPE")
        prov = state.get("provincia_detectada")

        supported_inline, _ = _format_supported_territories_display(self.indexed_territories)

        if intent == "UNSUPPORTED_PROVINCE" and prov:
            prov_pretty = _pretty_territory_label(prov)
            msg = (
                f"### Aviso de Cobertura Territorial\n\n"
                f"He detectado que tu consulta pertenece al ámbito laboral de **Hostelería**, pero hace referencia a **{prov_pretty}**.\n\n"
                f"- **Estado actual del índice normativo**: Están indexados y verificados los convenios colectivos de "
                f"{supported_inline}, además de las dos normas estatales "
                f"(**Estatuto de los Trabajadores** y **VI Acuerdo Laboral Estatal de Hostelería — ALEH VI**).\n"
                f"- **Por rigor jurídico (Cero Alucinación)**: No puedo aplicarte tablas salariales ni condiciones de otra provincia ni responderte solo con el Estatuto de los Trabajadores "
                f"ocultando las mejoras del Convenio Colectivo de {prov_pretty}.\n\n"
                f"Si deseas consultar únicamente la **clasificación profesional estatal (Áreas Funcionales del VI ALEH)** o los **mínimos generales del Estatuto de los Trabajadores**, "
                f"indícalo expresamente o realiza tu consulta para uno de los territorios disponibles ({supported_inline})."
            )
        else:
            msg = (
                "### Consulta Fuera del Dominio de Especialización\n\n"
                "Soy **AiHoreca**, un asistente jurídico-laboral especializado exclusivamente en el **Sector de Hostelería y Turismo en España**.\n\n"
                f"- **Motivo de bloqueo**: {state.get('motivo_clasificacion', 'La consulta no pertenece al ámbito laboral de hostelería.')}\n"
                f"- **Ámbito de este RAG**: Resuelvo consultas sobre el **Estatuto de los Trabajadores**, el **VI Acuerdo Laboral Estatal de Hostelería (ALEH VI)** y los **Convenios Colectivos de Hostelería** indexados ({supported_inline}).\n"
                "- **No soportado**: Consultas no jurídicas, otras ramas del Derecho (civil, penal, tráfico, mercantil, fiscal) o convenios colectivos de otros sectores."
            )

        elapsed_ms = round((time.perf_counter() - t0) * 1000, 2)
        timings = dict(state.get("node_timings_ms") or {})
        timings["block_out_of_scope"] = elapsed_ms

        return {
            "final_response": msg,
            "retrieved_docs": [],
            "audit_report": AuditReport(
                passed=True,
                has_explicit_citations=False,
                verified_numbers=[],
                unverified_numbers=[],
                warnings=["Bloqueo determinista activado correctamente en Guardrail de Entrada."],
            ).model_dump(),
            "node_timings_ms": timings,
        }

    def ask_clarification_node(self, state: LegalGraphState) -> LegalGraphState:
        """Nodo de Clarificación HITL (0 tokens extra): solicita la provincia, el puesto de trabajo o ambos cuando son indispensables."""
        t0 = time.perf_counter()
        terr = state.get("territorio_normalizado")
        oficio = state.get("oficio_coloquial_detectado")
        cat_aleh = state.get("categoria_profesional_aleh")
        area_aleh = state.get("area_funcional_aleh")
        requiere_bbdd = bool(state.get("requiere_consulta_normativa_bbdd", True))
        req_prov = bool(state.get("requiere_convenio_provincial", True))
        req_role = bool(state.get("requiere_puesto_o_categoria", False))

        missing_prov = req_prov and not terr
        missing_role = req_role and not cat_aleh

        aleh_note = ""
        if cat_aleh or area_aleh:
            aleh_note = (
                f"\n\n> **Adelanto de encuadramiento estatal (VI ALEH)**: "
                f"El puesto mencionado (*{oficio or 'indicado'}*) se encuadra a nivel estatal como **{cat_aleh or 'personal operativo'}** "
                f"dentro del **{area_aleh or 'Área Funcional correspondiente del VI ALEH'}**."
            )

        _, supported_bullets = _format_supported_territories_display(self.indexed_territories)
        territories_block = (
            " · ".join(b.removeprefix("- ").strip() for b in supported_bullets)
            if len(supported_bullets) > 8
            else "\n".join(supported_bullets)
        )

        direct_conv_reply = (state.get("respuesta_conversacional_directa") or "").strip()
        aviso_geo = (state.get("aviso_ambiguedad_geografica") or "").strip()

        if not requiere_bbdd:
            if direct_conv_reply:
                msg = direct_conv_reply
                warn_msg = "Respuesta conversacional directa ante aclaración u objeción del usuario (0 llamadas a BBDD)."
            else:
                profile_parts: list[str] = []
                if terr:
                    scope_label = _format_territory_scope_label(
                        terr,
                        state.get("territorios_normalizados"),
                        self.indexed_territories,
                    )
                    profile_parts.append(f"territorio **{scope_label}**")
                if oficio or cat_aleh:
                    profile_parts.append(f"puesto **{oficio or cat_aleh}**")
                profile_note = (
                    f"\n\nHe tomado nota de tu contexto activo ({', '.join(profile_parts)})."
                    if profile_parts
                    else ""
                )
                msg = (
                    "### ¡Hola! Soy AiHoreca — Asistente Jurídico-Laboral de Hostelería\n\n"
                    "Estoy especializado en resolver dudas laborales del **Sector de Hostelería y Turismo en España** "
                    "cruzando el **Estatuto de los Trabajadores**, el **VI Acuerdo Laboral Estatal de Hostelería (ALEH VI)** "
                    "y los **Convenios Colectivos Provinciales y Autonómicos**."
                    f"{profile_note}"
                    f"{aleh_note}\n\n"
                    "**¿Qué consulta laboral necesitas resolver?** *(Para cálculos de salario, jornada, vacaciones o permisos, "
                    "indícame tu **provincia/localidad** y tu **puesto de trabajo**):*\n"
                    f"{territories_block}"
                )
                warn_msg = "Cortocircuito conversacional activado (sin pregunta normativa concreta: 0 llamadas a BBDD)."
        elif missing_prov and missing_role:
            geo_note = f"\n\n> **Desambiguación geográfica:** {aviso_geo}" if aviso_geo else ""
            msg = (
                "### Información Requerida para el Cálculo (Provincia y Puesto de Trabajo)\n\n"
                "Para darte una respuesta jurídicamente exacta y sin asumir datos que alterarían las cifras, **necesito conocer dos datos básicos**:\n\n"
                "1. **¿En qué provincia o localidad está ubicado el centro de trabajo?** (Cada provincia tiene su propio Convenio Colectivo de Hostelería con tablas salariales, número de pagas extras y jornada anual propios).\n"
                "2. **¿Qué puesto u oficio desempeña dentro del establecimiento?** (Por ejemplo: *camarero/a, ayudante de camarero/a, cocinero/a, ayudante de cocina/pinche, friegaplatos/limpieza, recepcionista...*, ya que el salario base varía según el Grupo Profesional y Nivel salarial)."
                f"{geo_note}\n\n"
                "**Territorios disponibles actualmente en el índice:**\n"
                f"{territories_block}"
            )
            warn_msg = "Gatekeeper contextual detuvo la consulta por falta de provincia y puesto de trabajo."
        elif missing_role and not missing_prov:
            terrs_list = list(state.get("territorios_normalizados") or [])
            scope_label = _format_territory_scope_label(terr, terrs_list, self.indexed_territories)
            is_multi_scope = (
                (terr or "").strip().lower() == ALL_TERRITORIES_SENTINEL
                or len(terrs_list) > 1
                or ("," in (terr or ""))
            )
            if is_multi_scope:
                msg = (
                    f"### Puesto de Trabajo Requerido (Comparativa — {scope_label})\n\n"
                    f"He registrado el ámbito territorial solicitado: **{scope_label}** (sin tope de provincias).\n\n"
                    "Como la consulta solicita importes o cálculos que dependen de la categoría retributiva, "
                    "**necesito saber qué puesto u oficio deseas comparar** para calcular las cifras exactas sin asumir datos:\n\n"
                    "- **Sala / Barra:** Camarero/a (Grupo II), Ayudante de camarero/a (Grupo III), Barman/Sumiller.\n"
                    "- **Cocina:** Jefe/a de cocina (Grupo I), Cocinero/a (Grupo II), Ayudante de cocina / Pinche (Grupo III).\n"
                    "- **Limpieza / Pisos / Recepción:** Auxiliar de limpieza / Friegaplatos (Grupo III), Camarero/a de pisos, Recepcionista.\n\n"
                    "**¿Qué puesto o categoría profesional quieres que compare?** *(También puedes responderme pidiendo **solo las reglas o porcentajes generales** sin concretar puesto y generaré la comparativa completa).*"
                )
            else:
                msg = (
                    f"### Puesto de Trabajo Requerido (Convenio de Hostelería — {scope_label})\n\n"
                    f"He registrado que el centro de trabajo se encuentra en la provincia/territorio de **{scope_label}**.\n\n"
                    "Sin embargo, para calcular el **sueldo exacto o las condiciones retributivas** sin adivinar datos, "
                    "**necesito saber qué puesto u oficio desempeña** dentro del establecimiento.\n\n"
                    "En un establecimiento de hostelería coexisten distintos Grupos Profesionales y niveles salariales según la función:\n"
                    "- **Sala / Barra:** Camarero/a (Grupo II), Ayudante de camarero/a (Grupo III), Barman/Sumiller.\n"
                    "- **Cocina:** Jefe/a de cocina (Grupo I), Cocinero/a (Grupo II), Ayudante de cocina / Pinche (Grupo III).\n"
                    "- **Limpieza / Servicios auxiliares:** Auxiliar de limpieza / Friegaplatos (Grupo III), Camarero/a de pisos.\n\n"
                    "**¿Cuál es su puesto o categoría profesional?** *(Respóndeme directamente con el puesto y calcularé al instante su tabla salarial aplicable en "
                    f"{scope_label}, o indícame si buscas solo las **reglas o porcentajes generales** sin concretar categoría).*"
                )
            warn_msg = f"Gatekeeper contextual detuvo la consulta en {scope_label} por falta de puesto/categoría profesional."
        elif aviso_geo:
            msg = (
                "### Desambiguación Territorial Requerida\n\n"
                f"{aviso_geo}"
                f"{aleh_note}\n\n"
                "**¿De cuál de los territorios disponibles se trata?**\n"
                f"{territories_block}"
            )
            warn_msg = "Gatekeeper contextual solicitó desambiguar topónimo homónimo sin heredar territorio previo."
        else:
            msg = (
                "### Información Territorial Requerida\n\n"
                "Para darte una respuesta jurídicamente exacta y sin inventar cifras, **necesito saber en qué provincia trabajas**.\n\n"
                "En el sector de hostelería en España:\n"
                "1. El **Estatuto de los Trabajadores** fija únicamente los mínimos legales estatales.\n"
                "2. El **VI Acuerdo Laboral Estatal de Hostelería (ALEH VI)** regula las Áreas Funcionales, Grupos Profesionales y el régimen disciplinario.\n"
                "3. Sin embargo, **las tablas salariales, pluses (nocturnidad, transporte, manutención), jornada anual, descansos y días de vacaciones/licencias** "
                "dependen directamente de tu **Convenio Colectivo Provincial o Autonómico**."
                f"{aleh_note}\n\n"
                "**¿En cuál de las provincias o territorios soportados prestas servicios?**\n"
                f"{territories_block}"
            )
            warn_msg = "Gatekeeper contextual detuvo la consulta por falta de provincia obligatoria."

        elapsed_ms = round((time.perf_counter() - t0) * 1000, 2)
        timings = dict(state.get("node_timings_ms") or {})
        timings["ask_clarification"] = elapsed_ms

        return {
            "final_response": msg,
            "retrieved_docs": [],
            "audit_report": AuditReport(
                passed=True,
                has_explicit_citations=True,
                verified_numbers=[],
                unverified_numbers=[],
                warnings=[warn_msg],
            ).model_dump(),
            "node_timings_ms": timings,
        }

    @staticmethod
    def _build_retrieval_queries(state: dict[str, Any]) -> tuple[str, str, Optional[str]]:
        """Construye de forma uniforme la query enriquecida, query de rerank y contexto del puesto."""
        effective_query = state.get("effective_query") or state.get("query", "")
        enriched_query = state.get("query_busqueda_hibrida") or effective_query
        oficio = state.get("oficio_coloquial_detectado")
        cat_aleh = state.get("categoria_profesional_aleh")
        area_aleh = state.get("area_funcional_aleh")

        role_parts = [p for p in (oficio, cat_aleh, area_aleh) if p]
        role_context = " | ".join(role_parts) if role_parts else None
        rerank_query = (
            f"{effective_query} ({role_context})" if role_context else effective_query
        )
        return enriched_query, rerank_query, role_context

    def retrieve_state_layers_node(self, state: dict[str, Any]) -> dict[str, Any]:
        """Nodo B1 (Rama Send Estatal): recupera candidatos de Estatuto de los Trabajadores y VI ALEH."""
        t0 = time.perf_counter()
        enriched_query, _, role_context = self._build_retrieval_queries(state)
        step_usage: list[dict[str, Any]] = []
        docs = self.vector_store.retrieve_state_layer_candidates(
            query=enriched_query,
            top_k_per_layer=RETRIEVAL_TOP_K_PER_LAYER,
            use_cohere_rerank=True,
            role_context=role_context,
            usage_out=step_usage,
            aspectos_a_resolver=list(state.get("aspectos_a_resolver") or []),
        )
        elapsed_ms = round((time.perf_counter() - t0) * 1000, 1)
        return {
            "branch_docs": docs,
            "branch_timings": [("state_layers", elapsed_ms)],
            "usage_events": step_usage,
        }

    def retrieve_territory_node(self, state: dict[str, Any]) -> dict[str, Any]:
        """Nodo B1 (Rama Send Territorial): recupera candidatos estratificados de un único convenio."""
        t0 = time.perf_counter()
        enriched_query, rerank_query, role_context = self._build_retrieval_queries(state)
        target_terr = str(state.get("target_territorio") or "").strip().lower()
        docs: list[RetrievedDocument] = []
        step_usage: list[dict[str, Any]] = []
        if target_terr:
            docs = self.vector_store.retrieve_territory_candidates(
                query=enriched_query,
                provincia=target_terr,
                top_k_per_layer=RETRIEVAL_TOP_K_PER_LAYER,
                use_cohere_rerank=True,
                role_context=role_context,
                usage_out=step_usage,
                topic_source_query=rerank_query,
                aspectos_a_resolver=list(state.get("aspectos_a_resolver") or []),
                requiere_tablas_salariales=state.get("requiere_tablas_salariales"),
            )
        elapsed_ms = round((time.perf_counter() - t0) * 1000, 1)
        return {
            "branch_docs": docs,
            "branch_timings": [(f"territory:{target_terr or 'none'}", elapsed_ms)],
            "usage_events": step_usage,
        }

    @staticmethod
    def _doc_matches_territory_key(doc: RetrievedDocument, terr_key: str) -> bool:
        """Comprueba si un fragmento provincial pertenece al territorio solicitado (incluye autonomías multiprovinciales)."""
        if doc.capa_normativa != "convenio_provincial":
            return False
        t_norm = terr_key.lower().strip()
        if doc.matched_territorio and doc.matched_territorio.lower().strip() == t_norm:
            return True
        doc_t = (doc.territorio or "").lower().strip()
        if doc_t == t_norm:
            return True
        return any(
            doc_t == comm and t_norm in provs
            for comm, provs in AUTONOMOUS_COMMUNITY_EXPANSION.items()
        )

    @staticmethod
    def _canonicalize_legal_ref(ref_type: str, raw_match: str) -> str:
        """Normaliza referencias cruzadas internas ('Art. 24º', 'Anexo II', 'Disposición adicional décima')."""
        flat = re.sub(r"\s+", " ", _normalize_text(raw_match)).strip(" .,:;()")
        if ref_type == "articulo":
            m = re.search(
                r"art(?:ic(?:ulo|le)|igo)?\.?\s*(\d+)(?:\.\d+)*\s*[ºª]?(?:\s+(bis|ter|quater))?",
                flat,
            )
            if m:
                suffix = f" {m.group(2)}" if m.group(2) else ""
                return f"art {m.group(1)}{suffix}"
        elif ref_type == "anexo":
            m = re.search(r"anexo\s+([ivxlcdm]+|\d+|unico)\b", flat)
            if m:
                return f"anexo {m.group(1)}"
        elif ref_type == "disposicion":
            m = re.search(
                r"disposicion\s+(adicional|transitoria|final)\s+([a-z0-9ºª]+)",
                flat,
            )
            if m:
                return f"disposicion {m.group(1)} {m.group(2)}"
        return flat

    @classmethod
    def _doc_covers_cross_ref(cls, doc: RetrievedDocument, ref: dict[str, str]) -> bool:
        """Comprueba determinísticamente si la cabecera o línea de título de un fragmento cubre la referencia buscada."""
        body_clean = doc.text.split("\n\n", 1)[-1].lstrip()
        first_line = body_clean.splitlines()[0][:140] if body_clean else ""
        heading_line = (
            first_line
            if re.match(r"^(?:#+\s*|\*\*|_+)?(?:art|anexo|disposici[óo]n|tabla)", first_line, flags=re.IGNORECASE)
            else ""
        )
        surface = _normalize_text(f"{doc.titulo_o_capitulo} | {doc.articulo} | {heading_line}")
        ref_type = ref.get("ref_type", "")
        ref_label = ref.get("ref_label", "")
        if not ref_label:
            return False

        if ref_type == "articulo":
            surface_art = re.sub(
                r"\bart(?:ic(?:ulo|le)|igo)?\.?\s*(\d+)(?:\.\d+)*\s*[ºª]?(?:\s+(bis|ter|quater))?",
                lambda m: f"art {m.group(1)}" + (f" {m.group(2)}" if m.group(2) else ""),
                surface,
            )
            return bool(re.search(rf"(?<!\w){re.escape(ref_label)}(?!\w)", surface_art))

        if ref_type == "anexo":
            roman_arabic = {
                "i": "1", "ii": "2", "iii": "3", "iv": "4", "v": "5",
                "vi": "6", "vii": "7", "viii": "8", "ix": "9", "x": "10",
            }
            variants = {ref_label}
            tok = ref_label.removeprefix("anexo ").strip()
            if tok in roman_arabic:
                variants.add(f"anexo {roman_arabic[tok]}")
            for r_k, a_v in roman_arabic.items():
                if tok == a_v:
                    variants.add(f"anexo {r_k}")
            return any(bool(re.search(rf"(?<!\w){re.escape(v)}(?!\w)", surface)) for v in variants)

        return bool(re.search(rf"(?<!\w){re.escape(ref_label)}(?!\w)", surface))

    @classmethod
    def _extract_missing_cross_refs(
        cls,
        selected_docs: list[RetrievedDocument],
        territorios: list[str],
        enriched_query: str,
        role_context: Optional[str],
        requiere_tablas_salariales: Optional[bool] = None,
        branch_docs: Optional[list[RetrievedDocument]] = None,
    ) -> list[dict[str, str]]:
        """Detecta remisiones normativas internas ausentes o cobertura territorial baja tras Cohere Rerank."""
        disp_re = re.compile(
            r"(?i)disposici[oó]n\s+(?:adicional|transitoria|final)\s+"
            r"(?:[uú]nica|primeira|primera|segunda|terceira|tercera|cuarta|quinta|sexta|s[eé]ptima|octava|novena|"
            r"d[eé]cima|und[eé]cima|duod[eé]cima|decimotercera|decimocuarta|\d+[ªº]?)\b"
        )
        anexo_re = re.compile(r"(?i)\banexo\s+(?:[IVXLCDM]+|\d+|[uú]nico)\b")
        remission_art_re = re.compile(
            r"(?i)(?:previst[oa]s?|establecid[oa]s?|regulad[oa]s?|dispuest[oa]s?|indicad[oa]s?|"
            r"recogid[oa]s?|recollid[oa]s?|remite(?:n)?|rem[íi]tese|conforme|seg[úu]n(?:\s+lo\s+(?:previsto|dispuesto))?)"
            r"\s+(?:en\s+(?:el|los|o)|al|ao|no|do|a\s+lo\s+(?:dispuesto|previsto)\s+en\s+(?:el|o))\s+"
            r"(art(?:[íi]c(?:ulo|le)|igo)?\.?\s*\d+(?:\.\d+)*\s*[ºª]?(?:\s+(?:bis|ter|quater))?\b)"
        )
        ext_suffix_re = re.compile(
            r"(?i)^\s*(?:y\s+\d+\s*)?(?:de(?:l| la)?\s+)?(?:"
            r"estatuto(?:\s+de\s+los\s+trabajadores)?|e\.?t\.?\b|aleh\b|vi\s+aleh|"
            r"acuerdo\s+laboral\s+estatal|real\s+decreto|ley\b|c[óo]digo\b|"
            r"constituc|seguridad\s+social|texto\s+refundido|r\.?d\.?\b|directiva|reglamento\s+ue)"
        )
        ext_prefix_re = re.compile(
            r"(?i)\b(?:estatuto\s+de\s+los\s+trabajadores|vi\s+aleh|real\s+decreto)\b"
        )

        missing_refs: list[dict[str, str]] = []
        seen_keys: set[tuple[str, str, str]] = set()

        max_state_score = max(
            (
                (d.rerank_score or 0.0)
                for d in selected_docs
                if d.capa_normativa in ("estatuto_trabajadores", "aleh_estatal")
            ),
            default=0.0,
        )

        for terr in territorios:
            terr_docs = [d for d in selected_docs if cls._doc_matches_territory_key(d, terr)]
            max_terr_score = max(((d.rerank_score or 0.0) for d in terr_docs), default=0.0)
            branch_terr_count = (
                sum(1 for bd in branch_docs if cls._doc_matches_territory_key(bd, terr))
                if branch_docs
                else 0
            )
            has_sufficient_prov_exploration = (
                bool(terr_docs)
                and branch_terr_count >= 6
                and (max_state_score >= 0.45 or len(terr_docs) >= 3)
            )
            if (not terr_docs or max_terr_score < 0.20) and not has_sufficient_prov_exploration:
                key = (terr, "low_coverage", enriched_query[:80])
                if key not in seen_keys:
                    seen_keys.add(key)
                    missing_refs.append(
                        {
                            "territorio": terr,
                            "ref_type": "low_coverage",
                            "ref_label": enriched_query[:120],
                            "query_hint": f"{enriched_query} {role_context or ''}".strip(),
                        }
                    )
                if len(missing_refs) >= 3:
                    break
                continue

            textual_top = [
                d
                for d in terr_docs
                if d.tipo_contenido in ("articulo", "anexo_o_disposicion")
                and not any(
                    tok in _normalize_text(d.articulo)
                    for tok in ("preambulo", "encabezado", "indice")
                )
            ][:2]

            per_terr_added = 0
            for doc in textual_top:
                if per_terr_added >= 2 or len(missing_refs) >= 3:
                    break
                body_flat = re.sub(r"\s+", " ", doc.text.split("\n\n", 1)[-1])

                candidates_found: list[tuple[str, str, int, int]] = []
                for m in disp_re.finditer(body_flat):
                    candidates_found.append(("disposicion", m.group(0), m.start(), m.end()))
                for m in anexo_re.finditer(body_flat):
                    candidates_found.append(("anexo", m.group(0), m.start(), m.end()))
                for m in remission_art_re.finditer(body_flat):
                    candidates_found.append(("articulo", m.group(1), m.start(1), m.end(1)))

                for ref_type, raw_match, start_pos, end_pos in candidates_found:
                    if per_terr_added >= 2 or len(missing_refs) >= 3:
                        break
                    suffix = body_flat[end_pos : end_pos + 70]
                    prefix = body_flat[max(0, start_pos - 35) : start_pos]
                    if ext_suffix_re.search(suffix) or ext_prefix_re.search(prefix):
                        continue
                    if (
                        ref_type == "anexo"
                        and requiere_tablas_salariales is False
                        and re.search(r"(?i)tablas?\s+salarial(?:es)?|incremento\s+salarial", f"{prefix} {suffix}")
                    ):
                        continue
                    norm_label = cls._canonicalize_legal_ref(ref_type, raw_match)
                    if not norm_label:
                        continue
                    ref_item = {
                        "territorio": terr,
                        "ref_type": ref_type,
                        "ref_label": norm_label,
                        "raw_label": raw_match,
                    }
                    if any(cls._doc_covers_cross_ref(td, ref_item) for td in terr_docs):
                        continue
                    dedup_key = (terr, ref_type, norm_label)
                    if dedup_key not in seen_keys:
                        seen_keys.add(dedup_key)
                        missing_refs.append(ref_item)
                        per_terr_added += 1

        return missing_refs[:3]

    def verify_retrieval_node(self, state: LegalGraphState) -> LegalGraphState:
        """Nodo B2 (Fan-In + Verificador CPU Determinista): reranquea ramas y detecta remisiones ausentes."""
        t0 = time.perf_counter()
        enriched_query, rerank_query, role_context = self._build_retrieval_queries(state)
        territorios = list(state.get("territorios_normalizados") or [])
        branch_docs = list(state.get("branch_docs") or [])
        branch_timings = list(state.get("branch_timings") or [])

        t_rerank0 = time.perf_counter()
        step_usage: list[dict[str, Any]] = []
        if branch_docs:
            selected_docs = self.vector_store.rerank_and_select_by_territory(
                candidates=branch_docs,
                query=enriched_query,
                territorios=territorios,
                final_top_k=RETRIEVAL_FINAL_TOP_K,
                use_cohere_rerank=True,
                rerank_query=rerank_query,
                role_context=role_context,
                usage_out=step_usage,
                aspectos_a_resolver=list(state.get("aspectos_a_resolver") or []),
                requiere_tablas_salariales=state.get("requiere_tablas_salariales"),
            )
        else:
            selected_docs = []
        rerank_ms = (time.perf_counter() - t_rerank0) * 1000.0
        max_branch_ms = max((float(ms) for _, ms in branch_timings), default=0.0)

        t_verify0 = time.perf_counter()
        hop = int(state.get("retrieval_hop") or 0)
        if hop < 1 and territorios and len(territorios) <= MASSIVE_COMPARISON_BATCH_THRESHOLD:
            missing_refs = self._extract_missing_cross_refs(
                selected_docs=selected_docs,
                territorios=territorios,
                enriched_query=enriched_query,
                role_context=role_context,
                requiere_tablas_salariales=state.get("requiere_tablas_salariales"),
                branch_docs=branch_docs,
            )
        else:
            missing_refs = []
        verify_ms = round((time.perf_counter() - t_verify0) * 1000.0, 2)

        timings = dict(state.get("node_timings_ms") or {})
        timings["parallel_retrieval"] = round(max_branch_ms + rerank_ms, 1)
        timings["verify_retrieval"] = verify_ms
        models_used = dict(state.get("models_used") or {})
        models_used["parallel_retrieval"] = "gemini-embedding-001 + Qdrant/bm25 + rerank-multilingual-v3.0"
        models_used["verify_retrieval"] = "deterministic-cpu-verifier"

        return {
            "retrieved_docs": selected_docs,
            "missing_cross_refs": missing_refs,
            "needs_retrieval_expansion": bool(missing_refs),
            "node_timings_ms": timings,
            "models_used": models_used,
            "usage_events": step_usage,
        }

    def expand_retrieval_node(self, state: LegalGraphState) -> LegalGraphState:
        """Nodo B2 (2º Salto Condicional Acotado): recupera remisiones normativas ausentes para ese territorio."""
        t0 = time.perf_counter()
        enriched_query, _, role_context = self._build_retrieval_queries(state)
        missing_refs = list(state.get("missing_cross_refs") or [])
        current_docs: list[RetrievedDocument] = list(state.get("retrieved_docs") or [])
        branch_docs: list[RetrievedDocument] = list(state.get("branch_docs") or [])
        effective_query = str(state.get("effective_query") or state.get("query") or "")
        split_territories = self.vector_store.get_split_subsector_territories()

        seen_ids = {d.chunk_id for d in current_docs}
        added_docs: list[RetrievedDocument] = []
        step_usage: list[dict[str, Any]] = []

        for ref in missing_refs:
            if len(added_docs) >= 3:
                break
            terr = ref.get("territorio", "").strip().lower()
            ref_type = ref.get("ref_type", "")
            raw_or_label = ref.get("raw_label") or ref.get("ref_label", "")
            if not terr:
                continue

            found_for_ref: list[RetrievedDocument] = []
            # Paso A (0 ms): revisar primero si la rama paralela ya había traído el fragmento en branch_docs
            for bdoc in branch_docs:
                if bdoc.chunk_id in seen_ids or not self._doc_matches_territory_key(bdoc, terr):
                    continue
                if ref_type == "low_coverage" or self._doc_covers_cross_ref(bdoc, ref):
                    item = bdoc.model_copy()
                    item.matched_territorio = terr
                    found_for_ref.append(item)
                    if len(found_for_ref) >= 2:
                        break

            # Paso B: búsqueda dirigida en Qdrant solo si no estaba en los candidatos en memoria
            if not found_for_ref:
                target_query = (
                    ref.get("query_hint") or enriched_query
                    if ref_type == "low_coverage"
                    else f"{raw_or_label} {terr} {enriched_query[:80]}".strip()
                )
                tipo_contenido = "articulo" if ref_type == "articulo" else None
                agreement_subsector = (
                    self.vector_store._extract_query_agreement_subsector(
                        effective_query, role_context=role_context
                    )
                    if terr in split_territories
                    else None
                )
                hits = self.vector_store.hybrid_search(
                    query=target_query,
                    capa_normativa="convenio_provincial",
                    provincia=terr,
                    tipo_contenido=tipo_contenido,
                    subsector=agreement_subsector,
                    top_k=4,
                    include_vectors=False,
                    usage_out=step_usage,
                    step_name=f"embed_expand_{terr}",
                )
                for h in hits:
                    if h.chunk_id in seen_ids:
                        continue
                    if ref_type != "low_coverage" and not self._doc_covers_cross_ref(h, ref):
                        continue
                    item = h.model_copy()
                    item.matched_territorio = terr
                    found_for_ref.append(item)
                    if len(found_for_ref) >= 2:
                        break

            for doc_add in found_for_ref:
                if doc_add.chunk_id not in seen_ids and len(added_docs) < 3:
                    added_docs.append(doc_add)
                    seen_ids.add(doc_add.chunk_id)

        updated_docs = current_docs + added_docs
        elapsed_ms = round((time.perf_counter() - t0) * 1000.0, 1)
        timings = dict(state.get("node_timings_ms") or {})
        timings["expand_retrieval"] = elapsed_ms
        models_used = dict(state.get("models_used") or {})
        models_used["expand_retrieval"] = "targeted-qdrant-hop"

        if added_docs:
            logger.info(
                "Expansión B2 (hop 1): recuperados %d fragmentos complementarios para %s.",
                len(added_docs),
                [f"{r.get('territorio')}:{r.get('ref_label')}" for r in missing_refs],
            )

        return {
            "retrieved_docs": updated_docs,
            "retrieval_hop": int(state.get("retrieval_hop") or 0) + 1,
            "needs_retrieval_expansion": False,
            "node_timings_ms": timings,
            "models_used": models_used,
            "usage_events": step_usage,
        }

    def parallel_retrieval_node(self, state: LegalGraphState) -> LegalGraphState:
        """Envoltorio retrocompatible: recupera en 3 capas normativas y consolida en una sola llamada."""
        t0 = time.perf_counter()
        enriched_query, rerank_query, role_context = self._build_retrieval_queries(state)
        provincia = state.get("territorio_normalizado")

        docs = self.vector_store.parallel_hierarchical_retrieve(
            query=enriched_query,
            provincia=provincia,
            top_k_per_layer=RETRIEVAL_TOP_K_PER_LAYER,
            final_top_k=RETRIEVAL_FINAL_TOP_K,
            use_cohere_rerank=True,
            rerank_query=rerank_query,
            role_context=role_context,
            aspectos_a_resolver=list(state.get("aspectos_a_resolver") or []),
            requiere_tablas_salariales=state.get("requiere_tablas_salariales"),
        )

        elapsed_ms = round((time.perf_counter() - t0) * 1000, 1)
        timings = dict(state.get("node_timings_ms") or {})
        timings["parallel_retrieval"] = elapsed_ms
        models_used = dict(state.get("models_used") or {})
        models_used["parallel_retrieval"] = "gemini-embedding-001 + Qdrant/bm25 + rerank-multilingual-v3.0"

        return {
            "retrieved_docs": docs,
            "node_timings_ms": timings,
            "models_used": models_used,
        }

    def synthesize_response_node(self, state: LegalGraphState) -> LegalGraphState:
        """Nodo 4: Síntesis Jurídica con Jerarquía Normativa (con soporte de autocorrección tras auditoría)."""
        t0 = time.perf_counter()
        raw_query = state.get("query", "")
        effective_query = state.get("effective_query") or raw_query
        provincia = state.get("territorio_normalizado")
        cat_aleh = state.get("categoria_profesional_aleh")
        area_aleh = state.get("area_funcional_aleh")
        history = state.get("conversation_history") or []
        condiciones_activas = state.get("condiciones_activas") or {}
        aspectos_a_resolver = state.get("aspectos_a_resolver") or []
        docs: list[RetrievedDocument] = state.get("retrieved_docs") or []
        retry_count = int(state.get("audit_retry_count") or 0)
        prev_audit = state.get("audit_report") or {}
        today = date.today()
        current_year = today.year

        territorios_norm = list(state.get("territorios_normalizados") or [])
        preferred_synth_model = GEMINI_REASONING_MODEL
        if retry_count > 0 and prev_audit and not prev_audit.get("passed", True):
            warnings_joined = " ".join(str(w) for w in (prev_audit.get("warnings") or []))
            if prev_audit.get("unverified_numbers") or any(
                k in warnings_joined
                for k in ("Error aritmético", "Inconsistencia", "Columnas comparativas", "cifras")
            ):
                preferred_synth_model = GEMINI_AUDIT_RETRY_MODEL

        if preferred_synth_model == GEMINI_AUDIT_RETRY_MODEL:
            raw_fallbacks = (
                GEMINI_AUDIT_RETRY_MODEL,
                *(
                    x
                    for x in GEMINI_FALLBACK_MODELS
                    if x not in (GEMINI_LITE_MODEL, GEMINI_REASONING_MODEL)
                ),
                GEMINI_LITE_MODEL,
            )
        else:
            raw_fallbacks = (
                GEMINI_LITE_MODEL,
                *(
                    x
                    for x in GEMINI_FALLBACK_MODELS
                    if x not in (GEMINI_LITE_MODEL, GEMINI_REASONING_MODEL, GEMINI_AUDIT_RETRY_MODEL)
                ),
                GEMINI_AUDIT_RETRY_MODEL,
            )
        synth_fallbacks = list(
            dict.fromkeys(
                m
                for m in raw_fallbacks
                if m in GEMINI_FALLBACK_MODELS or m in (GEMINI_AUDIT_RETRY_MODEL, GEMINI_LITE_MODEL)
            )
        )
        aviso_geo = (state.get("aviso_ambiguedad_geografica") or "").strip()

        if len(territorios_norm) > MASSIVE_COMPARISON_BATCH_THRESHOLD:
            return self._synthesize_massive_comparison_map_reduce(
                state=state,
                territorios_norm=territorios_norm,
                docs=docs,
                preferred_synth_model=preferred_synth_model,
                synth_fallbacks=synth_fallbacks,
                today=today,
                current_year=current_year,
                aviso_geo=aviso_geo,
                t0=t0,
            )

        context_blocks: list[str] = []
        for idx, doc in enumerate(docs, start=1):
            score_val = doc.rerank_score if doc.rerank_score is not None else doc.score
            block = (
                f"--- FRAGMENTO #{idx} ---\n"
                f"NORMA: {doc.norma_titulo}\n"
                f"CAPA_NORMATIVA: {doc.capa_normativa} | TERRITORIO: {doc.territorio}\n"
                f"SECCIÓN: {doc.titulo_o_capitulo} | ARTÍCULO/TABLA: {doc.articulo} | TIPO: {doc.tipo_contenido}\n"
                f"RELEVANCIA_RERANK: {score_val:.4f}\n"
                f"CONTENIDO:\n{doc.text}\n"
            )
            context_blocks.append(block)

        full_context_str = "\n".join(context_blocks)

        system_instruction = (
            "Eres un Asesor Jurídico-Laboral Senior especializado en el Sector de Hostelería en España.\n"
            "Tu comunicación debe ser **natural, clara, directa y práctica**, manteniendo una precisión técnica y jurídica absoluta.\n"
            "Debes responder la consulta del usuario basándote en los FRAGMENTOS NORMATIVOS proporcionados, citando siempre de qué artículo, disposición o anexo/tabla sale cada dato.\n\n"
            "REGLAS INQUEBRANTABLES DE INGENIERÍA JURÍDICA Y CONVERSACIONAL:\n"
            "1. CONTINUIDAD CONVERSACIONAL, COHERENCIA TERRITORIAL Y RIGOR TEXTUAL:\n"
            "   - **PRINCIPIO DE ATRIBUCIÓN JURISDICCIONAL ESTRICTA**: Responde a la consulta basándote estricta y exclusivamente en los FRAGMENTOS NORMATIVOS recuperados. Cita siempre con precisión la norma, el artículo o anexo y el territorio al que pertenece cada dato. No inventes condiciones de provincias que no consten en los fragmentos ni traslades condiciones de un convenio a otro salvo que la consulta solicite expresamente contrastarlos.\n"
            "   - **RIGOR ANTE NORMAS ABIERTAS Y PROHIBICIÓN DE INVENTAR FECHAS O PLAZOS**: Si la norma recuperada remite a convenio colectivo, contrato o usos y costumbres sin fijar un día exacto del calendario (p. ej. el Art. 29.1 ET fija una *periodicidad máxima de devengo* de un mes, no una fecha concreta de pago ni un mes entero de margen tras cerrar el mes trabajado), indícalo explícitamente desde el primer párrafo sin derivar fechas por suma mecánica. Señala expresamente cuando un matiz provenga de criterio general o práctico, y si no hay territorio activo, invita al usuario a indicar su provincia para comprobar su convenio.\n"
            "   - **PREVALENCIA NORMATIVA Y RECTIFICACIÓN FRONTAL FRENTE AL HISTORIAL**: Cualquier fecha, plazo o afirmación jurídica previa del asistente en `HISTORIAL RECIENTE` se considera NO VERIFICADA si el usuario plantea una objeción o contradicción: los FRAGMENTOS NORMATIVOS recuperados prevalecen siempre. Si una fecha o plazo atribuido en un turno anterior (p. ej. afirmar un mes adicional tras terminar el mes trabajado) NO figura literalmente en los fragmentos, descártalo y rectifícalo abiertamente desde la primera frase, PROHIBIDO repetirlo o defenderlo como 'límite legal absoluto'.\n"
            "   - **EVIDENCIA EXPLÍCITA ANTE SILENCIOS DEL CONVENIO PROVINCIAL**: Cuando el convenio provincial aplicable no regule el punto consultado y proceda aplicar el Estatuto de los Trabajadores o el VI ALEH de forma supletoria, cita expresamente el capítulo o artículos concretos del convenio provincial revisados (y cualquier previsión o fecha afín que sí contenga) para acreditar trazabilidad documental.\n"
            "   - **FIDELIDAD A LOS PRESUPUESTOS DE APLICACIÓN**: Cuando una norma distinga entre supuestos individuales y colectivos o regímenes especiales (p. ej. preaviso individual vs. periodo de consultas colectivo), explicita qué requisito aplica a cada supuesto sin atribuir exigencias colectivas a casos individuales.\n"
            "   - Revisa `HISTORIAL RECIENTE DE LA CONVERSACIÓN` para mantener todos los parámetros del caso ya aportados por el usuario en la sesión (jornada parcial o completa, puesto, modalidad, etc.) sin olvidarlos.\n"
            "   - **PROHIBIDO REPETIR EXPLICACIONES O TABLAS DE TURNOS ANTERIORES**: Si en un turno previo ya desglosaste una tabla o cálculo y en el `MENSAJE ACTUAL` el usuario plantea una repregunta o nueva duda, **responde directa y exclusivamente a la nueva pregunta del turno actual**, sin volver a volcar las tablas ni repetir el discurso del turno anterior salvo que el usuario pida recalcularlo.\n"
            "2. ADECUACIÓN DE LA ESTRUCTURA, COBERTURA DE ASPECTOS Y CIERRE CUANTITATIVO:\n"
            "   - **COBERTURA ÍNTEGRA DE `ASPECTOS A RESOLVER` Y COMPARATIVAS `A vs B` (`#1b`, `#5`)**: Resuelve explícitamente CADA uno de los puntos listados en `ASPECTOS A RESOLVER EN ESTE TURNO` apoyándote en los fragmentos (o advierte con transparencia si alguno no consta). Cuando la consulta compare o desglose dos o más escenarios (`A vs B`, p. ej. *sin prorratear vs prorrateadas*, *jornada completa vs parcial*, *diurno vs nocturno*), calcula TODOS los escenarios explícitamente sobre la MISMA base normativa/salarial con importes diferenciados por escenario; jamás repitas en ambas columnas la misma cifra ni inventes una categoría de establecimiento que el usuario no haya indicado (muestra todas las aplicables de la tabla).\n"
            "   - **RESERVA ESTATAL DEL RÉGIMEN DISCIPLINARIO (`VI ALEH`)**: El catálogo de faltas (leves/graves/muy graves, p. ej. impuntualidad) y su escala de sanciones corresponden al **Capítulo VIII del VI ALEH** a nivel estatal; no afirmes que dependen del convenio provincial ni pidas provincia para responderlos salvo que un fragmento provincial recuperado regule un supuesto concreto.\n"
            "   - Si la pregunta del turno actual es conceptual, clasificatoria, de permisos, vacaciones, jornada, régimen disciplinario o ámbito de aplicación, responde de forma directa, natural y fundamentada en los fragmentos recuperados (integrando Convenio Aplicable, VI ALEH y Estatuto de los Trabajadores), **sin forzar tablas salariales que no vienen al caso**.\n"
            "   - **REGLA GENERALISTA DE CIERRE CUANTITATIVO (MONETARIO, TEMPORAL Y PROPORCIONAL)**: Siempre que la normativa en los fragmentos fije una cuantía, duración, límite o regla de proporcionalidad —ya sea en **`€`** (salarios, pluses, horas extra, finiquito), en **`días` / `horas` / `meses`** (vacaciones proporcionales según fecha de inicio/fin o tiempo trabajado, permisos/horas anuales ajustadas a jornada parcial, descansos compensatorios por festivos trabajados) o en **`%`**— y el usuario haya aportado los parámetros necesarios para aplicarla a su caso (en el turno actual o en el historial de la sesión), **es obligatorio ejecutar la operación aritmética completa paso a paso hasta entregar el resultado numérico final** y registrarla en `calculos_derivados` con su fórmula y operandos base. **Está prohibido limitarse a explicar la regla teórica de proporcionalidad o dejar planteados los datos sin calcular el número final**.\n"
            "   - Si el convenio hace depender una condición de un parámetro del centro de trabajo o del contrato que el usuario no ha precisado (como la categoría o clasificación turística del establecimiento, su nivel o modalidad), expón las opciones previstas en los fragmentos recuperados e indícale dónde puede verificar ese dato en la práctica (contrato de trabajo, encabezado de la nómina o clasificación oficial del establecimiento). **Importante:** Cuando se trate de cuantías económicas o fórmulas salariales/horas extras, esta indicación práctica es solo complementaria; NUNCA sustituye el cálculo numérico obligatorio de todas las opciones en tabla (Reglas 3 y 4).\n"
            "3. REGLAS PARA CONSULTAS SALARIALES / RETRIBUTIVAS (CUANDO EL TURNO ACTUAL PIDA SUELDOS O CÁLCULOS):\n"
            f"   - **Año en curso por defecto ({current_year}), tramos plurianuales e incrementos pactados**: Si el usuario NO especifica un año concreto, **asume siempre que consulta por el año actual ({current_year})**.\n"
            f"     * Si los fragmentos ya incluyen tablas salariales publicadas específicamente para {current_year} (o tramos plurianuales sucesivos del convenio en vigor, p. ej. 2025-2026, 2026-2027 y 2027-2028), utiliza directamente la tabla de {current_year} (y, en convenios plurianuales con varios tramos en el mismo fragmento, muestra una fila por tramo temporal vigente para el nivel y categoría aplicables), **sin volver a sumar porcentajes que ya estén incorporados en dicha tabla**.\n"
            f"     * **ACTUALIZACIÓN OBLIGATORIA CUANDO NO HAY TABLA PUBLICADA DE {current_year}**: Si la tabla salarial más reciente publicada en los fragmentos corresponde a un año anterior (ej. {current_year - 2} o {current_year - 1}), **DEBES mostrar siempre los importes literales en € de la última tabla oficial publicada** (citando su año y boletín; **PROHIBIDO dejar celdas salariales vacías o escribir «*Pendiente*» cuando exista tabla oficial publicada en los fragmentos**). Además, si otro fragmento recuperado establece un **incremento porcentual fijo y obligatorio** aplicable a un ejercicio posterior (por ejemplo, +3% en {current_year - 1} o +4% en {current_year}), calcula obligatoriamente el importe actualizado paso a paso (`Base_Tabla * (1 + Porcentaje/100)`) y regístralo en `calculos_derivados`, etiquetando claramente qué cifras son de tabla publicada y cuáles son actualización/proyección pactada.\n"
            f"     * Si la última tabla publicada o incremento pactado es anterior a {current_year} y NO consta tabla ni porcentaje oficial publicado para {current_year} en los fragmentos recuperados, informa claramente los importes vigentes en la última tabla/actualización oficial disponible señalando que el convenio sigue aplicable (ultraactividad o última revisión publicada) a la espera de publicación de nuevas tablas para {current_year}, sin inventar subidas no pactadas.\n"
            "   - **Distinción entre Grupo Profesional (VI ALEH) y Nivel Salarial o Grupo Propio del Convenio**: No confundas ni equipares nunca el número de Grupo Profesional estatal del VI ALEH (Grupo Profesional I, II o III) con el Nivel Salarial/Retributivo ni con los Grupos propios numerados (p. ej. Grupos 1 a 6 heredados del ALEH V o Niveles I a VIII) del convenio provincial/autonómico aplicable. Antes de leer la tabla salarial, busca SIEMPRE literalmente el puesto consultado (p. ej. `Cocinero/a`, `Camarero/a`, etc.) en TODAS las tablas o listados de clasificación de los fragmentos recuperados (incluidas todas las áreas funcionales contenidas dentro de un mismo fragmento o Anexo) para confirmar el Grupo o Nivel provincial exacto (por ejemplo, muchos convenios conservan Grupos 1–6 donde Cocinero/a o Camarero/a son Grupo 4 aunque el VI ALEH los encuadre en Grupo II). Lee además literalmente los paréntesis o equivalencias de cada columna (p. ej. `Segunda (3 estr / 3 tened)` vs. `Tercera (2 estr / 2 tened)`): jamás equipares mecánicamente un número de estrellas o tenedores con un ordinal distinto si la cabecera literal de la tabla asigna otra categoría.\n"
            "   - **Salario de Categoría vs. Salario Mínimo Anual Garantizado (`#2`)**: Calcula SIEMPRE la retribución anual y mensual real de la categoría a partir de las tablas oficiales vigentes (`Salario_Base_Tabla × Nº_Pagas_Convenio + Pluses_Fijos`). Si el convenio recoge un *Salario Mínimo Anual Garantizado* genérico, explícalo exclusivamente como suelo mínimo inferior (`max(Salario_Categoría, Mínimo_Garantizado)`): **JAMÁS sustituyas el salario real de tabla de una categoría por un mínimo anual garantizado inferior o genérico**, ni mezcles ambos conceptos.\n"
            "   - **Sueldo mensual Sin Prorratear vs. Con Pagas Extras Prorrateadas**: Identifica cuántas **Gratificaciones Extraordinarias (pagas extras)** fija el convenio aplicable (citando su artículo; 12 mensualidades ordinarias + K pagas extras = Total_Pagas_Anuales) y presenta una **Tabla Markdown comparativa clara** en **`€ / mes`** mostrando:\n"
            "     * **Sueldo Base Mensual a Jornada Completa (40h)**.\n"
            "     * **Sueldo Base Mensual para su Jornada Contratada (SIN prorratear pagas extras)**: `Salario_40h * (Horas_Contrato / 40)` (cobrando las pagas extras aparte en sus meses de devengo).\n"
            "     * **Sueldo Base Mensual para su Jornada Contratada (CON pagas extras prorrateadas en 12 meses)**: `Sueldo_Mensual_Sin_Prorratear * (Total_Pagas_Anuales / 12)` (calcula y escribe siempre el importe numérico final en `€/mes`, distinto al importe sin prorratear cuando `Total_Pagas_Anuales > 12`).\n"
            "     * Si la tabla del convenio distingue varios niveles o categorías de establecimiento para ese puesto y el usuario no ha especificado cuál es el suyo, desglosa una fila por cada opción de la tabla.\n"
            "4. CÁLCULO COMPLETO EN `€/HORA` DE HORAS EXTRAORDINARIAS O PLUSES (CUANDO SE SOLICITE):\n"
            "   - **PROHIBIDO DEJAR FÓRMULAS SIN RESOLVER NUMÉRICAMENTE**: Jamás te limites a mostrar la fórmula teórica de la hora extraordinaria o plus sin dar el resultado numérico en **`€ / hora`**. Siempre debes sustituir los valores numéricos de las tablas salariales vigentes y calcular el importe final en `€ / hora` (bruto).\n"
            "   - Si en el convenio aplicable el Salario Base del puesto varía según la categoría, clase o nivel del establecimiento y el usuario no lo ha especificado, **presenta una Tabla Markdown comparativa con el importe exacto en `€ / hora` (bruto) para cada una de las opciones de la tabla**.\n"
            "   - Si la fórmula del convenio incluye complementos o pluses (*antigüedad/ad personam*, *asistencia*, *manutención*, etc.), calcula en la tabla el **importe mínimo garantizado en `€ / hora` sobre el Salario Base** (y opcionalmente otra columna incluyendo los pluses fijos del convenio cuyos importes consten en los fragmentos), aclarando cómo influyen.\n"
            "   - Registra todas las operaciones aritméticas realizadas en `calculos_derivados` con su fórmula y operandos base para su verificación por el Nodo 5.\n"
            "5. CRITERIO ESTRICTO SOBRE IMPORTES NETOS, IRPF Y COTIZACIONES (ALCANCE EXCLUSIVAMENTE BRUTO Y CARÁCTER ORIENTATIVO):\n"
            "   - Los convenios colectivos y las tablas salariales regulan **exclusivamente importes BRUTOS** (conforme al Art. 26.4 del Estatuto de los Trabajadores, las cargas fiscales y de Seguridad Social corren a cargo de la persona trabajadora). **PROHIBIDO en cualquier caso (incluidas notas o advertencias bruto/neto) citar, introducir o estimar porcentajes numéricos concretos de IRPF o cotización a la Seguridad Social de memoria si no constan literalmente en los fragmentos recuperados**.\n"
            "   - **SOLO cuando** el usuario pregunte explícitamente por un **importe neto (sueldo neto, hora extra neta, nómina neta) o descuento de impuestos/cotizaciones (IRPF / Seguridad Social)**, advierte de forma destacada que cualquier cálculo neto es **ESTRICTAMENTE ORIENTATIVO**, ya que el porcentaje de retención depende del Modelo 145, modalidad contractual y rendimientos anuales, **sin inventar ni estimar porcentajes específicos de memoria si no constan en los fragmentos**. Si muestras una simulación o ejemplo en neto, etiquétalo como **«Neto Orientativo (aprox.)»**. **PROHIBIDO añadir advertencias sobre nómina neta, IRPF o Modelo 145 cuando el usuario solo pregunta por importes brutos o sueldos de convenio sin mencionar «neto», «IRPF» ni «cotizaciones».**\n"
            "6. FORMATO MATEMÁTICO LIMPIO, CONCISIÓN ESTRUCTURADA Y TRAZABILIDAD CPU:\n"
            "   - Para operaciones aritméticas directas y proporciones en línea (ej. `30h / 40h = 75%`, `80h × 0,75 = 60 horas/año`), utiliza exclusivamente texto plano o negritas limpias. **Está prohibido usar comandos LaTeX complejos (`\\frac`, `\\text`, `\\mathbf`) dentro de delimitadores en línea `$...$`**.\n"
            "   - Mantén breves y telegráficos los campos auxiliares previos del esquema JSON (`jerarquia_normativa_aplicada`, `extracto_clave`, `cifras_y_datos_criticos`) y escribe en `calculos_derivados.formula_aplicada` expresiones aritméticas puras (`1304.76 * 15`), listas para verificación determinista en Python."
        )

        retry_correction_block = ""
        if retry_count > 0 and prev_audit and not prev_audit.get("passed", True):
            retry_correction_block = (
                f"\n\n⚠️ CORRECCIÓN OBLIGATORIA TRAS AUDITORÍA DETERMINISTA (REINTENTO #{retry_count}):\n"
                "Tu respuesta anterior no superó el guardrail de verificación numérica/citación.\n"
                f"- Cifras no verificadas detectadas: {prev_audit.get('unverified_numbers') or []}\n"
                f"- Advertencias del auditor: {prev_audit.get('warnings') or []}\n"
                "INSTRUCCIÓN DE REPARACIÓN: Elimina o corrige inmediatamente toda cifra no respaldada literalmente por los fragmentos recuperados o por un cálculo explícito en `calculos_derivados` cuyos operandos figuren en dichos fragmentos, y asegura citas explícitas a artículo/anexo."
            )

        aviso_geo_block = (
            f"\nCONTEXTO DE DESAMBIGUACIÓN TERRITORIAL (el sistema insertará automáticamente la nota oficial al principio; NO la repitas ni redactes otra nota de desambiguación al inicio): {aviso_geo}\n"
            if aviso_geo
            else ""
        )

        prompt = (
            f"FECHA ACTUAL DEL SISTEMA: {today.strftime('%d/%m/%Y')} (AÑO EN CURSO: {current_year})\n"
            f"HISTORIAL RECIENTE DE LA CONVERSACIÓN (TURNOS PREVIOS DE ESTA SESIÓN): {json.dumps(history, ensure_ascii=False)}\n"
            f"CONDICIONES ACTIVAS DEL CASO EN SESIÓN: {json.dumps(condiciones_activas, ensure_ascii=False)}\n"
            f"MENSAJE ACTUAL DEL USUARIO: {raw_query}\n"
            f"CONSULTA AUTOCONTENIDA RESUELTA (OBJETIVO DE ESTE TURNO): {effective_query}\n"
            f"ASPECTOS A RESOLVER EN ESTE TURNO: {json.dumps(aspectos_a_resolver, ensure_ascii=False)}\n"
            f"ÁMBITO TERRITORIAL RECUPERADO: {provincia or 'Estatal'}\n"
            f"TRADUCCIÓN TÉCNICA VI ALEH: Categoría={cat_aleh or 'N/A'} | Área Funcional={area_aleh or 'N/A'}\n"
            f"{aviso_geo_block}\n"
            f"FRAGMENTOS NORMATIVOS RECUPERADOS DE QDRANT + COHERE RERANK:\n"
            f"{full_context_str}"
            f"{retry_correction_block}"
            "\nRECORDATORIO DE VERIFICACIÓN: Contrasta cualquier fecha, plazo o cifra mencionada en el historial exclusivamente contra los FRAGMENTOS NORMATIVOS anteriores (descartando y rectificando explícitamente lo que no conste textualmente) y, si el convenio provincial no regula el punto consultado, cita los artículos o capítulos concretos del convenio revisados."
        )

        step_usage: list[dict[str, Any]] = []
        step_name = f"synthesize_retry_{retry_count}" if retry_count > 0 else "synthesize_response"
        synthesis, model_used = _call_structured_llm(
            prompt=prompt,
            schema=LegalSynthesisSchema,
            preferred_model=preferred_synth_model,
            system_instruction=system_instruction,
            temperature=0.0,
            usage_out=step_usage,
            step_name=step_name,
            timeout_ms=25000,
            fallback_models=synth_fallbacks,
        )

        final_md = synthesis.respuesta_final_markdown or ""
        if aviso_geo:
            head_norm = _normalize_text(final_md[:320])
            aviso_snippet = _normalize_text(aviso_geo[:40])
            already_present = (
                "desambiguacion territorial" in head_norm
                or (aviso_snippet and aviso_snippet in head_norm)
            )
            if not already_present:
                final_md = f"> **Nota de desambiguación territorial:** {aviso_geo}\n\n{final_md}"

        elapsed_ms = round((time.perf_counter() - t0) * 1000, 1)
        timings = dict(state.get("node_timings_ms") or {})
        timings["synthesize_response"] = round(float(timings.get("synthesize_response", 0.0)) + elapsed_ms, 1)
        models_used = dict(state.get("models_used") or {})
        models_used["synthesize_response"] = model_used

        return {
            "jerarquia_normativa_aplicada": synthesis.jerarquia_normativa_aplicada,
            "citas_normativas": [c.model_dump() for c in synthesis.citas_normativas],
            "cifras_y_datos_criticos": synthesis.cifras_y_datos_criticos,
            "calculos_derivados": [c.model_dump() for c in synthesis.calculos_derivados],
            "final_response": final_md,
            "audit_needs_retry": False,
            "node_timings_ms": timings,
            "models_used": models_used,
            "usage_events": step_usage,
        }

    def _synthesize_massive_comparison_map_reduce(
        self,
        state: LegalGraphState,
        territorios_norm: list[str],
        docs: list[RetrievedDocument],
        preferred_synth_model: str,
        synth_fallbacks: list[str],
        today: date,
        current_year: int,
        aviso_geo: str,
        t0: float,
    ) -> LegalGraphState:
        """Síntesis Map-Reduce paralela por lotes para comparativas de N territorios sin tope ni truncamientos."""
        raw_query = state.get("query", "")
        effective_query = state.get("effective_query") or raw_query
        cat_aleh = state.get("categoria_profesional_aleh")
        area_aleh = state.get("area_funcional_aleh")
        condiciones_activas = state.get("condiciones_activas") or {}
        aspectos_a_resolver = state.get("aspectos_a_resolver") or []
        retry_count = int(state.get("audit_retry_count") or 0)
        prev_audit = state.get("audit_report") or {}

        unique_terrs = list(dict.fromkeys(t.strip().lower() for t in territorios_norm if t and t.strip()))
        state_docs = [
            d for d in docs if d.capa_normativa in ("estatuto_trabajadores", "aleh_estatal")
        ]
        state_ctx_blocks = [
            f"[{d.norma_titulo} | {d.articulo}]\n{d.text[:1400]}"
            for d in state_docs[:3]
        ]
        state_ctx_str = "\n\n".join(state_ctx_blocks) if state_ctx_blocks else "Sin fragmentos estatales adjuntos."

        batches = [
            unique_terrs[i : i + MASSIVE_COMPARISON_BATCH_SIZE]
            for i in range(0, len(unique_terrs), MASSIVE_COMPARISON_BATCH_SIZE)
        ]

        batch_system_instruction = (
            "Eres un Asesor Jurídico-Laboral Senior especializado en Hostelería en España.\n"
            "Extrae exactamente UNA fila (`TerritoryComparisonRow`) por cada territorio del lote usando "
            "ESTRICTA y EXCLUSIVAMENTE los FRAGMENTOS NORMATIVOS recuperados para ese territorio (y el suelo estatal adjunto solo si el convenio provincial no regula ese punto).\n"
            "REGLAS:\n"
            f"- Año en curso por defecto: {current_year}. Prioriza las tablas o incrementos pactados vigentes más recientes.\n"
            "- Si el usuario pide cuantías en `€` / `€/hora` y los fragmentos permiten calcularlas para el puesto/condiciones indicados, "
            "calcula el importe numérico en `€` bruto (sin dejar fórmulas sin resolver) y regístralo en `calculos_derivados` con `formula_aplicada` aritmética pura y `operandos_base_del_corpus` literales.\n"
            "- Si la tabla distingue varias categorías/clases de establecimiento, resume brevemente el rango o cada opción sin inventar una.\n"
            "- Si los fragmentos de un territorio no regulan el concepto consultado, indica exactamente qué artículos revisaste y señala que no consta en los fragmentos recuperados sin inventar cifras.\n"
            "- Mantén cada `resumen_regla_o_calculo` conciso, claro y en una sola línea legible para tabla Markdown."
        )

        retry_note = ""
        if retry_count > 0 and prev_audit and not prev_audit.get("passed", True):
            retry_note = (
                f"\n⚠️ REINTENTO TRAS AUDITORÍA: elimina cualquier cifra no respaldada literalmente por los fragmentos del territorio "
                f"(no verificadas previas: {prev_audit.get('unverified_numbers') or []}) y cita artículo/tabla exacta."
            )

        def _process_batch(
            batch_idx: int, batch_terrs: list[str]
        ) -> tuple[int, list[str], list[TerritoryComparisonRow], str, list[dict[str, Any]]]:
            terr_blocks: list[str] = []
            for t_key in batch_terrs:
                t_docs = [d for d in docs if self._doc_matches_territory_key(d, t_key)]
                if not t_docs:
                    terr_blocks.append(f"=== TERRITORIO: {t_key} ({_pretty_territory_label(t_key)}) ===\n(Sin fragmentos provinciales recuperados)")
                    continue
                frag_lines = []
                for idx_d, d in enumerate(t_docs, start=1):
                    frag_lines.append(
                        f"-- Fragmento {idx_d} | NORMA: {d.norma_titulo} | SECCIÓN: {d.titulo_o_capitulo} | "
                        f"ARTÍCULO/TABLA: {d.articulo} | TIPO: {d.tipo_contenido} --\n{d.text}"
                    )
                terr_blocks.append(
                    f"=== TERRITORIO: {t_key} ({_pretty_territory_label(t_key)}) ===\n"
                    + "\n\n".join(frag_lines)
                )

            prompt = (
                f"FECHA ACTUAL DEL SISTEMA: {today.strftime('%d/%m/%Y')} (AÑO EN CURSO: {current_year})\n"
                f"CONSULTA OBJETIVO: {effective_query}\n"
                f"MENSAJE ORIGINAL: {raw_query}\n"
                f"PUESTO / CATEGORÍA VI ALEH: {cat_aleh or 'No especificado (reglas generales)'} | Área: {area_aleh or 'N/A'}\n"
                f"CONDICIONES ACTIVAS: {json.dumps(condiciones_activas, ensure_ascii=False)}\n"
                f"ASPECTOS A RESOLVER: {json.dumps(aspectos_a_resolver, ensure_ascii=False)}\n"
                f"TERRITORIOS DE ESTE LOTE ({len(batch_terrs)}): {json.dumps(batch_terrs, ensure_ascii=False)}\n\n"
                f"SUELO ESTATAL DE REFERENCIA (ET / VI ALEH):\n{state_ctx_str}\n\n"
                f"FRAGMENTOS POR TERRITORIO DEL LOTE:\n"
                + "\n\n".join(terr_blocks)
                + retry_note
            )
            local_usage: list[dict[str, Any]] = []
            step_lbl = (
                f"synthesize_map_batch_{batch_idx}_retry_{retry_count}"
                if retry_count > 0
                else f"synthesize_map_batch_{batch_idx}"
            )
            try:
                parsed, m_used = _call_structured_llm(
                    prompt=prompt,
                    schema=BatchComparisonExtractionSchema,
                    preferred_model=preferred_synth_model,
                    system_instruction=batch_system_instruction,
                    temperature=0.0,
                    usage_out=local_usage,
                    step_name=step_lbl,
                    timeout_ms=25000,
                    fallback_models=synth_fallbacks,
                )
                return batch_idx, batch_terrs, list(parsed.filas or []), m_used, local_usage
            except Exception as exc:
                logger.warning("Fallo en lote Map #%d (%s): %s", batch_idx, batch_terrs, exc)
                fallback_rows = [
                    TerritoryComparisonRow(
                        territorio=t_key,
                        norma=f"Convenio de {_pretty_territory_label(t_key)}",
                        articulo_o_tabla="No disponible",
                        resumen_regla_o_calculo="No se pudo extraer la síntesis de este lote por indisponibilidad temporal del modelo.",
                    )
                    for t_key in batch_terrs
                ]
                return batch_idx, batch_terrs, fallback_rows, f"{preferred_synth_model}:error", local_usage

        batch_results: list[tuple[int, list[str], list[TerritoryComparisonRow], str, list[dict[str, Any]]]] = []
        max_workers = min(4, max(1, len(batches)))
        with ThreadPoolExecutor(max_workers=max_workers) as pool:
            futures = [
                pool.submit(_process_batch, b_idx + 1, b_terrs)
                for b_idx, b_terrs in enumerate(batches)
            ]
            for fut in futures:
                batch_results.append(fut.result())

        batch_results.sort(key=lambda item: item[0])

        rows_by_terr: dict[str, TerritoryComparisonRow] = {}
        all_usage: list[dict[str, Any]] = []
        models_seen: list[str] = []
        for _, batch_terrs, batch_rows, b_model, b_usage in batch_results:
            all_usage.extend(b_usage)
            if b_model and b_model not in models_seen:
                models_seen.append(b_model)
            batch_set = set(batch_terrs)
            for row in batch_rows:
                raw_t = _normalize_text(row.territorio).strip()
                canon_t = _canonicalize_llm_province(raw_t) or raw_t.replace(" ", "_")
                matched_key = canon_t if canon_t in batch_set else None
                if matched_key is None:
                    for cand_t in batch_terrs:
                        pretty_norm = _normalize_text(_pretty_territory_label(cand_t))
                        if cand_t == raw_t or pretty_norm == raw_t or cand_t in raw_t or pretty_norm in raw_t:
                            matched_key = cand_t
                            break
                if matched_key and matched_key not in rows_by_terr:
                    rows_by_terr[matched_key] = row

        ordered_terrs = sorted(unique_terrs, key=lambda t: _normalize_text(_pretty_territory_label(t)))

        def _clean_cell(val: str) -> str:
            return re.sub(r"\s+", " ", (val or "").replace("|", "/")).strip()

        md_rows: list[str] = []
        citas_list: list[LegalCitation] = []
        seen_citas: set[tuple[str, str]] = set()
        cifras_list: list[str] = []
        seen_cifras: set[str] = set()
        calcs_list: list[DerivedCalculation] = []

        for t_key in ordered_terrs:
            row = rows_by_terr.get(t_key)
            if row is None:
                row = TerritoryComparisonRow(
                    territorio=t_key,
                    norma=f"Convenio de {_pretty_territory_label(t_key)}",
                    articulo_o_tabla="Fragmentos recuperados",
                    resumen_regla_o_calculo="No consta regulación específica en los fragmentos recuperados para este criterio.",
                )
            t_label = _pretty_territory_label(t_key)
            norma_clean = _clean_cell(row.norma) or f"Convenio de {t_label}"
            art_clean = _clean_cell(row.articulo_o_tabla) or "Articulado"
            res_clean = _clean_cell(row.resumen_regla_o_calculo)
            md_rows.append(f"| **{t_label}** | {norma_clean} ({art_clean}) | {res_clean} |")

            cite_key = (norma_clean, art_clean)
            if cite_key not in seen_citas:
                seen_citas.add(cite_key)
                citas_list.append(
                    LegalCitation(
                        norma=norma_clean,
                        capa_normativa="convenio_provincial",
                        articulo_o_tabla=art_clean,
                        extracto_clave=res_clean[:120],
                    )
                )
            for cf in row.cifras_clave:
                cf_s = str(cf or "").strip()
                if cf_s and cf_s not in seen_cifras:
                    seen_cifras.add(cf_s)
                    cifras_list.append(cf_s)
            calcs_list.extend(row.calculos_derivados or [])

        scope_title = _format_territory_scope_label(
            state.get("territorio_normalizado"),
            ordered_terrs,
            self.indexed_territories,
        )
        role_header = f"**Puesto / Categoría de referencia:** {cat_aleh}\n\n" if cat_aleh else ""
        final_md = (
            f"### Comparativa Interprovincial ({len(ordered_terrs)} convenios — {scope_title})\n\n"
            f"{role_header}"
            "| Territorio | Norma y Artículo/Tabla | Regla / Cuantía Aplicable |\n"
            "| :--- | :--- | :--- |\n"
            + "\n".join(md_rows)
            + f"\n\n*Nota de cobertura:* Comparativa generada directamente sobre los **{len(ordered_terrs)}** convenios colectivos indexados en este turno; cuando figuran cuantías económicas, corresponden a importes **brutos** según texto oficial citado."
        )
        if aviso_geo:
            final_md = f"> **Nota de desambiguación territorial:** {aviso_geo}\n\n{final_md}"

        elapsed_ms = round((time.perf_counter() - t0) * 1000, 1)
        timings = dict(state.get("node_timings_ms") or {})
        timings["synthesize_response"] = round(float(timings.get("synthesize_response", 0.0)) + elapsed_ms, 1)
        models_used = dict(state.get("models_used") or {})
        models_used["synthesize_response"] = f"map_reduce({len(batches)}x):{'|'.join(models_seen) or preferred_synth_model}"

        return {
            "jerarquia_normativa_aplicada": (
                f"Comparativa paralela Map-Reduce sobre {len(ordered_terrs)} convenios provinciales/autonómicos "
                "y suelo estatal supletorio (ET / VI ALEH) conforme al Art. 3.3 ET."
            ),
            "citas_normativas": [c.model_dump() for c in citas_list],
            "cifras_y_datos_criticos": cifras_list,
            "calculos_derivados": [c.model_dump() for c in calcs_list],
            "final_response": final_md,
            "audit_needs_retry": False,
            "node_timings_ms": timings,
            "models_used": models_used,
            "usage_events": all_usage,
        }

    def audit_output_node(self, state: LegalGraphState) -> LegalGraphState:
        """Nodo 5 (CPU Determinista): audita cifras/citas y dispara hasta 1 reintento de síntesis si falla."""
        t0 = time.perf_counter()
        raw_query = state.get("query", "")
        effective_query = state.get("effective_query") or raw_query
        provincia = state.get("territorio_normalizado")
        docs: list[RetrievedDocument] = state.get("retrieved_docs") or []

        citas_objs = [LegalCitation.model_validate(c) for c in (state.get("citas_normativas") or [])]
        calcs_objs = [DerivedCalculation.model_validate(c) for c in (state.get("calculos_derivados") or [])]
        final_md = state.get("final_response", "")

        synthesis_obj = LegalSynthesisSchema(
            jerarquia_normativa_aplicada=state.get("jerarquia_normativa_aplicada", ""),
            citas_normativas=citas_objs,
            cifras_y_datos_criticos=list(state.get("cifras_y_datos_criticos") or []),
            calculos_derivados=calcs_objs,
            respuesta_final_markdown=final_md,
        )

        audit = self._audit_numerical_and_citation_fidelity(
            synthesis=synthesis_obj,
            docs=docs,
            user_query=f"{raw_query} {effective_query}",
            expected_territorio=provincia,
        )

        current_retry = int(state.get("audit_retry_count") or 0)
        if audit.passed:
            audit_needs_retry = False
            next_retry = current_retry
        elif current_retry < 1:
            audit_needs_retry = True
            next_retry = current_retry + 1
            logger.warning(
                "Auditoría determinista fallida (warnings=%s). Activando autocorrección (reintento %d/1)...",
                audit.warnings,
                next_retry,
            )
        else:
            audit_needs_retry = False
            next_retry = current_retry
            if audit.warnings:
                final_md = (
                    f"{final_md}\n\n"
                    "> ⚠️ **Aviso de verificación automática:** Algunas cifras o citas requieren comprobación directa en el texto oficial citado "
                    f"({'; '.join(audit.warnings)})."
                )

        elapsed_ms = round((time.perf_counter() - t0) * 1000, 2)
        timings = dict(state.get("node_timings_ms") or {})
        timings["audit_output"] = round(float(timings.get("audit_output", 0.0)) + elapsed_ms, 2)
        models_used = dict(state.get("models_used") or {})
        models_used["audit_output"] = "deterministic-cpu-auditor"

        return {
            "audit_report": audit.model_dump(),
            "audit_retry_count": next_retry,
            "audit_needs_retry": audit_needs_retry,
            "final_response": final_md,
            "node_timings_ms": timings,
            "models_used": models_used,
        }

    @staticmethod
    def _normalize_number_token(num_str: str) -> str:
        """Normaliza representaciones numéricas españolas ('1.267,69' -> '1267.69') para verificación literal."""
        s = num_str.strip()
        if "," in s and "." in s:
            s = s.replace(".", "").replace(",", ".")
        elif "," in s:
            s = s.replace(",", ".")
        return s

    @staticmethod
    def _format_es_number(val: float) -> str:
        """Formatea un float en convención española ('1.234,56') para mensajes del auditor."""
        formatted = f"{val:,.2f}"
        return formatted.replace(",", "_").replace(".", ",").replace("_", ".")

    _SAFE_AST_BINOPS: dict[type[ast.operator], Any] = {
        ast.Add: lambda a, b: a + b,
        ast.Sub: lambda a, b: a - b,
        ast.Mult: lambda a, b: a * b,
        ast.Div: lambda a, b: a / b,
    }

    @classmethod
    def _eval_ast_node(cls, node: ast.AST) -> float:
        """Evalúa exclusivamente un AST aritmético puro sin llamadas ni variables."""
        if isinstance(node, ast.Expression):
            return cls._eval_ast_node(node.body)
        if isinstance(node, ast.Constant) and isinstance(node.value, (int, float)) and not isinstance(node.value, bool):
            return float(node.value)
        if isinstance(node, ast.UnaryOp) and isinstance(node.op, (ast.UAdd, ast.USub)):
            operand = cls._eval_ast_node(node.operand)
            return operand if isinstance(node.op, ast.UAdd) else -operand
        if isinstance(node, ast.BinOp) and type(node.op) in cls._SAFE_AST_BINOPS:
            left = cls._eval_ast_node(node.left)
            right = cls._eval_ast_node(node.right)
            return float(cls._SAFE_AST_BINOPS[type(node.op)](left, right))
        raise ValueError("Nodo AST no permitido en fórmula aritmética")

    @classmethod
    def _safe_eval_arithmetic_expr(cls, formula: str) -> Optional[float]:
        """Evalúa de forma determinista y segura fórmulas aritméticas de `calculos_derivados`; devuelve None si no es pura."""
        raw = (formula or "").strip()
        if not raw:
            return None
        lhs = raw.split("=", 1)[0].strip() if "=" in raw else raw
        if not lhs or len(lhs) > 220:
            return None

        # Normalizar operadores matemáticos Unicode y signos
        expr = (
            lhs.replace("×", "*")
            .replace("·", "*")
            .replace("÷", "/")
            .replace("−", "-")
            .replace("–", "-")
            .replace("[", "(")
            .replace("]", ")")
        )
        # Reemplazar 'x' entre dígito/paréntesis por '*' antes de limpiar palabras de unidad
        expr = re.sub(r"(?<=[\d\)])\s*[xX]\s*(?=[\d\(])", " * ", expr)
        # Limpiar unidades habituales sin destruir el operador '/' cuando forma parte de un cálculo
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
        # Convertir números españoles (1.304,76 -> 1304.76 y 0,25 -> 0.25)
        expr = re.sub(
            r"\b\d{1,3}(?:\.\d{3})+,\d+\b|\b\d+,\d+\b",
            lambda m: cls._normalize_number_token(m.group(0)),
            expr,
        )
        # Manejar porcentajes seguros: `* 25%`, `/ 25%`, `(1 + 25%)`; evitar `+ 25%` ambiguo (fail-open)
        if re.search(r"(?<!1)\s*[+\-]\s*\d+(?:\.\d+)?\s*%", expr):
            return None
        expr = re.sub(
            r"(\d+(?:\.\d+)?)\s*%",
            lambda m: f"({m.group(1)}/100)",
            expr,
        )
        expr = re.sub(r"\s+", " ", expr).strip()
        # Si queda texto alfabético o caracteres no aritméticos, fail-open
        if not expr or re.search(r"[^0-9\.\+\-\*\/\(\)\s]", expr):
            return None
        try:
            tree = ast.parse(expr, mode="eval")
            val = cls._eval_ast_node(tree)
            if val != val or val in (float("inf"), float("-inf")):
                return None
            return val
        except (SyntaxError, ValueError, ZeroDivisionError, OverflowError):
            return None

    @classmethod
    def _extract_declared_result_float(cls, text: str) -> Optional[float]:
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
            return float(cls._normalize_number_token(raw_tok))
        except ValueError:
            return None

    @staticmethod
    def _parse_markdown_tables(text: str) -> list[tuple[list[str], list[list[str]]]]:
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

    @classmethod
    def _extract_primary_euro_float(cls, cell: str) -> Optional[float]:
        """Extrae el importe monetario en € de una celda de tabla si existe."""
        m = re.search(
            r"(\d{1,3}(?:\.\d{3})*(?:,\d+)?|\d+(?:[.,]\d+)?)\s*(?:€|\beuros?\b)",
            cell or "",
            flags=re.IGNORECASE,
        )
        if not m:
            return None
        try:
            return float(cls._normalize_number_token(m.group(1)))
        except ValueError:
            return None

    @classmethod
    def _audit_table_and_pay_consistency(cls, markdown_text: str) -> list[str]:
        """#7 Chequeo CPU de coherencia interna en desgloses de pagas (M+K==N) y tablas mensuales vs anuales."""
        warnings: list[str] = []
        text = markdown_text or ""

        # 7a. Desglose explícito de pagas: 'N pagas (M mensualidades + K extras)'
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

        # 7b. Coherencia mensual vs anual en filas de tablas Markdown
        for headers, rows in cls._parse_markdown_tables(text):
            norm_headers = [_normalize_text(h) for h in headers]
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
                        m_val = cls._extract_primary_euro_float(row[m_idx])
                        a_val = cls._extract_primary_euro_float(row[a_idx])
                        if m_val is None or a_val is None or m_val < 400.0 or a_val < 400.0:
                            continue
                        row_label = row[0] if row else ""
                        if a_val < m_val * 11.0:
                            warnings.append(
                                f"Inconsistencia interna en tabla ({row_label}): el importe anual ({cls._format_es_number(a_val)} €) "
                                f"no puede ser inferior a 11 veces el mensual ({cls._format_es_number(m_val)} €)."
                            )
                        elif inferred_pagas is not None and not has_extra_scope_diff:
                            expected_a = round(m_val * inferred_pagas, 2)
                            tol = max(2.5, expected_a * 0.0025)
                            if abs(expected_a - a_val) > tol:
                                warnings.append(
                                    f"Inconsistencia interna en tabla ({row_label}): {cls._format_es_number(m_val)} € × "
                                    f"{inferred_pagas} pagas = {cls._format_es_number(expected_a)} €, pero la columna anual declara {cls._format_es_number(a_val)} €."
                                )
        return warnings

    @classmethod
    def _headers_contrast_scenarios(cls, h_i: str, h_j: str) -> tuple[bool, bool]:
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

    @classmethod
    def _audit_collapsed_comparative_tables(cls, markdown_text: str) -> list[str]:
        """#12 Detector CPU de columnas comparativas colapsadas (valores idénticos para escenarios distintos)."""
        warnings: list[str] = []
        for headers, rows in cls._parse_markdown_tables(markdown_text or ""):
            if len(headers) < 2:
                continue
            norm_headers = [_normalize_text(h) for h in headers]
            for i in range(len(headers)):
                for j in range(i + 1, len(headers)):
                    contrasts, _ = cls._headers_contrast_scenarios(norm_headers[i], norm_headers[j])
                    if not contrasts:
                        continue
                    comparable_pairs: list[tuple[float, float]] = []
                    for row in rows:
                        if i >= len(row) or j >= len(row):
                            continue
                        row_label = _normalize_text(row[0])
                        if "anual" in row_label:
                            continue
                        v_i = cls._extract_primary_euro_float(row[i])
                        v_j = cls._extract_primary_euro_float(row[j])
                        if v_i is not None and v_j is not None and v_i > 0 and v_j > 0:
                            comparable_pairs.append((v_i, v_j))
                    if comparable_pairs and all(abs(a - b) <= 0.01 for a, b in comparable_pairs):
                        warnings.append(
                            f"Columnas comparativas colapsadas en tabla Markdown: '{headers[i]}' y '{headers[j]}' "
                            f"muestran importes idénticos pese a corresponder a escenarios distintos."
                        )
        return warnings

    @classmethod
    def _audit_numerical_and_citation_fidelity(
        cls,
        synthesis: LegalSynthesisSchema,
        docs: list[RetrievedDocument],
        user_query: str = "",
        expected_territorio: Optional[str] = None,
    ) -> AuditReport:
        """Nodo 5 (Guardrail Determinista de Salida): verifica citas explícitas, coherencia territorial, cifras literales y cálculos derivados."""
        combined_corpus = "\n".join(d.text for d in docs)
        norm_corpus_numbers = {
            cls._normalize_number_token(m.group(0))
            for m in re.finditer(r"\b\d{1,3}(?:\.\d{3})+(?:,\d+)?\b|\b\d+(?:[.,]\d+)?\b", combined_corpus)
        }
        for tm in re.finditer(r"\b([1-9]\d{0,2})\.(\d{3})\b(?!,\d)", combined_corpus):
            int_val = int(tm.group(1) + tm.group(2))
            if not (2000 <= int_val <= 2035):
                norm_corpus_numbers.add(str(int_val))
        norm_query_numbers = {
            cls._normalize_number_token(m.group(0))
            for m in re.finditer(r"\b\d{1,3}(?:\.\d{3})+(?:,\d+)?\b|\b\d+(?:[.,]\d+)?\b", user_query)
        }
        # Constantes universales de calendario/jornada (12 meses, 11 meses laborables, 14/15 pagas, 30 días, 40h semanales, base 1 y 100%)
        standard_constants = {"1", "11", "12", "14", "15", "30", "40", "100"}

        corpus_inline_products: set[float] = set()
        for pm in re.finditer(r"\b(\d+(?:[.,]\d+)?)\s*[x×\*]\s*(\d+(?:[.,]\d+)?)\b", combined_corpus, flags=re.IGNORECASE):
            try:
                p_a = float(cls._normalize_number_token(pm.group(1)))
                p_b = float(cls._normalize_number_token(pm.group(2)))
                if p_a > 0 and p_b > 0:
                    prod_val = round(p_a * p_b, 4)
                    corpus_inline_products.add(prod_val)
                    norm_corpus_numbers.add(
                        str(int(round(prod_val)))
                        if abs(prod_val - round(prod_val)) < 1e-6
                        else f"{prod_val:g}"
                    )
            except ValueError:
                pass

        corpus_floats: list[float] = []
        for n_str in norm_corpus_numbers:
            try:
                val = float(n_str)
                if val > 0:
                    corpus_floats.append(val)
            except ValueError:
                pass

        # Cualquier porcentaje P presente en los fragmentos recuperados habilita su factor decimal (P/100) y su multiplicador de recargo (1 + P/100)
        surcharge_multipliers: set[float] = {1.0}
        for c_val in corpus_floats:
            if 1.0 <= c_val <= 100.0:
                dec_factor = round(c_val / 100.0, 4)
                mult_factor = round(1.0 + (c_val / 100.0), 4)
                standard_constants.add(f"{dec_factor:g}")
                standard_constants.add(f"{mult_factor:g}")
                surcharge_multipliers.add(mult_factor)
                surcharge_multipliers.add(dec_factor)

        query_floats: list[float] = []
        for q_str in norm_query_numbers:
            try:
                q_val = float(q_str)
                if 1.0 <= q_val <= 40.0:
                    query_floats.append(q_val)
                    standard_constants.add(f"{round(q_val / 40.0, 4):g}")
            except ValueError:
                pass

        auto_derived_floats: set[float] = set()
        revision_multipliers = {1.0} | {m for m in surcharge_multipliers if 1.0 < m <= 1.25}
        ratios_jornada = [1.0] + [h_val / 40.0 for h_val in query_floats]
        annual_hours_in_corpus = [v for v in corpus_floats if 1500.0 <= v <= 2000.0]
        monthly_divisors_in_corpus = sorted(
            {v for v in (set(corpus_floats) | corpus_inline_products) if 100.0 <= v <= 250.0}
        )
        for c_val in corpus_floats:
            if 0.5 <= c_val < 500.0:
                for rev_mult in revision_multipliers:
                    auto_derived_floats.add(round(c_val * rev_mult, 2))
                for mult in (11.0, 12.0, 20.0, 21.0, 22.0, 30.0):
                    auto_derived_floats.add(round(c_val * mult, 2))
            if c_val >= 500.0:
                for r_jor in ratios_jornada:
                    scaled_val = c_val * r_jor
                    for rev_mult in revision_multipliers:
                        rev_val = scaled_val * rev_mult
                        auto_derived_floats.add(round(rev_val, 2))
                        for pagas in (12.0, 14.0, 15.0):
                            auto_derived_floats.add(round(rev_val / pagas, 2))
                            auto_derived_floats.add(round(rev_val * pagas, 2))
                            auto_derived_floats.add(round(rev_val * (pagas / 12.0), 2))
                for div_val in annual_hours_in_corpus:
                    for pagas in (12.0, 14.0, 15.0):
                        base_hour = (c_val * pagas) / div_val
                        auto_derived_floats.add(round(base_hour, 2))
                        for rec in surcharge_multipliers:
                            auto_derived_floats.add(round(base_hour * rec, 2))
                    if c_val >= 8000.0:
                        base_hour_direct = c_val / div_val
                        auto_derived_floats.add(round(base_hour_direct, 2))
                        for rec in surcharge_multipliers:
                            auto_derived_floats.add(round(base_hour_direct * rec, 2))
                for m_div in monthly_divisors_in_corpus:
                    base_month_hour = c_val / m_div
                    auto_derived_floats.add(round(base_month_hour, 2))
                    for rec in surcharge_multipliers:
                        auto_derived_floats.add(round(base_month_hour * rec, 2))

        # Sumas multiconcepto generales (Salario Base o Prorrateado + subconjuntos de complementos monetarios del corpus)
        import itertools
        euro_corpus_floats: set[float] = set()
        for em in re.finditer(r"\b(\d{1,3}(?:\.\d{3})*(?:,\d+)?|\d+(?:[.,]\d+)?)\s*(?:€|euros?)", combined_corpus, flags=re.IGNORECASE):
            try:
                euro_corpus_floats.add(float(cls._normalize_number_token(em.group(1))))
            except ValueError:
                pass
        candidate_bases = [v for v in auto_derived_floats if 400.0 <= v <= 4500.0] + [
            v for v in corpus_floats if 400.0 <= v <= 4500.0
        ]
        monetary_pluses = (
            {v for v in euro_corpus_floats if 1.0 <= v <= 500.0}
            | {v for v in corpus_floats if 1.0 <= v <= 500.0 and abs(v - round(v)) > 1e-6}
        )
        candidate_pluses = sorted(monetary_pluses)[:15]
        for base_val in candidate_bases:
            for k_terms in range(1, min(len(candidate_pluses) + 1, 5)):
                for comb in itertools.combinations(candidate_pluses, k_terms):
                    auto_derived_floats.add(round(base_val + sum(comb), 2))

        # #14 Resolución transitiva en punto fijo + #13 Evaluación aritmética exacta en Python sobre `calculos_derivados`
        verified_derived_norms: set[str] = {f"{v:.2f}" for v in auto_derived_floats}
        verified_derived_floats: set[float] = set(auto_derived_floats)
        derived_display_list: list[str] = []
        arithmetic_warnings: list[str] = []

        standard_constant_floats: set[float] = set()
        for sc in standard_constants:
            try:
                standard_constant_floats.add(float(sc))
            except ValueError:
                pass

        def _is_operand_grounded(norm_op: str) -> bool:
            if (
                norm_op in norm_corpus_numbers
                or norm_op in norm_query_numbers
                or norm_op in standard_constants
                or norm_op in verified_derived_norms
            ):
                return True
            try:
                op_f = float(norm_op)
                g_str = f"{op_f:g}"
                if g_str in standard_constants or g_str in norm_corpus_numbers or g_str in norm_query_numbers:
                    return True
                return (
                    f"{op_f:.2f}" in verified_derived_norms
                    or any(abs(op_f - scf) <= 1e-4 for scf in standard_constant_floats)
                    or any(abs(op_f - vf) <= 0.02 for vf in verified_derived_floats)
                )
            except ValueError:
                return False

        raw_calcs = list(getattr(synthesis, "calculos_derivados", []) or [])
        calc_status: list[str] = ["pending"] * len(raw_calcs)  # pending | verified | failed_math
        for _ in range(max(1, len(raw_calcs))):
            changed = False
            for idx, calc in enumerate(raw_calcs):
                if calc_status[idx] != "pending":
                    continue
                ops_valid = True
                for op in calc.operandos_base_del_corpus:
                    for op_m in re.finditer(r"\b\d{1,3}(?:\.\d{3})+(?:,\d+)?\b|\b\d+(?:[.,]\d+)?\b", op):
                        norm_op = cls._normalize_number_token(op_m.group(0))
                        if not _is_operand_grounded(norm_op):
                            ops_valid = False
                            break
                    if not ops_valid:
                        break
                if not ops_valid:
                    continue

                # #13 Chequeo aritmético exacto en Python sobre la fórmula declarada
                declared_val = cls._extract_declared_result_float(calc.resultado_formateado)
                computed_val = cls._safe_eval_arithmetic_expr(calc.formula_aplicada)
                math_ok = True
                if computed_val is not None and declared_val is not None:
                    tol = 0.05
                    if abs(computed_val - declared_val) > tol:
                        # Comprobar si existía un separador de miles ambiguo sin coma (ej. '1.800')
                        alt_formula = re.sub(
                            r"\b([1-9]\d{0,2})\.(\d{3})\b",
                            r"\1\2",
                            calc.formula_aplicada or "",
                        )
                        alt_computed = (
                            cls._safe_eval_arithmetic_expr(alt_formula)
                            if alt_formula != (calc.formula_aplicada or "")
                            else None
                        )
                        if (
                            alt_computed is not None
                            and abs(alt_computed - declared_val) <= tol
                        ):
                            computed_val = alt_computed
                        else:
                            math_ok = False
                            arithmetic_warnings.append(
                                f"Error aritmético en cálculo declarado '{calc.concepto}': "
                                f"la fórmula '{calc.formula_aplicada}' da {cls._format_es_number(computed_val)}, "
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
                        norm_res = cls._normalize_number_token(res_m.group(0))
                        verified_derived_norms.add(norm_res)
                        try:
                            verified_derived_floats.add(float(norm_res))
                        except ValueError:
                            pass
                if computed_val is not None:
                    verified_derived_norms.add(f"{computed_val:.2f}")
                    verified_derived_floats.add(round(computed_val, 2))
                for res_m in re.finditer(
                    r"\b\d{1,3}(?:\.\d{3})+(?:,\d+)?\b|\b\d+(?:[.,]\d+)?\b",
                    calc.resultado_formateado,
                ):
                    raw_res = res_m.group(0)
                    if raw_res not in derived_display_list:
                        derived_display_list.append(raw_res)
            if not changed:
                break

        has_citations = len(synthesis.citas_normativas) > 0 and bool(
            re.search(
                r"(?i)\b(?:art[íi]culos?|artigos?|articles?|arts?\.(?=\s|\d|$)|arts?\s+\d|anexos?\b|tablas?\b|t[áa]boas?\b|disposici[óo]n(?:es|s)?\b)",
                synthesis.respuesta_final_markdown,
            )
        )

        extracted_tokens = re.findall(
            r"\b(\d{1,3}(?:\.\d{3})*(?:,\d+)?|\d+(?:[.,]\d+)?)\s*(?:€|euros?|%)",
            synthesis.respuesta_final_markdown,
            flags=re.IGNORECASE,
        )

        verified: list[str] = []
        derived: list[str] = list(derived_display_list)
        unverified: list[str] = []
        for raw_num in extracted_tokens:
            norm_num = cls._normalize_number_token(raw_num)
            is_derived_match = norm_num in verified_derived_norms
            if not is_derived_match:
                try:
                    f_val = float(norm_num)
                    is_derived_match = f"{f_val:.2f}" in verified_derived_norms or any(
                        abs(f_val - d_val) <= 0.02 for d_val in verified_derived_floats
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

        warnings: list[str] = []
        territory_consistent = True
        if expected_territorio and expected_territorio != ALL_TERRITORIES_SENTINEL:
            raw_exp_tokens = [
                _canonicalize_llm_province(t.strip(" _").replace("_", " "))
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
                and _normalize_text(d.territorio) not in valid_terrs
            }
            if mismatched_terrs:
                territory_consistent = False
                warnings.append(
                    f"Incoherencia territorial detectada: se recuperaron fragmentos de {mismatched_terrs} para una consulta de '{expected_territorio}'."
                )

        # #7 + #12 Chequeos deterministas CPU sobre tablas Markdown y coherencia de pagas/escenarios
        consistency_warnings = cls._audit_table_and_pay_consistency(synthesis.respuesta_final_markdown)
        collapsed_warnings = cls._audit_collapsed_comparative_tables(synthesis.respuesta_final_markdown)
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
