"""Tests unitarios deterministas para la remediación de la auditoría (Puntos 1, 2, 3 y 4).

Cubre:
1. Punto 1: Detección de comparativa global / indiferencia provincial y respuesta pedagógica con suelo estatutario (ET).
2. Punto 2: Cuarentena de 24h para modelos con 404 NOT_FOUND en la cadena de failover.
3. Punto 3: Atajo determinista CPU para saludos y despedidas (0 tokens, latencia <1ms) y control de thoughts en enrutamiento.
4. Punto 4: Creación perezosa de sesiones en SQLite (sin sesiones fantasma de 0 turnos en visitas web) y timeout por intento.
"""

from __future__ import annotations

import time
import unittest
from unittest.mock import MagicMock, patch

from src.app.service import AiHorecaEngineService
from src.graph.memory import SessionMemoryStore
from src.graph.nodes import (
    _MODEL_COOLDOWN_UNTIL,
    _NOT_FOUND_COOLDOWN_SECONDS,
    ALL_TERRITORIES_SENTINEL,
    MASSIVE_COMPARISON_BATCH_THRESHOLD,
    AiHorecaGraphNodes,
    _call_structured_llm,
    _canonical_indexed_territories,
    _collapse_multiprovincial_territories,
)
from src.graph.state import (
    BatchComparisonExtractionSchema,
    LegalGraphState,
    QueryAnalysisSchema,
    SessionContextSlots,
    TerritoryComparisonRow,
)
from src.retrieval.schemas import RetrievedDocument


class TestAuditRemediation(unittest.TestCase):
    """Batería de tests de remediación de auditoría (Puntos 1 a 4)."""

    def setUp(self) -> None:
        self.nodes = AiHorecaGraphNodes()
        self.mem = SessionMemoryStore()

    def tearDown(self) -> None:
        # Limpiar cooldowns para evitar contaminación entre tests
        _MODEL_COOLDOWN_UNTIL.clear()

    # -------------------------------------------------------------------------
    # Punto 3: Atajo determinista CPU para saludos y despedidas (0 tokens)
    # -------------------------------------------------------------------------
    def test_greeting_deterministic_cpu_shortcut(self) -> None:
        """Verifica que saludos y despedidas aislados sin aclaración pendiente cortocircuitan en CPU."""
        greetings = ["hola", "¡Hola!", "buenos días", "Buenas tardes", "adiós", "muchas gracias", "gracias"]
        for g in greetings:
            state: LegalGraphState = {
                "session_id": "ses-test-greeting",
                "query": g,
                "session_slots": SessionContextSlots().model_dump(),
                "conversation_history": [],
            }
            res = self.nodes.analyze_and_route_node(state)
            self.assertEqual(res["intent"], "HOSPITALITY_CORE")
            self.assertFalse(res["requiere_consulta_normativa_bbdd"])
            self.assertEqual(res["route_decision"], "ask_clarification")
            self.assertEqual(res["models_used"].get("analyze_and_route"), "cpu_deterministic_shortcut")
            self.assertFalse(res.get("usage_events"))  # 0 llamadas API, 0 tokens

            # Verificar que ask_clarification_node devuelve el mensaje de bienvenida y no una petición de provincia
            state_clarif: LegalGraphState = {**state, **res}
            clarif_res = self.nodes.ask_clarification_node(state_clarif)
            body = clarif_res["final_response"]
            self.assertIn("¡Hola! Soy AiHoreca", body)
            self.assertNotIn("necesito saber en qué provincia trabajas", body.lower())

    def test_greeting_with_pending_clarification_does_not_shortcut(self) -> None:
        """Verifica que si había una consulta bloqueada pendiente, el saludo NO activa el atajo determinista."""
        state: LegalGraphState = {
            "session_id": "ses-test-pending",
            "query": "hola",
            "session_slots": SessionContextSlots(
                pending_clarification_query="¿Cuántos días de vacaciones me corresponden?"
            ).model_dump(),
            "conversation_history": [],
        }
        # Mock de _call_structured_llm para no consumir API en test unitario
        mock_analysis = QueryAnalysisSchema(
            intent="HOSPITALITY_CORE",
            motivo_clasificacion="Aclaración pendiente",
            provincias_detectadas_en_turno_actual=[],
            cambio_de_puesto_en_turno_actual=False,
            requiere_consulta_normativa_bbdd=True,
            requiere_convenio_provincial=True,
            requiere_puesto_o_categoria=False,
            consulta_autocontenida_resuelta="¿Cuántos días de vacaciones me corresponden?",
            query_busqueda_hibrida="vacaciones",
        )
        with patch("src.graph.nodes._call_structured_llm", return_value=(mock_analysis, "mock_model")):
            res = self.nodes.analyze_and_route_node(state)
            self.assertNotEqual(res["models_used"].get("analyze_and_route"), "cpu_deterministic_shortcut")

    # -------------------------------------------------------------------------
    # Punto 1: Comparativas globales e indiferencia provincial
    # -------------------------------------------------------------------------
    def test_global_comparison_detection_and_pedagogical_baseline(self) -> None:
        """Verifica expansión sin tope a todos los convenios indexados en comparativas globales y clarificación solo de puesto."""
        canonical_all = _canonical_indexed_territories(self.nodes.indexed_territories)
        self.assertGreaterEqual(len(canonical_all), 35)
        self.assertIn("catalunya", canonical_all)
        self.assertNotIn("barcelona", canonical_all)

        # 1) Comparativa global SIN necesidad de puesto (ej. vacaciones): entra directo a parallel_retrieve sin tope
        for q in (
            "Hazme una tabla comparativa con los dias de vacaciones de cada provincia",
            "Da igual en que provincia trabaje. Te he pedido una tabla comparativa",
            "Quiero comparar todas las provincias de hostelería",
        ):
            mock_no_role = QueryAnalysisSchema(
                intent="HOSPITALITY_CORE",
                motivo_clasificacion="Comparativa global sin puesto requerido",
                provincias_detectadas_en_turno_actual=[],
                cambio_de_puesto_en_turno_actual=False,
                requiere_consulta_normativa_bbdd=True,
                requiere_convenio_provincial=True,
                requiere_puesto_o_categoria=False,
                es_comparativa_global=True,
                consulta_autocontenida_resuelta=q,
                query_busqueda_hibrida="vacaciones comparativa convenio",
            )
            state: LegalGraphState = {
                "session_id": "ses-test-global-comp-no-role",
                "query": q,
                "session_slots": SessionContextSlots().model_dump(),
                "conversation_history": [],
            }
            with patch("src.graph.nodes._call_structured_llm", return_value=(mock_no_role, "mock_model")):
                res = self.nodes.analyze_and_route_node(state)
            self.assertEqual(res["route_decision"], "parallel_retrieve")
            self.assertEqual(res["territorio_normalizado"], ALL_TERRITORIES_SENTINEL)
            self.assertEqual(res["territorios_normalizados"], canonical_all)
            self.assertTrue(res["es_comparativa_global"])

        # 2) Comparativa global CON puesto requerido (Turno 1 auditoría): resuelve territorios y pide SOLO el puesto
        q_role = "Hazme una comparativa de a cuanto se paga cada hora extra normal, y nocturna, en cada provincia"
        mock_with_role = QueryAnalysisSchema(
            intent="HOSPITALITY_CORE",
            motivo_clasificacion="Comparativa global que requiere puesto",
            provincias_detectadas_en_turno_actual=[],
            cambio_de_puesto_en_turno_actual=False,
            requiere_consulta_normativa_bbdd=True,
            requiere_convenio_provincial=True,
            requiere_puesto_o_categoria=True,
            es_comparativa_global=True,
            consulta_autocontenida_resuelta=q_role,
            query_busqueda_hibrida="hora extra normal nocturna tabla salarial",
        )
        state_role: LegalGraphState = {
            "session_id": "ses-test-global-comp-with-role",
            "query": q_role,
            "session_slots": SessionContextSlots().model_dump(),
            "conversation_history": [],
        }
        with patch("src.graph.nodes._call_structured_llm", return_value=(mock_with_role, "mock_model")):
            res_role = self.nodes.analyze_and_route_node(state_role)
        self.assertEqual(res_role["route_decision"], "ask_clarification")
        self.assertEqual(res_role["territorio_normalizado"], ALL_TERRITORIES_SENTINEL)
        self.assertEqual(res_role["territorios_normalizados"], canonical_all)

        clarif_res = self.nodes.ask_clarification_node({**state_role, **res_role})
        body = clarif_res["final_response"]
        self.assertIn("Puesto de Trabajo Requerido", body)
        self.assertIn("sin tope de provincias", body)
        self.assertIn("reglas o porcentajes generales", body)
        self.assertNotIn("qué provincias o territorios deseas comparar", body.lower())
        self.assertNotIn("necesito saber en qué provincia trabajas", body.lower())

    # -------------------------------------------------------------------------
    # Punto 2: Cuarentena 24h para modelos con 404 NOT_FOUND
    # -------------------------------------------------------------------------
    def test_model_404_quarantined_for_24_hours(self) -> None:
        """Verifica que si un modelo devuelve 404 NOT_FOUND, queda en cuarentena de 24h y no se reintenta."""
        model_bad = "gemini-model-inexistente"
        model_good = "gemini-model-bueno"

        mock_client = MagicMock()
        # Primer modelo lanza 404 NOT_FOUND; segundo modelo responde OK
        mock_response_good = MagicMock()
        mock_response_good.parsed = QueryAnalysisSchema(
            intent="HOSPITALITY_CORE",
            motivo_clasificacion="OK",
            provincias_detectadas_en_turno_actual=["madrid"],
            cambio_de_puesto_en_turno_actual=False,
            requiere_consulta_normativa_bbdd=True,
            requiere_convenio_provincial=True,
            requiere_puesto_o_categoria=False,
            consulta_autocontenida_resuelta="consulta",
            query_busqueda_hibrida="consulta",
        )
        mock_response_good.usage_metadata = None

        def mock_generate_content(model, contents, config):
            if model == model_bad:
                raise RuntimeError("404 NOT_FOUND. models/gemini-model-inexistente is not found for API version v1")
            return mock_response_good

        mock_client.models.generate_content.side_effect = mock_generate_content

        with patch("src.graph.nodes.get_genai_client", return_value=mock_client), patch(
            "src.graph.nodes.GEMINI_FALLBACK_MODELS", (model_good,)
        ):
            usage_events = []
            obj, used = _call_structured_llm(
                prompt="test prompt",
                schema=QueryAnalysisSchema,
                preferred_model=model_bad,
                system_instruction="sys",
                usage_out=usage_events,
            )
            self.assertEqual(used, model_good)
            # El modelo con 404 debe tener cooldown de ~86400s
            cd_until = _MODEL_COOLDOWN_UNTIL.get(model_bad, 0.0)
            self.assertGreater(cd_until, time.time() + 80000.0)

            # Verificar que el status de telemetría reporta failed_404
            fail_event = next(e for e in usage_events if e["model"] == model_bad)
            self.assertEqual(fail_event["status"], "failed_404")

    # -------------------------------------------------------------------------
    # Punto 4: Creación perezosa de sesiones y purga de sesiones de 0 turnos
    # -------------------------------------------------------------------------
    def test_lazy_session_does_not_insert_on_read(self) -> None:
        """Verifica que leer slots o historial de una sesión nueva en memoria NO crea fila en SQLite."""
        new_sid = "ses-test-lazy-ghost"
        # Asegurarse de que no existe previamente
        self.mem.delete_session(new_sid)

        # 1. get_slots no debe insertar
        slots = self.mem.get_slots(new_sid)
        self.assertIsInstance(slots, SessionContextSlots)
        sessions_in_db = [s["session_id"] for s in self.mem.list_sessions()]
        self.assertNotIn(new_sid, sessions_in_db)

        # 2. get_compact_history no debe insertar
        history = self.mem.get_compact_history(new_sid)
        self.assertEqual(history, [])
        sessions_in_db = [s["session_id"] for s in self.mem.list_sessions()]
        self.assertNotIn(new_sid, sessions_in_db)

    def test_purge_inactive_sessions_removes_orphaned_zero_turn_sessions(self) -> None:
        """Verifica que purge_inactive_sessions elimina sesiones fantasma de 0 turnos."""
        ghost_sid = "ses-test-ghost-zero-turns"
        self.mem.ensure_session(ghost_sid, title="Sesión Fantasma")

        # Comprobar que existe con 0 turnos
        all_sessions = {s["session_id"]: s["num_turns"] for s in self.mem.list_sessions()}
        self.assertIn(ghost_sid, all_sessions)
        self.assertEqual(all_sessions[ghost_sid], 0)

        # Ejecutar purga
        purged = self.mem.purge_inactive_sessions(retention_days=90)
        self.assertGreaterEqual(purged, 1)

        # Comprobar que ya no existe en la base de datos
        remaining_sids = [s["session_id"] for s in self.mem.list_sessions()]
        self.assertNotIn(ghost_sid, remaining_sids)

    def test_ui_init_state_generates_lazy_session_id_without_name_error(self) -> None:
        """Verifica que ui._init_ui_state genera ses-<hex> sin NameError ni escritura previa en SQLite."""
        from src.app import ui

        class _FakeSessionState(dict):
            def __getattr__(self, name: str):
                try:
                    return self[name]
                except KeyError as exc:
                    raise AttributeError(name) from exc

            def __setattr__(self, name: str, value) -> None:
                self[name] = value

        fake_state = _FakeSessionState()
        mock_service = MagicMock()
        with patch.object(ui.st, "session_state", fake_state):
            ui._init_ui_state(mock_service)

        self.assertEqual(fake_state.turn_telemetry_cache, {})
        self.assertEqual(len(fake_state.visitor_session_ids), 1)
        sid = fake_state.visitor_session_ids[0]
        self.assertTrue(sid.startswith("ses-"))
        self.assertEqual(len(sid), 10)
        self.assertEqual(fake_state.active_session_id, sid)
        mock_service.create_session.assert_not_called()

    def test_ui_sidebar_renders_editorial_sections_and_legal_controls(self) -> None:
        """Verifica que _render_sidebar renderiza el panel editorial, modo técnico, RGPD y contacto."""
        from contextlib import nullcontext
        from src.app import ui

        class _FakeSessionState(dict):
            def __getattr__(self, name: str):
                try:
                    return self[name]
                except KeyError as exc:
                    raise AttributeError(name) from exc

            def __setattr__(self, name: str, value) -> None:
                self[name] = value

        fake_state = _FakeSessionState(
            visitor_session_ids=["ses-demo01"],
            active_session_id="ses-demo01",
            turn_telemetry_cache={},
            technical_audit_mode=False,
        )
        expander_titles: list[tuple[str, bool]] = []

        fake_st = MagicMock()
        fake_st.session_state = fake_state
        fake_st.sidebar = nullcontext()
        fake_st.expander.side_effect = lambda title, expanded=True: (
            expander_titles.append((title, expanded)) or nullcontext()
        )
        fake_st.selectbox.return_value = "ses-demo01"
        fake_st.columns.return_value = (nullcontext(), nullcontext())
        fake_st.button.return_value = False

        mock_service = MagicMock()
        mock_service.list_visitor_sessions.return_value = []
        mock_service.get_session_slots.return_value = SessionContextSlots()

        with patch.object(ui, "st", fake_st):
            active_sid = ui._render_sidebar(mock_service)

        self.assertEqual(active_sid, "ses-demo01")
        fake_st.toggle.assert_called_once()
        toggle_args, toggle_kwargs = fake_st.toggle.call_args
        self.assertEqual(toggle_args[0], "Modo auditoría técnica")
        self.assertEqual(toggle_kwargs.get("key"), "technical_audit_mode")

        self.assertEqual(expander_titles, [("Leer condiciones completas", False)])

        fake_st.link_button.assert_called_once()
        link_args, _ = fake_st.link_button.call_args
        self.assertIn(ui.CONTACT_EMAIL, link_args[0])
        self.assertTrue(link_args[1].startswith(f"mailto:{ui.CONTACT_EMAIL}"))

        rendered_markdown = "\n".join(str(call.args[0]) for call in fake_st.markdown.call_args_list if call.args)
        self.assertIn("ah-context-card", rendered_markdown)
        self.assertIn("ah-sidebar-legal", rendered_markdown)
        self.assertIn("Convenios colectivos de España", rendered_markdown)
        self.assertNotIn("Working Memory", rendered_markdown)
        self.assertNotIn("1. Gestión de Tu Sesión", rendered_markdown)

    # -------------------------------------------------------------------------
    # Mejoras de auditoría 27/11: objeciones conversacionales, topónimos y costes
    # -------------------------------------------------------------------------
    def test_conversational_objection_uses_direct_response_instead_of_greeting(self) -> None:
        """Objeción meta con requiere_consulta_normativa_bbdd=False responde contextualmente sin saludo enlatado."""
        mock_analysis = QueryAnalysisSchema(
            intent="HOSPITALITY_CORE",
            motivo_clasificacion="Objeción conversacional sobre suposición previa sin consulta normativa nueva.",
            provincias_detectadas_en_turno_actual=[],
            cambio_de_puesto_en_turno_actual=False,
            requiere_consulta_normativa_bbdd=False,
            requiere_convenio_provincial=True,
            requiere_puesto_o_categoria=False,
            respuesta_conversacional_directa=(
                "Lo asumí por continuidad con la comarca mencionada previamente; "
                "si te refieres a otra provincia, indícamela y reviso su convenio."
            ),
            consulta_autocontenida_resuelta="Aclaración sobre territorio inferido en el turno anterior.",
            query_busqueda_hibrida="aclaracion territorio",
        )
        state: LegalGraphState = {
            "session_id": "ses-test-objection",
            "query": "¿Por qué asumes esa localidad y no otra con el mismo nombre?",
            "session_slots": SessionContextSlots(active_territorio="leon").model_dump(),
            "conversation_history": [
                {"user_query": "Ponferrada", "assistant_summary": "Convenio de León aplicado."}
            ],
        }
        with patch("src.graph.nodes._call_structured_llm", return_value=(mock_analysis, "mock_model")):
            res = self.nodes.analyze_and_route_node(state)

        self.assertEqual(res["route_decision"], "ask_clarification")
        self.assertFalse(res["requiere_consulta_normativa_bbdd"])
        self.assertTrue(res["respuesta_conversacional_directa"])

        clarif_res = self.nodes.ask_clarification_node({**state, **res})
        body = clarif_res["final_response"]
        self.assertIn("continuidad con la comarca", body)
        self.assertNotIn("¡Hola! Soy AiHoreca", body)

        # Garantizar que NO ensucia pending_clarification_query ni pierde active_territorio
        self.mem.save_turn_and_update_slots(
            session_id="ses-test-objection",
            state={
                **state,
                **res,
                **clarif_res,
            },
        )
        saved_slots = self.mem.get_slots("ses-test-objection")
        self.assertIsNone(saved_slots.pending_clarification_query)
        self.mem.delete_session("ses-test-objection")

    def test_ambiguous_toponym_option_b_with_and_without_context(self) -> None:
        """Opción B: inyecta aviso si encaja con territorio activo; si no encaja, evita heredar y pregunta."""
        from src.graph.state import LegalCitation, LegalSynthesisSchema
        from src.retrieval.schemas import RetrievedDocument

        # Subcaso B.1: hay territorio activo compatible -> mantiene provincia y añade aviso determinista
        aviso_compat = (
            "Asumo la localidad homónima dentro de la provincia activa por el contexto previo; "
            "si te refieres a otra provincia, indícamela para revisar su convenio."
        )
        analysis_compat = QueryAnalysisSchema(
            intent="HOSPITALITY_CORE",
            motivo_clasificacion="Topónimo homónimo compatible con el territorio activo en sesión.",
            provincias_detectadas_en_turno_actual=["leon"],
            cambio_de_puesto_en_turno_actual=False,
            requiere_consulta_normativa_bbdd=True,
            requiere_convenio_provincial=True,
            requiere_puesto_o_categoria=False,
            aviso_ambiguedad_geografica=aviso_compat,
            consulta_autocontenida_resuelta="Descanso mínimo en jornada partida en localidad compatible.",
            query_busqueda_hibrida="jornada partida descanso leon",
        )
        state_b1: LegalGraphState = {
            "session_id": "ses-test-ambig-b1",
            "query": "¿Y en esa localidad homónima?",
            "session_slots": SessionContextSlots(active_territorio="leon").model_dump(),
            "conversation_history": [],
        }
        with patch("src.graph.nodes._call_structured_llm", return_value=(analysis_compat, "mock_model")):
            route_b1 = self.nodes.analyze_and_route_node(state_b1)
        self.assertEqual(route_b1["route_decision"], "parallel_retrieve")
        self.assertEqual(route_b1["territorio_normalizado"], "leon")
        self.assertEqual(route_b1["aviso_ambiguedad_geografica"], aviso_compat)

        mock_synth = LegalSynthesisSchema(
            jerarquia_normativa_aplicada="ET + ALEH + Convenio Provincial",
            citas_normativas=[
                LegalCitation(
                    norma="Convenio Colectivo de León",
                    capa_normativa="convenio_provincial",
                    articulo_o_tabla="Art. 19",
                    extracto_clave="Al menos 2 horas de descanso.",
                )
            ],
            cifras_y_datos_criticos=["2 horas"],
            calculos_derivados=[],
            respuesta_final_markdown="El descanso mínimo en jornada partida es de **2 horas** (Art. 19).",
        )
        fake_doc = RetrievedDocument(
            chunk_id="c1",
            source_file="convenio_leon_texto.md",
            norma_titulo="Convenio León",
            capa_normativa="convenio_provincial",
            territorio="leon",
            titulo_o_capitulo="Jornada",
            articulo="Art. 19",
            tipo_contenido="articulo",
            text="Se entenderá por jornada partida aquella con descanso de al menos 2 horas.",
            score=0.9,
        )
        with patch("src.graph.nodes._call_structured_llm", return_value=(mock_synth, "mock_model")):
            synth_b1 = self.nodes.synthesize_response_node({
                **state_b1,
                **route_b1,
                "retrieved_docs": [fake_doc],
            })
        self.assertTrue(synth_b1["final_response"].startswith("> **Nota de desambiguación territorial:**"))
        self.assertIn("2 horas", synth_b1["final_response"])

        # Subcaso B.2: topónimo ambiguo sin coincidencia en la provincia activa -> no hereda slot previo
        aviso_incompat = (
            "Existen varias localidades homónimas en distintas provincias de España. "
            "¿A qué provincia concreta te refieres?"
        )
        analysis_incompat = QueryAnalysisSchema(
            intent="HOSPITALITY_CORE",
            motivo_clasificacion="Topónimo homónimo sin encaje en la provincia activa.",
            provincias_detectadas_en_turno_actual=[],
            cambio_de_puesto_en_turno_actual=False,
            requiere_consulta_normativa_bbdd=True,
            requiere_convenio_provincial=True,
            requiere_puesto_o_categoria=False,
            aviso_ambiguedad_geografica=aviso_incompat,
            consulta_autocontenida_resuelta="Descanso mínimo en localidad homónima sin provincia.",
            query_busqueda_hibrida="jornada partida descanso",
        )
        state_b2: LegalGraphState = {
            "session_id": "ses-test-ambig-b2",
            "query": "¿Y en esa otra localidad?",
            "session_slots": SessionContextSlots(active_territorio="madrid").model_dump(),
            "conversation_history": [],
        }
        with patch("src.graph.nodes._call_structured_llm", return_value=(analysis_incompat, "mock_model")):
            route_b2 = self.nodes.analyze_and_route_node(state_b2)
        self.assertEqual(route_b2["route_decision"], "ask_clarification")
        self.assertIsNone(route_b2["territorio_normalizado"])
        clarif_b2 = self.nodes.ask_clarification_node({**state_b2, **route_b2})
        self.assertIn("Desambiguación Territorial Requerida", clarif_b2["final_response"])
        self.assertIn("distintas provincias", clarif_b2["final_response"])

    def test_pricing_markdoc_parser_date_tiers_and_turn_cost_calculation(self) -> None:
        """Verifica el parseo Markdoc oficial con cambios por fecha y cálculo real + Tier Lite + Tier Flash."""
        from datetime import date
        from src.app.pricing import PricingCatalog, compute_turn_cost, parse_official_gemini_pricing_markdown
        from src.graph.state import StepUsageRecord, TurnUsageSummary

        sample_md = """
## Gemini 3.1 Flash-Lite  {% id="gemini-3.1-flash-lite" %}
*[`gemini-3.1-flash-lite`](/docs/models/gemini-3.1-flash-lite)*
{% tabs %}
  {% tab title="Standard" %}
  {% table %}
  * Feature
  * Free Tier
  * Paid Tier, per 1M tokens in USD

  ---

  * Input price
  * Free of charge
  * $0.25 (text / image / video)

  ---

  * Output price (including thinking tokens)
  * Free of charge
  * $1.50

  ---

  * Context caching price
  * Not available
  * $0.025 (text / image / video)
  $1.00 / 1,000,000 tokens per hour (storage price)
  {% /table %}
  {% /tab %}
{% /tabs %}

## Gemini 3.8 Flash  {% id="gemini-3.8-flash" %}
*[`gemini-3.8-flash`](/docs/models/gemini-3.8-flash)*
{% tabs %}
  {% tab title="Standard" %}
  {% table %}
  * Feature
  * Free Tier
  * Paid Tier, per 1M tokens in USD

  ---

  * Input price
  * Free of charge
  * $0.75 through December 31, 2026.
  $1.50 starting January 1, 2027.

  ---

  * Output price (including thinking tokens)
  * Free of charge
  * $3.75 through December 31, 2026.
  $7.50 starting January 1, 2027.

  ---

  * Context caching price
  * Free of charge
  * $0.075 through December 31, 2026.
  $0.15 starting January 1, 2027.
  $0.50 / 1,000,000 tokens per hour (storage price) through December 31, 2026.
  {% /table %}
  {% /tab %}
{% /tabs %}

## Gemini 3.5 Flash-Lite  {% id="gemini-3.5-flash-lite" %}
*[`gemini-3.5-flash-lite`](/docs/models/gemini-3.5-flash-lite)*
{% tabs %}
  {% tab title="Standard" %}
  {% table %}
  * Feature
  * Free Tier
  * Paid Tier, per 1M tokens in USD

  ---

  * Input price
  * Free of charge
  * $0.30

  ---

  * Output price (including thinking tokens)
  * Free of charge
  * $2.50
  {% /table %}
  {% /tab %}
{% /tabs %}

## Gemini Embedding  {% id="gemini-embedding" %}
*[`gemini-embedding-001`](/docs/models/gemini-embedding-001)*
{% tabs %}
  {% tab title="Standard" %}
  {% table %}
  * Feature
  * Free Tier
  * Paid Tier, per 1M tokens in USD

  ---

  * Input price
  * Free of charge
  * $0.15
  {% /table %}
  {% /tab %}
{% /tabs %}
"""
        rates_2026 = parse_official_gemini_pricing_markdown(sample_md, as_of=date(2026, 11, 27))
        rates_2027 = parse_official_gemini_pricing_markdown(sample_md, as_of=date(2027, 2, 1))
        self.assertAlmostEqual(rates_2026["gemini-3.8-flash"].input_per_1m, 0.75)
        self.assertAlmostEqual(rates_2026["gemini-3.8-flash"].output_per_1m, 3.75)
        self.assertAlmostEqual(rates_2027["gemini-3.8-flash"].input_per_1m, 1.50)
        self.assertAlmostEqual(rates_2027["gemini-3.8-flash"].output_per_1m, 7.50)
        self.assertAlmostEqual(rates_2026["gemini-3.5-flash-lite"].cached_input_per_1m, 0.03)
        self.assertAlmostEqual(rates_2026["gemini-embedding-001"].input_per_1m, 0.15)

        catalog = PricingCatalog(
            checked_at="2026-11-27T18:00:00+00:00",
            as_of_date="2026-11-27",
            source="live_official",
            usd_to_eur=0.92,
            cohere_usd_per_1k_units=2.0,
            models=rates_2026,
        )
        usage = TurnUsageSummary(
            input_tokens=1_000_000,
            output_tokens=100_000,
            thoughts_tokens=50_000,
            cached_tokens=200_000,
            total_tokens=1_150_000,
            embedding_calls=1,
            embedding_chars=400,
            cohere_calls=1,
            cohere_search_units=1,
            steps=[
                StepUsageRecord(
                    step="analyze_and_route",
                    provider="gemini_llm",
                    model="gemini-3.1-flash-lite",
                    input_tokens=200_000,
                    cached_tokens=200_000,
                    output_tokens=50_000,
                    api_calls=1,
                ),
                StepUsageRecord(
                    step="embed_state_layers",
                    provider="gemini_embedding",
                    model="gemini-embedding-001",
                    api_calls=1,
                    cache_hit=False,
                    chars=400,
                ),
                StepUsageRecord(
                    step="embed_territory",
                    provider="gemini_embedding",
                    model="gemini-embedding-001",
                    api_calls=0,
                    cache_hit=True,
                    chars=400,
                ),
                StepUsageRecord(
                    step="synthesize_response",
                    provider="gemini_llm",
                    model="gemini-3.5-flash-lite",
                    input_tokens=800_000,
                    output_tokens=50_000,
                    thoughts_tokens=50_000,
                    api_calls=1,
                ),
            ],
        )
        cost = compute_turn_cost(usage, catalog)
        # Router: 200k cached * 0.025/1M + 50k out * 1.50/1M = 0.005 + 0.075 = 0.080
        # Synth Lite: 800k in * 0.30/1M + (50k+50k) out * 2.50/1M = 0.240 + 0.250 = 0.490
        # Emb: ceil(400/4)=100 tok * 0.15/1M = 0.000015 -> Cohere: 1 * 0.002 = 0.002
        self.assertAlmostEqual(cost.coste_gemini_real_usd, 0.57, places=5)
        self.assertAlmostEqual(cost.coste_gemini_tier_lite_usd, 0.57, places=5)
        # Synth Flash: 800k * 0.75/1M + 100k * 3.75/1M = 0.600 + 0.375 = 0.975 -> + 0.080 = 1.055
        self.assertAlmostEqual(cost.coste_gemini_tier_flash_usd, 1.055, places=5)
        self.assertEqual(cost.embedding_tokens_est, 100)
        self.assertAlmostEqual(cost.coste_cohere_usd, 0.002, places=6)
        self.assertAlmostEqual(cost.coste_total_tier_lite_usd, 0.572015, places=6)
        self.assertAlmostEqual(cost.coste_total_tier_flash_usd, 1.057015, places=6)

    def test_cost_analytics_csv_upsert_preserves_historical_purged_sessions(self) -> None:
        """Verifica exportación idempotente sin PII a historico_sesiones_costes y historico_turnos_costes."""
        import csv
        import tempfile
        from pathlib import Path
        from src.app.audit_runner import export_cost_analytics_csvs
        from src.app.pricing import load_pricing_catalog
        from src.graph.memory import SessionMemoryStore
        from src.graph.state import AuditReport, StepUsageRecord, TurnUsageSummary

        with tempfile.TemporaryDirectory() as tmpdir:
            tmp = Path(tmpdir)
            db_path = tmp / "sessions.db"
            sess_csv = tmp / "historico_sesiones_costes.csv"
            turn_csv = tmp / "historico_turnos_costes.csv"

            # Sembrar una fila histórica de sesión ya purgada hace meses
            sess_csv.write_text(
                "session_id,fecha_inicio,total_turnos,coste_total_tier_lite_usd\n"
                "ses-purgada,2026-01-10,2,0.015000\n",
                encoding="utf-8-sig",
            )

            mem = SessionMemoryStore(db_path=db_path)
            mem.save_turn_and_update_slots(
                session_id="ses-activa01",
                state={
                    "session_id": "ses-activa01",
                    "query": "Consulta secreta con DNI 12345678A",
                    "effective_query": "Consulta efectiva",
                    "intent": "HOSPITALITY_CORE",
                    "route_decision": "parallel_retrieve",
                    "territorio_normalizado": "madrid",
                    "oficio_coloquial_detectado": "camarero",
                    "final_response": "Respuesta completa confidencial.",
                    "audit_report": AuditReport(passed=True, has_explicit_citations=True).model_dump(),
                    "node_timings_ms": {"analyze_and_route": 1200.0, "synthesize_response": 2800.0},
                    "models_used": {
                        "analyze_and_route": "gemini-3.1-flash-lite",
                        "synthesize_response": "gemini-3.5-flash-lite",
                    },
                    "usage_events": [
                        StepUsageRecord(
                            step="analyze_and_route",
                            provider="gemini_llm",
                            model="gemini-3.1-flash-lite",
                            input_tokens=3000,
                            output_tokens=300,
                            api_calls=1,
                        ).model_dump(),
                        StepUsageRecord(
                            step="synthesize_response",
                            provider="gemini_llm",
                            model="gemini-3.5-flash-lite",
                            input_tokens=7000,
                            output_tokens=600,
                            api_calls=1,
                        ).model_dump(),
                    ],
                },
            )

            catalog = load_pricing_catalog(fetch_live=False, snapshot_path=tmp / "no_snap.json")
            res1 = export_cost_analytics_csvs(
                db_path=db_path,
                pricing_catalog=catalog,
                sessions_csv_path=sess_csv,
                turns_csv_path=turn_csv,
            )
            res2 = export_cost_analytics_csvs(
                db_path=db_path,
                pricing_catalog=catalog,
                sessions_csv_path=sess_csv,
                turns_csv_path=turn_csv,
            )

            self.assertEqual(res1["sessions_total_csv"], 2)
            self.assertEqual(res2["sessions_total_csv"], 2)
            self.assertEqual(res2["turns_total_csv"], 1)

            raw_sess_text = sess_csv.read_text(encoding="utf-8-sig")
            raw_turn_text = turn_csv.read_text(encoding="utf-8-sig")
            self.assertNotIn("12345678A", raw_sess_text)
            self.assertNotIn("12345678A", raw_turn_text)
            self.assertNotIn("Respuesta completa", raw_turn_text)

            with sess_csv.open("r", encoding="utf-8-sig", newline="") as f:
                rows = {r["session_id"]: r for r in csv.DictReader(f)}
            self.assertIn("ses-purgada", rows)
            self.assertIn("ses-activa01", rows)
            self.assertEqual(rows["ses-activa01"]["territorio"], "madrid")
            self.assertGreater(float(rows["ses-activa01"]["coste_total_tier_lite_usd"]), 0.0)
            self.assertGreater(
                float(rows["ses-activa01"]["coste_total_tier_flash_usd"]),
                float(rows["ses-activa01"]["coste_total_tier_lite_usd"]),
            )

    def test_pricing_radar_detects_price_changes_new_models_and_upcoming_step_ups(self) -> None:
        """Verifica que el radar detecta cambios de tarifa, deprecación, modelos nuevos y subidas futuras."""
        from datetime import date
        from src.app.pricing import ModelRate, PricingCatalog, build_pricing_radar, parse_official_gemini_pricing_markdown

        sample_md = """
## Gemini 3.1 Flash-Lite  {% id="gemini-3.1-flash-lite" %}
*[`gemini-3.1-flash-lite`](/docs/models/gemini-3.1-flash-lite)*
{% tabs %}
  {% tab title="Standard" %}
  {% table %}
  * Feature
  * Free Tier
  * Paid Tier, per 1M tokens in USD

  ---

  * Input price
  * Free of charge
  * $0.20

  ---

  * Output price (including thinking tokens)
  * Free of charge
  * $1.50
  {% /table %}
  {% /tab %}
{% /tabs %}

## Gemini 3.8 Flash  {% id="gemini-3.8-flash" %}
*[`gemini-3.8-flash`](/docs/models/gemini-3.8-flash)*
{% tabs %}
  {% tab title="Standard" %}
  {% table %}
  * Feature
  * Free Tier
  * Paid Tier, per 1M tokens in USD

  ---

  * Input price
  * Free of charge
  * $0.75 through December 31, 2026.
  $1.50 starting January 1, 2027.

  ---

  * Output price (including thinking tokens)
  * Free of charge
  * $3.75 through December 31, 2026.
  $7.50 starting January 1, 2027.
  {% /table %}
  {% /tab %}
{% /tabs %}

## Gemini Old Legacy  {% id="gemini-old-legacy" %}
*[`gemini-old-legacy`](/docs/models/gemini-old-legacy)*
Warning: Gemini Old Legacy (`gemini-old-legacy`) is deprecated and will be shut down.
{% tabs %}
  {% tab title="Standard" %}
  {% table %}
  * Feature
  * Free Tier
  * Paid Tier, per 1M tokens in USD

  ---

  * Input price
  * Free of charge
  * $0.10

  ---

  * Output price (including thinking tokens)
  * Free of charge
  * $0.40
  {% /table %}
  {% /tab %}
{% /tabs %}
"""
        parsed = parse_official_gemini_pricing_markdown(sample_md, as_of=date(2026, 11, 27))
        self.assertIn("Desde 2027-01-01", parsed["gemini-3.8-flash"].upcoming_change)
        self.assertTrue(parsed["gemini-old-legacy"].deprecated)
        self.assertFalse(parsed["gemini-3.1-flash-lite"].deprecated)

        prev_catalog = PricingCatalog(
            checked_at="2026-11-26T08:00:00+00:00",
            as_of_date="2026-11-26",
            source="live_official",
            models={
                "gemini-3.1-flash-lite": ModelRate(model_id="gemini-3.1-flash-lite", input_per_1m=0.25, output_per_1m=1.50, cached_input_per_1m=0.025),
                "gemini-retired": ModelRate(model_id="gemini-retired", input_per_1m=0.50, output_per_1m=2.00, cached_input_per_1m=0.05),
            },
        )
        radar = build_pricing_radar(
            prev_catalog=prev_catalog,
            new_models=parsed,
            live_parsed_ids=set(parsed.keys()),
            configured_models=["gemini-3.1-flash-lite", "gemini-old-legacy"],
        )
        self.assertTrue(radar.needs_attention)
        self.assertIn("gemini-3.8-flash", radar.new_models)
        self.assertIn("gemini-retired", radar.removed_models)
        self.assertTrue(any("gemini-3.1-flash-lite" in c for c in radar.price_changes))
        self.assertTrue(any("gemini-old-legacy" in d for d in radar.deprecated_configured_models))
        self.assertTrue(any("gemini-3.8-flash" in u for u in radar.upcoming_price_changes))

    def test_cost_dashboard_html_generation_is_self_contained_and_pii_free(self) -> None:
        """Verifica que generate_cost_dashboard_html crea un HTML sin CDNs externos ni texto libre/PII."""
        import tempfile
        from pathlib import Path
        from src.app.audit_runner import export_cost_analytics_csvs
        from src.app.cost_dashboard import generate_cost_dashboard_html
        from src.app.pricing import load_pricing_catalog
        from src.graph.memory import SessionMemoryStore
        from src.graph.state import AuditReport, StepUsageRecord

        with tempfile.TemporaryDirectory() as tmpdir:
            tmp = Path(tmpdir)
            db_path = tmp / "sessions.db"
            sess_csv = tmp / "historico_sesiones_costes.csv"
            turn_csv = tmp / "historico_turnos_costes.csv"
            out_html = tmp / "dashboard_costes.html"

            mem = SessionMemoryStore(db_path=db_path)
            mem.save_turn_and_update_slots(
                session_id="ses-dash01",
                state={
                    "session_id": "ses-dash01",
                    "query": "Consulta confidencial con DNI 99988877Z",
                    "effective_query": "Consulta efectiva",
                    "intent": "HOSPITALITY_CORE",
                    "route_decision": "parallel_retrieve",
                    "territorio_normalizado": "zaragoza",
                    "oficio_coloquial_detectado": "cocinero",
                    "final_response": "Texto confidencial.",
                    "audit_report": AuditReport(passed=True, has_explicit_citations=True).model_dump(),
                    "node_timings_ms": {"analyze_and_route": 1000.0, "synthesize_response": 2000.0},
                    "models_used": {"analyze_and_route": "gemini-3.1-flash-lite", "synthesize_response": "gemini-3.5-flash-lite"},
                    "usage_events": [
                        StepUsageRecord(step="analyze_and_route", provider="gemini_llm", model="gemini-3.1-flash-lite", input_tokens=2500, output_tokens=250, api_calls=1).model_dump(),
                        StepUsageRecord(step="synthesize_response", provider="gemini_llm", model="gemini-3.5-flash-lite", input_tokens=7500, output_tokens=700, api_calls=1).model_dump(),
                    ],
                },
            )
            catalog = load_pricing_catalog(fetch_live=False, snapshot_path=tmp / "no_snap.json")
            export_cost_analytics_csvs(db_path=db_path, pricing_catalog=catalog, sessions_csv_path=sess_csv, turns_csv_path=turn_csv)
            dash = generate_cost_dashboard_html(
                sessions_csv_path=sess_csv,
                turns_csv_path=turn_csv,
                pricing_catalog=catalog,
                output_path=out_html,
            )
            self.assertTrue(out_html.exists())
            self.assertEqual(dash["sessions_in_dashboard"], 1)
            html_txt = out_html.read_text(encoding="utf-8")
            self.assertIn("ses-dash01", html_txt)
            self.assertNotIn("99988877Z", html_txt)
            self.assertNotIn("<script src=\"http", html_txt)

    def test_bloque_c_arithmetic_verification_and_transitive_fixed_point(self) -> None:
        """Verifica #13 (evaluación Python segura + aviso exacto) y #14 (resolución transitiva en punto fijo)."""
        from src.graph.state import DerivedCalculation, LegalCitation, LegalSynthesisSchema
        from src.retrieval.schemas import RetrievedDocument

        corpus_doc = RetrievedDocument(
            chunk_id="c-leon-1",
            source_file="convenio_leon_texto.md",
            norma_titulo="Convenio León",
            capa_normativa="convenio_provincial",
            territorio="leon",
            titulo_o_capitulo="Salarios",
            articulo="Art. 15",
            tipo_contenido="articulo",
            text="El salario base mensual es de 1.304,76 € en 15 pagas anuales, con un plus de nocturnidad del 20%.",
            score=0.95,
        )

        # #14 Cadena encadenada válida de 4 pasos (A -> B -> C -> D)
        valid_synth = LegalSynthesisSchema(
            jerarquia_normativa_aplicada="Convenio León + ET.",
            citas_normativas=[
                LegalCitation(
                    norma="Convenio León",
                    capa_normativa="convenio_provincial",
                    articulo_o_tabla="Art. 15",
                    extracto_clave="1.304,76 € en 15 pagas + 20% nocturnidad.",
                )
            ],
            cifras_y_datos_criticos=["1.304,76 €", "20%"],
            calculos_derivados=[
                DerivedCalculation(
                    concepto="Salario anual base",
                    formula_aplicada="1304.76 * 15",
                    operandos_base_del_corpus=["1.304,76", "15"],
                    resultado_formateado="19.571,40 €/año",
                ),
                DerivedCalculation(
                    concepto="Plus nocturno anual 20%",
                    formula_aplicada="19571.40 * 0.20",
                    operandos_base_del_corpus=["19.571,40", "0.20"],
                    resultado_formateado="3.914,28 €/año",
                ),
                DerivedCalculation(
                    concepto="Total anual con nocturnidad",
                    formula_aplicada="19571.40 + 3914.28",
                    operandos_base_del_corpus=["19.571,40", "3.914,28"],
                    resultado_formateado="23.485,68 €/año",
                ),
                DerivedCalculation(
                    concepto="Mensual prorrateado con nocturnidad",
                    formula_aplicada="23485.68 / 12",
                    operandos_base_del_corpus=["23.485,68", "12"],
                    resultado_formateado="1.957,14 €/mes",
                ),
            ],
            respuesta_final_markdown=(
                "Según el Art. 15 del Convenio de León, el salario anual es **19.571,40 €**, "
                "el plus nocturno **3.914,28 €**, el total anual **23.485,68 €** y el mensual prorrateado **1.957,14 €**."
            ),
        )
        ok_report = self.nodes._audit_numerical_and_citation_fidelity(
            synthesis=valid_synth,
            docs=[corpus_doc],
            expected_territorio="leon",
        )
        self.assertTrue(ok_report.passed, msg=f"Warnings inesperados: {ok_report.warnings}")
        self.assertEqual(ok_report.unverified_numbers, [])

        # #13 Error aritmético real ('19.571,40 + 3.914,28' != '23.486,03 €')
        bad_math_synth = LegalSynthesisSchema(
            jerarquia_normativa_aplicada="Convenio León.",
            citas_normativas=valid_synth.citas_normativas,
            cifras_y_datos_criticos=["1.304,76 €"],
            calculos_derivados=[
                DerivedCalculation(
                    concepto="Salario anual base",
                    formula_aplicada="1304.76 * 15",
                    operandos_base_del_corpus=["1.304,76", "15"],
                    resultado_formateado="19.571,40 €/año",
                ),
                DerivedCalculation(
                    concepto="Total anual erróneo",
                    formula_aplicada="19571.40 + 3914.28",
                    operandos_base_del_corpus=["19.571,40", "15"],
                    resultado_formateado="23.486,03 €/año",
                ),
            ],
            respuesta_final_markdown="Según el Art. 15 del Convenio de León, el total asciende a **23.486,03 €**.",
        )
        bad_report = self.nodes._audit_numerical_and_citation_fidelity(
            synthesis=bad_math_synth,
            docs=[corpus_doc],
            expected_territorio="leon",
        )
        self.assertFalse(bad_report.passed)
        self.assertTrue(any("23.485,68" in w for w in bad_report.warnings))
        self.assertIsNone(self.nodes._safe_eval_arithmetic_expr("Según convenio proporcional a días"))

    def test_bloque_c_pay_breakdown_and_collapsed_tables(self) -> None:
        """Verifica #7 (coherencia de pagas M+K=N y mensual*N vs anual) y #12 (columnas comparativas colapsadas)."""
        from src.graph.state import LegalCitation, LegalSynthesisSchema
        from src.retrieval.schemas import RetrievedDocument

        doc = RetrievedDocument(
            chunk_id="c-t1",
            source_file="convenio_leon_texto.md",
            norma_titulo="Convenio León",
            capa_normativa="convenio_provincial",
            territorio="leon",
            titulo_o_capitulo="Salarios",
            articulo="Anexo I",
            tipo_contenido="tabla_salarial",
            text="Base mensual 1.304,76 €. Prorrateado 1.630,95 €. Anual 19.571,40 €. Año 2026: 1.304,76 €.",
            score=0.95,
        )
        cite = [
            LegalCitation(
                norma="Convenio León",
                capa_normativa="convenio_provincial",
                articulo_o_tabla="Anexo I",
                extracto_clave="1.304,76 €",
            )
        ]

        # #7 Desglose inválido de pagas (13 mensualidades + 2 extras)
        bad_pay = LegalSynthesisSchema(
            jerarquia_normativa_aplicada="Convenio León.",
            citas_normativas=cite,
            respuesta_final_markdown="Según el Anexo I se perciben 15 pagas (13 mensualidades + 2 pagas extraordinarias).",
        )
        rep_pay = self.nodes._audit_numerical_and_citation_fidelity(bad_pay, [doc], expected_territorio="leon")
        self.assertFalse(rep_pay.passed)
        self.assertTrue(any("desglose de pagas" in w for w in rep_pay.warnings))

        # #12 Columnas comparativas colapsadas (Sin prorratear vs Con pagas prorrateadas idénticas)
        collapsed_md = (
            "Según el Anexo I:\n\n"
            "| Nivel | Sin prorratear (€/mes) | Con pagas prorrateadas (€/mes) |\n"
            "| --- | --- | --- |\n"
            "| Camarero | 1.630,95 € | 1.630,95 € |\n"
        )
        bad_collapsed = LegalSynthesisSchema(
            jerarquia_normativa_aplicada="Convenio León.",
            citas_normativas=cite,
            respuesta_final_markdown=collapsed_md,
        )
        rep_col = self.nodes._audit_numerical_and_citation_fidelity(bad_collapsed, [doc], expected_territorio="leon")
        self.assertFalse(rep_col.passed)
        self.assertTrue(any("colapsadas" in w for w in rep_col.warnings))

        # No falso positivo en comparativa entre años (2025 vs 2026) o totales anuales sin vs con prorrateo
        valid_years_md = (
            "Según el Anexo I (15 pagas: 12 mensualidades + 3 pagas extraordinarias):\n\n"
            "| Nivel | Salario 2025 (€/mes) | Salario 2026 (€/mes) | Total Anual (Sin prorratear) | Total Anual (Prorrateadas) |\n"
            "| --- | --- | --- | --- | --- |\n"
            "| Camarero | 1.304,76 € | 1.304,76 € | 19.571,40 € | 19.571,40 € |\n"
        )
        ok_years = LegalSynthesisSchema(
            jerarquia_normativa_aplicada="Convenio León.",
            citas_normativas=cite,
            respuesta_final_markdown=valid_years_md,
        )
        rep_ok = self.nodes._audit_numerical_and_citation_fidelity(ok_years, [doc], expected_territorio="leon")
        self.assertTrue(rep_ok.passed, msg=f"Falso positivo detectado: {rep_ok.warnings}")

    def test_bloque_c_selective_a1_model_escalation(self) -> None:
        """Verifica #8: A1 escala a GEMINI_AUDIT_RETRY_MODEL solo cuando el reintento proviene de fallo numérico."""
        from src.config import GEMINI_AUDIT_RETRY_MODEL, GEMINI_REASONING_MODEL
        from src.graph.state import AuditReport, LegalCitation, LegalSynthesisSchema
        from src.retrieval.schemas import RetrievedDocument

        mock_synth = LegalSynthesisSchema(
            jerarquia_normativa_aplicada="Convenio León.",
            citas_normativas=[
                LegalCitation(
                    norma="Convenio León",
                    capa_normativa="convenio_provincial",
                    articulo_o_tabla="Art. 15",
                    extracto_clave="1.304,76 €",
                )
            ],
            respuesta_final_markdown="Importe según Art. 15: **1.304,76 €**.",
        )
        doc = RetrievedDocument(
            chunk_id="c1",
            source_file="convenio_leon_texto.md",
            norma_titulo="Convenio León",
            capa_normativa="convenio_provincial",
            territorio="leon",
            titulo_o_capitulo="Salarios",
            articulo="Art. 15",
            tipo_contenido="articulo",
            text="1.304,76 €",
            score=0.9,
        )
        base_state: LegalGraphState = {
            "session_id": "ses-a1",
            "query": "¿Cuánto cobro?",
            "effective_query": "¿Cuánto cobra un camarero en León?",
            "territorio_normalizado": "leon",
            "retrieved_docs": [doc],
        }
        with patch("src.graph.nodes._call_structured_llm", return_value=(mock_synth, "mock")) as m_call:
            self.nodes.synthesize_response_node({**base_state, "audit_retry_count": 0})
            self.assertEqual(m_call.call_args.kwargs["preferred_model"], GEMINI_REASONING_MODEL)

            failed_audit = AuditReport(
                passed=False,
                has_explicit_citations=True,
                unverified_numbers=["23.486,03"],
                warnings=["Error aritmético en cálculo declarado: da 23.485,83"],
            ).model_dump()
            self.nodes.synthesize_response_node(
                {**base_state, "audit_retry_count": 1, "audit_report": failed_audit}
            )
            self.assertEqual(m_call.call_args.kwargs["preferred_model"], GEMINI_AUDIT_RETRY_MODEL)

    def test_bloque_a_condiciones_migration_isolation_and_router_compaction(self) -> None:
        """Verifica #4 (migración SQLite de active_condiciones sin state poisoning) y #11 (compactación CPU)."""
        import sqlite3
        import tempfile
        from pathlib import Path
        from src.graph.state import AuditReport

        with tempfile.TemporaryDirectory() as tmpdir:
            db_path = Path(tmpdir) / "legacy_sessions.db"
            # Crear esquema antiguo SIN active_condiciones_json
            conn = sqlite3.connect(str(db_path))
            conn.executescript(
                """
                CREATE TABLE sessions (
                    session_id TEXT PRIMARY KEY,
                    title TEXT NOT NULL,
                    active_territorio TEXT,
                    active_oficio_coloquial TEXT,
                    active_categoria_aleh TEXT,
                    active_area_funcional_aleh TEXT,
                    pending_clarification_query TEXT,
                    created_at TEXT NOT NULL,
                    updated_at TEXT NOT NULL
                );
                """
            )
            conn.commit()
            conn.close()

            mem = SessionMemoryStore(db_path=db_path)
            with mem._connect() as c:
                cols = {r["name"] for r in c.execute("PRAGMA table_info(sessions)").fetchall()}
            self.assertIn("active_condiciones_json", cols)

            mem.save_turn_and_update_slots(
                session_id="ses-cond",
                state={
                    "query": "Trabajo en un bingo en Ponferrada horario nocturno 40h",
                    "effective_query": "Salario camarero bingo Ponferrada nocturno 40h",
                    "intent": "HOSPITALITY_CORE",
                    "route_decision": "parallel_retrieve",
                    "territorio_normalizado": "leon",
                    "condiciones_activas": {"establecimiento": "bingo", "horario": "nocturno", "jornada": "40h"},
                    "final_response": "Respuesta OK.",
                    "audit_report": AuditReport(passed=True, has_explicit_citations=True).model_dump(),
                },
            )
            self.assertEqual(
                mem.get_slots("ses-cond").active_condiciones,
                {"establecimiento": "bingo", "horario": "nocturno", "jornada": "40h"},
            )

            # Intento OUT_OF_SCOPE / UNSUPPORTED_PROVINCE no envenena active_condiciones
            mem.save_turn_and_update_slots(
                session_id="ses-cond",
                state={
                    "query": "¿Y en Valencia en un hotel?",
                    "effective_query": "¿Y en Valencia?",
                    "intent": "UNSUPPORTED_PROVINCE",
                    "route_decision": "block_out_of_scope",
                    "condiciones_activas": {"establecimiento": "hotel_5"},
                    "final_response": "Bloqueado.",
                    "audit_report": AuditReport(passed=True, has_explicit_citations=False).model_dump(),
                },
            )
            self.assertEqual(
                mem.get_slots("ses-cond").active_condiciones,
                {"establecimiento": "bingo", "horario": "nocturno", "jornada": "40h"},
            )

        # #11 Compactación determinista del historial
        old_table_resp = "Resumen inicial.\n| Col A | Col B |\n| --- | --- |\n| 1.200 € | 1.500 € |\n" + ("Texto adicional largo. " * 30)
        history = [
            {"role": "user", "content": "Turno 1 usuario"},
            {"role": "assistant", "content": old_table_resp},
            {"role": "user", "content": "Turno 2 usuario"},
            {"role": "assistant", "content": "Última respuesta reciente con tabla breve."},
        ]
        compacted = SessionMemoryStore.compact_history_for_router(history, max_old_chars=120)
        self.assertEqual(compacted[0]["content"], "Turno 1 usuario")
        self.assertNotIn("| Col A |", compacted[1]["content"])
        self.assertLessEqual(len(compacted[1]["content"]), 120)
        self.assertEqual(compacted[3]["content"], "Última respuesta reciente con tabla breve.")

        # Compatibilidad estricta Gemini response_schema (sin additionalProperties)
        import json as _json
        from src.graph.state import LegalSynthesisSchema
        self.assertNotIn("additionalProperties", _json.dumps(QueryAnalysisSchema.model_json_schema()))
        self.assertNotIn("additionalProperties", _json.dumps(LegalSynthesisSchema.model_json_schema()))

    def test_bloque_e_geo_deduplication_and_pdf_export_conversational(self) -> None:
        """Verifica E1 (aviso_geo sin duplicar) y E2 (petición PDF/exportación sin bloqueo OUT_OF_SCOPE)."""
        from src.graph.state import LegalCitation, LegalSynthesisSchema
        from src.retrieval.schemas import RetrievedDocument

        # E1: Si el LLM repite el texto del aviso al principio, synthesize_response_node no debe duplicarlo
        aviso_txt = "Se asume Ponferrada (León) por el contexto activo de la sesión; si te refieres a otra provincia indícamelo."
        dup_synth = LegalSynthesisSchema(
            jerarquia_normativa_aplicada="Convenio León.",
            citas_normativas=[
                LegalCitation(
                    norma="Convenio León",
                    capa_normativa="convenio_provincial",
                    articulo_o_tabla="Art. 15",
                    extracto_clave="1.304,76 €",
                )
            ],
            respuesta_final_markdown=f"{aviso_txt}\n\nEl salario es **1.304,76 €** (Art. 15).",
        )
        doc = RetrievedDocument(
            chunk_id="c-e1",
            source_file="convenio_leon_texto.md",
            norma_titulo="Convenio León",
            capa_normativa="convenio_provincial",
            territorio="leon",
            titulo_o_capitulo="Salarios",
            articulo="Art. 15",
            tipo_contenido="articulo",
            text="1.304,76 €",
            score=0.9,
        )
        with patch("src.graph.nodes._call_structured_llm", return_value=(dup_synth, "mock")):
            out = self.nodes.synthesize_response_node(
                {
                    "session_id": "ses-e1",
                    "query": "¿Y allí?",
                    "effective_query": "¿Salario en Ponferrada?",
                    "territorio_normalizado": "leon",
                    "aviso_ambiguedad_geografica": aviso_txt,
                    "retrieved_docs": [doc],
                }
            )
        self.assertEqual(out["final_response"].lower().count("se asume ponferrada"), 1)

        # E2: Petición de resumen en PDF en sesión activa -> respuesta conversacional sin OUT_OF_SCOPE
        pdf_analysis = QueryAnalysisSchema(
            intent="HOSPITALITY_CORE",
            motivo_clasificacion="Solicitud de formato/exportación sobre la sesión activa.",
            provincias_detectadas_en_turno_actual=[],
            cambio_de_puesto_en_turno_actual=False,
            requiere_consulta_normativa_bbdd=False,
            requiere_convenio_provincial=False,
            requiere_puesto_o_categoria=False,
            respuesta_conversacional_directa=(
                "No puedo generar archivos PDF descargables directamente, pero puedo redactarte aquí un resumen estructurado listo para copiar o imprimir como PDF."
            ),
            consulta_autocontenida_resuelta="Exportación a PDF de la respuesta anterior.",
            query_busqueda_hibrida="resumen pdf",
        )
        st_pdf: LegalGraphState = {
            "session_id": "ses-e2",
            "query": "¿Me haces un resumen en pdf?",
            "session_slots": SessionContextSlots(active_territorio="madrid").model_dump(),
            "conversation_history": [{"role": "user", "content": "Consulta previa de faltas"}],
        }
        with patch("src.graph.nodes._call_structured_llm", return_value=(pdf_analysis, "mock")):
            route_pdf = self.nodes.analyze_and_route_node(st_pdf)
        self.assertEqual(route_pdf["intent"], "HOSPITALITY_CORE")
        self.assertEqual(route_pdf["route_decision"], "ask_clarification")
        clarif_pdf = self.nodes.ask_clarification_node({**st_pdf, **route_pdf})
        self.assertIn("PDF", clarif_pdf["final_response"])
        self.assertNotIn("Fuera del Dominio", clarif_pdf["final_response"])

    def test_bloque_b_conditional_table_gating_and_dynamic_aspect_bm25(self) -> None:
        """Verifica #10 (no cargar tablas si requiere_tablas_salariales=False) y #1c (BM25 dinámico)."""
        from src.retrieval.schemas import RetrievedDocument
        from src.retrieval.vector_store import AiHorecaVectorStore

        vs = AiHorecaVectorStore.__new__(AiHorecaVectorStore)
        vs.cohere = None
        candidates = [
            RetrievedDocument(
                chunk_id="art1",
                source_file="convenio_leon_texto.md",
                norma_titulo="Convenio León",
                capa_normativa="convenio_provincial",
                territorio="leon",
                titulo_o_capitulo="Ámbito",
                articulo="Art. 2",
                tipo_contenido="articulo",
                text="Ámbito funcional aplicable a establecimientos de hostelería, bares, cafeterías y bingos.",
                score=0.95,
                rerank_score=0.95,
            ),
            RetrievedDocument(
                chunk_id="tbl1",
                source_file="convenio_leon_texto.md",
                norma_titulo="Convenio León",
                capa_normativa="convenio_provincial",
                territorio="leon",
                titulo_o_capitulo="Tablas Salariales",
                articulo="Anexo I",
                tipo_contenido="tabla_salarial",
                text="| Categoría | Mes |\n| --- | --- |\n| Camarero | 1.304,76 € |",
                score=0.92,
                rerank_score=0.92,
            ),
        ]
        selected_no_tables = vs.rerank_and_select_by_territory(
            candidates=candidates,
            query="¿Esas tablas valen para un bingo?",
            territorios=["leon"],
            use_cohere_rerank=False,
            requiere_tablas_salariales=False,
        )
        self.assertTrue(any(d.chunk_id == "art1" for d in selected_no_tables))
        self.assertFalse(any(d.tipo_contenido == "tabla_salarial" for d in selected_no_tables))

        dyn_bm25 = AiHorecaVectorStore._extract_dynamic_aspect_bm25_queries(
            ["acumulación de faltas leves de puntualidad y sanciones"],
            [],
        )
        self.assertEqual(len(dyn_bm25), 1)
        self.assertIn("puntualidad", dyn_bm25[0])
        self.assertIn("sanciones", dyn_bm25[0])

    def test_bloque_e4_aleh_vi_base_2023_chunks_and_cap_viii(self) -> None:
        """Verifica E4: el texto base BOE 10/03/2023 del VI ALEH aporta Cap. VIII (Arts. 38-42) sin alterar aleh_vi_estatal.md."""
        from src.config import PROCESSED_DATA_DIR
        from src.retrieval.chunker import chunk_all_processed_documents

        all_chunks = chunk_all_processed_documents(PROCESSED_DATA_DIR)
        base_chunks = [c for c in all_chunks if c.source_file == "aleh_vi_base_2023.md"]
        mod_2026_chunks = [c for c in all_chunks if c.source_file == "aleh_vi_estatal.md"]

        self.assertEqual(len(base_chunks), 156)
        self.assertEqual(len(mod_2026_chunks), 33)
        self.assertTrue(all(c.capa_normativa == "aleh_estatal" for c in base_chunks))
        art_38 = [c for c in base_chunks if "Artículo 38" in c.articulo]
        art_41 = [c for c in base_chunks if "Artículo 41" in c.articulo]
        self.assertTrue(art_38 and any("puntualidad" in c.text.lower() for c in art_38))
        self.assertTrue(art_41 and any("amonestación" in c.text.lower() or "suspensión" in c.text.lower() for c in art_41))

    def test_validator_lowercase_article_heading_and_intact_articles(self) -> None:
        """Verifica LOWERCASE_ARTICLE_HEADING en validator y chunks íntegros de Art. 29 ET y Art. 16.º León."""
        import json
        import tempfile
        from pathlib import Path
        from src.config import BOUNDARIES_CACHE_PATH, PROCESSED_DATA_DIR
        from src.ingestion.validator import validate_document
        from src.retrieval.chunker import chunk_markdown_document

        with tempfile.TemporaryDirectory(prefix="val_lc_art_") as tmpdir:
            bad_md = Path(tmpdir) / "doc_malo.md"
            bad_md.write_text(
                "# Título\n\n### Artículo 1. Pago.\n\nTexto previo en el\n\n### artículo 49.2.\n\nFin.\n",
                encoding="utf-8",
            )
            rep = validate_document(bad_md, strict=False)
            self.assertFalse(rep.passed)
            self.assertTrue(any(i.code == "LOWERCASE_ARTICLE_HEADING" and i.severity == "ERROR" for i in rep.issues))

        cache = json.loads(BOUNDARIES_CACHE_PATH.read_text(encoding="utf-8"))
        et_chunks = chunk_markdown_document(PROCESSED_DATA_DIR / "estatuto_trabajadores_consolidado.md", cache)
        art29 = [c for c in et_chunks if c.articulo.startswith("Artículo 29.")]
        self.assertTrue(art29)
        self.assertTrue(any("interés por mora" in c.text.lower() for c in art29))

        leon_chunks = chunk_markdown_document(PROCESSED_DATA_DIR / "convenio_leon_texto.md", cache)
        art16_leon = [c for c in leon_chunks if "Artículo 16." in c.articulo]
        self.assertTrue(art16_leon and all("82.3" in c.articulo for c in art16_leon))

    def test_territory_display_accents_sorting_and_compact_format(self) -> None:
        """Verifica tilde en Almería, orden alfabético, formato compacto ' · ' y sin jerga interna."""
        from src.graph.nodes import _format_supported_territories_display

        inline, bullets = _format_supported_territories_display(
            {"almeria", "catalunya", "alava", "madrid", "leon", "huelva", "a_coruna", "jaen", "cadiz"}
        )
        self.assertIn("Almería", inline)
        self.assertNotIn("Almeria", inline)
        plain_bullets = [b.removeprefix("- ").strip().strip("*") for b in bullets]
        self.assertEqual(plain_bullets[0], "A Coruña")
        cat_idx = next(i for i, b in enumerate(plain_bullets) if b.startswith("Cataluña"))
        self.assertLess(plain_bullets.index("Almería"), cat_idx)

        nodes_many = AiHorecaGraphNodes.__new__(AiHorecaGraphNodes)
        nodes_many.indexed_territories = {
            "alava", "almeria", "baleares", "cadiz", "catalunya",
            "cordoba", "huelva", "jaen", "leon", "madrid", "sevilla",
        }
        nodes_many.vector_store = None
        state: LegalGraphState = {
            "session_id": "ses-compact-test",
            "query": "¿Cuál es mi sueldo de camarero?",
            "requiere_consulta_normativa_bbdd": True,
            "requiere_convenio_provincial": True,
            "requiere_puesto_o_categoria": False,
        }
        res = nodes_many.ask_clarification_node(state)
        body = res["final_response"]
        self.assertIn("Almería", body)
        self.assertIn(" · ", body)
        self.assertNotIn("Gatekeeper Contextual", body)

    def test_router_cpu_guardrail_blocks_normative_direct_reply(self) -> None:
        """Si el router filtra artículos o plazos legales en respuesta directa, la guarda CPU fuerza RAG."""
        leaky_analysis = QueryAnalysisSchema(
            intent="HOSPITALITY_CORE",
            motivo_clasificacion="Aclaración directa.",
            provincias_detectadas_en_turno_actual=["leon"],
            cambio_de_puesto_en_turno_actual=False,
            requiere_consulta_normativa_bbdd=False,
            requiere_convenio_provincial=True,
            requiere_puesto_o_categoria=False,
            respuesta_conversacional_directa=(
                "Según el Art. 29.1 del Estatuto de los Trabajadores, el límite es el 31 de diciembre."
            ),
            consulta_autocontenida_resuelta="Plazo legal máximo del salario de noviembre en León.",
            query_busqueda_hibrida="plazo pago salario leon estatuto articulo 29",
        )
        state: LegalGraphState = {
            "session_id": "ses-guard-leak",
            "query": "¿En qué quedamos con el 31 de diciembre?",
            "session_slots": SessionContextSlots(active_territorio="leon").model_dump(),
            "conversation_history": [],
        }
        with patch("src.graph.nodes._call_structured_llm", return_value=(leaky_analysis, "mock_model")):
            res = self.nodes.analyze_and_route_node(state)

        self.assertTrue(res["requiere_consulta_normativa_bbdd"])
        self.assertEqual(res["route_decision"], "parallel_retrieve")
        self.assertIsNone(res["respuesta_conversacional_directa"])

    def test_state_only_rerank_threshold_filters_low_score_noise(self) -> None:
        """En consultas sin territorio, el relleno estatal exige rerank_score >= 0.15 tras los mínimos."""
        from src.retrieval.schemas import RetrievedDocument
        from src.retrieval.vector_store import AiHorecaVectorStore

        vs = AiHorecaVectorStore.__new__(AiHorecaVectorStore)
        vs.is_cloud = False
        vs._cohere_client = None

        docs = [
            RetrievedDocument(
                chunk_id="et1", source_file="et.md", norma_titulo="ET",
                capa_normativa="estatuto_trabajadores", territorio="estatal",
                titulo_o_capitulo="Cap II", articulo="Art. 29", tipo_contenido="articulo",
                text="Pago del salario.", score=0.9, rerank_score=0.90,
            ),
            RetrievedDocument(
                chunk_id="et2", source_file="et.md", norma_titulo="ET",
                capa_normativa="estatuto_trabajadores", territorio="estatal",
                titulo_o_capitulo="Cap II", articulo="Art. 26", tipo_contenido="articulo",
                text="Del salario.", score=0.7, rerank_score=0.70,
            ),
            RetrievedDocument(
                chunk_id="aleh1", source_file="aleh.md", norma_titulo="VI ALEH",
                capa_normativa="aleh_estatal", territorio="estatal",
                titulo_o_capitulo="Cap I", articulo="Art. 1", tipo_contenido="articulo",
                text="Ámbito.", score=0.5, rerank_score=0.30,
            ),
            RetrievedDocument(
                chunk_id="aleh_noise", source_file="aleh.md", norma_titulo="VI ALEH",
                capa_normativa="aleh_estatal", territorio="estatal",
                titulo_o_capitulo="Cap VIII", articulo="Art. 40", tipo_contenido="articulo",
                text="Faltas muy graves.", score=0.2, rerank_score=0.05,
            ),
            RetrievedDocument(
                chunk_id="et_noise", source_file="et.md", norma_titulo="ET",
                capa_normativa="estatuto_trabajadores", territorio="estatal",
                titulo_o_capitulo="Cap V", articulo="Art. 55", tipo_contenido="articulo",
                text="Despido disciplinario.", score=0.1, rerank_score=0.02,
            ),
        ]
        selected = vs.rerank_and_select_by_territory(
            candidates=docs,
            query="¿Hasta qué día pueden pagarme el sueldo?",
            territorios=[],
            use_cohere_rerank=False,
        )
        sel_ids = {d.chunk_id for d in selected}
        self.assertIn("et1", sel_ids)
        self.assertIn("et2", sel_ids)
        self.assertIn("aleh1", sel_ids)
        self.assertNotIn("aleh_noise", sel_ids)
        self.assertNotIn("et_noise", sel_ids)

    def test_b2_skips_low_coverage_when_silent_prov_and_skips_tables_on_false(self) -> None:
        """No dispara low_coverage ante silencio provincial con ET fuerte ni anexa tablas si requiere_tablas=False."""
        from src.retrieval.schemas import RetrievedDocument

        et_strong = RetrievedDocument(
            chunk_id="et_29", source_file="et.md", norma_titulo="ET",
            capa_normativa="estatuto_trabajadores", territorio="estatal",
            titulo_o_capitulo="Cap II", articulo="Art. 29", tipo_contenido="articulo",
            text="Liquidación y pago.", score=0.8, rerank_score=0.80,
        )
        leon_low = [
            RetrievedDocument(
                chunk_id=f"leon_{i}", source_file="convenio_leon_texto.md", norma_titulo="León",
                capa_normativa="convenio_provincial", territorio="leon",
                titulo_o_capitulo="Cap III", articulo=f"Art. {i}", tipo_contenido="articulo",
                text=f"Texto general {i}. Ver anexo salarial.", score=0.3, rerank_score=0.12,
                matched_territorio="leon",
            )
            for i in range(6)
        ]
        leon_low[0].text = "Ver las tablas salariales del Anexo I para retribuciones."
        refs = AiHorecaGraphNodes._extract_missing_cross_refs(
            selected_docs=[et_strong, leon_low[0]],
            territorios=["leon"],
            enriched_query="plazo pago sueldo noviembre",
            role_context=None,
            requiere_tablas_salariales=False,
            branch_docs=leon_low,
        )
        self.assertEqual(refs, [])

    def test_call_structured_llm_custom_fallback_order(self) -> None:
        """Verifica que _call_structured_llm respeta el orden personalizado de fallback_models tras 503."""
        from types import SimpleNamespace
        from unittest.mock import MagicMock
        from src.graph.nodes import _MODEL_COOLDOWN_UNTIL, _call_structured_llm

        tried: list[str] = []
        ok_obj = QueryAnalysisSchema(
            intent="HOSPITALITY_CORE",
            motivo_clasificacion="OK",
            provincias_detectadas_en_turno_actual=["leon"],
            cambio_de_puesto_en_turno_actual=False,
            requiere_consulta_normativa_bbdd=True,
            requiere_convenio_provincial=True,
            requiere_puesto_o_categoria=False,
            consulta_autocontenida_resuelta="Test",
            query_busqueda_hibrida="test",
        )

        def _fake_generate(model, contents, config):
            tried.append(model)
            if model == "m-primary":
                raise RuntimeError("503 UNAVAILABLE")
            return SimpleNamespace(parsed=ok_obj, text="", usage_metadata=None)

        fake_client = MagicMock()
        fake_client.models.generate_content.side_effect = _fake_generate
        _MODEL_COOLDOWN_UNTIL.clear()
        with patch("src.graph.nodes.get_genai_client", return_value=fake_client):
            parsed, used = _call_structured_llm(
                prompt="hola",
                schema=QueryAnalysisSchema,
                preferred_model="m-primary",
                system_instruction="sys",
                fallback_models=["m-synth-backup", "m-lite-router"],
            )
        self.assertEqual(used, "m-synth-backup")
        self.assertEqual(tried, ["m-primary", "m-synth-backup"])
        _MODEL_COOLDOWN_UNTIL.clear()

    def test_global_comparison_turn2_todas_las_provincias_dedup_and_memory(self) -> None:
        """Verifica Turno 2: 'Todas las provincias' rompe el bucle, deduplica Cataluña y guarda slot real."""
        sid = "ses-test-global-turn2"
        self.mem.delete_session(sid)
        try:
            canonical_all = _canonical_indexed_territories(self.nodes.indexed_territories)
            mock_t2 = QueryAnalysisSchema(
                intent="HOSPITALITY_CORE",
                motivo_clasificacion="Desbloqueo ámbito global",
                provincias_detectadas_en_turno_actual=["catalunya", "barcelona", "girona", "madrid"],
                cambio_de_puesto_en_turno_actual=False,
                requiere_consulta_normativa_bbdd=True,
                requiere_convenio_provincial=True,
                requiere_puesto_o_categoria=True,
                es_comparativa_global=True,
                consulta_autocontenida_resuelta="Comparativa de horas extra en todas las provincias",
                query_busqueda_hibrida="hora extra tabla salarial",
            )
            state_t2: LegalGraphState = {
                "session_id": sid,
                "query": "Todas las provincias",
                "session_slots": SessionContextSlots(
                    active_territorio=ALL_TERRITORIES_SENTINEL,
                    pending_clarification_query="Comparativa de horas extra en cada provincia",
                ).model_dump(),
                "conversation_history": [],
            }
            with patch("src.graph.nodes._call_structured_llm", return_value=(mock_t2, "mock_model")):
                res_t2 = self.nodes.analyze_and_route_node(state_t2)
            # Debe colapsar catalunya+barcelona+girona a ['catalunya', 'madrid'] sin duplicados
            self.assertEqual(res_t2["territorios_normalizados"], ["catalunya", "madrid"])
            self.assertEqual(res_t2["route_decision"], "ask_clarification")

            # Si el LLM devuelve [] ante "Todas las provincias", Python expande al universo completo canónico
            mock_t2_empty = mock_t2.model_copy(update={"provincias_detectadas_en_turno_actual": []})
            with patch("src.graph.nodes._call_structured_llm", return_value=(mock_t2_empty, "mock_model")):
                res_t2_all = self.nodes.analyze_and_route_node(state_t2)
            self.assertEqual(res_t2_all["territorio_normalizado"], ALL_TERRITORIES_SENTINEL)
            self.assertEqual(res_t2_all["territorios_normalizados"], canonical_all)

            clarif_t2 = self.nodes.ask_clarification_node({**state_t2, **res_t2_all})
            self.assertIn("Puesto de Trabajo Requerido", clarif_t2["final_response"])
            self.assertNotIn("qué provincias o territorios deseas comparar", clarif_t2["final_response"].lower())

            full_state_t2: LegalGraphState = {**state_t2, **res_t2_all, **clarif_t2}
            slots_after = self.mem.save_turn_and_update_slots(sid, full_state_t2)
            self.assertEqual(slots_after.active_territorio, ALL_TERRITORIES_SENTINEL)
            turns = self.mem.get_full_turns(sid)
            self.assertIn("Solicitó puesto de trabajo al usuario", turns[-1].assistant_summary)
            self.assertNotIn("selección de provincias", turns[-1].assistant_summary)
        finally:
            self.mem.delete_session(sid)

    def test_ui_list_collapse_and_no_global_contagion_when_narrowed(self) -> None:
        """Verifica colapso de subprovincias de Cataluña (sin Lleida) y no-contagio desde effective_query."""
        collapsed = _collapse_multiprovincial_territories(
            ["madrid", "barcelona", "girona", "tarragona", "lleida", "leon"],
            self.nodes.indexed_territories,
        )
        self.assertEqual(collapsed, ["madrid", "catalunya", "lleida", "leon"])
        # Una subprovincia aislada sigue conservando su clave si el usuario solo pidió Barcelona
        single = _collapse_multiprovincial_territories(["barcelona", "madrid"], self.nodes.indexed_territories)
        self.assertEqual(single, ["barcelona", "madrid"])

        # Turno acotado explícito tras historial global: effective_query menciona 'todas las provincias',
        # pero el turno actual seleccionó solo ['madrid', 'leon'] -> no debe expandirse ni contagiarse is_global_comp
        mock_subset = QueryAnalysisSchema(
            intent="HOSPITALITY_CORE",
            motivo_clasificacion="Subconjunto explícito",
            provincias_detectadas_en_turno_actual=["Madrid · Cataluña (Barcelona, Girona, Tarragona)"],
            cambio_de_puesto_en_turno_actual=False,
            requiere_consulta_normativa_bbdd=True,
            requiere_convenio_provincial=True,
            requiere_puesto_o_categoria=False,
            es_comparativa_global=False,
            consulta_autocontenida_resuelta="Comparar vacaciones en todas las provincias seleccionadas: Madrid y Cataluña",
            query_busqueda_hibrida="vacaciones madrid catalunya",
        )
        state_sub: LegalGraphState = {
            "session_id": "ses-test-no-contagion",
            "query": "Solo Madrid y Cataluña (Barcelona, Girona, Tarragona)",
            "session_slots": SessionContextSlots(active_territorio=ALL_TERRITORIES_SENTINEL).model_dump(),
            "conversation_history": [],
        }
        with patch("src.graph.nodes._call_structured_llm", return_value=(mock_subset, "mock_model")):
            res_sub = self.nodes.analyze_and_route_node(state_sub)
        self.assertEqual(res_sub["territorios_normalizados"], ["madrid", "catalunya"])
        self.assertFalse(res_sub["es_comparativa_global"])
        self.assertEqual(res_sub["route_decision"], "parallel_retrieve")

    def test_rerank_and_select_by_territory_no_cap_beyond_20_chunks(self) -> None:
        """Verifica que comparativas amplias (>6 territorios) conservan TODOS los territorios sin tope de 20 chunks."""
        from src.retrieval.vector_store import AiHorecaVectorStore

        vs = AiHorecaVectorStore.__new__(AiHorecaVectorStore)
        terrs = [f"prov_{i:02d}" for i in range(1, 16)]  # 15 territorios
        candidates: list[RetrievedDocument] = []
        for idx, t in enumerate(terrs):
            score_base = 0.95 - (idx * 0.01)
            candidates.append(
                RetrievedDocument(
                    chunk_id=f"{t}_art",
                    source_file=f"convenio_{t}.md",
                    norma_titulo=f"Convenio {t}",
                    capa_normativa="convenio_provincial",
                    territorio=t,
                    titulo_o_capitulo="Cap. Retribución",
                    articulo="Art. 20",
                    tipo_contenido="articulo",
                    text="Las horas extraordinarias se abonan con un recargo del 50%.",
                    score=score_base,
                    rerank_score=score_base,
                    matched_territorio=t,
                )
            )
            candidates.append(
                RetrievedDocument(
                    chunk_id=f"{t}_tbl",
                    source_file=f"convenio_{t}.md",
                    norma_titulo=f"Convenio {t}",
                    capa_normativa="convenio_provincial",
                    territorio=t,
                    titulo_o_capitulo="Anexo I",
                    articulo="Anexo I - Tablas Salariales 2026",
                    tipo_contenido="tabla_salarial",
                    text="| Puesto | Mensual |\n| --- | --- |\n| Camarero/a | 1.300,00 € |",
                    score=score_base - 0.005,
                    rerank_score=score_base - 0.005,
                    matched_territorio=t,
                )
            )

        selected = vs.rerank_and_select_by_territory(
            candidates=candidates,
            query="¿Cuánto se paga la hora extra de camarero en estas 15 provincias?",
            territorios=terrs,
            use_cohere_rerank=False,
            role_context="Camarero/a",
            requiere_tablas_salariales=True,
        )
        covered = {d.territorio for d in selected if d.capa_normativa == "convenio_provincial"}
        self.assertEqual(covered, set(terrs))
        self.assertGreater(len(selected), 20)

    def test_synthesize_response_map_reduce_massive_comparison(self) -> None:
        """Verifica síntesis paralela Map-Reduce por lotes y auditoría Nodo 5 aprobada para 10 territorios."""
        terrs = [f"prov_{i:02d}" for i in range(1, 11)]  # 10 > MASSIVE_COMPARISON_BATCH_THRESHOLD (6)
        self.assertGreater(len(terrs), MASSIVE_COMPARISON_BATCH_THRESHOLD)

        docs: list[RetrievedDocument] = [
            RetrievedDocument(
                chunk_id=f"doc_{t}",
                source_file=f"convenio_{t}.md",
                norma_titulo=f"Convenio {t}",
                capa_normativa="convenio_provincial",
                territorio=t,
                titulo_o_capitulo="Cap. Jornada",
                articulo="Art. 18",
                tipo_contenido="articulo",
                text="Las horas extras se retribuyen con el 75% de recargo sobre 1.780 horas anuales.",
                score=0.9,
                rerank_score=0.9,
                matched_territorio=t,
            )
            for t in terrs
        ]

        batch_calls: list[list[str]] = []

        def _fake_map_llm(**kwargs):
            prompt = kwargs["prompt"]
            import json as _json
            import re as _re

            m = _re.search(r"TERRITORIOS DE ESTE LOTE \(\d+\): (\[.*?\])", prompt)
            batch_terrs = _json.loads(m.group(1)) if m else []
            batch_calls.append(batch_terrs)
            rows = [
                TerritoryComparisonRow(
                    territorio=tk,
                    norma=f"Convenio de {tk.upper()}",
                    articulo_o_tabla="Art. 18",
                    resumen_regla_o_calculo="Recargo del 75% sobre hora ordinaria (jornada 1.780 h/año).",
                    cifras_clave=["75%", "1.780"],
                )
                for tk in batch_terrs
            ]
            return BatchComparisonExtractionSchema(filas=rows), "mock-gemini-synth"

        state: LegalGraphState = {
            "query": "Compara el recargo de horas extra en 10 provincias",
            "effective_query": "Comparar recargo de horas extra",
            "territorio_normalizado": ",_".join(terrs),
            "territorios_normalizados": terrs,
            "retrieved_docs": docs,
            "conversation_history": [],
            "condiciones_activas": {},
            "aspectos_a_resolver": ["recargo horas extra"],
            "audit_retry_count": 0,
        }
        with patch("src.graph.nodes._call_structured_llm", side_effect=_fake_map_llm):
            synth_res = self.nodes.synthesize_response_node(state)

        self.assertEqual(len(batch_calls), 2)
        self.assertTrue(synth_res["models_used"]["synthesize_response"].startswith("map_reduce(2x):"))
        for tk in terrs:
            self.assertIn(tk.replace("_", " ").title(), synth_res["final_response"])

        audit_res = self.nodes.audit_output_node({**state, **synth_res})
        self.assertTrue(audit_res["audit_report"]["passed"], audit_res["audit_report"]["warnings"])
        self.assertEqual(audit_res["audit_report"]["unverified_numbers"], [])

    def test_auxiliary_mini_tables_do_not_eclipse_base_salary_tables(self) -> None:
        """Verifica que mini-tablas auxiliares (p. ej. Arts. 21/23 de Murcia) no descartan tablas salariales base."""
        from src.retrieval.chunker import chunk_all_processed_documents
        from src.retrieval.vector_store import AiHorecaVectorStore

        vs = AiHorecaVectorStore.__new__(AiHorecaVectorStore)
        chunks = chunk_all_processed_documents()

        def _to_docs(terr_filter: str) -> list[RetrievedDocument]:
            return [
                RetrievedDocument(
                    chunk_id=c.chunk_id,
                    text=c.text,
                    score=0.5,
                    rerank_score=0.5,
                    norma_titulo=c.norma_titulo,
                    capa_normativa=c.capa_normativa,
                    territorio=c.territorio,
                    titulo_o_capitulo=c.titulo_o_capitulo,
                    articulo=c.articulo,
                    tipo_contenido=c.tipo_contenido,
                    source_file=c.source_file,
                )
                for c in chunks
                if c.territorio == terr_filter and c.tipo_contenido == "tabla_salarial"
            ]

        mur_euro = [d for d in _to_docs("murcia") if vs._is_monetary_table(d)]
        mur_pref = vs._select_preferred_monetary_tables(mur_euro, [])
        mur_pref_docs = [d for d in mur_euro if d.chunk_id in mur_pref]
        self.assertTrue(
            any("AREA FUNCIONAL TERCERA" in d.articulo and vs._extract_chunk_year(d) == 2024 for d in mur_pref_docs)
        )
        self.assertTrue(any("Artículo 23" in d.articulo for d in mur_pref_docs))
        self.assertTrue(any(not vs._is_auxiliary_concepts_table(d) for d in mur_pref_docs))

        cat_euro = [d for d in _to_docs("catalunya") if vs._is_monetary_table(d)]
        cat_pref = vs._select_preferred_monetary_tables(cat_euro, [])
        cat_pref_docs = [d for d in cat_euro if d.chunk_id in cat_pref]
        self.assertTrue(cat_pref_docs)
        self.assertTrue(all(vs._extract_chunk_year(d) == 2026 for d in cat_pref_docs))

        lle_euro = [d for d in _to_docs("lleida") if vs._is_monetary_table(d)]
        lle_pref = vs._select_preferred_monetary_tables(lle_euro, [])
        lle_pref_docs = [d for d in lle_euro if d.chunk_id in lle_pref]
        self.assertTrue(any("Taules Salarials 2025" in d.articulo and not vs._is_auxiliary_concepts_table(d) for d in lle_pref_docs))
        self.assertTrue(all(vs._extract_chunk_year(d) == 2025 for d in lle_pref_docs))

    def test_catalunya_provinces_and_lleida_have_dedicated_salary_tables(self) -> None:
        """Verifica desacoplamiento de Lleida y presencia real de tablas vigentes en BCN/TGN/GIR/LLE."""
        from src.graph.nodes import AUTONOMOUS_COMMUNITY_EXPANSION
        from src.retrieval.chunker import chunk_all_processed_documents
        from src.retrieval.vector_store import AiHorecaVectorStore

        vs = AiHorecaVectorStore.__new__(AiHorecaVectorStore)
        self.assertNotIn("lleida", AUTONOMOUS_COMMUNITY_EXPANSION["catalunya"])
        chunks = chunk_all_processed_documents()

        cat_chunks = [c for c in chunks if c.source_file == "convenio_catalunya_bcn.md"]
        self.assertTrue(cat_chunks)
        for c in cat_chunks:
            self.assertNotIn("lleida", c.provincias_aplicables)
            for prov in ("barcelona", "girona", "tarragona"):
                self.assertIn(prov, c.provincias_aplicables)

        for prov in ("barcelona", "tarragona", "girona"):
            prov_tabs = [
                c
                for c in cat_chunks
                if c.tipo_contenido == "tabla_salarial" and prov in f"{c.titulo_o_capitulo} {c.articulo}".lower()
            ]
            self.assertTrue(any("2026" in c.text for c in prov_tabs), f"Falta tabla 2026 para {prov}")

        lle_chunks = [c for c in chunks if c.territorio == "lleida"]
        self.assertTrue(any(c.source_file == "convenio_lleida_tablas_2025.md" for c in lle_chunks))
        self.assertTrue(any("Cambrers/es" in c.text and "Cuiner/a" in c.text for c in lle_chunks))
        lle_cls = [
            c
            for c in lle_chunks
            if vs._is_classification_level_table(
                RetrievedDocument(
                    chunk_id=c.chunk_id,
                    text=c.text,
                    score=0.5,
                    norma_titulo=c.norma_titulo,
                    capa_normativa=c.capa_normativa,
                    territorio=c.territorio,
                    titulo_o_capitulo=c.titulo_o_capitulo,
                    articulo=c.articulo,
                    tipo_contenido=c.tipo_contenido,
                    source_file=c.source_file,
                )
            )
        ]
        self.assertTrue(any("Nivells salarials" in c.articulo for c in lle_cls))

    def test_synthesis_failover_order_defers_preview_on_normal_turns(self) -> None:
        """Verifica que en turnos normales GEMINI_AUDIT_RETRY_MODEL queda al final y no bloquea el failover."""
        from src.config import GEMINI_AUDIT_RETRY_MODEL, GEMINI_LITE_MODEL
        from src.graph.state import LegalSynthesisSchema

        captured: list[tuple[str, list[str]]] = []

        def _fake_synth(*, preferred_model, fallback_models=None, **kwargs):
            captured.append((preferred_model, list(fallback_models or [])))
            return (
                LegalSynthesisSchema(
                    respuesta_final_markdown="El salario base es 1.528,13 € (Art. 35 Convenio de Lleida).",
                    jerarquia_normativa_aplicada="Convenio Provincial de Lleida > VI ALEH > ET",
                    citas_normativas=[
                        {
                            "norma": "Convenio de Lleida",
                            "capa_normativa": "convenio_provincial",
                            "articulo_o_tabla": "Art. 35 y Taules Salarials 2025",
                            "extracto_clave": "Nivell III: 1.528,13 €",
                        }
                    ],
                    cifras_y_datos_criticos=["1.528,13 €"],
                ),
                "mock-synth",
            )

        base_state: LegalGraphState = {
            "query": "¿Cuál es el salario base?",
            "effective_query": "Salario base",
            "territorio_normalizado": "lleida",
            "territorios_normalizados": ["lleida"],
            "retrieved_docs": [],
            "conversation_history": [],
            "condiciones_activas": {},
            "aspectos_a_resolver": ["salario base"],
            "audit_retry_count": 0,
        }
        with patch("src.graph.nodes._call_structured_llm", side_effect=_fake_synth):
            self.nodes.synthesize_response_node(base_state)
            self.nodes.synthesize_response_node(
                {
                    **base_state,
                    "audit_retry_count": 1,
                    "audit_report": {"passed": False, "unverified_numbers": ["9.999 €"], "warnings": ["Error aritmético"]},
                }
            )

        normal_pref, normal_fb = captured[0]
        retry_pref, retry_fb = captured[1]
        self.assertNotEqual(normal_pref, GEMINI_AUDIT_RETRY_MODEL)
        self.assertLess(normal_fb.index(GEMINI_LITE_MODEL), normal_fb.index(GEMINI_AUDIT_RETRY_MODEL))
        self.assertEqual(retry_pref, GEMINI_AUDIT_RETRY_MODEL)
        self.assertEqual(retry_fb[0], GEMINI_AUDIT_RETRY_MODEL)


if __name__ == "__main__":
    unittest.main()
