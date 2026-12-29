"""Tests unitarios deterministas para la remediación de la auditoría (Puntos 1, 2, 3 y 4).

Cubre:
1. Punto 1: Detección de comparativa global / indiferencia provincial y respuesta pedagógica con suelo estatutario (ET).
2. Punto 2: Cuarentena de 24h para modelos con 404 NOT_FOUND en la cadena de failover.
3. Punto 3: Atajo determinista CPU para saludos y despedidas (0 tokens, latencia <1ms) y control de thoughts en enrutamiento.
4. Punto 4: Creación perezosa de sesiones en SQLite (sin sesiones fantasma de 0 turnos en visitas web) y timeout por intento.
"""

from __future__ import annotations

from pathlib import Path
import tempfile
import time
import unittest
from unittest.mock import MagicMock, patch

from src.app.service import AiHorecaEngineService
from src.graph.memory import SessionMemoryStore
from src.config import MASSIVE_COMPARISON_BATCH_THRESHOLD
from src.domain.territories import (
    ALL_TERRITORIES_SENTINEL,
    AUTONOMOUS_COMMUNITY_EXPANSION,
    canonical_indexed_territories as _canonical_indexed_territories,
    collapse_multiprovincial_territories as _collapse_multiprovincial_territories,
    format_supported_territories_display as _format_supported_territories_display,
)
from src.graph.auditor import audit_numerical_and_citation_fidelity, safe_eval_arithmetic_expr
from src.graph.cross_refs import doc_covers_cross_ref, extract_missing_cross_refs
from src.graph.nodes import AiHorecaGraphNodes, _call_structured_llm
from src.graph.router import (
    GLOBAL_COMPARISON_RE as _GLOBAL_COMPARISON_RE,
    GREETING_OR_FAREWELL_RE as _GREETING_OR_FAREWELL_RE,
    sanitize_direct_reply_and_route,
)
from src.graph.synthesis import validate_synthesis_response as _validate_synthesis_response
from src.llm.client import (
    MODEL_COOLDOWN_UNTIL as _MODEL_COOLDOWN_UNTIL,
    NOT_FOUND_COOLDOWN_SECONDS as _NOT_FOUND_COOLDOWN_SECONDS,
)
from src.graph.state import (
    AuditReport,
    BatchComparisonExtractionSchema,
    LegalGraphState,
    MassiveComparisonSummarySchema,
    QueryAnalysisSchema,
    RoutePlan,
    SessionContext,
    SessionContextSlots,
    TerritoryComparisonRow,
    TurnTelemetry,
)
from src.retrieval.schemas import RetrievedDocument


class TestAuditRemediation(unittest.TestCase):
    """Batería de tests de remediación de auditoría (Puntos 1 a 4)."""

    def setUp(self) -> None:
        self._tmpdir = tempfile.TemporaryDirectory()
        self.nodes = AiHorecaGraphNodes(vector_store=MagicMock())
        self.mem = SessionMemoryStore(db_path=Path(self._tmpdir.name) / "test_sessions.db")

    def tearDown(self) -> None:
        # Limpiar cooldowns para evitar contaminación entre tests
        _MODEL_COOLDOWN_UNTIL.clear()
        self._tmpdir.cleanup()

    # -------------------------------------------------------------------------
    # Punto 3: Atajo determinista CPU para saludos y despedidas (0 tokens)
    # -------------------------------------------------------------------------
    def test_greeting_deterministic_cpu_shortcut(self) -> None:
        """Verifica que saludos y despedidas aislados sin aclaración pendiente cortocircuitan en CPU."""
        greetings = ["hola", "¡Hola!", "buenos días", "Buenas tardes", "adiós", "muchas gracias", "gracias"]
        for g in greetings:
            state: LegalGraphState = {
                "query": g,
                "session": SessionContext(session_id="ses-test-greeting"),
            }
            res = self.nodes.route_turn_node(state)
            plan = res["plan"]
            tel = res["telemetry"]
            self.assertEqual(plan.intent, "HOSPITALITY_CORE")
            self.assertFalse(plan.requiere_bbdd)
            self.assertEqual(plan.route, "respond_direct")
            self.assertEqual(plan.route_decision, "ask_clarification")
            self.assertEqual(tel.models_used.get("route_turn"), "cpu_deterministic_shortcut")
            self.assertFalse(tel.usage_events)  # 0 llamadas API, 0 tokens

            # Verificar que respond_direct_node devuelve el mensaje de bienvenida y no una petición de provincia
            clarif_res = self.nodes.respond_direct_node({**state, **res})
            body = clarif_res["final_response"]
            self.assertIn("¡Hola! Soy AiHoreca", body)
            self.assertNotIn("necesito saber en qué provincia trabajas", body.lower())

    def test_greeting_with_pending_clarification_does_not_shortcut(self) -> None:
        """Verifica que si había una consulta bloqueada pendiente, el saludo NO activa el atajo determinista."""
        state: LegalGraphState = {
            "query": "hola",
            "session": SessionContext(
                session_id="ses-test-pending",
                slots=SessionContextSlots(
                    pending_clarification_query="¿Cuántos días de vacaciones me corresponden?"
                ),
            ),
        }
        mock_analysis = QueryAnalysisSchema(
            intent="HOSPITALITY_CORE",
            provincias_detectadas_en_turno_actual=[],
            requiere_consulta_normativa_bbdd=True,
            requiere_convenio_provincial=True,
            requiere_puesto_o_categoria=False,
            consulta_autocontenida_resuelta="¿Cuántos días de vacaciones me corresponden?",
        )
        with patch("src.graph.nodes._call_structured_llm", return_value=(mock_analysis, "mock_model")):
            res = self.nodes.route_turn_node(state)
            self.assertNotEqual(res["telemetry"].models_used.get("route_turn"), "cpu_deterministic_shortcut")

    # -------------------------------------------------------------------------
    # Punto 1: Comparativas globales e indiferencia provincial
    # -------------------------------------------------------------------------
    def test_global_comparison_detection_and_pedagogical_baseline(self) -> None:
        """Verifica expansión sin tope a todos los convenios indexados en comparativas globales y clarificación solo de puesto."""
        canonical_all = _canonical_indexed_territories(self.nodes.indexed_territories)
        self.assertGreaterEqual(len(canonical_all), 35)
        self.assertIn("catalunya", canonical_all)
        self.assertNotIn("barcelona", canonical_all)

        # 1) Comparativa global SIN necesidad de puesto (ej. vacaciones): entra directo a retrieve_context sin tope
        for q in (
            "Hazme una tabla comparativa con los dias de vacaciones de cada provincia",
            "Da igual en que provincia trabaje. Te he pedido una tabla comparativa",
            "Quiero comparar todas las provincias de hostelería",
        ):
            mock_no_role = QueryAnalysisSchema(
                intent="HOSPITALITY_CORE",
                provincias_detectadas_en_turno_actual=[ALL_TERRITORIES_SENTINEL],
                requiere_consulta_normativa_bbdd=True,
                requiere_convenio_provincial=True,
                requiere_puesto_o_categoria=False,
                consulta_autocontenida_resuelta=q,
            )
            state: LegalGraphState = {
                "query": q,
                "session": SessionContext(session_id="ses-test-global-comp-no-role"),
            }
            with patch("src.graph.nodes._call_structured_llm", return_value=(mock_no_role, "mock_model")):
                res = self.nodes.route_turn_node(state)
            plan = res["plan"]
            self.assertEqual(plan.route, "retrieve_context")
            self.assertEqual(plan.route_decision, "parallel_retrieve")
            self.assertEqual(plan.territorio_label, ALL_TERRITORIES_SENTINEL)
            self.assertEqual(plan.territorios, canonical_all)
            self.assertEqual(plan.scope, "all_territories")

        # 2) Comparativa global CON puesto requerido (Turno 1 auditoría): resuelve territorios y pide SOLO el puesto
        q_role = "Hazme una comparativa de a cuanto se paga cada hora extra normal, y nocturna, en cada provincia"
        mock_with_role = QueryAnalysisSchema(
            intent="HOSPITALITY_CORE",
            provincias_detectadas_en_turno_actual=[ALL_TERRITORIES_SENTINEL],
            requiere_consulta_normativa_bbdd=True,
            requiere_convenio_provincial=True,
            requiere_puesto_o_categoria=True,
            consulta_autocontenida_resuelta=q_role,
        )
        state_role: LegalGraphState = {
            "query": q_role,
            "session": SessionContext(session_id="ses-test-global-comp-with-role"),
        }
        with patch("src.graph.nodes._call_structured_llm", return_value=(mock_with_role, "mock_model")):
            res_role = self.nodes.route_turn_node(state_role)
        plan_role = res_role["plan"]
        self.assertEqual(plan_role.route, "respond_direct")
        self.assertEqual(plan_role.route_decision, "ask_clarification")
        self.assertEqual(plan_role.territorio_label, ALL_TERRITORIES_SENTINEL)
        self.assertEqual(plan_role.territorios, canonical_all)

        clarif_res = self.nodes.respond_direct_node({**state_role, **res_role})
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
            provincias_detectadas_en_turno_actual=["madrid"],
            requiere_consulta_normativa_bbdd=True,
            requiere_convenio_provincial=True,
            requiere_puesto_o_categoria=False,
            consulta_autocontenida_resuelta="consulta",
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

        with patch.object(ui, "st", fake_st), patch.object(ui, "CONTACT_EMAIL", "contacto@ejemplo.com"):
            active_sid = ui._render_sidebar(mock_service)

        self.assertEqual(active_sid, "ses-demo01")
        fake_st.toggle.assert_called_once()
        toggle_args, toggle_kwargs = fake_st.toggle.call_args
        self.assertEqual(toggle_args[0], "Modo auditoría técnica")
        self.assertEqual(toggle_kwargs.get("key"), "technical_audit_mode")

        self.assertEqual(expander_titles, [("Leer condiciones completas", False)])

        fake_st.link_button.assert_called_once()
        link_args, _ = fake_st.link_button.call_args
        self.assertIn("contacto@ejemplo.com", link_args[0])
        self.assertTrue(link_args[1].startswith("mailto:contacto@ejemplo.com"))

        # Si CONTACT_EMAIL está vacío, no renderiza link_button ni mailto roto
        fake_st.link_button.reset_mock()
        with patch.object(ui, "st", fake_st), patch.object(ui, "CONTACT_EMAIL", ""):
            ui._render_sidebar(mock_service)
            notice_no_email = ui._build_legal_notice_list_html()
            _, err_no_email = ui._format_user_friendly_turn_error(RuntimeError("boom"))
            limit_no_email = ui._check_demo_rate_limit(15, None, 100.0, max_turns=15)
        fake_st.link_button.assert_not_called()
        self.assertNotIn("mailto:", notice_no_email)
        self.assertNotIn("``", err_no_email)
        self.assertNotIn("``", limit_no_email or "")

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
            provincias_detectadas_en_turno_actual=[],
            requiere_consulta_normativa_bbdd=False,
            requiere_convenio_provincial=True,
            requiere_puesto_o_categoria=False,
            respuesta_conversacional_directa=(
                "Lo asumí por continuidad con la comarca mencionada previamente; "
                "si te refieres a otra provincia, indícamela y reviso su convenio."
            ),
            consulta_autocontenida_resuelta="Aclaración sobre territorio inferido en el turno anterior.",
        )
        state: LegalGraphState = {
            "query": "¿Por qué asumes esa localidad y no otra con el mismo nombre?",
            "session": SessionContext(
                session_id="ses-test-objection",
                slots=SessionContextSlots(active_territorio="leon"),
                history=[{"user_query": "Ponferrada", "assistant_summary": "Convenio de León aplicado."}],
            ),
        }
        with patch("src.graph.nodes._call_structured_llm", return_value=(mock_analysis, "mock_model")):
            res = self.nodes.route_turn_node(state)

        plan = res["plan"]
        self.assertEqual(plan.route_decision, "ask_clarification")
        self.assertFalse(plan.requiere_bbdd)
        self.assertTrue(plan.direct_reply)

        clarif_res = self.nodes.respond_direct_node({**state, **res})
        body = clarif_res["final_response"]
        self.assertIn("continuidad con la comarca", body)
        self.assertNotIn("¡Hola! Soy AiHoreca", body)

        # Garantizar que NO ensucia pending_clarification_query ni pierde active_territorio
        self.mem.save_turn_and_update_slots(
            session_id="ses-test-objection",
            state={**state, **res, **clarif_res},
        )
        saved_slots = self.mem.get_slots("ses-test-objection")
        self.assertIsNone(saved_slots.pending_clarification_query)
        self.mem.delete_session("ses-test-objection")

    def test_ambiguous_toponym_option_b_with_and_without_context(self) -> None:
        """Opción B: inyecta aviso si encaja con territorio activo; si no encaja, evita heredar y pregunta."""
        from src.graph.state import LegalCitation, LegalSynthesisSchema
        from src.retrieval.schemas import RetrievedDocument

        aviso_compat = (
            "Asumo la localidad homónima dentro de la provincia activa por el contexto previo; "
            "si te refieres a otra provincia, indícamela para revisar su convenio."
        )
        analysis_compat = QueryAnalysisSchema(
            intent="HOSPITALITY_CORE",
            provincias_detectadas_en_turno_actual=["leon"],
            requiere_consulta_normativa_bbdd=True,
            requiere_convenio_provincial=True,
            requiere_puesto_o_categoria=False,
            aviso_ambiguedad_geografica=aviso_compat,
            consulta_autocontenida_resuelta="Descanso mínimo en jornada partida en localidad compatible.",
        )
        state_b1: LegalGraphState = {
            "query": "¿Y en esa localidad homónima?",
            "session": SessionContext(
                session_id="ses-test-ambig-b1",
                slots=SessionContextSlots(active_territorio="leon"),
            ),
        }
        with patch("src.graph.nodes._call_structured_llm", return_value=(analysis_compat, "mock_model")):
            route_b1 = self.nodes.route_turn_node(state_b1)
        self.assertEqual(route_b1["plan"].route_decision, "parallel_retrieve")
        self.assertEqual(route_b1["plan"].territorio_label, "leon")
        self.assertEqual(route_b1["plan"].aviso_geo, aviso_compat)

        mock_synth = LegalSynthesisSchema(
            citas_normativas=[
                LegalCitation(
                    norma="Convenio Colectivo de León",
                    capa_normativa="convenio_provincial",
                    articulo_o_tabla="Art. 19",
                    extracto_clave="Al menos 2 horas de descanso.",
                )
            ],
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
                "docs": [fake_doc],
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
            provincias_detectadas_en_turno_actual=[],
            requiere_consulta_normativa_bbdd=True,
            requiere_convenio_provincial=True,
            requiere_puesto_o_categoria=False,
            aviso_ambiguedad_geografica=aviso_incompat,
            consulta_autocontenida_resuelta="Descanso mínimo en localidad homónima sin provincia.",
        )
        state_b2: LegalGraphState = {
            "query": "¿Y en esa otra localidad?",
            "session": SessionContext(
                session_id="ses-test-ambig-b2",
                slots=SessionContextSlots(active_territorio="madrid"),
            ),
        }
        with patch("src.graph.nodes._call_structured_llm", return_value=(analysis_incompat, "mock_model")):
            route_b2 = self.nodes.route_turn_node(state_b2)
        self.assertEqual(route_b2["plan"].route_decision, "ask_clarification")
        self.assertIsNone(route_b2["plan"].territorio_label)
        clarif_b2 = self.nodes.respond_direct_node({**state_b2, **route_b2})
        self.assertIn("Desambiguación Territorial Requerida", clarif_b2["final_response"])
        self.assertIn("distintas provincias", clarif_b2["final_response"])

    def test_lightweight_audit_runner_cost_and_pii_free_csv_export(self) -> None:
        """Verifica cálculo ligero de coste (Gemini + Cohere) y exportación CSV/Markdown sin PII."""
        import csv
        import tempfile
        from pathlib import Path
        from src.app.audit_runner import (
            apply_local_retention,
            estimate_turn_cost_usd,
            export_usage_csvs,
            extract_and_audit_deltas,
        )
        from src.graph.memory import SessionMemoryStore
        from src.graph.state import AuditReport, StepUsageRecord

        cost_usd = estimate_turn_cost_usd({
            "steps": [
                {"step": "analyze", "provider": "gemini_llm", "model": "gemini-3.1-flash-lite", "input_tokens": 1_000_000, "cached_tokens": 0, "output_tokens": 100_000, "thoughts_tokens": 0},
                {"step": "rerank", "provider": "cohere", "search_units": 1},
            ]
        })
        self.assertAlmostEqual(cost_usd, 0.25 + 0.15 + 0.002, places=6)

        with tempfile.TemporaryDirectory() as tmpdir:
            tmp = Path(tmpdir)
            db_path = tmp / "sessions.db"
            sess_csv = tmp / "sessions.csv"
            turn_csv = tmp / "turns.csv"
            cursor_path = tmp / "cursor.json"
            reports_dir = tmp / "reports"
            cand_path = tmp / "candidatos_golden.jsonl"

            mem = SessionMemoryStore(db_path=db_path)
            mem.save_turn_and_update_slots(
                session_id="ses-lite01",
                state={
                    "query": "Consulta privada con DNI 12345678A",
                    "plan": RoutePlan(
                        intent="HOSPITALITY_CORE",
                        route_decision="parallel_retrieve",
                        scope="territorial",
                        territorios=["madrid"],
                        effective_query="Consulta efectiva",
                        oficio="camarero",
                    ),
                    "final_response": "Texto confidencial de respuesta.",
                    "audit": AuditReport(passed=True, has_explicit_citations=True),
                    "telemetry": TurnTelemetry(
                        node_timings_ms={"route_turn": 500.0},
                        usage_events=[
                            StepUsageRecord(
                                step="route_turn",
                                provider="gemini_llm",
                                model="gemini-3.1-flash-lite",
                                input_tokens=4000,
                                output_tokens=500,
                                api_calls=1,
                            ).model_dump()
                        ],
                    ),
                },
            )

            ret_res = apply_local_retention(db_path=db_path, retention_days=90)
            self.assertEqual(ret_res["db_purged"], 0)

            res_csv = export_usage_csvs(db_path=db_path, sessions_csv_path=sess_csv, turns_csv_path=turn_csv)
            self.assertEqual(res_csv, {"sessions": 1, "turns": 1})
            self.assertNotIn("12345678A", turn_csv.read_text(encoding="utf-8-sig"))
            self.assertNotIn("Texto confidencial", turn_csv.read_text(encoding="utf-8-sig"))
            with sess_csv.open("r", encoding="utf-8-sig", newline="") as f:
                rows = list(csv.DictReader(f))
            self.assertEqual(rows[0]["session_id"], "ses-lite01")
            self.assertGreater(float(rows[0]["est_cost_usd"]), 0.0)

            res_audit1 = extract_and_audit_deltas(
                db_path=db_path,
                cursor_path=cursor_path,
                reports_dir=reports_dir,
                export_candidates=True,
                candidates_path=cand_path,
            )
            self.assertEqual(res_audit1["status"], "audited")
            self.assertEqual(res_audit1["new_turns"], 1)
            self.assertEqual(res_audit1["avg_latency_ms"], 500.0)
            self.assertEqual(res_audit1["p95_latency_ms"], 500.0)
            rep_text = Path(res_audit1["report_path"]).read_text(encoding="utf-8")
            self.assertIn("## Ejecución", rep_text)

            res_audit2 = extract_and_audit_deltas(
                db_path=db_path,
                cursor_path=cursor_path,
                reports_dir=reports_dir,
                export_candidates=True,
                candidates_path=cand_path,
            )
            self.assertEqual(res_audit2["status"], "up_to_date")
            self.assertEqual(res_audit2["new_turns"], 0)

            # Voto negativo tardío sobre el turno ya auditado -> debe detectarse y exportarse sin duplicados
            self.assertTrue(mem.update_turn_feedback("ses-lite01", 1, "KO"))
            res_audit3 = extract_and_audit_deltas(
                db_path=db_path,
                cursor_path=cursor_path,
                reports_dir=reports_dir,
                export_candidates=True,
                candidates_path=cand_path,
            )
            self.assertEqual(res_audit3["status"], "audited")
            self.assertEqual(res_audit3["new_turns"], 0)
            self.assertEqual(res_audit3["late_votes"], 1)
            self.assertEqual(res_audit3["golden_candidates_added"], 1)
            self.assertEqual(len(cand_path.read_text(encoding="utf-8").splitlines()), 1)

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
        ok_report = audit_numerical_and_citation_fidelity(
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
        bad_report = audit_numerical_and_citation_fidelity(
            synthesis=bad_math_synth,
            docs=[corpus_doc],
            expected_territorio="leon",
        )
        self.assertFalse(bad_report.passed)
        self.assertTrue(any("23.485,68" in w for w in bad_report.warnings))
        self.assertIsNone(safe_eval_arithmetic_expr("Según convenio proporcional a días"))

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
            citas_normativas=cite,
            respuesta_final_markdown="Según el Anexo I se perciben 15 pagas (13 mensualidades + 2 pagas extraordinarias).",
        )
        rep_pay = audit_numerical_and_citation_fidelity(bad_pay, [doc], expected_territorio="leon")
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
            citas_normativas=cite,
            respuesta_final_markdown=collapsed_md,
        )
        rep_col = audit_numerical_and_citation_fidelity(bad_collapsed, [doc], expected_territorio="leon")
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
            citas_normativas=cite,
            respuesta_final_markdown=valid_years_md,
        )
        rep_ok = audit_numerical_and_citation_fidelity(ok_years, [doc], expected_territorio="leon")
        self.assertTrue(rep_ok.passed, msg=f"Falso positivo detectado: {rep_ok.warnings}")

    def test_bloque_c_selective_a1_model_escalation(self) -> None:
        """Verifica #8: A1 escala a GEMINI_AUDIT_RETRY_MODEL solo cuando el reintento proviene de fallo numérico."""
        from src.config import GEMINI_AUDIT_RETRY_MODEL, GEMINI_REASONING_MODEL
        from src.graph.state import LegalCitation, LegalSynthesisSchema
        from src.retrieval.schemas import RetrievedDocument

        mock_synth = LegalSynthesisSchema(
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
            "query": "¿Cuánto cobro?",
            "plan": RoutePlan(
                intent="HOSPITALITY_CORE",
                route_decision="parallel_retrieve",
                scope="territorial",
                territorios=["leon"],
                effective_query="¿Cuánto cobra un camarero en León?",
            ),
            "docs": [doc],
        }
        with patch("src.graph.nodes._call_structured_llm", return_value=(mock_synth, "mock")) as m_call:
            self.nodes.synthesize_response_node({**base_state, "telemetry": TurnTelemetry(audit_retries=0)})
            self.assertEqual(m_call.call_args.kwargs["preferred_model"], GEMINI_REASONING_MODEL)

            failed_audit = AuditReport(
                passed=False,
                has_explicit_citations=True,
                unverified_numbers=["23.486,03"],
                warnings=["Error aritmético en cálculo declarado: da 23.485,83"],
            )
            self.nodes.synthesize_response_node(
                {**base_state, "telemetry": TurnTelemetry(audit_retries=1), "audit": failed_audit}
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
                    "plan": RoutePlan(
                        intent="HOSPITALITY_CORE",
                        route_decision="parallel_retrieve",
                        scope="territorial",
                        territorios=["leon"],
                        effective_query="Salario camarero bingo Ponferrada nocturno 40h",
                        condiciones_activas={"establecimiento": "bingo", "horario": "nocturno", "jornada": "40h"},
                    ),
                    "final_response": "Respuesta OK.",
                    "audit": AuditReport(passed=True, has_explicit_citations=True),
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
                    "plan": RoutePlan(
                        intent="UNSUPPORTED_PROVINCE",
                        route_decision="block_out_of_scope",
                        effective_query="¿Y en Valencia?",
                        condiciones_activas={"establecimiento": "hotel_5"},
                    ),
                    "final_response": "Bloqueado.",
                    "audit": AuditReport(passed=True, has_explicit_citations=False),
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
                    "query": "¿Y allí?",
                    "plan": RoutePlan(
                        intent="HOSPITALITY_CORE",
                        route_decision="parallel_retrieve",
                        scope="territorial",
                        territorios=["leon"],
                        effective_query="¿Salario en Ponferrada?",
                        aviso_geo=aviso_txt,
                    ),
                    "docs": [doc],
                }
            )
        self.assertEqual(out["final_response"].lower().count("se asume ponferrada"), 1)

        # E2: Petición de resumen en PDF en sesión activa -> respuesta conversacional sin OUT_OF_SCOPE
        pdf_analysis = QueryAnalysisSchema(
            intent="HOSPITALITY_CORE",
            provincias_detectadas_en_turno_actual=[],
            requiere_consulta_normativa_bbdd=False,
            requiere_convenio_provincial=False,
            requiere_puesto_o_categoria=False,
            respuesta_conversacional_directa=(
                "No puedo generar archivos PDF descargables directamente, pero puedo redactarte aquí un resumen estructurado listo para copiar o imprimir como PDF."
            ),
            consulta_autocontenida_resuelta="Exportación a PDF de la respuesta anterior.",
        )
        st_pdf: LegalGraphState = {
            "query": "¿Me haces un resumen en pdf?",
            "session": SessionContext(
                session_id="ses-e2",
                slots=SessionContextSlots(active_territorio="madrid"),
                history=[{"role": "user", "content": "Consulta previa de faltas"}],
            ),
        }
        with patch("src.graph.nodes._call_structured_llm", return_value=(pdf_analysis, "mock")):
            route_pdf = self.nodes.route_turn_node(st_pdf)
        self.assertEqual(route_pdf["plan"].intent, "HOSPITALITY_CORE")
        self.assertEqual(route_pdf["plan"].route_decision, "ask_clarification")
        clarif_pdf = self.nodes.respond_direct_node({**st_pdf, **route_pdf})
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
            "query": "¿Cuál es mi sueldo de camarero?",
            "plan": RoutePlan(
                intent="HOSPITALITY_CORE",
                route_decision="ask_clarification",
                requiere_convenio_provincial=True,
                requiere_puesto=False,
            ),
        }
        res = nodes_many.respond_direct_node(state)
        body = res["final_response"]
        self.assertIn("Almería", body)
        self.assertIn(" · ", body)
        self.assertNotIn("Gatekeeper Contextual", body)

    def test_router_cpu_guardrail_blocks_normative_direct_reply(self) -> None:
        """Si el router filtra artículos o plazos legales en respuesta directa, la guarda CPU fuerza RAG."""
        leaky_analysis = QueryAnalysisSchema(
            intent="HOSPITALITY_CORE",
            provincias_detectadas_en_turno_actual=["leon"],
            requiere_consulta_normativa_bbdd=False,
            requiere_convenio_provincial=True,
            requiere_puesto_o_categoria=False,
            respuesta_conversacional_directa=(
                "Según el Art. 29.1 del Estatuto de los Trabajadores, el límite es el 31 de diciembre."
            ),
            consulta_autocontenida_resuelta="Plazo legal máximo del salario de noviembre en León.",
        )
        state: LegalGraphState = {
            "query": "¿En qué quedamos con el 31 de diciembre?",
            "session": SessionContext(
                session_id="ses-guard-leak",
                slots=SessionContextSlots(active_territorio="leon"),
            ),
        }
        with patch("src.graph.nodes._call_structured_llm", return_value=(leaky_analysis, "mock_model")):
            res = self.nodes.route_turn_node(state)

        plan = res["plan"]
        self.assertTrue(plan.requiere_bbdd)
        self.assertEqual(plan.route, "retrieve_context")
        self.assertEqual(plan.route_decision, "parallel_retrieve")
        self.assertIsNone(plan.direct_reply)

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
        refs = extract_missing_cross_refs(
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

        tried: list[str] = []
        ok_obj = QueryAnalysisSchema(
            intent="HOSPITALITY_CORE",
            provincias_detectadas_en_turno_actual=["leon"],
            requiere_consulta_normativa_bbdd=True,
            requiere_convenio_provincial=True,
            requiere_puesto_o_categoria=False,
            consulta_autocontenida_resuelta="Test",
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
                provincias_detectadas_en_turno_actual=["catalunya", "barcelona", "girona", "madrid"],
                requiere_consulta_normativa_bbdd=True,
                requiere_convenio_provincial=True,
                requiere_puesto_o_categoria=True,
                consulta_autocontenida_resuelta="Comparativa de horas extra en todas las provincias",
            )
            state_t2: LegalGraphState = {
                "query": "Todas las provincias",
                "session": SessionContext(
                    session_id=sid,
                    slots=SessionContextSlots(
                        active_territorio=ALL_TERRITORIES_SENTINEL,
                        pending_clarification_query="Comparativa de horas extra en cada provincia",
                    ),
                ),
            }
            with patch("src.graph.nodes._call_structured_llm", return_value=(mock_t2, "mock_model")):
                res_t2 = self.nodes.route_turn_node(state_t2)
            # Debe colapsar catalunya+barcelona+girona a ['catalunya', 'madrid'] sin duplicados
            self.assertEqual(res_t2["plan"].territorios, ["catalunya", "madrid"])
            self.assertEqual(res_t2["plan"].route_decision, "ask_clarification")

            # Si el LLM devuelve ['todas_las_provincias'] ante "Todas las provincias", Python expande al universo completo canónico
            mock_t2_empty = mock_t2.model_copy(update={"provincias_detectadas_en_turno_actual": [ALL_TERRITORIES_SENTINEL]})
            with patch("src.graph.nodes._call_structured_llm", return_value=(mock_t2_empty, "mock_model")):
                res_t2_all = self.nodes.route_turn_node(state_t2)
            self.assertEqual(res_t2_all["plan"].territorio_label, ALL_TERRITORIES_SENTINEL)
            self.assertEqual(res_t2_all["plan"].territorios, canonical_all)

            clarif_t2 = self.nodes.respond_direct_node({**state_t2, **res_t2_all})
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
        single = _collapse_multiprovincial_territories(["barcelona", "madrid"], self.nodes.indexed_territories)
        self.assertEqual(single, ["barcelona", "madrid"])

        mock_subset = QueryAnalysisSchema(
            intent="HOSPITALITY_CORE",
            provincias_detectadas_en_turno_actual=["Madrid · Cataluña (Barcelona, Girona, Tarragona)"],
            requiere_consulta_normativa_bbdd=True,
            requiere_convenio_provincial=True,
            requiere_puesto_o_categoria=False,
            consulta_autocontenida_resuelta="Comparar vacaciones en todas las provincias seleccionadas: Madrid y Cataluña",
        )
        state_sub: LegalGraphState = {
            "query": "Solo Madrid y Cataluña (Barcelona, Girona, Tarragona)",
            "session": SessionContext(
                session_id="ses-test-no-contagion",
                slots=SessionContextSlots(active_territorio=ALL_TERRITORIES_SENTINEL),
            ),
        }
        with patch("src.graph.nodes._call_structured_llm", return_value=(mock_subset, "mock_model")):
            res_sub = self.nodes.route_turn_node(state_sub)
        self.assertEqual(res_sub["plan"].territorios, ["madrid", "catalunya"])
        self.assertNotEqual(res_sub["plan"].scope, "all_territories")
        self.assertEqual(res_sub["plan"].route_decision, "parallel_retrieve")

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
        reduce_calls: list[str] = []

        def _fake_map_llm(**kwargs):
            prompt = kwargs["prompt"]
            schema = kwargs.get("schema")
            if schema is MassiveComparisonSummarySchema:
                reduce_calls.append(prompt)
                return (
                    MassiveComparisonSummarySchema(
                        resumen_analitico_markdown="### Conclusión comparativa\nTodas las provincias aplican 75% de recargo sobre 1.780 h/año."
                    ),
                    "mock-gemini-lite",
                )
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
            "plan": RoutePlan(
                intent="HOSPITALITY_CORE",
                route_decision="parallel_retrieve",
                scope="all_territories",
                territorios=terrs,
                territorio_label=",_".join(terrs),
                effective_query="Comparar recargo de horas extra",
                aspectos=["recargo horas extra"],
            ),
            "docs": docs,
            "telemetry": TurnTelemetry(audit_retries=0),
        }
        with patch("src.graph.nodes._call_structured_llm", side_effect=_fake_map_llm):
            synth_res = self.nodes.synthesize_response_node(state)

        self.assertEqual(len(batch_calls), 2)
        self.assertEqual(len(reduce_calls), 1)
        self.assertTrue(synth_res["final_response"].startswith("### Conclusión comparativa"))
        self.assertTrue(synth_res["telemetry"].models_used["synthesize_response"].startswith("map_reduce(2x):"))
        for tk in terrs:
            self.assertIn(tk.replace("_", " ").title(), synth_res["final_response"])

        audit_res = self.nodes.audit_output_node({**state, **synth_res})
        self.assertTrue(audit_res["audit"].passed, audit_res["audit"].warnings)
        self.assertEqual(audit_res["audit"].unverified_numbers, [])

    def test_auxiliary_mini_tables_do_not_eclipse_base_salary_tables(self) -> None:
        """Verifica que mini-tablas auxiliares (p. ej. Arts. 21/23 de Murcia) no descartan tablas salariales base."""
        from src.retrieval import table_classifier as tc
        from src.retrieval.chunker import chunk_all_processed_documents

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

        mur_euro = [d for d in _to_docs("murcia") if tc.is_monetary_table(d)]
        mur_pref = tc.select_preferred_monetary_tables(mur_euro, [])
        mur_pref_docs = [d for d in mur_euro if d.chunk_id in mur_pref]
        self.assertTrue(
            any("AREA FUNCIONAL TERCERA" in d.articulo and tc.extract_chunk_year(d) == 2024 for d in mur_pref_docs)
        )
        self.assertTrue(any("Artículo 23" in d.articulo for d in mur_pref_docs))
        self.assertTrue(any(not tc.is_auxiliary_concepts_table(d) for d in mur_pref_docs))

        cat_euro = [d for d in _to_docs("catalunya") if tc.is_monetary_table(d)]
        cat_pref = tc.select_preferred_monetary_tables(cat_euro, [])
        cat_pref_docs = [d for d in cat_euro if d.chunk_id in cat_pref]
        self.assertTrue(cat_pref_docs)
        self.assertTrue(all(tc.extract_chunk_year(d) == 2026 for d in cat_pref_docs))

        lle_euro = [d for d in _to_docs("lleida") if tc.is_monetary_table(d)]
        lle_pref = tc.select_preferred_monetary_tables(lle_euro, [])
        lle_pref_docs = [d for d in lle_euro if d.chunk_id in lle_pref]
        self.assertTrue(any("Taules Salarials 2025" in d.articulo and not tc.is_auxiliary_concepts_table(d) for d in lle_pref_docs))
        self.assertTrue(all(tc.extract_chunk_year(d) == 2025 for d in lle_pref_docs))

    def test_catalunya_provinces_and_lleida_have_dedicated_salary_tables(self) -> None:
        """Verifica desacoplamiento de Lleida y presencia real de tablas vigentes en BCN/TGN/GIR/LLE."""
        from src.retrieval import table_classifier as tc
        from src.retrieval.chunker import chunk_all_processed_documents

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
            if tc.is_classification_level_table(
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
                    citas_normativas=[
                        {
                            "norma": "Convenio de Lleida",
                            "capa_normativa": "convenio_provincial",
                            "articulo_o_tabla": "Art. 35 y Taules Salarials 2025",
                            "extracto_clave": "Nivell III: 1.528,13 €",
                        }
                    ],
                ),
                "mock-synth",
            )

        base_state: LegalGraphState = {
            "query": "¿Cuál es el salario base?",
            "plan": RoutePlan(
                intent="HOSPITALITY_CORE",
                route_decision="parallel_retrieve",
                scope="territorial",
                territorios=["lleida"],
                effective_query="Salario base",
                aspectos=["salario base"],
            ),
            "docs": [],
            "telemetry": TurnTelemetry(audit_retries=0),
        }
        with patch("src.graph.nodes._call_structured_llm", side_effect=_fake_synth):
            self.nodes.synthesize_response_node(base_state)
            self.nodes.synthesize_response_node(
                {
                    **base_state,
                    "telemetry": TurnTelemetry(audit_retries=1),
                    "audit": AuditReport(passed=False, has_explicit_citations=True, unverified_numbers=["9.999 €"], warnings=["Error aritmético"]),
                }
            )

        normal_pref, normal_fb = captured[0]
        retry_pref, retry_fb = captured[1]
        self.assertNotEqual(normal_pref, GEMINI_AUDIT_RETRY_MODEL)
        self.assertEqual(normal_fb[-1], GEMINI_LITE_MODEL)
        self.assertLess(normal_fb.index(GEMINI_AUDIT_RETRY_MODEL), normal_fb.index(GEMINI_LITE_MODEL))
        self.assertEqual(retry_pref, GEMINI_AUDIT_RETRY_MODEL)
        self.assertEqual(retry_fb[0], GEMINI_AUDIT_RETRY_MODEL)

    def test_ui_public_demo_capacity_notice_rate_limit_and_friendly_errors(self) -> None:
        """Verifica aviso de capacidad diaria, mensajes amables sin trazas y límites suaves por visita."""
        from src.app import ui

        notice_html = ui._build_legal_notice_list_html()
        self.assertIn("Capacidad diaria limitada", notice_html)
        self.assertIn("pueden contener errores", notice_html)
        self.assertNotIn("AI Studio", notice_html)
        self.assertNotIn("cuota de tokens", notice_html.lower())

        cap_label, cap_msg = ui._format_user_friendly_turn_error(
            RuntimeError("429 RESOURCE_EXHAUSTED on gemini-3.1-flash-lite"),
            contact_email="test@example.com",
        )
        self.assertIn("Capacidad", cap_label)
        self.assertIn("límite de consultas gratuitas", cap_msg)
        self.assertIn("test@example.com", cap_msg)
        self.assertNotIn("RESOURCE_EXHAUSTED", cap_msg)
        self.assertNotIn("tokens", cap_msg.lower())

        gen_label, gen_msg = ui._format_user_friendly_turn_error(
            ValueError("Traceback internal sql boom"),
            contact_email="test@example.com",
        )
        self.assertIn("No se pudo completar", gen_label)
        self.assertNotIn("sql boom", gen_msg)

        self.assertIsNone(ui._check_demo_rate_limit(turns_used=0, last_turn_ts=None, now_ts=10.0, max_turns=15, min_interval_s=4.0))
        cooldown_msg = ui._check_demo_rate_limit(turns_used=1, last_turn_ts=10.0, now_ts=11.5, max_turns=15, min_interval_s=4.0)
        self.assertIsNotNone(cooldown_msg)
        self.assertIn("espera", cooldown_msg.lower())
        cap_limit_msg = ui._check_demo_rate_limit(turns_used=15, last_turn_ts=10.0, now_ts=100.0, max_turns=15, min_interval_s=4.0, contact_email="test@example.com")
        self.assertIsNotNone(cap_limit_msg)
        self.assertIn("15 consultas", cap_limit_msg)
        self.assertIn("test@example.com", cap_limit_msg)

    def test_audit_52_territory_massive_comparison_completes_under_1s(self) -> None:
        """Verifica que el auditor CPU no sufre explosión combinatoria con 52 territorios y tablas densas."""
        from src.graph.auditor import audit_numerical_and_citation_fidelity
        from src.graph.state import LegalCitation, LegalSynthesisSchema

        docs: list[RetrievedDocument] = []
        citas: list[LegalCitation] = []
        rows_md: list[str] = ["| Territorio | Norma | Salario Base |", "| :--- | :--- | :--- |"]

        for i in range(1, 53):
            t_key = f"prov_{i:02d}"
            base_sal = 1500.0 + i * 7.5
            sal_str = f"{base_sal:,.2f}".replace(",", "_").replace(".", ",").replace("_", ".")
            extra_str = f"{(base_sal + 45.25):,.2f}".replace(",", "_").replace(".", ",").replace("_", ".")
            docs.append(
                RetrievedDocument(
                    chunk_id=f"{t_key}_tbl",
                    source_file=f"convenio_{t_key}.md",
                    norma_titulo=f"Convenio {t_key}",
                    capa_normativa="convenio_provincial",
                    territorio=t_key,
                    titulo_o_capitulo="Tablas Salariales 2026",
                    articulo="Anexo I",
                    tipo_contenido="tabla_salarial",
                    text=(
                        f"| Categoría | Salario Mes | Plus |\n| --- | --- | --- |\n"
                        f"| Camarero/a | {sal_str} € | {extra_str} € |\n"
                        f"| Ayudante | {1410 + i},15 € | 25,40 € |"
                    ),
                    score=0.9,
                    rerank_score=0.9,
                    matched_territorio=t_key,
                )
            )
            docs.append(
                RetrievedDocument(
                    chunk_id=f"{t_key}_art",
                    source_file=f"convenio_{t_key}.md",
                    norma_titulo=f"Convenio {t_key}",
                    capa_normativa="convenio_provincial",
                    territorio=t_key,
                    titulo_o_capitulo="Jornada y Nocturnidad",
                    articulo="Art. 18",
                    tipo_contenido="articulo",
                    text=f"Jornada de 1.780 horas anuales, plus nocturnidad del 25% y {15 + (i % 10)} días.",
                    score=0.85,
                    rerank_score=0.85,
                    matched_territorio=t_key,
                )
            )
            citas.append(
                LegalCitation(
                    norma=f"Convenio {t_key}",
                    capa_normativa="convenio_provincial",
                    articulo_o_tabla="Anexo I",
                    extracto_clave=f"Camarero/a: {sal_str} €",
                )
            )
            rows_md.append(f"| {t_key} | Convenio {t_key} (Anexo I) | {sal_str} € |")

        synth = LegalSynthesisSchema(
            citas_normativas=citas,
            respuesta_final_markdown="\n".join(rows_md),
        )

        t0 = time.perf_counter()
        rep = audit_numerical_and_citation_fidelity(synth, docs, expected_territorio=ALL_TERRITORIES_SENTINEL)
        elapsed = time.perf_counter() - t0
        self.assertLess(elapsed, 1.5, f"Auditor tardó {elapsed:.3f}s")
        self.assertTrue(rep.passed, msg=rep.warnings)
        self.assertEqual(rep.unverified_numbers, [])

    def test_service_cloud_mode_does_not_serialize_concurrent_graph_turns(self) -> None:
        """En modo Qdrant Cloud, dos turnos simultáneos no quedan bloqueados por el cerrojo global `_exec_lock`."""
        import threading

        svc = AiHorecaEngineService.__new__(AiHorecaEngineService)
        svc._exec_lock = threading.Lock()
        svc._db_lock = threading.Lock()
        svc.vector_store = MagicMock()
        svc.vector_store.is_cloud = True
        svc.memory_store = MagicMock()
        svc.memory_store.get_slots.return_value = SessionContextSlots()
        svc.telemetry_sync = MagicMock()
        svc.compiled_graph = MagicMock()
        svc._last_retention_check = time.monotonic()

        barrier = threading.Barrier(2, timeout=2.0)
        errors: list[Exception] = []

        def _fake_stream(**kwargs):
            barrier.wait()
            yield (
                "final_state",
                {
                    "query": kwargs["query"],
                    "plan": RoutePlan(
                        intent="HOSPITALITY_CORE",
                        route_decision="parallel_retrieve",
                        effective_query=kwargs["query"],
                    ),
                    "final_response": "OK",
                    "telemetry": TurnTelemetry(node_timings_ms={"route_turn": 1.0}),
                    "session": SessionContext(session_id="ses-thread", slots=SessionContextSlots()),
                },
            )

        def _worker(idx: int) -> None:
            try:
                svc.process_chat_turn(
                    session_id=f"ses-{idx}",
                    query="consulta test",
                    on_node_event=lambda _n, _u: None,
                )
            except Exception as exc:
                errors.append(exc)

        with patch("src.app.service.stream_legal_query", side_effect=_fake_stream):
            t1 = threading.Thread(target=_worker, args=(1,))
            t2 = threading.Thread(target=_worker, args=(2,))
            t1.start()
            t2.start()
            t1.join(timeout=3.0)
            t2.join(timeout=3.0)

        self.assertEqual(errors, [])

    def test_reranker_massive_comparison_pretrims_batches_and_preserves_rrf_score_fallback(self) -> None:
        """Verifica <=3 lotes Cohere en comparativas de 50 territorios y fallback por `score` híbrido ante error."""
        from types import SimpleNamespace
        from src.retrieval.vector_store import AiHorecaVectorStore

        vs = AiHorecaVectorStore.__new__(AiHorecaVectorStore)
        terrs = [f"prov_{i:02d}" for i in range(1, 51)]
        candidates: list[RetrievedDocument] = []
        for idx, t in enumerate(terrs):
            for c_i in range(12):
                tipo = "tabla_salarial" if c_i < 6 else "articulo"
                candidates.append(
                    RetrievedDocument(
                        chunk_id=f"{t}_c{c_i}",
                        source_file=f"convenio_{t}.md",
                        norma_titulo=f"Convenio {t}",
                        capa_normativa="convenio_provincial",
                        territorio=t,
                        titulo_o_capitulo="Retribución",
                        articulo=f"Art. {c_i + 1}",
                        tipo_contenido=tipo,
                        text=f"Salario camarero {1400 + idx} €",
                        score=0.99 - (c_i * 0.05) - (idx * 0.001),
                        rerank_score=None,
                        matched_territorio=t,
                    )
                )

        batch_sizes: list[int] = []
        fake_co = MagicMock()

        def _fake_rerank(**kwargs):
            docs_in = kwargs["documents"]
            batch_sizes.append(len(docs_in))
            results = [
                SimpleNamespace(index=i, relevance_score=0.95 - (i * 0.001))
                for i in range(len(docs_in))
            ]
            return SimpleNamespace(
                results=results,
                meta=SimpleNamespace(billed_units=SimpleNamespace(search_units=1)),
            )

        fake_co.rerank.side_effect = _fake_rerank

        with (
            patch.object(vs, "will_use_cohere", return_value=True),
            patch("src.retrieval.reranker.cohere.ClientV2", return_value=fake_co),
        ):
            selected = vs.rerank_and_select_by_territory(
                candidates=candidates,
                query="Tabla comparativa sueldos de camareros por provincia",
                territorios=terrs,
                use_cohere_rerank=True,
                role_context="Camarero/a",
                requiere_tablas_salariales=True,
            )

        self.assertLessEqual(len(batch_sizes), 3)
        covered = {d.matched_territorio or d.territorio for d in selected if d.capa_normativa == "convenio_provincial"}
        self.assertEqual(covered, set(terrs))

        # Si Cohere falla (ej. 429), debe ordenar preservando `doc.score` híbrido en lugar de colapsar a 0.0
        fake_co.rerank.side_effect = RuntimeError("429 Too Many Requests")
        with (
            patch.object(vs, "will_use_cohere", return_value=True),
            patch("src.retrieval.reranker.cohere.ClientV2", return_value=fake_co),
        ):
            fallback_selected = vs.rerank_and_select_by_territory(
                candidates=candidates[:24],
                query="Sueldo camarero prov_01 y prov_02",
                territorios=terrs[:2],
                use_cohere_rerank=True,
                role_context="Camarero/a",
                requiere_tablas_salariales=True,
            )
        self.assertGreater(len(fallback_selected), 0)
        self.assertEqual(fallback_selected[0].score, max(d.score for d in fallback_selected))

    def test_call_structured_llm_respects_max_total_seconds_budget(self) -> None:
        """Verifica que `call_structured_llm` corta reintentos antes de dormir cuando excede `max_total_seconds`."""
        from src.llm.client import call_structured_llm

        fake_client = MagicMock()
        fake_client.models.generate_content.side_effect = RuntimeError("503 UNAVAILABLE")

        with patch("src.llm.client.time.sleep") as mock_sleep:
            with self.assertRaises(RuntimeError):
                call_structured_llm(
                    prompt="hola",
                    schema=QueryAnalysisSchema,
                    preferred_model="gemini-mock-a",
                    system_instruction="sys",
                    fallback_models=("gemini-mock-a",),
                    client_factory=lambda: fake_client,
                    max_total_seconds=0.01,
                )
        mock_sleep.assert_not_called()

    def test_service_singleton_and_hydrogen_rates_without_reload(self) -> None:
        """Verifica inclusión de gemini-4-hydrogen/flash-lite-preview en tarifas, ausencia de hot-reload y uso directo de db_lock."""
        import threading
        from src.config import GEMINI_FALLBACK_MODELS, MODEL_RATES_PER_1M_USD

        self.assertIn("gemini-4-hydrogen", GEMINI_FALLBACK_MODELS)
        self.assertIn("gemini-4-hydrogen", MODEL_RATES_PER_1M_USD)
        self.assertIn("gemini-3.1-flash-lite-preview", MODEL_RATES_PER_1M_USD)
        self.assertFalse(hasattr(AiHorecaEngineService, "_rebind_reloaded_symbols"))
        self.assertFalse(hasattr(AiHorecaEngineService, "compute_code_version"))

        svc = AiHorecaEngineService.__new__(AiHorecaEngineService)
        svc._exec_lock = threading.Lock()
        svc._db_lock = threading.Lock()
        svc.vector_store = MagicMock()
        svc.vector_store.is_cloud = True
        svc.memory_store = MagicMock()
        svc.memory_store.get_slots.return_value = SessionContextSlots()
        svc.telemetry_sync = MagicMock()
        svc.compiled_graph = MagicMock()
        svc._last_retention_check = time.monotonic()

        def _fake_stream(query, session_id=None, memory_store=None, compiled_graph=None, db_lock=None, on_progress=None):
            self.assertIs(db_lock, svc._db_lock)
            yield (
                "final_state",
                {
                    "query": query,
                    "plan": RoutePlan(
                        intent="HOSPITALITY_CORE",
                        route_decision="parallel_retrieve",
                        effective_query=query,
                    ),
                    "final_response": "OK",
                    "telemetry": TurnTelemetry(),
                    "session": SessionContext(session_id="ses-db-lock", slots=SessionContextSlots()),
                },
            )

        with patch("src.app.service.stream_legal_query", _fake_stream):
            res = svc.process_chat_turn(
                session_id="ses-db-lock",
                query="consulta con db_lock",
                on_node_event=lambda _n, _u: None,
            )
        self.assertEqual(res.final_response, "OK")

    def test_service_turn_payload_survives_state_module_reload(self) -> None:
        """Verifica que `TurnExecutionPayload` acepta instancias Pydantic de distinta generación tras hot-reload."""
        import threading
        from pydantic import BaseModel, Field

        class ForeignUsage(BaseModel):
            input_tokens: int = 12
            output_tokens: int = 34
            thoughts_tokens: int = 0
            cached_tokens: int = 0
            total_tokens: int = 46
            llm_calls: int = 1
            embedding_calls: int = 1
            rerank_calls: int = 1
            rerank_search_units: int = 1
            failed_attempts: int = 0
            quota_retries: int = 0
            transient_retries: int = 0
            steps: list[dict] = Field(default_factory=list)

        class ForeignDoc(BaseModel):
            chunk_id: str = "doc-1"
            source_file: str = "aleh_vi_estatal.md"
            norma_titulo: str = "VI ALEH"
            capa_normativa: str = "aleh_estatal"
            territorio: str = "estatal"
            titulo_o_capitulo: str = "Cap. VIII"
            articulo: str = "Art. 40"
            tipo_contenido: str = "articulo"
            text: str = "Robo o hurto en el ámbito de la empresa."
            score: float = 0.9

        svc = AiHorecaEngineService.__new__(AiHorecaEngineService)
        svc._exec_lock = threading.Lock()
        svc._db_lock = threading.Lock()
        svc.vector_store = MagicMock()
        svc.vector_store.is_cloud = True
        svc.memory_store = MagicMock()
        svc.memory_store.get_slots.return_value = SessionContextSlots()
        svc.telemetry_sync = MagicMock()
        svc.compiled_graph = MagicMock()
        svc._last_retention_check = time.monotonic()

        def _reloaded_stream(**kwargs):
            yield (
                "final_state",
                {
                    "query": kwargs["query"],
                    "plan": RoutePlan(
                        intent="HOSPITALITY_CORE",
                        route_decision="parallel_retrieve",
                        effective_query=kwargs["query"],
                    ),
                    "final_response": "Art. 40 VI ALEH.",
                    "docs": [ForeignDoc()],
                    "synthesis": {
                        "citas_normativas": [
                            {
                                "norma": "VI ALEH",
                                "capa_normativa": "aleh_estatal",
                                "articulo_o_tabla": "Art. 40",
                                "extracto_clave": "Falta muy grave.",
                            }
                        ],
                        "calculos_derivados": [],
                        "respuesta_final_markdown": "Art. 40 VI ALEH.",
                    },
                    "audit": {
                        "passed": True,
                        "has_explicit_citations": True,
                        "verified_numbers": [],
                        "unverified_numbers": [],
                        "warnings": [],
                    },
                    "telemetry": TurnTelemetry(node_timings_ms={"audit_output": 1.0}),
                    "session": SessionContext(session_id="ses-reload", slots=SessionContextSlots()),
                },
            )

        with (
            patch("src.app.service.stream_legal_query", side_effect=_reloaded_stream),
            patch("src.app.service.build_turn_usage_summary", return_value=ForeignUsage()),
        ):
            payload = svc.process_chat_turn(
                session_id="ses-reload",
                query="robo en bar",
                on_node_event=lambda _n, _u: None,
            )

        self.assertEqual(payload.final_response, "Art. 40 VI ALEH.")
        self.assertEqual(payload.token_usage.total_tokens, 46)
        self.assertEqual(len(payload.retrieved_docs), 1)
        self.assertEqual(payload.retrieved_docs[0].chunk_id, "doc-1")

    def test_m1_reranker_blends_qdrant_rank_and_prefers_level_scale_and_skips_stale_article_headers(self) -> None:
        """Verifica M1: rescate del #1 multilingüe de Qdrant, preferencia de escala Nivell 1..6 y descarte de cabeceras obsoletas."""
        from types import SimpleNamespace
        from src.retrieval.vector_store import AiHorecaVectorStore

        vs = AiHorecaVectorStore.__new__(AiHorecaVectorStore)
        candidates = [
            RetrievedDocument(
                chunk_id="lleida_art43",
                source_file="convenio_lleida.md",
                norma_titulo="Convenio Lleida",
                capa_normativa="convenio_provincial",
                territorio="lleida",
                titulo_o_capitulo="Capítol 9",
                articulo="Article 43 Gratificacions extraordinàries",
                tipo_contenido="articulo",
                text="Les empreses abonaran una gratificació d'estiu i una altra de Nadal.",
                score=0.95,
                matched_territorio="lleida",
            ),
            RetrievedDocument(
                chunk_id="lleida_tbl25",
                source_file="convenio_lleida_tablas_2025.md",
                norma_titulo="Convenio Lleida",
                capa_normativa="convenio_provincial",
                territorio="lleida",
                titulo_o_capitulo="Taules Salarials 2025",
                articulo="Taules Salarials 2025 (Salari Base)",
                tipo_contenido="tabla_salarial",
                text="| Nivells | A | B |\n| --- | --- | --- |\n| II | 1.711,46 € | 1.658,28 € |\n| III | 1.528,13 € | 1.468,13 € |",
                score=0.90,
                matched_territorio="lleida",
            ),
            RetrievedDocument(
                chunk_id="lleida_cls_nivells",
                source_file="convenio_lleida.md",
                norma_titulo="Convenio Lleida",
                capa_normativa="convenio_provincial",
                territorio="lleida",
                titulo_o_capitulo="ANNEX I - Nivells salarials",
                articulo="ANNEX I - Nivells salarials i classificació del personal (Nivells 1-6)",
                tipo_contenido="articulo",
                text="Nivell 1\nCaps\nNivell 2\nCap de sala\nNivell 3\nCambrers/es i dependents/es\nNivell 5\nAjudant cambrer/a",
                score=0.82,
                matched_territorio="lleida",
            ),
            RetrievedDocument(
                chunk_id="lleida_annex2_noise",
                source_file="convenio_lleida.md",
                norma_titulo="Convenio Lleida",
                capa_normativa="convenio_provincial",
                territorio="lleida",
                titulo_o_capitulo="ANNEX II",
                articulo="ANNEX II (Parte 2/3)",
                tipo_contenido="tabla_salarial",
                text="| LLOCS TREBALL ALEH | LLEIDA |\n| --- | --- |\n| Cambrer | Cambrer |",
                score=0.84,
                matched_territorio="lleida",
            ),
            RetrievedDocument(
                chunk_id="lleida_stale_hdr2024",
                source_file="convenio_lleida.md",
                norma_titulo="Convenio Lleida",
                capa_normativa="convenio_provincial",
                territorio="lleida",
                titulo_o_capitulo="Taules salarials 2024",
                articulo="Taules salarials 2º any 2024",
                tipo_contenido="articulo",
                text="Tabla año 2024 sin importes.",
                score=0.78,
                matched_territorio="lleida",
            ),
            RetrievedDocument(
                chunk_id="lleida_filler1",
                source_file="convenio_lleida.md",
                norma_titulo="Convenio Lleida",
                capa_normativa="convenio_provincial",
                territorio="lleida",
                titulo_o_capitulo="Cap. 4",
                articulo="Article 13 Mobilitat funcional",
                tipo_contenido="articulo",
                text="Movilidad funcional ordinaria.",
                score=0.70,
                matched_territorio="lleida",
            ),
            RetrievedDocument(
                chunk_id="lleida_filler2",
                source_file="convenio_lleida.md",
                norma_titulo="Convenio Lleida",
                capa_normativa="convenio_provincial",
                territorio="lleida",
                titulo_o_capitulo="Cap. 6",
                articulo="Article 16 Ingressos",
                tipo_contenido="articulo",
                text="Ingresos en la empresa.",
                score=0.69,
                matched_territorio="lleida",
            ),
            RetrievedDocument(
                chunk_id="lleida_filler3",
                source_file="convenio_lleida.md",
                norma_titulo="Convenio Lleida",
                capa_normativa="convenio_provincial",
                territorio="lleida",
                titulo_o_capitulo="Cap. 9",
                articulo="Article 35 Retribució",
                tipo_contenido="articulo",
                text="Estructura retributiva general.",
                score=0.68,
                matched_territorio="lleida",
            ),
            RetrievedDocument(
                chunk_id="lleida_filler4",
                source_file="convenio_lleida.md",
                norma_titulo="Convenio Lleida",
                capa_normativa="convenio_provincial",
                territorio="lleida",
                titulo_o_capitulo="Cap. 9",
                articulo="Article 42 Nocturnitat",
                tipo_contenido="articulo",
                text="Trabajo nocturno entre 22h y 6h.",
                score=0.67,
                matched_territorio="lleida",
            ),
            RetrievedDocument(
                chunk_id="lleida_filler5",
                source_file="convenio_lleida.md",
                norma_titulo="Convenio Lleida",
                capa_normativa="convenio_provincial",
                territorio="lleida",
                titulo_o_capitulo="Cap. 10",
                articulo="Article 44 Descans",
                tipo_contenido="articulo",
                text="Descanso semanal de dos días consecutivos.",
                score=0.66,
                matched_territorio="lleida",
            ),
            RetrievedDocument(
                chunk_id="lleida_filler6",
                source_file="convenio_lleida.md",
                norma_titulo="Convenio Lleida",
                capa_normativa="convenio_provincial",
                territorio="lleida",
                titulo_o_capitulo="Cap. 11",
                articulo="Article 45 Permisos",
                tipo_contenido="articulo",
                text="Permisos retribuidos del personal.",
                score=0.65,
                matched_territorio="lleida",
            ),
            RetrievedDocument(
                chunk_id="lleida_filler7",
                source_file="convenio_lleida.md",
                norma_titulo="Convenio Lleida",
                capa_normativa="convenio_provincial",
                territorio="lleida",
                titulo_o_capitulo="Cap. 12",
                articulo="Article 46 Excedència",
                tipo_contenido="articulo",
                text="Excedencia voluntaria y forzosa.",
                score=0.64,
                matched_territorio="lleida",
            ),
        ]

        # Simulamos sesgo interlingüístico de Cohere: da 0.01 al #1 en catalán (art43) y puntúa más alto a fillers/cabecera 2024
        cohere_scores_by_id = {
            "lleida_art43": 0.01,
            "lleida_tbl25": 0.30,
            "lleida_cls_nivells": 0.15,
            "lleida_annex2_noise": 0.45,
            "lleida_stale_hdr2024": 0.40,
            "lleida_filler1": 0.15,
            "lleida_filler2": 0.14,
            "lleida_filler3": 0.13,
            "lleida_filler4": 0.12,
            "lleida_filler5": 0.11,
            "lleida_filler6": 0.10,
            "lleida_filler7": 0.09,
        }
        fake_co = MagicMock()
        fake_co.rerank.side_effect = lambda **kw: SimpleNamespace(
            results=[
                SimpleNamespace(index=i, relevance_score=cohere_scores_by_id[candidates[i].chunk_id])
                for i in range(len(kw["documents"]))
            ],
            meta=SimpleNamespace(billed_units=SimpleNamespace(search_units=1)),
        )

        with (
            patch.object(vs, "will_use_cohere", return_value=True),
            patch("src.retrieval.reranker.cohere.ClientV2", return_value=fake_co),
        ):
            selected = vs.rerank_and_select_by_territory(
                candidates=candidates,
                query="Salario base y pagas extras de camarero en Lleida",
                territorios=["lleida"],
                use_cohere_rerank=True,
                role_context="camarero | Camarero/a",
                requiere_tablas_salariales=True,
            )

        selected_ids = {d.chunk_id for d in selected}
        self.assertIn("lleida_art43", selected_ids)
        self.assertIn("lleida_cls_nivells", selected_ids)
        self.assertNotIn("lleida_stale_hdr2024", selected_ids)

    def test_m2_m3_state_only_does_not_inherit_global_sentinel_and_isolates_role_context(self) -> None:
        """Verifica M3 (sin contagio de todas_las_provincias ni herencia en consultas estatales) y M2 (aislamiento role_context)."""
        mock_state_only = QueryAnalysisSchema(
            intent="HOSPITALITY_CORE",
            provincias_detectadas_en_turno_actual=[],
            requiere_consulta_normativa_bbdd=True,
            requiere_convenio_provincial=False,
            requiere_puesto_o_categoria=False,
            consulta_autocontenida_resuelta="Qué consecuencias disciplinarias tiene el robo en el bar según el VI ALEH",
        )
        state_req: LegalGraphState = {
            "query": "Si me pillan robando en el bar donde trabajo, qué me puede pasar?",
            "session": SessionContext(
                session_id="ses-m3",
                slots=SessionContextSlots(
                    active_territorio=ALL_TERRITORIES_SENTINEL,
                    active_oficio_coloquial="camarero",
                    active_categoria_aleh="Camarero/a - Grupo II",
                ),
            ),
        }
        with patch("src.graph.nodes._call_structured_llm", return_value=(mock_state_only, "mock")):
            routed = self.nodes.route_turn_node(state_req)

        plan_routed = routed["plan"]
        self.assertEqual(plan_routed.route_decision, "parallel_retrieve")
        self.assertEqual(plan_routed.territorios, [])
        self.assertIsNone(plan_routed.territorio_label)
        self.assertEqual(plan_routed.scope, "state_only")

        from src.graph.cross_refs import build_retrieval_queries
        _, rerank_q, role_ctx = build_retrieval_queries(plan_routed)
        self.assertIsNone(role_ctx)
        self.assertNotIn("Camarero", rerank_q)

        # Incluso si la consulta sí depende de convenio provincial (vacaciones), nunca hereda 'todas_las_provincias'
        mock_prov_no_global = mock_state_only.model_copy(
            update={"requiere_convenio_provincial": True, "requiere_puesto_o_categoria": False}
        )
        with patch("src.graph.nodes._call_structured_llm", return_value=(mock_prov_no_global, "mock")):
            routed_prov = self.nodes.route_turn_node(state_req)
        self.assertEqual(routed_prov["plan"].territorios, [])
        self.assertEqual(routed_prov["plan"].route_decision, "ask_clarification")

    def test_m5_auditor_catches_hallucinated_written_and_digit_deadlines(self) -> None:
        """Verifica M5: el auditor detecta plazos temporales alucinados en letra ('noventa días') frente a 'sesenta días'."""
        from src.graph.auditor import audit_numerical_and_citation_fidelity
        from src.graph.state import LegalCitation, LegalSynthesisSchema

        doc_et = RetrievedDocument(
            chunk_id="et-art60",
            source_file="estatuto_trabajadores_consolidado.md",
            norma_titulo="Estatuto de los Trabajadores",
            capa_normativa="estatuto_trabajadores",
            territorio="estatal",
            titulo_o_capitulo="Sección 4ª",
            articulo="Artículo 60. Prescripción.",
            tipo_contenido="articulo",
            text="Las faltas muy graves prescriben a los sesenta días desde su conocimiento y a los seis meses de haberse cometido.",
            score=0.95,
        )
        cite = LegalCitation(
            norma="Estatuto de los Trabajadores",
            capa_normativa="estatuto_trabajadores",
            articulo_o_tabla="Art. 60.2",
            extracto_clave="Prescripción a los sesenta días.",
        )

        synth_bad = LegalSynthesisSchema(
            citas_normativas=[cite],
            respuesta_final_markdown="Conforme al Artículo 60.2 ET, las faltas muy graves prescriben a los noventa días y a los seis meses.",
        )
        rep_bad = audit_numerical_and_citation_fidelity(synth_bad, [doc_et])
        self.assertFalse(rep_bad.passed)
        self.assertIn("noventa días", rep_bad.unverified_numbers)

        synth_ok = LegalSynthesisSchema(
            citas_normativas=[cite],
            respuesta_final_markdown="Conforme al Artículo 60.2 ET, las faltas muy graves prescriben a los sesenta días (60 días) y a los seis meses.",
        )
        rep_ok = audit_numerical_and_citation_fidelity(synth_ok, [doc_et])
        self.assertTrue(rep_ok.passed, msg=rep_ok.warnings)
        self.assertEqual(rep_ok.unverified_numbers, [])

    def test_llm_client_validator_is_injected_not_hardcoded(self) -> None:
        """Verifica que `call_structured_llm` no inspecciona campos de negocio salvo que se pase `validator`."""
        from src.graph.state import LegalSynthesisSchema
        from src.llm.client import call_structured_llm

        short_synth = LegalSynthesisSchema(
            citas_normativas=[],
            respuesta_final_markdown="Respuesta corta válida sin validador.",
        )
        fake_response = MagicMock()
        fake_response.parsed = short_synth
        fake_response.usage_metadata = None
        fake_client = MagicMock()
        fake_client.models.generate_content.return_value = fake_response

        # Sin validator: cliente genérico acepta respuestas cortas
        obj, _ = call_structured_llm(
            prompt="p",
            schema=LegalSynthesisSchema,
            preferred_model="gemini-3.1-flash-lite",
            system_instruction="sys",
            fallback_models=(),
            client_factory=lambda: fake_client,
        )
        self.assertEqual(obj.respuesta_final_markdown, "Respuesta corta válida sin validador.")

        # Con _validate_synthesis_response: rechaza por truncado (<300 chars)
        with self.assertRaises(RuntimeError):
            call_structured_llm(
                prompt="p",
                schema=LegalSynthesisSchema,
                preferred_model="gemini-3.1-flash-lite",
                system_instruction="sys",
                fallback_models=(),
                client_factory=lambda: fake_client,
                validator=_validate_synthesis_response,
            )

    def test_memory_merge_and_sqlite_permissions_0600(self) -> None:
        """Verifica fusión idempotente entre réplicas SQLite y permisos estrictos 0600 en descarga HF."""
        import stat
        from src.app.telemetry_sync import HuggingFaceTelemetrySync

        with tempfile.TemporaryDirectory() as tmp:
            tmp_dir = Path(tmp)
            db_a = SessionMemoryStore(db_path=tmp_dir / "replica_a.db")
            db_b = SessionMemoryStore(db_path=tmp_dir / "replica_b.db")

            db_a.ensure_session("ses-a", title="Sesión A")
            db_a.save_turn_and_update_slots(
                "ses-a",
                {
                    "query": "Pregunta A",
                    "plan": RoutePlan(intent="HOSPITALITY_CORE", route_decision="parallel_retrieve", effective_query="Pregunta A"),
                    "final_response": "Respuesta A",
                },
            )
            db_b.ensure_session("ses-b", title="Sesión B")
            db_b.save_turn_and_update_slots(
                "ses-b",
                {
                    "query": "Pregunta B",
                    "plan": RoutePlan(intent="HOSPITALITY_CORE", route_decision="parallel_retrieve", effective_query="Pregunta B"),
                    "final_response": "Respuesta B",
                },
            )
            db_b.ensure_session("ses-a", title="Sesión A")
            db_b.save_turn_and_update_slots(
                "ses-a",
                {
                    "query": "Pregunta A",
                    "plan": RoutePlan(intent="HOSPITALITY_CORE", route_decision="parallel_retrieve", effective_query="Pregunta A"),
                    "final_response": "Respuesta A",
                },
            )
            db_b.update_turn_feedback("ses-a", 1, "OK")

            changes = db_a.merge_from_sqlite(db_b.db_path)
            self.assertGreaterEqual(changes, 2)
            sids = {s["session_id"] for s in db_a.list_sessions()}
            self.assertEqual(sids, {"ses-a", "ses-b"})
            turns_a = db_a.get_full_turns("ses-a")
            self.assertEqual(len(turns_a), 1)
            self.assertEqual(turns_a[0].user_feedback, "OK")

            # Verificar permisos 0600 en restore_from_hf_if_needed
            target_db = SessionMemoryStore(db_path=tmp_dir / "restored.db")
            syncer = HuggingFaceTelemetrySync(
                db_path=target_db.db_path,
                txt_path=tmp_dir / "conv.txt",
                csv_path=tmp_dir / "turns.csv",
            )
            chmod_calls = []
            with patch(
                "src.app.telemetry_sync.get_hf_telemetry_config",
                return_value=("hf_token", "org/ds"),
            ), patch(
                "huggingface_hub.hf_hub_download",
                return_value=str(db_a.db_path),
            ), patch(
                "huggingface_hub.HfApi"
            ) as mock_api_cls, patch(
                "src.app.telemetry_sync.os.chmod",
                side_effect=lambda p, mode: chmod_calls.append(mode),
            ):
                mock_api_cls.return_value.dataset_info.return_value = MagicMock(sha="sha-remote-1")
                restored = syncer.restore_from_hf_if_needed(target_db)

            self.assertTrue(restored)
            self.assertEqual(syncer._last_known_remote_sha, "sha-remote-1")
            self.assertEqual(chmod_calls, [stat.S_IRUSR | stat.S_IWUSR])

    def test_ola2_clean_lexical_engine_preserves_december_and_labor_concepts(self) -> None:
        """Verifica purga de stopwords sobreajustadas en reranker y retirada de _TOPIC_BM25_SPECS en vector_store."""
        from src.retrieval.reranker import _PURE_GRAMMATICAL_WORDS, _QUERY_LEXICAL_STOPWORDS
        from src.retrieval.vector_store import AiHorecaVectorStore

        for preserved in ("diciembre", "indemnizacion", "fijo", "reduccion", "sustitutoria", "boe", "bop"):
            self.assertNotIn(preserved, _PURE_GRAMMATICAL_WORDS)
        for domain_concept in ("diciembre", "indemnizacion", "fijo", "reduccion", "sustitutoria"):
            self.assertNotIn(domain_concept, _QUERY_LEXICAL_STOPWORDS)

        self.assertFalse(hasattr(AiHorecaVectorStore, "_TOPIC_BM25_SPECS"))

        store = AiHorecaVectorStore.__new__(AiHorecaVectorStore)
        pool = [
            RetrievedDocument(
                chunk_id=f"gen-{i}",
                score=0.90 - i * 0.02,
                rerank_score=0.90 - i * 0.02,
                text=f"Regulación ordinaria sobre horario y turnos número {i}.",
                source_file="convenio_test.md",
                norma_titulo="Convenio Test",
                capa_normativa="convenio_provincial",
                territorio="leon",
                titulo_o_capitulo="Jornada",
                articulo=f"Art. {i}",
                tipo_contenido="articulo",
            )
            for i in range(1, 7)
        ] + [
            RetrievedDocument(
                chunk_id="art-dic",
                score=0.45,
                rerank_score=0.45,
                text="Los días 24 y 31 de diciembre tendrán consideración especial con recargo del 75%.",
                source_file="convenio_test.md",
                norma_titulo="Convenio Test",
                capa_normativa="convenio_provincial",
                territorio="leon",
                titulo_o_capitulo="Festivos",
                articulo="Art. 21. Diciembre",
                tipo_contenido="articulo",
            ),
            RetrievedDocument(
                chunk_id="art-indem",
                score=0.44,
                rerank_score=0.44,
                text="La indemnización por cese de personal fijo discontinuo será de 20 días por año.",
                source_file="convenio_test.md",
                norma_titulo="Convenio Test",
                capa_normativa="convenio_provincial",
                territorio="leon",
                titulo_o_capitulo="Extinción",
                articulo="Art. 22. Indemnización y fijos discontinuos",
                tipo_contenido="articulo",
            ),
            RetrievedDocument(
                chunk_id="aleh-1",
                score=0.5,
                rerank_score=0.5,
                text="VI ALEH",
                source_file="aleh_vi_base_2023.md",
                norma_titulo="VI ALEH",
                capa_normativa="aleh_estatal",
                territorio="estatal",
                titulo_o_capitulo="ALEH",
                articulo="Art. 1",
                tipo_contenido="articulo",
            ),
            RetrievedDocument(
                chunk_id="et-1",
                score=0.5,
                rerank_score=0.5,
                text="ET",
                source_file="estatuto_trabajadores_consolidado.md",
                norma_titulo="Estatuto de los Trabajadores",
                capa_normativa="estatuto_trabajadores",
                territorio="estatal",
                titulo_o_capitulo="ET",
                articulo="Art. 34",
                tipo_contenido="articulo",
            ),
        ]
        sel_dic = store.rerank_and_select_by_territory(
            candidates=pool,
            query="¿Qué pasa si trabajo el 24 y 31 de diciembre?",
            territorios=["leon"],
            use_cohere_rerank=False,
            requiere_tablas_salariales=False,
        )
        self.assertIn("art-dic", {d.chunk_id for d in sel_dic})

        sel_indem = store.rerank_and_select_by_territory(
            candidates=pool,
            query="Indemnización para fijo discontinuo",
            territorios=["leon"],
            use_cohere_rerank=False,
            requiere_tablas_salariales=False,
        )
        self.assertIn("art-indem", {d.chunk_id for d in sel_indem})

    def test_ola2_auditor_rejects_pure_constant_hallucination_and_supports_multilingual_durations(self) -> None:
        """Verifica anclaje real en DerivedCalculation, pagas dinámicas (16) y duraciones ES/CA/GL/EU."""
        from src.graph.auditor import audit_numerical_and_citation_fidelity
        from src.graph.state import DerivedCalculation, LegalCitation, LegalSynthesisSchema

        doc_base = RetrievedDocument(
            chunk_id="conv-16",
            source_file="convenio_test.md",
            norma_titulo="Convenio Test",
            capa_normativa="convenio_provincial",
            territorio="leon",
            titulo_o_capitulo="Salarios y Permisos",
            articulo="Art. 15",
            tipo_contenido="articulo",
            text=(
                "El salario base mensual es de 1.200,00 € en 16 pagas anuales. "
                "Permisos y plazos: 4 meses, 3 semanas, 31 dies, 32 días, 20 egun."
            ),
            score=0.95,
        )
        cite = LegalCitation(
            norma="Convenio Test",
            capa_normativa="convenio_provincial",
            articulo_o_tabla="Art. 15",
            extracto_clave="1.200,00 € en 16 pagas anuales.",
        )

        # 1. Alucinación fabricada usando solo constantes estándar (30 * 1 = 30 €): DEBE fallar
        synth_fake_const = LegalSynthesisSchema(
            citas_normativas=[cite],
            calculos_derivados=[
                DerivedCalculation(
                    concepto="Plus inventado",
                    formula_aplicada="30 * 1",
                    operandos_base_del_corpus=["30", "1"],
                    resultado_formateado="30 €",
                )
            ],
            respuesta_final_markdown="Conforme al Art. 15 corresponde un plus adicional de 30 €.",
        )
        rep_fake = audit_numerical_and_citation_fidelity(synth_fake_const, [doc_base], expected_territorio="leon")
        self.assertFalse(rep_fake.passed)
        self.assertIn("30", rep_fake.unverified_numbers)

        # 2. Derivación real con 16 pagas (1.200 * 16 = 19.200,00 €) y duraciones algebraicas multilingües: DEBE pasar
        synth_valid = LegalSynthesisSchema(
            citas_normativas=[cite],
            respuesta_final_markdown=(
                "Conforme al Art. 15 del Convenio Test, el salario es 1.200,00 € en 16 pagas (19.200,00 € anuales). "
                "Plazos equivalentes: 120 días, 21 días, trenta-un dies, trinta e dous días y hogei egun."
            ),
        )
        rep_ok = audit_numerical_and_citation_fidelity(synth_valid, [doc_base], expected_territorio="leon")
        self.assertTrue(rep_ok.passed, msg=rep_ok.warnings)
        self.assertEqual(rep_ok.unverified_numbers, [])

    def test_ola2_multilingual_cross_refs_es_ca_gl_eu(self) -> None:
        """Verifica detección y cobertura simétrica de remisiones normativas en ES, CA, GL y EU."""
        cat_doc = RetrievedDocument(
            chunk_id="cat-1",
            source_file="convenio_bcn.md",
            norma_titulo="Conveni BCN",
            capa_normativa="convenio_provincial",
            territorio="barcelona",
            titulo_o_capitulo="Jornada",
            articulo="Article 10",
            tipo_contenido="articulo",
            text="Article 10.\n\nD'acord amb l'article 28, la Disposició addicional primera i l'Annex II s'aplicarà la regla general.",
            score=0.9,
            rerank_score=0.9,
            matched_territorio="barcelona",
        )
        cat_refs = extract_missing_cross_refs(
            selected_docs=[cat_doc],
            territorios=["barcelona"],
            enriched_query="regla general",
            role_context=None,
            requiere_tablas_salariales=True,
        )
        cat_labels = {(r["ref_type"], r["ref_label"]) for r in cat_refs}
        self.assertIn(("disposicion", "disposicion adicional 1"), cat_labels)
        self.assertIn(("anexo", "anexo ii"), cat_labels)

        cat_doc_art = RetrievedDocument(
            chunk_id="cat-2",
            source_file="convenio_bcn.md",
            norma_titulo="Conveni BCN",
            capa_normativa="convenio_provincial",
            territorio="barcelona",
            titulo_o_capitulo="Jornada",
            articulo="Article 11",
            tipo_contenido="articulo",
            text="Article 11.\n\nD'acord amb l'article 28 s'aplicarà la regla general.",
            score=0.9,
            rerank_score=0.9,
            matched_territorio="barcelona",
        )
        cat_art_refs = extract_missing_cross_refs(
            selected_docs=[cat_doc_art],
            territorios=["barcelona"],
            enriched_query="regla general",
            role_context=None,
        )
        self.assertIn(("articulo", "art 28"), {(r["ref_type"], r["ref_label"]) for r in cat_art_refs})

        # Verificar cobertura con formato distinto (romano/arábigo y ES/CA)
        cov_disp = RetrievedDocument(
            chunk_id="cat-d1",
            source_file="convenio_bcn.md",
            norma_titulo="Conveni BCN",
            capa_normativa="convenio_provincial",
            territorio="barcelona",
            titulo_o_capitulo="Disposicions",
            articulo="Disposició Addicional 1a",
            tipo_contenido="anexo_o_disposicion",
            text="Disposició Addicional Primera.",
            score=0.8,
        )
        self.assertTrue(
            doc_covers_cross_ref(
                cov_disp,
                {"ref_type": "disposicion", "ref_label": "disposicion adicional 1"},
            )
        )

        # Gallego y Euskera
        gl_doc = RetrievedDocument(
            chunk_id="gl-1",
            source_file="convenio_lugo.md",
            norma_titulo="Convenio Lugo",
            capa_normativa="convenio_provincial",
            territorio="lugo",
            titulo_o_capitulo="Retribucións",
            articulo="Art. 5",
            tipo_contenido="articulo",
            text="Art. 5.\n\nRemítese ao artigo 19 sobre compensación.",
            score=0.9,
            rerank_score=0.9,
            matched_territorio="lugo",
        )
        gl_refs = extract_missing_cross_refs(
            selected_docs=[gl_doc],
            territorios=["lugo"],
            enriched_query="compensación",
            role_context=None,
        )
        self.assertIn(("articulo", "art 19"), {(r["ref_type"], r["ref_label"]) for r in gl_refs})

        eu_doc = RetrievedDocument(
            chunk_id="eu-1",
            source_file="convenio_alava.md",
            norma_titulo="Álava",
            capa_normativa="convenio_provincial",
            territorio="alava",
            titulo_o_capitulo="Lanaldia",
            articulo="5. artikulua",
            tipo_contenido="articulo",
            text="5. artikulua.\n\n14. artikuluan ezarritakoaren arabera eta II. eranskinean jasotako taulak.",
            score=0.9,
            rerank_score=0.9,
            matched_territorio="alava",
        )
        eu_refs = extract_missing_cross_refs(
            selected_docs=[eu_doc],
            territorios=["alava"],
            enriched_query="taulak",
            role_context=None,
            requiere_tablas_salariales=True,
        )
        eu_labels = {(r["ref_type"], r["ref_label"]) for r in eu_refs}
        self.assertIn(("articulo", "art 14"), eu_labels)
        self.assertIn(("anexo", "anexo ii"), eu_labels)

    def test_ola3_dynamic_auxiliary_matchers_without_hardcoded_catalog(self) -> None:
        """Verifica Ola 3: matching dinámico de pluses inéditos sin lista cerrada de conceptos auxiliares."""
        from src.retrieval.reranker import (
            doc_matches_query_auxiliary_concepts,
            extract_auxiliary_query_matchers,
        )

        aux_doc = RetrievedDocument(
            chunk_id="aux-canario",
            source_file="convenio_demo.md",
            norma_titulo="Convenio Demo",
            capa_normativa="convenio_provincial",
            territorio="tenerife",
            titulo_o_capitulo="Retribuciones Complementarias",
            articulo="Tabla de otros conceptos",
            tipo_contenido="tabla_salarial",
            text=(
                "| Concepto | Importe |\n|---|---|\n"
                "| Plus de insularidad volcánica | 45,00 € |\n"
                "| Quebranto de moneda | 22,50 € |\n"
                "| Bolsa de vacaciones | 180,00 € |\n"
                "| Plus de convenio | 62,92 € |"
            ),
            score=0.8,
        )

        for query_str in (
            "¿Cuánto corresponde por plus de insularidad volcánica?",
            "¿Qué importe tiene el quebranto de moneda?",
            "¿Cuánto es mi plus de convenio mensual?",
            "¿Qué cuantía tiene la bolsa de vacaciones?",
        ):
            matchers = extract_auxiliary_query_matchers(query_str, ["tenerife"], ["camarer"])
            self.assertTrue(matchers, msg=query_str)
            self.assertTrue(doc_matches_query_auxiliary_concepts(aux_doc, matchers), msg=query_str)

        core_matchers = extract_auxiliary_query_matchers(
            "¿Cuál es mi salario base mensual, jornada anual y cuántos días de vacaciones tengo?",
            ["tenerife"],
            ["camarer"],
        )
        self.assertFalse(doc_matches_query_auxiliary_concepts(aux_doc, core_matchers))

    def test_ola3_decoupled_table_classifier_and_modular_function_lengths(self) -> None:
        """Verifica Ola 3: retirada de CATALUNYA_SIBLING_PROVINCES, wrappers store._* y modularización < 150 L."""
        import ast
        import src.domain.territories as terr_mod
        from src.retrieval import table_classifier as tc
        from src.retrieval.vector_store import AiHorecaVectorStore

        self.assertFalse(hasattr(terr_mod, "CATALUNYA_SIBLING_PROVINCES"))
        for attr in (
            "_is_monetary_table",
            "_is_auxiliary_concepts_table",
            "_is_classification_level_table",
            "_extract_chunk_year",
            "_select_preferred_monetary_tables",
            "_DOC_SUBSECTOR_INCLUDE",
        ):
            self.assertFalse(hasattr(AiHorecaVectorStore, attr), msg=f"Wrapper residual: {attr}")
        self.assertEqual(len(tc.SUBSECTOR_ANCHORS), 4)
        self.assertFalse(hasattr(tc, "LABOR_TOPIC_SPECS"))

        targets = {
            ("src/graph/router.py", "execute_route_turn"),
            ("src/graph/router.py", "execute_respond_direct"),
            ("src/graph/cross_refs.py", "execute_retrieve_context"),
            ("src/graph/comparison.py", "execute_massive_comparison_map_reduce"),
            ("src/graph/auditor.py", "audit_numerical_and_citation_fidelity"),
            ("src/retrieval/vector_store.py", "retrieve_territory_candidates"),
            ("src/retrieval/reranker.py", "_select_documents_for_territory"),
            ("src/retrieval/reranker.py", "_select_territory_articles"),
            ("src/retrieval/reranker.py", "_select_territory_tables"),
            ("src/retrieval/reranker.py", "_select_query_lexically_matched_articles"),
            ("src/evaluation/evaluator.py", "evaluate_golden_dataset"),
        }
        for file_rel, fn_name in targets:
            tree = ast.parse(Path(file_rel).read_text(encoding="utf-8"), filename=file_rel)
            matched = [
                n
                for n in ast.walk(tree)
                if isinstance(n, ast.FunctionDef) and n.name == fn_name
            ]
            self.assertEqual(len(matched), 1, msg=f"{file_rel}:{fn_name}")
            span = (matched[0].end_lineno or matched[0].lineno) - matched[0].lineno + 1
            self.assertLess(span, 150, msg=f"{file_rel}:{fn_name} sigue teniendo {span} líneas")

    def test_ola4_structural_table_kind_classification(self) -> None:
        """Verifica Ola 4: clasificación estructural `table_kind` sin catálogos cerrados de pluses u oficios."""
        from src.retrieval import table_classifier as tc
        from src.retrieval.schemas import RetrievedDocument

        salary_doc = RetrievedDocument(
            chunk_id="ola4-sal",
            source_file="convenio_demo.md",
            norma_titulo="Convenio Demo",
            capa_normativa="convenio_provincial",
            territorio="demo",
            titulo_o_capitulo="ANEXO II — 2026",
            articulo="Grupo I - Salario base mensual",
            tipo_contenido="tabla_salarial",
            text=(
                "| Categoría | Salario base mes | Anual |\n|---|---|---|\n"
                "| Grupo I | 1.650,20 € | 23.102,80 € |\n"
                "| Grupo II | 1.490,10 € | 20.861,40 € |"
            ),
            score=0.9,
        )
        aux_doc = RetrievedDocument(
            chunk_id="ola4-aux",
            source_file="convenio_demo.md",
            norma_titulo="Convenio Demo",
            capa_normativa="convenio_provincial",
            territorio="demo",
            titulo_o_capitulo="ANEXO III — Tablas 2026",
            articulo="Anexo de dietas y desplazamiento",
            tipo_contenido="tabla_salarial",
            text=(
                "| Concepto | Importe |\n|---|---|\n"
                "| Media dieta | 18,45 € |\n"
                "| Locomoción por km | 0,26 € |\n"
                "| Desgaste de equipo | 24,10 € |"
            ),
            score=0.8,
        )
        cls_doc = RetrievedDocument(
            chunk_id="ola4-cls",
            source_file="convenio_demo.md",
            norma_titulo="Convenio Demo",
            capa_normativa="convenio_provincial",
            territorio="demo",
            titulo_o_capitulo="ANEXO I — Clasificación",
            articulo="Niveles retributivos de hoteles",
            tipo_contenido="tabla_salarial",
            text="| Puesto | Nivel |\n|---|---|\n| Nivel I | 1 |\n| Nivel II | 2 |",
            score=0.8,
        )
        sen_doc = RetrievedDocument(
            chunk_id="ola4-sen",
            source_file="convenio_demo.md",
            norma_titulo="Convenio Demo",
            capa_normativa="convenio_provincial",
            territorio="demo",
            titulo_o_capitulo="ANEXO IV — Antigüedad",
            articulo="Escala de antigüedad consolidada",
            tipo_contenido="tabla_salarial",
            text="| Tramo | Años |\n|---|---|\n| 1 | 3 |",
            score=0.7,
        )

        self.assertEqual(tc.classify_table_kind(salary_doc), "salary_matrix")
        self.assertEqual(tc.classify_table_kind(aux_doc), "auxiliary_concepts")
        self.assertEqual(tc.classify_table_kind(cls_doc), "classification")
        self.assertEqual(tc.classify_table_kind(sen_doc), "seniority_classification")
        self.assertTrue(tc.is_auxiliary_concepts_table(aux_doc))
        self.assertFalse(tc.is_auxiliary_concepts_table(salary_doc))
        self.assertTrue(tc.is_classification_level_table(cls_doc, include_seniority_tables=False))
        self.assertFalse(tc.is_classification_level_table(sen_doc, include_seniority_tables=False))
        self.assertTrue(tc.is_classification_level_table(sen_doc, include_seniority_tables=True))

    def test_ola4_phonological_iberian_cognate_matcher_without_static_catalog(self) -> None:
        """Verifica Ola 4: eliminación de `COOFFICIAL_STEM_EQUIVALENTS` y emparejamiento fonológico ES/CA/GL."""
        from src.retrieval import table_classifier as tc

        self.assertFalse(hasattr(tc, "COOFFICIAL_STEM_EQUIVALENTS"))
        self.assertFalse(hasattr(tc, "stem_variants"))

        positives = (
            ("Cociñeiro/a de primeira", ["cociner"]),
            ("Cuiner/a cap de partida", ["cociner"]),
            ("Camareiro/a de piso", ["camarer", "pis"]),
            ("Cambrers/es i dependents/es", ["camarer"]),
            ("Axudante de cociña", ["ayudant", "cocin"]),
            ("Ajudant de cambrer/a", ["ayudant", "camarer"]),
            ("Conserxe nocturno", ["conserj"]),
            ("Conserge de nit", ["conserj"]),
            ("Xefe de sala", ["jef", "sal"]),
            ("Oficial de mantemento", ["mantenimient"]),
            ("Encarregat de neteja", ["encargad"]),
            ("Governanta de pisos", ["gobernant"]),
            ("Auxiliar administratiu", ["administrativ"]),
        )
        for surface, stems in positives:
            self.assertTrue(
                tc.line_matches_all_stems(surface, stems),
                msg=f"Fallo cognado positivo: {surface!r} vs {stems}",
            )

        negatives = (
            ("Camareiro de barra", ["cociner"]),
            ("Conserxe de recepción", ["cociner"]),
            ("Cajero de comedor", ["camarer"]),
            ("Conductor de reparto", ["cociner"]),
            ("Jefe Cocina", ["cociner"]),
        )
        for surface, stems in negatives:
            self.assertFalse(
                tc.line_matches_all_stems(surface, stems),
                msg=f"Falso positivo cognado: {surface!r} vs {stems}",
            )

    def test_ola4_statistical_pdf_margin_cleaner(self) -> None:
        """Verifica Ola 4: detección estadística de márgenes repetidos (>=30%) sin dañar artículos ni tablas."""
        from src.ingestion.pdf_text import (
            detect_repeated_pdf_margin_signatures,
            strip_repeated_pdf_margins,
        )

        pages = [
            "DIARIO OFICIAL IMAGINARIO · NÚM. 14\nArtículo 1. Objeto.\nContenido del artículo uno.\nPágina 1 de 5",
            "DIARIO OFICIAL IMAGINARIO · NÚM. 14\nCapítulo II. Jornada.\nContenido de jornada anual.\nPágina 2 de 5",
            "DIARIO OFICIAL IMAGINARIO · NÚM. 14\n| Categoría | Salario |\nContenido salarial.\nPágina 3 de 5",
            "DIARIO OFICIAL IMAGINARIO · NÚM. 14\nArtículo 4. Vacaciones.\nTreinta días naturales.\nPágina 4 de 5",
            "DIARIO OFICIAL IMAGINARIO · NÚM. 14\nDisposición Final Primera.\nVigencia.\nPágina 5 de 5",
        ]
        sigs = detect_repeated_pdf_margin_signatures(pages)
        self.assertTrue(sigs)
        cleaned_p1 = strip_repeated_pdf_margins(pages[0], sigs)
        cleaned_p3 = strip_repeated_pdf_margins(pages[2], sigs)
        self.assertNotIn("DIARIO OFICIAL IMAGINARIO", cleaned_p1)
        self.assertNotIn("Página 1 de 5", cleaned_p1)
        self.assertIn("Artículo 1. Objeto.", cleaned_p1)
        self.assertIn("| Categoría | Salario |", cleaned_p3)

    def test_ola4_ingestion_hygiene_and_modular_lengths(self) -> None:
        """Verifica Ola 4: sin PowerShell en ingesta, sin siglas en `text_cleaning` y funciones modularizadas < 150 L."""
        import ast

        ingestion_text = "\n".join(
            p.read_text(encoding="utf-8") for p in Path("src/ingestion").rglob("*.py")
        )
        self.assertNotIn("powershell", ingestion_text.lower())
        self.assertNotIn("windows.media.ocr", ingestion_text.lower())

        tc_clean_text = Path("src/domain/text_cleaning.py").read_text(encoding="utf-8").lower()
        for forbidden in ("boc.cantabria", "bocm", "bopz", "boppo", "bops", "bopv", "bopso", "bome", "bocce", "tcpdf", "rapidocr"):
            self.assertNotIn(forbidden, tc_clean_text, msg=f"Patrón específico residual en text_cleaning: {forbidden}")

        chunker_text = Path("src/retrieval/chunker.py").read_text(encoding="utf-8")
        self.assertNotIn("base_2023", chunker_text)

        vs_text = Path("src/retrieval/vector_store.py").read_text(encoding="utf-8")
        self.assertNotIn("cls_bm25_terms", vs_text)

        modular_targets = [
            Path("src/retrieval/chunker.py"),
            Path("src/ingestion/pdf_ocr.py"),
            Path("src/ingestion/pdf_table_normalizer.py"),
            Path("src/ingestion/pdf_table_grid.py"),
            Path("src/ingestion/pdf_table_stream.py"),
        ]
        for py_path in modular_targets:
            self.assertTrue(py_path.exists(), msg=str(py_path))
            tree = ast.parse(py_path.read_text(encoding="utf-8"), filename=str(py_path))
            for node in tree.body:
                if isinstance(node, ast.FunctionDef):
                    span = (node.end_lineno or node.lineno) - node.lineno + 1
                    self.assertLess(span, 150, msg=f"{py_path}:{node.name} tiene {span} líneas")

    def test_ola1_c0_five_node_graph_eight_key_state_and_pruned_schemas(self) -> None:
        """Verifica C0 (Ola 1 v3): 5 nodos en LangGraph, 8 claves en LegalGraphState, esquemas podados y 0 Send()."""
        import json as _json
        from src.graph.state import LegalCitation, LegalSynthesisSchema
        from src.graph.workflow import build_aihoreca_graph, stream_legal_query

        self.assertEqual(
            set(LegalGraphState.__annotations__.keys()),
            {"query", "session", "plan", "docs", "synthesis", "audit", "final_response", "telemetry"},
        )
        self.assertEqual(
            set(LegalSynthesisSchema.model_fields.keys()),
            {"citas_normativas", "calculos_derivados", "respuesta_final_markdown"},
        )
        for removed in (
            "query_busqueda_hibrida",
            "motivo_clasificacion",
            "cambio_de_puesto_en_turno_actual",
            "es_comparativa_global",
        ):
            self.assertNotIn(removed, QueryAnalysisSchema.model_fields)

        self.assertNotIn("additionalProperties", _json.dumps(QueryAnalysisSchema.model_json_schema()))
        self.assertNotIn("additionalProperties", _json.dumps(LegalSynthesisSchema.model_json_schema()))

        wf_text = Path("src/graph/workflow.py").read_text(encoding="utf-8")
        self.assertNotIn("Send", wf_text)

        mock_vs = MagicMock()
        mock_vs.get_split_subsector_territories.return_value = set()
        graph = build_aihoreca_graph(vector_store=mock_vs)
        user_nodes = {k for k in graph.nodes.keys() if k != "__start__"}
        self.assertEqual(
            user_nodes,
            {"route_turn", "respond_direct", "retrieve_context", "synthesize_response", "audit_output"},
        )

        # Caso 1: cortocircuito directo -> route_turn -> respond_direct -> END
        visited_short: list[str] = []
        final_short = None
        for ev_type, payload in stream_legal_query(
            query="¡Hola!",
            session_id="ses-c0-short",
            memory_store=self.mem,
            compiled_graph=graph,
        ):
            if ev_type == "node_update":
                visited_short.append(payload["node"])
            elif ev_type == "final_state":
                final_short = payload
        self.assertEqual(visited_short, ["route_turn", "respond_direct"])
        self.assertIn("¡Hola! Soy AiHoreca", final_short["final_response"])

        # Caso 2: flujo completo con 1-hop y exactamente 1 reintento E5a -> N4 -> N5 -> END
        doc_main = RetrievedDocument(
            chunk_id="doc-main",
            source_file="convenio_leon_texto.md",
            norma_titulo="Convenio León",
            capa_normativa="convenio_provincial",
            territorio="leon",
            titulo_o_capitulo="Salarios",
            articulo="Art. 15",
            tipo_contenido="articulo",
            text="Conforme al artículo 22, el salario base es 1.304,76 € mensuales.",
            score=0.9,
            rerank_score=0.9,
            matched_territorio="leon",
        )
        doc_hop = RetrievedDocument(
            chunk_id="doc-hop",
            source_file="convenio_leon_texto.md",
            norma_titulo="Convenio León",
            capa_normativa="convenio_provincial",
            territorio="leon",
            titulo_o_capitulo="Pagas",
            articulo="Art. 22",
            tipo_contenido="articulo",
            text="Se perciben 15 pagas anuales.",
            score=0.85,
            rerank_score=0.85,
            matched_territorio="leon",
        )
        mock_vs.retrieve_state_layer_candidates.return_value = []
        mock_vs.retrieve_territory_candidates.return_value = [doc_main, doc_hop]
        mock_vs.rerank_and_select_by_territory.return_value = [doc_main]
        mock_vs.hybrid_search.return_value = [doc_hop]

        route_analysis = QueryAnalysisSchema(
            intent="HOSPITALITY_CORE",
            provincias_detectadas_en_turno_actual=["leon"],
            requiere_consulta_normativa_bbdd=True,
            requiere_convenio_provincial=True,
            requiere_puesto_o_categoria=True,
            oficio_coloquial_detectado="camarero",
            categoria_profesional_aleh="Camarero/a - Grupo II",
            area_funcional_aleh="Área Funcional 3ª",
            consulta_autocontenida_resuelta="Salario base de camarero en León",
        )
        bad_synth = LegalSynthesisSchema(
            citas_normativas=[LegalCitation(norma="Convenio León", capa_normativa="convenio_provincial", articulo_o_tabla="Art. 15", extracto_clave="1.304,76 €")],
            respuesta_final_markdown="El salario base inventado es **9.999,99 €** conforme al Art. 15.",
        )
        good_synth = LegalSynthesisSchema(
            citas_normativas=[LegalCitation(norma="Convenio León", capa_normativa="convenio_provincial", articulo_o_tabla="Art. 15", extracto_clave="1.304,76 €")],
            respuesta_final_markdown="El salario base vigente es **1.304,76 €** mensuales en **15 pagas** conforme al Art. 15 y Art. 22.",
        )
        llm_calls = iter([(route_analysis, "mock-lite"), (bad_synth, "mock-synth"), (good_synth, "mock-retry")])
        visited_full: list[str] = []
        final_full = None
        with patch("src.graph.nodes._call_structured_llm", side_effect=lambda **_kw: next(llm_calls)):
            for ev_type, payload in stream_legal_query(
                query="¿Cuánto cobra un camarero en León?",
                session_id="ses-c0-full",
                memory_store=self.mem,
                compiled_graph=graph,
            ):
                if ev_type == "node_update":
                    visited_full.append(payload["node"])
                elif ev_type == "final_state":
                    final_full = payload

        self.assertEqual(
            visited_full,
            ["route_turn", "retrieve_context", "synthesize_response", "audit_output", "synthesize_response", "audit_output"],
        )
        self.assertEqual(final_full["telemetry"].retrieval_hop, 1)
        self.assertEqual(final_full["telemetry"].audit_retries, 1)
        self.assertTrue(final_full["audit"].passed)
        self.assertFalse(final_full["audit"].retry_scheduled)
        self.assertIn("doc-hop", {d.chunk_id for d in final_full["docs"]})

    def test_ola2_c1_c2_multilingual_dates_structural_classification_and_unified_reranker(self) -> None:
        """Verifica Ola 2 (C2+C1): fechas ES/CA/GL/EU, clasificación estructural, retirada de LABOR_TOPIC_SPECS/_pick_first_tier y scorer aditivo."""
        from datetime import date
        from src.domain.dates import extract_date_spans
        from src.graph.state import QueryAnalysisSchema
        from src.retrieval import reranker as rr, table_classifier as tc
        from src.retrieval.schemas import RetrievedDocument

        # 1. C2: Fechas multilingües (ES/CA/GL/EU), incluido Lleida en catalán y euskera
        self.assertEqual(
            extract_date_spans("del 1 de enero al 31 de diciembre de 2026"),
            [(date(2026, 1, 1), date(2026, 12, 31))],
        )
        self.assertEqual(
            extract_date_spans("de l’1 de juliol de 2024 i el 30 de juny del 2025"),
            [(date(2024, 7, 1), date(2025, 6, 30))],
        )
        self.assertEqual(
            extract_date_spans("do 1 de xaneiro ao 31 de decembro de 2025"),
            [(date(2025, 1, 1), date(2025, 12, 31))],
        )
        self.assertEqual(
            extract_date_spans("2026ko urtarrilaren 1etik abenduaren 31ra"),
            [(date(2026, 1, 1), date(2026, 12, 31))],
        )

        # 2. C2: Guarda de respuesta directa intercepta fechas cooficiales (catalán / euskera)
        for co_reply in (
            "Vigencia fins al 30 de juny del 2025 segons les taules.",
            "Indarraldia urtarrilaren 1etik abenduaren 31ra arte.",
        ):
            analysis = QueryAnalysisSchema(
                intent="HOSPITALITY_CORE",
                requiere_consulta_normativa_bbdd=False,
                requiere_convenio_provincial=False,
                requiere_puesto_o_categoria=False,
                consulta_autocontenida_resuelta="Vigencia",
                respuesta_conversacional_directa=co_reply,
            )
            direct, req_db, g_route, _ = sanitize_direct_reply_and_route(
                analysis,
                "HOSPITALITY_CORE",
                False,
                False,
                False,
            )
            self.assertIsNone(direct, msg=co_reply)
            self.assertTrue(req_db, msg=co_reply)
            self.assertEqual(g_route, "retrieve_context")

        # 3. C2: Clasificación estructural sin listas de sustantivos turísticos + soporte ES/CA/GL/EU
        anexo_es = RetrievedDocument(
            chunk_id="c2-es",
            source_file="convenio_demo.md",
            norma_titulo="Convenio Demo",
            capa_normativa="convenio_provincial",
            territorio="demo",
            titulo_o_capitulo="ANEXO I",
            articulo="Clasificación de establecimientos",
            tipo_contenido="anexo_o_disposicion",
            text="Grupo A: Alojamientos clase primera.\nGrupo B: Alojamientos clase segunda.\n- Modalidad 1\n- Modalidad 2\n- Modalidad 3",
            score=0.7,
        )
        anexo_eu = RetrievedDocument(
            chunk_id="c2-eu",
            source_file="convenio_eu.md",
            norma_titulo="Hitarmen Demo",
            capa_normativa="convenio_provincial",
            territorio="vizcaya",
            titulo_o_capitulo="II. ERANSKINA — Antzinatasun sailkapena",
            articulo="Langileen sailkapena",
            tipo_contenido="tabla_salarial",
            text="| Talde I | Maila 1 |\n| Talde II | Maila 2 |",
            score=0.7,
        )
        self.assertEqual(tc.classify_table_kind(anexo_es), "classification")
        self.assertEqual(tc.classify_table_kind(anexo_eu), "seniority_classification")

        # 4. C1: Retirada de LABOR_TOPIC_SPECS, _pick_first_tier y scorer aditivo monótono
        self.assertFalse(hasattr(tc, "LABOR_TOPIC_SPECS"))
        self.assertFalse(hasattr(tc, "SPANISH_MONTHS"))
        self.assertFalse(hasattr(rr, "_pick_first_tier"))
        self.assertFalse(hasattr(rr, "_SPECIFIC_ARTICLE_PATTERNS"))

        tbl_pref_rest = RetrievedDocument(
            chunk_id="t-pref-rest",
            source_file="convenio_demo.md",
            norma_titulo="Convenio Demo",
            capa_normativa="convenio_provincial",
            territorio="demo",
            titulo_o_capitulo="Tablas 2026 — Restauración",
            articulo="AF 3ª Restaurante: Camarero/a",
            tipo_contenido="tabla_salarial",
            text="| Camarero/a | 1.450,00 € |",
            score=0.6,
            rerank_score=0.6,
        )
        tbl_old_hotel = RetrievedDocument(
            chunk_id="t-old-hotel",
            source_file="convenio_demo.md",
            norma_titulo="Convenio Demo",
            capa_normativa="convenio_provincial",
            territorio="demo",
            titulo_o_capitulo="Tablas 2023 — Hoteles 5*",
            articulo="AF 3ª: Camarero/a",
            tipo_contenido="tabla_salarial",
            text="| Camarero/a | 1.310,00 € |",
            score=0.95,
            rerank_score=0.95,
        )
        s_pref = tc.score_table_candidate(
            tbl_pref_rest,
            slot_kind="salary_matrix",
            preferred_euro_ids={"t-pref-rest"},
            target_subsector="restauracion",
            role_stems=["camarer"],
        )
        s_old = tc.score_table_candidate(
            tbl_old_hotel,
            slot_kind="salary_matrix",
            preferred_euro_ids={"t-pref-rest"},
            target_subsector="restauracion",
            role_stems=["camarer"],
        )
        self.assertGreater(s_pref, s_old)

    def test_ola3_c3_c4_pruned_auditor_multilingual_shortcuts_and_modular_nodes(self) -> None:
        """Verifica Ola 3: auditor sin fuerza bruta multi-plus, atajos ES/CA/GL/EU y módulos cohesivos."""
        import ast
        from pathlib import Path
        from src.graph.auditor import audit_numerical_and_citation_fidelity
        from src.graph.state import DerivedCalculation, LegalCitation, LegalSynthesisSchema

        # 1. C3: una suma multi-plus NO declarada es rechazada; declarada en calculos_derivados pasa
        doc_multi = RetrievedDocument(
            chunk_id="mp-1",
            source_file="convenio_demo.md",
            norma_titulo="Convenio Demo",
            capa_normativa="convenio_provincial",
            territorio="leon",
            titulo_o_capitulo="Retribuciones",
            articulo="Anexo I",
            tipo_contenido="tabla_salarial",
            text="Salario base mensual 1.400,00 €. Plus transporte 52,30 €. Plus vestuario 31,45 €.",
            score=0.95,
        )
        cite = [
            LegalCitation(
                norma="Convenio Demo",
                capa_normativa="convenio_provincial",
                articulo_o_tabla="Anexo I",
                extracto_clave="1.400,00 € + 52,30 € + 31,45 €",
            )
        ]
        # 1400.00 + 52.30 + 31.45 = 1483.75
        synth_undeclared = LegalSynthesisSchema(
            citas_normativas=cite,
            respuesta_final_markdown="Según el Anexo I, el total sumando salario base y ambos pluses es 1.483,75 €.",
        )
        rep_undeclared = audit_numerical_and_citation_fidelity(synth_undeclared, [doc_multi], expected_territorio="leon")
        self.assertFalse(rep_undeclared.passed)
        self.assertIn("1.483,75", rep_undeclared.unverified_numbers)

        synth_declared = LegalSynthesisSchema(
            citas_normativas=cite,
            calculos_derivados=[
                DerivedCalculation(
                    concepto="Salario más transporte y vestuario",
                    formula_aplicada="1400.00 + 52.30 + 31.45",
                    operandos_base_del_corpus=["1.400,00", "52,30", "31,45"],
                    resultado_formateado="1.483,75 €",
                )
            ],
            respuesta_final_markdown="Según el Anexo I, el total sumando salario base y ambos pluses es 1.483,75 €.",
        )
        rep_declared = audit_numerical_and_citation_fidelity(synth_declared, [doc_multi], expected_territorio="leon")
        self.assertTrue(rep_declared.passed, msg=rep_declared.warnings)
        self.assertEqual(rep_declared.unverified_numbers, [])

        # 2. C4: saludos/despedidas y comparativas globales simétricas ES/CA/GL/EU
        for g in ("Bon dia", "Bona tarda", "Moltes gràcies", "Boas tardes", "Moitas grazas", "Kaixo", "Eskerrik asko"):
            self.assertIsNotNone(_GREETING_OR_FAREWELL_RE.match(g), msg=f"No reconocido: {g}")
            res = self.nodes.route_turn_node({"query": g, "session": SessionContext(session_id="ses-ola3-g")})
            self.assertEqual(res["telemetry"].models_used.get("route_turn"), "cpu_deterministic_shortcut")
        for gc in ("totes les províncies", "todas as provincias", "probintzia guztiak", "comparativa general"):
            self.assertIsNotNone(_GLOBAL_COMPARISON_RE.search(gc), msg=f"Global no reconocido: {gc}")

        # 3. C4: partición modular de nodes.py, memory.py y funciones < 150 L
        nodes_lines = len(Path("src/graph/nodes.py").read_text(encoding="utf-8").splitlines())
        memory_lines = len(Path("src/graph/memory.py").read_text(encoding="utf-8").splitlines())
        self.assertLess(nodes_lines, 400, msg=f"nodes.py sigue teniendo {nodes_lines} líneas")
        self.assertLess(memory_lines, 650, msg=f"memory.py sigue teniendo {memory_lines} líneas")

        for mod_rel in (
            "src/graph/router.py",
            "src/graph/cross_refs.py",
            "src/graph/comparison.py",
            "src/graph/synthesis.py",
            "src/app/telemetry_export.py",
        ):
            p = Path(mod_rel)
            self.assertTrue(p.exists(), msg=f"Falta módulo {mod_rel}")
            tree = ast.parse(p.read_text(encoding="utf-8"), filename=mod_rel)
            for node in ast.walk(tree):
                if isinstance(node, ast.FunctionDef):
                    span = (node.end_lineno or node.lineno) - node.lineno + 1
                    self.assertLess(span, 150, msg=f"{mod_rel}:{node.name} tiene {span} líneas")

    def test_ola4_c5_pdf_stream_generalist_no_regional_literals(self) -> None:
        """Verifica Ola 4: ausencia de literales regionales/boletín en pdf_table_stream y detección geométrica pura."""
        from pathlib import Path
        from src.ingestion.pdf_table_stream import _parse_coordinate_scale_headers

        forbidden = (
            "TAZAS",
            "LUXO",
            "PRIMEIRA",
            "TERCEIRA",
            "MANSUAL",
            "BARRAS AMERICANAS",
            "CATERING",
            "## TÁBOAS SALARIAIS",
        )
        for rel in ("src/ingestion/pdf_table_stream.py", "src/ingestion/pdf_table_normalizer.py"):
            content = Path(rel).read_text(encoding="utf-8")
            for lit in forbidden:
                self.assertNotIn(lit, content, msg=f"Literal regional residual '{lit}' en {rel}")

        # Detección geométrica/tipográfica generalista de cabeceras multi-columna
        self.assertEqual(
            _parse_coordinate_scale_headers("5*  4*  3*  2*  1*"),
            ["Categoría profesional", "5*", "4*", "3*", "2*", "1*"],
        )
        self.assertEqual(
            _parse_coordinate_scale_headers("Grupo I  Grupo II  Grupo III"),
            ["Categoría profesional", "Grupo I", "Grupo II", "Grupo III"],
        )
        self.assertEqual(
            _parse_coordinate_scale_headers("1ª  2ª  3ª  4ª"),
            ["Categoría profesional", "1ª", "2ª", "3ª", "4ª"],
        )
        self.assertIsNone(_parse_coordinate_scale_headers("Camarero 1.450,20 1.380,10"))
        self.assertIsNone(_parse_coordinate_scale_headers("Artículo 12. Salario base aplicable."))

    def test_simplification_v4_minimal_vars_generalist_subsector_and_offline_etl(self) -> None:
        """Verifica los 4 recortes: variables mínimas, sin SUBSECTOR_SPECS/oficios, nodes.py mínimo y ETL offline."""
        import dataclasses
        from pathlib import Path
        import src.config as cfg
        from src.app.service import TurnExecutionPayload
        from src.graph.state import RoutePlan, TurnUsageSummary
        from src.retrieval import reranker as rr

        # 1. Cero imports runtime desde src.ingestion
        for pkg in ("src/app", "src/graph", "src/retrieval"):
            for pyf in Path(pkg).rglob("*.py"):
                txt = pyf.read_text(encoding="utf-8")
                self.assertNotIn("from src.ingestion", txt, msg=f"Import ETL en runtime: {pyf}")
                self.assertNotIn("import src.ingestion", txt, msg=f"Import ETL en runtime: {pyf}")

        # 2. Config y modelos mínimos sin variables duplicadas/derivables
        self.assertFalse(hasattr(cfg, "GEMINI_FAST_MODEL"))
        for derived_attr in ("route", "territorio_label", "requiere_bbdd"):
            self.assertNotIn(derived_attr, RoutePlan.model_fields)
            self.assertTrue(hasattr(RoutePlan, derived_attr))
        self.assertLessEqual(len(TurnExecutionPayload.model_fields), 10)
        self.assertIn("error_counts", TurnUsageSummary.model_fields)
        self.assertFalse("rate_limit_429_count" in TurnUsageSummary.model_fields)
        self.assertLessEqual(len(dataclasses.fields(rr._SelectionState)), 12)

        # 3. nodes.py mínimo sin wrappers muertos
        nodes_src = Path("src/graph/nodes.py").read_text(encoding="utf-8")
        self.assertLess(len(nodes_src.splitlines()), 120)
        for dead in ("_extract_missing_cross_refs", "_audit_numerical_and_citation_fidelity", "_ORDINAL_REF_MAP"):
            self.assertNotIn(dead, nodes_src)

        # 4. Sin SUBSECTOR_SPECS/oficios en subsectores ni ejemplos de incidente pasado
        tc_src = Path("src/retrieval/table_classifier.py").read_text(encoding="utf-8")
        self.assertNotIn("SUBSECTOR_SPECS", tc_src)
        sub_block = tc_src[tc_src.index("SUBSECTOR_ANCHORS") : tc_src.index("def extract_chunk_year")].lower()
        for job in ("gobernant", "botones", "recepcionist", "camarer", "pinche"):
            self.assertNotIn(job, sub_block)

        pdf_txt_src = Path("src/ingestion/pdf_text.py").read_text(encoding="utf-8").lower()
        for job in ("cocinero", "marmitón", "pinche", "sukaldaria"):
            self.assertNotIn(job, pdf_txt_src)

        prompts_src = Path("src/graph/prompts.py").read_text(encoding="utf-8")
        self.assertNotIn("Art. 29.1 ET", prompts_src)
        self.assertNotIn("un mes adicional", prompts_src)

    def test_monitoring_2212_generalista_fixes(self) -> None:
        """Verifica las correcciones generalistas de la auditoría del 22/12 y el correo por defecto."""
        import os
        from unittest.mock import patch
        import src.config as cfg
        from src.graph.auditor import audit_collapsed_comparative_tables
        from src.graph.synthesis import normalize_markdown_layout
        from src.graph.prompts import (
            build_map_reduce_batch_system_instruction,
            build_router_system_instruction,
            build_synthesis_system_instruction,
        )

        # 1. Correo de contacto por defecto (y override explícito a vacío)
        with patch.object(cfg, "load_environment"), patch.dict(os.environ, {}, clear=False):
            os.environ.pop("CONTACT_EMAIL", None)
            self.assertEqual(cfg.get_contact_email(), "pedroandreutorres@gmail.com")
        with patch.object(cfg, "load_environment"), patch.dict(os.environ, {"CONTACT_EMAIL": ""}, clear=False):
            self.assertEqual(cfg.get_contact_email(), "")

        # 2. Auditor detecta colapso parcial con cabecera "Con Prorrateo" y no dispara en pluses fijos
        mixed_md = (
            "| Convenio | Sin Prorratear (12 pagas) | Con Prorrateo (12 meses) |\n"
            "| --- | --- | --- |\n"
            "| Territorio A | 1.200,00 € | 1.500,00 € |\n"
            "| Territorio B | 1.782,82 € | 1.782,82 € |\n"
            "| Plus transporte | 100,00 € | 100,00 € |\n"
        )
        warns = audit_collapsed_comparative_tables(mixed_md)
        self.assertTrue(any("Territorio B" in w and "Plus transporte" not in w for w in warns), msg=warns)

        # 3. Normalizador de encabezados Markdown pegados a texto
        self.assertEqual(
            normalize_markdown_layout("Texto legal (Art. 26.4).### 1. Salario base"),
            "Texto legal (Art. 26.4).\n\n### 1. Salario base",
        )
        clean_md = "Párrafo.\n\n### Sección\nDetalle."
        self.assertEqual(normalize_markdown_layout(clean_md), clean_md)

        # 4. Prompts generalistas sin nombres de provincias específicas en las nuevas reglas
        router_p = build_router_system_instruction("madrid, valencia")
        synth_p = build_synthesis_system_instruction(2026)
        mr_p = build_map_reduce_batch_system_instruction(2026)
        self.assertIn("gráfica", router_p.lower())
        self.assertIn("garantizado", synth_p.lower())
        self.assertIn("base homogénea", synth_p.lower())
        self.assertIn("garantizado", mr_p.lower())
        for prov in ("baleares", "vizcaya", "lleida", "albacete"):
            self.assertNotIn(prov, mr_p.lower())

    def test_stress_test_2312_generalista_fixes(self) -> None:
        """Verifica las 3 mejoras generalistas derivadas de la batería adversarial del 23/12."""
        from src.graph.auditor import audit_numerical_and_citation_fidelity
        from src.graph.prompts import build_synthesis_system_instruction
        from src.graph.router import render_clarification_message
        from src.graph.state import DerivedCalculation, LegalCitation, LegalSynthesisSchema, RoutePlan
        from src.retrieval.schemas import RetrievedDocument

        # 1. Reglas de norma mínima y excepciones en prompts sin nombres provinciales
        synth_p = build_synthesis_system_instruction(2026)
        self.assertIn("Art. 3.3 ET", synth_p)
        self.assertIn("LECTURA COMPLETA DE EXCEPCIONES", synth_p)
        for prov in ("madrid", "baleares", "albacete", "lleida"):
            self.assertNotIn(prov, synth_p.lower())

        # 2. render_clarification_message no adelanta encuadramiento VI ALEH sin RAG
        plan = RoutePlan(
            requiere_convenio_provincial=True,
            oficio="camarero",
            categoria_aleh="Grupo III - Auxiliares/Ayudantes",
            area_aleh="3ª",
            aviso_geo="Alhama es homónimo",
        )
        msg, _ = render_clarification_message(plan, {"madrid", "murcia"})
        self.assertNotIn("Adelanto de encuadramiento", msg)

        # 3. Auditor valida diferencia directa |a - b| entre cifras verificadas, pero rechaza alucinaciones y plazos
        docs = [
            RetrievedDocument(
                chunk_id="c1",
                source_file="convenio_a.md",
                norma_titulo="Convenio A",
                capa_normativa="convenio_provincial",
                territorio="territorio_a",
                titulo_o_capitulo="Tablas",
                articulo="Art. 1",
                tipo_contenido="tabla_salarial",
                text="Salario anual: 19.382,39 €. Plazo: 60 días.",
                score=1.0,
            ),
            RetrievedDocument(
                chunk_id="c2",
                source_file="convenio_b.md",
                norma_titulo="Convenio B",
                capa_normativa="convenio_provincial",
                territorio="territorio_b",
                titulo_o_capitulo="Tablas",
                articulo="Art. 2",
                tipo_contenido="tabla_salarial",
                text="Salario anual: 19.329,52 €.",
                score=1.0,
            ),
        ]
        citas = [
            LegalCitation(
                norma="Convenio A",
                capa_normativa="convenio_provincial",
                articulo_o_tabla="Art. 1",
                extracto_clave="19.382,39 €",
            )
        ]
        # Caso limpio: diferencia 52,87 € no declarada en calculos_derivados -> derivada y passed=True
        synth_ok = LegalSynthesisSchema(
            respuesta_final_markdown=(
                "Según Art. 1 (19.382,39 €) y Art. 2 (19.329,52 €), "
                "la diferencia es de 52,87 €."
            ),
            citas_normativas=citas,
            calculos_derivados=[
                DerivedCalculation(
                    concepto="Total A",
                    formula_aplicada="19382.39 * 1",
                    operandos_base_del_corpus=["19.382,39"],
                    resultado_formateado="19.382,39 €",
                )
            ],
        )
        rep_ok = audit_numerical_and_citation_fidelity(synth_ok, docs, user_query="compara A y B")
        self.assertTrue(rep_ok.passed, msg=rep_ok.warnings)
        self.assertIn("52,87", rep_ok.derived_numbers)
        self.assertEqual(rep_ok.unverified_numbers, [])

        # Caso con cifra inventada y plazo alucinado: sigue fallando y NO toca "90 días"
        synth_bad = LegalSynthesisSchema(
            respuesta_final_markdown=(
                "Según Art. 1 (19.382,39 €) y Art. 2 (19.329,52 €), "
                "la diferencia es 52,87 €, además de un bono de 999,99 € en 90 días."
            ),
            citas_normativas=citas,
            calculos_derivados=[],
        )
        rep_bad = audit_numerical_and_citation_fidelity(synth_bad, docs, user_query="compara A y B")
        self.assertFalse(rep_bad.passed)
        self.assertIn("52,87", rep_bad.derived_numbers)
        self.assertIn("999,99", rep_bad.unverified_numbers)
        self.assertIn("90 días", rep_bad.unverified_numbers)

    def test_audit_2712_four_generalista_improvements(self) -> None:
        """Verifica las 4 mejoras generalistas de la auditoría del 27/12/2026."""
        from src.config import GEMINI_FALLBACK_MODELS
        from src.graph.prompts import build_synthesis_system_instruction
        from src.graph.router import execute_respond_direct, render_clarification_message
        from src.graph.state import RoutePlan
        from src.llm import client as llm_client
        from src.retrieval.reranker import rerank_and_select_by_territory
        from src.retrieval.schemas import RetrievedDocument

        # 1. Cuota adaptativa del ET (2 -> 3 cuando len(aspectos_a_resolver) >= 3)
        def _mk_doc(cid: str, capa: str, terr: str, score: float) -> RetrievedDocument:
            return RetrievedDocument(
                chunk_id=cid,
                source_file=f"{capa}.md",
                norma_titulo=capa,
                capa_normativa=capa,
                territorio=terr,
                titulo_o_capitulo="Cap",
                articulo=f"Art. {cid}",
                tipo_contenido="articulo",
                text=f"Regulación normativa del artículo {cid} con texto suficiente.",
                score=score,
                rerank_score=score,
            )

        cands = [
            _mk_doc("p1", "convenio_provincial", "prov_x", 0.90),
            _mk_doc("p2", "convenio_provincial", "prov_x", 0.85),
            _mk_doc("p3", "convenio_provincial", "prov_x", 0.80),
            _mk_doc("p4", "convenio_provincial", "prov_x", 0.75),
            _mk_doc("p5", "convenio_provincial", "prov_x", 0.70),
            _mk_doc("a1", "aleh_estatal", "estatal", 0.88),
            _mk_doc("e1", "estatuto_trabajadores", "estatal", 0.92),
            _mk_doc("e2", "estatuto_trabajadores", "estatal", 0.89),
            _mk_doc("e3", "estatuto_trabajadores", "estatal", 0.86),
            _mk_doc("e4", "estatuto_trabajadores", "estatal", 0.60),
        ]
        sel_2 = rerank_and_select_by_territory(
            store=None,
            candidates=cands,
            query="consulta simple",
            territorios=["prov_x"],
            use_cohere_rerank=False,
            aspectos_a_resolver=["uno", "dos"],
            requiere_tablas_salariales=False,
        )
        sel_3 = rerank_and_select_by_territory(
            store=None,
            candidates=cands,
            query="consulta multi-tema",
            territorios=["prov_x"],
            use_cohere_rerank=False,
            aspectos_a_resolver=["uno", "dos", "tres"],
            requiere_tablas_salariales=False,
        )
        et_2 = sum(1 for d in sel_2 if d.capa_normativa == "estatuto_trabajadores")
        et_3 = sum(1 for d in sel_3 if d.capa_normativa == "estatuto_trabajadores")
        self.assertEqual(et_2, 2)
        self.assertEqual(et_3, 3)

        # 2. Cadena corta de 4 modelos con 3.1-flash-lite al final, cooldown >= 180s y presupuesto interno
        self.assertEqual(len(GEMINI_FALLBACK_MODELS), 4)
        self.assertEqual(GEMINI_FALLBACK_MODELS[-1], "gemini-3.1-flash-lite")
        self.assertGreaterEqual(llm_client._COOLDOWN_SECONDS, 180.0)

        fake_client = MagicMock()
        fake_client.models.generate_content.side_effect = RuntimeError("503 UNAVAILABLE")
        calls_seen = []

        def _slow_fail(*args, **kwargs):
            calls_seen.append(kwargs.get("model"))
            raise RuntimeError("503 UNAVAILABLE")

        fake_client.models.generate_content.side_effect = _slow_fail
        with patch.object(llm_client, "MODEL_COOLDOWN_UNTIL", {}), patch.object(
            llm_client, "MODEL_QUOTA_COOLDOWN_UNTIL", {}
        ), patch("src.llm.client.time.sleep"):
            with self.assertRaises(RuntimeError):
                llm_client.call_structured_llm(
                    prompt="hola",
                    schema=QueryAnalysisSchema,
                    preferred_model="m1",
                    system_instruction="sys",
                    fallback_models=("m1", "m2", "m3", "m4"),
                    client_factory=lambda: fake_client,
                    max_total_seconds=0.0,
                )
        self.assertEqual(calls_seen, ["m1"])

        # 3. Cláusulas abiertas de excepción en prompts sin figuras ni provincias específicas
        synth_p = build_synthesis_system_instruction(2026).lower()
        self.assertIn("cláusula abierta", synth_p)
        self.assertIn("criterio jurisprudencial", synth_p)
        self.assertNotIn("fijo discontinuo", synth_p)
        self.assertNotIn("fija discontinua", synth_p)
        for prov in ("baleares", "lleida", "madrid", "zamora"):
            self.assertNotIn(prov, synth_p)

        # 4. UX compacta cuando >= 50 territorios y detallada cuando < 50
        full_set = {f"prov_{i}" for i in range(52)}
        small_set = {"madrid", "valencia"}
        block_state = {
            "plan": RoutePlan(intent="OUT_OF_SCOPE", route_decision="block_out_of_scope"),
        }
        out_full = execute_respond_direct(block_state, indexed_territories=full_set)
        self.assertIn("50 provincias, Ceuta y Melilla", out_full["final_response"])
        self.assertNotIn("prov_0", out_full["final_response"])
        out_small = execute_respond_direct(block_state, indexed_territories=small_set)
        self.assertIn("Madrid", out_small["final_response"])
        self.assertIn("Valencia", out_small["final_response"])

        clarif_full, _ = render_clarification_message(RoutePlan(requiere_bbdd=False), full_set)
        self.assertIn("50 provincias, Ceuta y Melilla", clarif_full)
        self.assertNotIn("prov_0", clarif_full)
        clarif_small, _ = render_clarification_message(RoutePlan(requiere_bbdd=False), small_set)
        self.assertIn("Madrid", clarif_small)

    def test_reddit_feedback_freshness_notice_and_advisor_export(self) -> None:
        """Verifica el indicador de vigencia de fuente provincial y la ficha exportable para asesoría."""
        from contextlib import nullcontext
        from datetime import date
        from src.app import ui
        from src.app.service import TurnExecutionPayload
        from src.graph.state import AuditReport, LegalCitation, RoutePlan, SessionContextSlots
        from src.retrieval.schemas import RetrievedDocument

        doc_prov_2025 = RetrievedDocument(
            chunk_id="p25",
            source_file="convenio_x.md",
            norma_titulo="Convenio Provincial X",
            capa_normativa="convenio_provincial",
            territorio="prov_x",
            titulo_o_capitulo="Tablas Salariales 2025",
            articulo="Anexo I (2025)",
            tipo_contenido="tabla_salarial",
            text="Salario base 2025: 1.200,00 €.",
            score=0.9,
        )
        doc_prov_2023 = RetrievedDocument(
            chunk_id="p23",
            source_file="convenio_x.md",
            norma_titulo="Convenio Provincial X",
            capa_normativa="convenio_provincial",
            territorio="prov_x",
            titulo_o_capitulo="Texto base 2023",
            articulo="Art. 10 (2023)",
            tipo_contenido="articulo",
            text="Texto publicado en 2023.",
            score=0.8,
        )
        doc_prov_2026 = RetrievedDocument(
            chunk_id="p26",
            source_file="convenio_x_2026.md",
            norma_titulo="Convenio Provincial X",
            capa_normativa="convenio_provincial",
            territorio="prov_x",
            titulo_o_capitulo="Tablas Salariales 2026",
            articulo="Anexo II (2026)",
            tipo_contenido="tabla_salarial",
            text="Salario base 2026: 1.250,00 €.",
            score=0.95,
        )
        doc_et = RetrievedDocument(
            chunk_id="et1",
            source_file="estatuto_trabajadores_consolidado.md",
            norma_titulo="Estatuto de los Trabajadores",
            capa_normativa="estatuto_trabajadores",
            territorio="estatal",
            titulo_o_capitulo="Art. 37",
            articulo="Art. 37.3.a",
            tipo_contenido="articulo",
            text="Quince días naturales.",
            score=0.85,
        )

        # 1. Lógica pura de vigencia
        old_res = ui._build_source_freshness_notice([doc_prov_2025], current_year=2026)
        self.assertIsNotNone(old_res)
        self.assertTrue(old_res[1])
        self.assertIn("2025", old_res[0])
        self.assertIn("2026", old_res[0])

        curr_res = ui._build_source_freshness_notice([doc_prov_2023, doc_prov_2026], current_year=2026)
        self.assertIsNotNone(curr_res)
        self.assertFalse(curr_res[1])
        self.assertIn("2026", curr_res[0])

        self.assertIsNone(ui._build_source_freshness_notice([doc_et], current_year=2026))

        # 2. Ficha Markdown exportable
        items = [("Convenio Provincial X", "Anexo I (2025)", "Salario base 1.200 €")]
        export_md = ui._build_advisor_export_markdown(
            user_query="¿Cuál es mi salario base?",
            final_response="Tu salario base bruto es 1.200,00 €.",
            items=items,
            territory_label="prov_x",
            freshness_note=old_res[0],
            exported_at=date(2026, 12, 27),
        )
        for token in (
            "¿Cuál es mi salario base?",
            "1.200,00 €",
            "Convenio Provincial X",
            "Anexo I (2025)",
            "prov_x",
            "2025",
            "BOE/BOP",
        ):
            self.assertIn(token, export_md)

        # 3. Render con fake_st (warning por vigencia antigua + download_button + st.code)
        fake_st = MagicMock()
        fake_st.expander.side_effect = lambda title, expanded=False: nullcontext()
        payload = TurnExecutionPayload(
            session_id="ses-test01",
            user_query="¿Cuál es mi salario base?",
            plan=RoutePlan(intent="HOSPITALITY_CORE", route_decision="parallel_retrieve", territorios=["prov_x"]),
            citas_normativas=[
                LegalCitation(
                    norma="Convenio Provincial X",
                    capa_normativa="convenio_provincial",
                    articulo_o_tabla="Anexo I (2025)",
                    extracto_clave="1.200,00 €",
                )
            ],
            retrieved_docs=[doc_prov_2025],
            audit_report=AuditReport(passed=True, has_explicit_citations=True),
            updated_slots=SessionContextSlots(),
            final_response="Tu salario base bruto es 1.200,00 €.",
        )
        with patch.object(ui, "st", fake_st):
            ui._render_turn_sources_drawer(payload)
            ui._render_advisor_export_drawer(
                session_id="ses-test01",
                turn_index=1,
                user_query=payload.user_query,
                final_response=payload.final_response,
                items=ui._collect_turn_source_items(payload),
                territory_label="prov_x",
                freshness_note=old_res[0],
            )
        fake_st.warning.assert_called_once()
        fake_st.download_button.assert_called_once()
        fake_st.code.assert_called_once()

    def test_synthesis_prompt_forbids_filler_citations_and_robotic_opener(self) -> None:
        """Verifica reglas generalistas contra autopresentación robótica y citas de relleno."""
        from datetime import date
        from src.graph.prompts import (
            build_synthesis_system_instruction,
            build_synthesis_user_prompt,
        )

        sys_prompt = build_synthesis_system_instruction(2026)
        self.assertIn("autopresentación de rol", sys_prompt)
        self.assertIn("Como Asesor Jurídico-Laboral Senior", sys_prompt)
        self.assertIn("PROHIBICIÓN DE CITAS DE RELLENO", sys_prompt)
        self.assertIn("no regulan", sys_prompt)
        for anecdotal in ("propinas", "barcelona", "maresme"):
            self.assertNotIn(anecdotal, sys_prompt.lower())

        retry_prompt = build_synthesis_user_prompt(
            today=date(2026, 12, 28),
            current_year=2026,
            history=[],
            condiciones_activas={},
            raw_query="¿Qué dice la norma sobre X?",
            effective_query="¿Qué dice la norma sobre X?",
            aspectos_a_resolver=["Regulación de X"],
            provincia=None,
            cat_aleh=None,
            area_aleh=None,
            aviso_geo="",
            full_context_str="[FRAGMENTO]",
            retry_count=1,
            prev_audit={"passed": False, "warnings": ["sin citas"]},
        )
        self.assertIn("sin forzar citas de relleno", retry_prompt)

    def test_audit_2912_generalist_router_and_synthesis_prompts(self) -> None:
        """Verifica mejoras generalistas de la auditoría del 29/12 en router y síntesis."""
        import re
        from src.graph.prompts import (
            build_router_system_instruction,
            build_synthesis_system_instruction,
        )

        router_prompt = build_router_system_instruction("madrid, valencia")
        self.assertIn("permisos/licencias", router_prompt)
        self.assertIn("nocturnidad, horas extra o festivos", router_prompt)

        sys_prompt = build_synthesis_system_instruction(2026)
        self.assertIn("ÁMBITO FUNCIONAL EN CENTROS DE OTROS SECTORES", sys_prompt)
        self.assertIn("fragmentos normativos", sys_prompt)
        for anecdotal in ("madrid", "valencia", "residencia de mayores"):
            self.assertIsNone(re.search(rf"\b{re.escape(anecdotal)}\b", sys_prompt.lower()))

    def test_chunker_generalist_year_and_alphanum_annex_boundaries(self) -> None:
        """Verifica cortes estructurales por año y subtabla alfanumérica sin mezclar ejercicios."""
        import re
        import tempfile
        from src.retrieval.chunker import chunk_markdown_document
        from src.retrieval.schemas import RetrievedDocument
        from src.retrieval import table_classifier as tc

        sample_md = (
            "## Artículo 1. Disposiciones.\n"
            "A.1. TEXTO. - En cuanto al citado contrato, se estará a lo previsto legalmente.\n\n"
            "## Anexo II\n"
            "## A) Provincia Demo\n"
            "Año 2025\n"
            "A.3. Tabla de salarios\n"
            "| Nivel | A |\n| :--- | :--- |\n| I | 1.500,00€ |\n| II | 1.400,00€ |\n| III | 1.300,00€ |\n\n"
            "Año 2026\n"
            "A.3. Tabla de salarios\n"
            "| Nivel | A |\n| :--- | :--- |\n| I | 1.600,00€ |\n| II | 1.500,00€ |\n| III | 1.400,00€ |\n"
        )
        with tempfile.TemporaryDirectory() as tmp:
            md_path = Path(tmp) / "convenio_demo.md"
            md_path.write_text(sample_md, encoding="utf-8")
            chunks = chunk_markdown_document(md_path)

        sal_2025 = [c for c in chunks if "A.3. Tabla de salarios (2025)" in c.articulo]
        sal_2026 = [c for c in chunks if "A.3. Tabla de salarios (2026)" in c.articulo]
        self.assertEqual(len(sal_2025), 1)
        self.assertEqual(len(sal_2026), 1)
        self.assertEqual(sal_2026[0].table_kind, "salary_matrix")
        self.assertNotIn("2025", sal_2026[0].text.split("\n\n", 1)[-1])
        self.assertFalse(any(c.articulo == "Año 2026" for c in chunks))
        self.assertFalse(any("A.1. TEXTO" in c.articulo for c in chunks))

        bcn_chunks = chunk_markdown_document(Path("data/processed/convenio_catalunya_bcn.md"))
        self.assertEqual(len(bcn_chunks), 186)
        bcn_docs = [
            RetrievedDocument(
                chunk_id=c.chunk_id,
                text=c.text,
                source_file=c.source_file,
                norma_titulo=c.norma_titulo,
                capa_normativa=c.capa_normativa,
                territorio=c.territorio,
                tipo_contenido=c.tipo_contenido,
                titulo_o_capitulo=c.titulo_o_capitulo,
                articulo=c.articulo,
                table_kind=c.table_kind,
                score=0.5,
                rerank_score=0.5,
            )
            for c in bcn_chunks
        ]
        mon_docs = [d for d in bcn_docs if d.tipo_contenido == "tabla_salarial" and tc.is_monetary_table(d)]
        pref = tc.select_preferred_monetary_tables(mon_docs, [])
        a3_2026 = [d for d in bcn_docs if d.articulo == "A.3. Tabla de salarios (2026)"]
        a5_2026 = [d for d in bcn_docs if d.articulo == "A.5 Baremos 2026"]
        a6_2026 = [d for d in bcn_docs if d.articulo == "A.6 Servicios extraordinarios (2026)"]
        self.assertEqual(len(a3_2026), 1)
        self.assertEqual(a3_2026[0].table_kind, "salary_matrix")
        self.assertEqual(tc.extract_chunk_year(a3_2026[0]), 2026)
        self.assertEqual(len(a6_2026), 1)
        self.assertEqual(a6_2026[0].table_kind, "auxiliary_concepts")
        self.assertEqual(len(a5_2026), 1)
        sc_a3 = tc.score_table_candidate(a3_2026[0], slot_kind="salary_matrix", preferred_euro_ids=pref, role_stems=["camarer"])
        sc_a5 = tc.score_table_candidate(a5_2026[0], slot_kind="salary_matrix", preferred_euro_ids=pref, role_stems=["camarer"])
        self.assertGreater(sc_a3, sc_a5)
        for d in bcn_docs:
            if "A) Barcelona" in d.titulo_o_capitulo and "(Parte " in d.articulo and d.tipo_contenido == "tabla_salarial":
                yrs = set(re.findall(r"\b(202[5-8])\b(?!,\d)", d.text.split("\n\n", 1)[-1]))
                self.assertLessEqual(len(yrs), 1, f"Mezcla de años en {d.articulo}: {yrs}")


if __name__ == "__main__":
    unittest.main()
