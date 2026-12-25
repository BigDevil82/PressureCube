import unittest
from enum import Enum
from types import SimpleNamespace
from unittest.mock import patch

from jsonschema import ValidationError
from streamlit.testing.v1 import AppTest

from src.app.design_chat import prepare_draft, request_intent, section_catalog
from src.app.parameter_editor import calculation_patch, model_patch, model_rows
from src.app.parametric_helpers import default_ui_state
from src.structure.section_assignment import BEAM_SECTION_TYPES
from src.structure.section_library import SectionLibrary, SectionType


class DesignChatTest(unittest.TestCase):
    @patch("src.app.design_chat.requests.post")
    def test_ppo_aliases_are_routed_to_strategy_recommendation(self, post):
        import json

        for kind in ("强化学习优化", "RL", "PPO", "策略推荐"):
            with self.subTest(kind=kind):
                post.return_value.json.return_value = {
                    "choices": [
                        {
                            "finish_reason": "stop",
                            "message": {
                                "content": json.dumps(
                                    {
                                        "action": "job",
                                        "kind": kind,
                                        "options": {"max_steps": 5},
                                    }
                                )
                            },
                        }
                    ]
                }
                self.assertEqual(
                    request_intent([], {}, "test"),
                    {"action": "job", "kind": "recommend", "options": {"max_steps": 5}},
                )

    @patch("src.app.design_chat.requests.post")
    def test_invalid_intent_response_uses_plain_language(self, post):
        post.return_value.json.return_value = {
            "choices": [{"finish_reason": "stop", "message": {"content": ""}}]
        }
        with self.assertRaisesRegex(ValueError, "^没太理解您的意思，请换一种表述$"):
            request_intent([], {}, "test")
        self.assertEqual(post.call_count, 2)

    @patch("src.app.design_chat.requests.post")
    def test_retry_recovers_after_unknown_intent(self, post):
        post.return_value.json.side_effect = [
            {"choices": [{"finish_reason": "stop", "message": {"content": content}}]}
            for content in (
                '{"action":"unknown"}',
                '{"action":"job","kind":"ga","options":{}}',
            )
        ]
        self.assertEqual(request_intent([], {}, "test")["kind"], "ga")

    @patch("src.app.design_chat.api_key", return_value="test")
    @patch("src.app.design_chat.request_intent", return_value={"action": "unknown"})
    def test_welcome_features_and_unknown_command(self, _intent, _key):
        app = AppTest.from_file("app.py", default_timeout=30).run()
        self.assertTrue(
            any(
                "遗传算法（GA）" in c.value and "强化学习（PPO）" in c.value
                for c in app.caption
            )
        )
        app.chat_input[0].set_value("不清楚的指令").run()
        self.assertEqual(
            app.session_state["design_history"][-1]["content"],
            "没太理解您的意思，请换一种表述",
        )

    @patch("src.app.design_chat.api_key", return_value="test")
    @patch("src.app.design_chat.request_intent")
    def test_confirm_applies_table_edits_and_keeps_invalid_draft(self, intent, _key):
        app = AppTest.from_file("app.py", default_timeout=30).run()
        intent.return_value = {"action": "draft", "patch": {}}
        app.chat_input[0].set_value("用默认参数建模").run()
        app.text_input(key="edit_model_1_0").set_value("99")
        next(b for b in app.button if b.label == "生成模型").click().run()
        self.assertFalse(app.exception)
        self.assertIn("7.2 至 12.0", app.session_state["design_history"][-1]["content"])
        self.assertEqual(app.session_state["app_model_bundle"], {})
        self.assertEqual(app.text_input(key="edit_model_1_0").value, "99")

        app.text_input(key="edit_model_1_0").set_value("9.7")
        next(b for b in app.button if b.label == "生成模型").click().run()
        self.assertEqual(app.session_state["app_model_bundle"]["params"].length, 9.7)
        intent.return_value = {
            "action": "job",
            "kind": "static",
            "options": {"pressure_kpa": 30},
        }
        app.chat_input[0].set_value("做静力分析").run()
        self.assertFalse(app.exception)
        self.assertEqual(
            app.session_state["app_analysis_state"].result_settings["pressure_pa"],
            30000,
        )

    @patch("src.app.design_chat.api_key", return_value="test")
    @patch("src.app.design_chat.request_intent")
    def test_no_model_job_allows_editing_job_table_before_confirm(self, intent, _key):
        intent.return_value = {
            "action": "job",
            "kind": "static",
            "options": {"pressure_kpa": 30},
        }
        app = AppTest.from_file("app.py", default_timeout=30).run()
        app.chat_input[0].set_value("做静力分析").run()
        app.text_input(key="edit_job_1_0").set_value("25")
        next(b for b in app.button if b.label == "确认运行").click().run()
        self.assertFalse(app.exception)
        self.assertEqual(
            app.session_state["app_analysis_state"].result_settings["pressure_pa"],
            25000,
        )

    @patch("src.app.design_chat.api_key", return_value="test")
    @patch("src.app.design_chat.request_intent")
    def test_plain_fea_phrase_routes_to_analysis_tab_without_llm(self, intent, _key):
        app = AppTest.from_file("app.py", default_timeout=30).run()
        app.chat_input[0].set_value("用当前参数算一下有限元").run()
        self.assertFalse(app.exception)
        intent.assert_not_called()
        self.assertEqual(app.session_state["design_job"]["kind"], "static")
        self.assertEqual(
            app.session_state["workspace_tab_selection"], ("有限元模型", None)
        )

    def test_editable_tables_convert_cells_to_validated_parameters(self):
        library = SectionLibrary()
        draft = prepare_draft({}, default_ui_state(), library)
        edits = {0: "9.7", 5: "不添加", 6: "2，4", 9: "1"}
        patch = model_patch(draft, edits, section_catalog(library))
        revised = prepare_draft(patch, draft, library)
        self.assertEqual(model_rows(revised, section_catalog(library))[6]["值"], "2、4")
        self.assertEqual(
            (
                revised["L"],
                revised["add_brace"],
                revised["front_spans"],
                revised["frame_idx"],
            ),
            (9.7, False, [1, 3], 1),
        )
        job = {
            "kind": "static",
            "settings": {"pressure_kpa": 30, "load_case": "strength"},
        }
        edits = {0: "25", 1: "使用组合"}
        self.assertEqual(
            calculation_patch(job, edits),
            {"pressure_kpa": 25.0, "load_case": "service"},
        )
        with self.assertRaisesRegex(ValueError, "内压"):
            calculation_patch(job, {0: "不确定"})

    def test_catalog_accepts_section_types_from_a_different_import(self):
        library = SectionLibrary()
        imported_again = Enum("SectionType", {t.name: t.value for t in SectionType})
        self.assertNotEqual(imported_again.BOX, SectionType.BOX)
        expected = section_catalog(library)
        new_mapping = {
            kind: imported_again[section.name]
            for kind, section in BEAM_SECTION_TYPES.items()
        }
        with patch.dict(BEAM_SECTION_TYPES, new_mapping):
            self.assertEqual(section_catalog(library), expected)
            self.assertEqual(
                prepare_draft({}, default_ui_state(), library)["frame_idx"], 2
            )
        self.assertIs(
            library.get_section(imported_again.BOX, 0),
            library.get_section(SectionType.BOX, 0),
        )

    @patch("src.app.design_chat.api_key", return_value="test")
    @patch("src.app.design_chat.request_intent")
    def test_default_model_request_accepts_empty_patch_and_resets_from_current_model(
        self, intent, _key
    ):
        app = AppTest.from_file("app.py", default_timeout=30).run()
        intent.return_value = {"action": "draft", "patch": {}}
        app.chat_input[0].set_value("用默认参数建一个模型").run()
        self.assertFalse(app.exception)
        self.assertEqual(app.session_state["design_draft"]["L"], 8.9)

        intent.return_value = {"action": "draft", "patch": {"L": 10.0}}
        app.chat_input[0].set_value("长度改为10米").run()
        next(b for b in app.button if b.label == "生成模型").click().run()
        self.assertEqual(app.session_state["app_model_bundle"]["params"].length, 10.0)

        intent.return_value = {"action": "draft", "base": "defaults", "patch": {}}
        app.chat_input[0].set_value("用默认参数建一个模型").run()
        self.assertFalse(app.exception)
        self.assertEqual(app.session_state["design_draft"]["L"], 8.9)
        self.assertEqual(app.session_state["app_model_bundle"]["params"].length, 10.0)

    @patch("src.app.design_chat.api_key", return_value="test")
    @patch("src.app.design_chat.request_intent")
    def test_analysis_first_confirms_model_then_calculates(self, intent, _key):
        intent.return_value = {
            "action": "job",
            "kind": "static",
            "options": {"load_case": "service", "pressure_kpa": 30, "mesh_size": 0.5},
        }
        app = AppTest.from_file("app.py", default_timeout=30).run()
        app.chat_input[0].set_value("用使用组合做静力分析").run()
        self.assertFalse(app.exception)
        self.assertEqual(app.session_state["app_model_bundle"], {})
        self.assertEqual(app.session_state["design_job"]["initial_model"]["L"], 8.9)
        self.assertIn("右侧确认", app.session_state["design_history"][-1]["content"])
        next(b for b in app.button if b.label == "确认运行").click().run()
        self.assertFalse(app.exception)
        self.assertEqual(app.session_state["app_model_bundle"]["params"].length, 8.9)
        self.assertTrue(app.session_state["app_analysis_state"].analysis_done)
        self.assertTrue(any(metric.label == "最大位移" for metric in app.metric))

    def test_draft_rejects_unknown_fields_bad_span_and_invalid_geometry(self):
        base = default_ui_state()
        library = SectionLibrary()
        for values, error in [
            ({"pressure": 30}, ValidationError),
            ({"L": float("nan")}, ValueError),
            ({"front_spans": [99]}, ValueError),
            ({"frame_idx": 99}, ValueError),
            ({"W": 2, "beam_spacing": 1.5}, ValueError),
        ]:
            with self.subTest(values=values), self.assertRaises(error):
                prepare_draft(values, base, library)

    @patch("src.app.design_chat.api_key", return_value="test")
    @patch("src.app.design_chat.request_intent")
    def test_home_runs_jobs_and_renders_results_without_navigation(self, intent, _key):
        app = AppTest.from_file("app.py", default_timeout=40).run()

        def say(question, command=None):
            if command is not None:
                intent.return_value = command
            app.chat_input[0].set_value(question).run()
            self.assertFalse(app.exception)

        say("建模", {"action": "draft", "patch": {"L": 8.0}})
        self.assertFalse(app.session_state["app_model_bundle"])
        say("试图自动确认", {"action": "confirm"})
        self.assertFalse(app.session_state["app_model_bundle"])
        say("确认生成")
        self.assertEqual(app.session_state["app_model_bundle"]["params"].length, 8.0)

        say(
            "做使用组合静力",
            {
                "action": "job",
                "kind": "static",
                "options": {"load_case": "service", "pressure_kpa": 25},
            },
        )
        self.assertEqual(
            app.session_state["app_analysis_state"].result_settings["pressure_pa"],
            25000,
        )
        self.assertTrue(any(m.label == "最大位移" for m in app.metric))
        say(
            "看板应力",
            {
                "action": "view",
                "target": "分析",
                "chart": "plate_stress",
                "component": "von_mises",
            },
        )
        self.assertEqual(app.radio(key="workspace_chart").value, "plate_stress")

        say(
            "算前两阶模态",
            {"action": "job", "kind": "modal", "options": {"num_modes": 2}},
        )
        self.assertEqual(
            len(app.session_state["app_analysis_state"].modal_results.frequencies_hz), 2
        )
        say("看第二阶", {"action": "view", "target": "分析", "mode": 2})
        self.assertEqual(app.selectbox(key="workspace_mode").value, 2)

        ga = {
            "n_evaluations": 8,
            "time_seconds": 0.1,
            "initial_mass": 1000,
            "optimal_mass": 900,
            "mass_reduction_pct": 10,
            "u_sigma": 0.8,
            "u_delta": 0.9,
            "is_feasible": True,
            "pressure_pa": 25000,
            "topology": {
                "main_beam_spacing": 0.95,
                "support_beam_max_spacing": 0.75,
                "add_support_beam": True,
            },
            "sections": {
                "FRAME-SG1": 2,
                "MAIN-SG1": 8,
                "SECONDARY-SG1": 7,
                "BRACE-SG1": 14,
            },
        }
        with patch("src.app.design_jobs.run_ungrouped_ga", return_value=ga) as run:
            say(
                "用代理模型优化两轮",
                {"action": "job", "kind": "ga", "options": {"generations": 2}},
            )
            if "running_design_job" in app.session_state:
                app.session_state["running_design_job"]["future"].result(timeout=5)
                app.run()
            self.assertFalse(app.exception)
            self.assertEqual(run.call_args.kwargs["generations"], 2)
        self.assertEqual(
            app.session_state["workspace_tab_selection"], ("参数化模型", "ga")
        )
        self.assertEqual(
            app.session_state["last_optimization_result"]["optimal_mass"], 900
        )
        self.assertEqual(app.number_input(key="opt_generations").value, 2)
        self.assertTrue(
            any(m.label == "优化后质量" and m.value == "900 kg" for m in app.metric)
        )
        self.assertTrue(app.session_state["app_analysis_state"].analysis_done)

    @patch("src.app.design_chat.api_key", return_value="test")
    @patch("src.app.design_chat.request_intent")
    def test_chat_draft_confirmation_and_page_handoff(self, intent, _key):
        app = AppTest.from_file("app.py", default_timeout=30).run()
        self.assertFalse(app.exception)
        intent.return_value = {
            "action": "draft",
            "patch": {"L": 9.6, "W": 3.8, "front_spans": [2, 4]},
        }
        app.chat_input[0].set_value("建一个9.6米的舱").run()
        self.assertFalse(app.exception)
        self.assertEqual(app.session_state["app_model_bundle"], {})
        next(b for b in app.button if b.label == "生成模型").click().run()
        self.assertFalse(app.exception)
        bundle = app.session_state["app_model_bundle"]
        self.assertEqual(bundle["params"].window.front_spans, [1, 3])
        self.assertEqual(bundle["params"].width, 3.8)

        intent.return_value = {
            "action": "lookup",
            "scope": "model",
            "kind": "node",
            "id": 0,
        }
        app.chat_input[0].set_value("节点0在哪").run()
        self.assertIn(
            "原始模型 · 节点 0", app.session_state["design_history"][-1]["content"]
        )
        self.assertGreater(intent.call_args.args[1]["model"]["mass_kg"], 0)

        app.run()
        self.assertFalse(app.exception)
        self.assertEqual(
            app.session_state["app_model_bundle"]["signature"], bundle["signature"]
        )
        self.assertEqual(app.slider(key="L").value, 9.6)
        self.assertEqual(app.multiselect(key="front_spans").value, [1, 3])
        self.assertFalse(app.exception)
        self.assertEqual(app.session_state["app_model_bundle"]["params"].length, 9.6)
        next(b for b in app.button if "运行分析" in b.label).click().run()
        self.assertFalse(app.exception)
        self.assertTrue(app.session_state["app_analysis_state"].analysis_done)

        app.run()
        self.assertFalse(app.exception)
        bundle = app.session_state["app_model_bundle"]
        old_model = bundle["model"]
        old_analysis = app.session_state["app_analysis_state"]
        bundle["section_library"] = SimpleNamespace(
            file_path=bundle["section_library"].file_path
        )
        app.run()
        self.assertFalse(app.exception)
        self.assertIsInstance(bundle["section_library"], SectionLibrary)
        self.assertIs(old_model.section_lib, bundle["section_library"])
        self.assertIs(app.session_state["app_analysis_state"], old_analysis)
        self.assertFalse(app.exception)
        self.assertTrue(any(m.label == "最大位移" for m in app.metric))

        intent.return_value = {"action": "draft", "patch": {"L": 10.0}}
        app.chat_input[0].set_value("长度改为10米").run()
        next(b for b in app.button if b.label == "生成模型").click().run()
        self.assertFalse(app.exception)
        self.assertFalse(app.session_state["app_analysis_state"].analysis_done)

    @patch("src.app.design_chat.api_key", return_value="")
    @patch("src.app.design_chat.request_intent")
    def test_user_can_configure_and_clear_api_key_in_session(self, intent, _key):
        intent.return_value = {"action": "answer", "text": "已连接。"}
        app = AppTest.from_file("app.py", default_timeout=30).run()
        self.assertFalse(app.exception)
        self.assertTrue(app.chat_input[0].disabled)
        self.assertTrue(any("密钥图标" in w.value for w in app.warning))

        app.text_input(key="api_key_input").set_value("  'sk-user-test'  ")
        next(b for b in app.button if b.label == "保存").click().run()
        self.assertFalse(app.exception)
        self.assertFalse(app.chat_input[0].disabled)
        self.assertEqual(app.session_state["user_deepseek_api_key"], "sk-user-test")

        app.chat_input[0].set_value("你好").run()
        self.assertFalse(app.exception)
        self.assertEqual(intent.call_args.args[2], "sk-user-test")
        self.assertNotIn("sk-user-test", str(intent.call_args.args[1]))

        next(b for b in app.button if b.label == "清除").click().run()
        self.assertFalse(app.exception)
        self.assertTrue(app.chat_input[0].disabled)
        self.assertNotIn("user_deepseek_api_key", app.session_state)

    @patch("src.app.design_chat.requests.post")
    def test_intent_normalization_handles_chinese_aliases_and_temperature(self, post):
        import json

        post.return_value.json.return_value = {
            "choices": [
                {
                    "finish_reason": "stop",
                    "message": {
                        "content": json.dumps(
                            {
                                "action": "静力分析",
                                "options": {
                                    "load_case": "位移",
                                    "eval_mode": "有限元",
                                },
                            }
                        )
                    },
                }
            ]
        }
        result = request_intent([], {}, "test")
        self.assertEqual(
            result,
            {
                "action": "job",
                "kind": "static",
                "options": {"load_case": "service", "eval_mode": "fea"},
            },
        )
        self.assertEqual(post.call_args.kwargs["json"]["temperature"], 0.1)

    @patch("src.app.design_chat.api_key", return_value="test")
    @patch("src.app.design_chat.request_intent")
    def test_guide_dialog_button_and_non_executing_confirm_hint(self, intent, _key):
        app = AppTest.from_file("app.py", default_timeout=30).run()
        self.assertTrue(any("使用指南" in b.label for b in app.button))
        intent.return_value = {"action": "job", "kind": "ga", "options": {}}
        app.chat_input[0].set_value("优化一下").run()
        intent.return_value = {"action": "confirm"}
        app.chat_input[0].set_value("好的，按这个来").run()
        self.assertIn("确认运行", app.session_state["design_history"][-1]["content"])
        self.assertIn("design_job", app.session_state)

    @patch("src.app.design_chat.api_key", return_value="test")
    @patch("src.app.design_chat.request_intent")
    def test_optimization_history_keeps_multiple_runs_and_switches(self, intent, _key):
        app = AppTest.from_file("app.py", default_timeout=30).run()
        intent.return_value = {"action": "draft", "patch": {}}
        app.chat_input[0].set_value("默认建模").run()
        next(b for b in app.button if b.label == "生成模型").click().run()

        def make_ga(mass):
            return {
                "n_evaluations": 8,
                "time_seconds": 0.1,
                "initial_mass": 1000,
                "optimal_mass": mass,
                "mass_reduction_pct": (1000 - mass) / 10,
                "u_sigma": 0.8,
                "u_delta": 0.9,
                "is_feasible": True,
                "pressure_pa": 30000,
                "topology": {
                    "main_beam_spacing": 0.95,
                    "support_beam_max_spacing": 0.75,
                    "add_support_beam": True,
                },
                "sections": {
                    "FRAME-SG1": 2,
                    "MAIN-SG1": 8,
                    "SECONDARY-SG1": 7,
                    "BRACE-SG1": 14,
                },
            }

        for mass in (900, 820):
            with patch("src.app.design_jobs.run_ungrouped_ga", return_value=make_ga(mass)):
                intent.return_value = {"action": "job", "kind": "ga", "options": {"generations": 2}}
                app.chat_input[0].set_value("优化").run()
                if "running_design_job" in app.session_state:
                    app.session_state["running_design_job"]["future"].result(timeout=5)
                    app.run()

        self.assertEqual(len(app.session_state["optimization_history"]["ga"]), 2)
        self.assertTrue(
            any(m.label == "优化后质量" and m.value == "820 kg" for m in app.metric)
        )
        app.selectbox(key="history_select_ga").select(1).run()
        self.assertFalse(app.exception)
        self.assertEqual(app.session_state["last_optimization_result"]["optimal_mass"], 900)
        self.assertTrue(
            any(m.label == "优化后质量" and m.value == "900 kg" for m in app.metric)
        )
        next(b for b in app.button if b.label == "采用此方案").click().run()
        self.assertFalse(app.exception)
        self.assertEqual(
            app.session_state["app_model_bundle"]["params"].main_beam_spacing, 0.95
        )

    @patch("src.app.design_chat.api_key", return_value="test")
    @patch("src.app.design_chat.request_intent")
    def test_generic_optimization_creates_default_job_without_llm(self, intent, _key):
        app = AppTest.from_file("app.py", default_timeout=30).run()
        self.assertEqual(
            [tab.label for tab in app.tabs[:3]],
            ["参数化模型", "有限元模型", "截面分组设计"],
        )
        app.chat_input[0].set_value("帮我优化结构吧").run()
        self.assertFalse(app.exception)
        intent.assert_not_called()
        job = app.session_state["design_job"]
        self.assertEqual(
            (job["kind"], job["settings"]["eval_mode"]), ("ga", "fea")
        )
        self.assertFalse(app.session_state["app_model_bundle"])


if __name__ == "__main__":
    unittest.main()
