import unittest
from unittest.mock import patch

from jsonschema import ValidationError
from streamlit.testing.v1 import AppTest

from src.app.design_chat import prepare_draft
from src.app.parametric_helpers import default_ui_state
from src.structure.section_library import SectionLibrary


class DesignChatTest(unittest.TestCase):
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

        app.switch_page("pages/01_参数化模型.py").run()
        self.assertFalse(app.exception)
        self.assertEqual(
            app.session_state["app_model_bundle"]["signature"], bundle["signature"]
        )
        app.switch_page("pages/02_有限元模型.py").run()
        self.assertFalse(app.exception)
        self.assertEqual(app.session_state["app_model_bundle"]["params"].length, 9.6)
        next(b for b in app.button if "运行分析" in b.label).click().run()
        self.assertFalse(app.exception)
        self.assertTrue(app.session_state["app_analysis_state"].analysis_done)

        app.switch_page("app.py").run()
        self.assertFalse(app.exception)
        app.radio(key="workspace_view").set_value("分析").run()
        self.assertFalse(app.exception)
        self.assertTrue(any(m.label == "最大位移" for m in app.metric))

        intent.return_value = {"action": "draft", "patch": {"L": 10.0}}
        app.chat_input[0].set_value("长度改为10米").run()
        next(b for b in app.button if b.label == "生成模型").click().run()
        self.assertFalse(app.exception)
        self.assertFalse(app.session_state["app_analysis_state"].analysis_done)


if __name__ == "__main__":
    unittest.main()
