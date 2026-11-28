# 可选真实分词器回归。MODEL 只需要 config、generation_config、tokenizer 与聊天模板文件。
# GLM5_TEST_MODEL=/path/to/model python engine/frontend/test_glm5_next_template.py
import os
import sys
import unittest

MODEL = os.environ.get("GLM5_TEST_MODEL")


@unittest.skipUnless(MODEL, "需要本地 GLM5_TEST_MODEL 的分词器与聊天模板")
class GlmTemplate(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        argv, sys.argv = sys.argv, ["serve.py", "--model", MODEL, "--socket", "/nonexistent.sock"]
        try:
            import serve
        finally:
            sys.argv = argv
        cls.s = serve
        if not serve.GLM5_NEXT:
            raise RuntimeError("GLM5_TEST_MODEL must be glm5_next")

    def test_effort_sample_defaults_and_thinking(self):
        s = self.s
        self.assertEqual((s.DEFAULT_TEMPERATURE, s.DEFAULT_TOP_P), (1.0, 0.95))
        msgs = [{"role": "user", "content": "为这个函数写测试"}]
        for effort, marker in (("low", "Low"), ("medium", "High"), ("high", "High"),
                               ("max", "Max"), ("xhigh", "Max"), ("none", "Max")):
            with self.subTest(effort=effort):
                body = dict(messages=msgs, reasoning_effort=effort)
                prompt, thinking = s.render(body)
                text = s.tok.decode(prompt["tokens"], skip_special_tokens=False)
                self.assertIn("Reasoning Effort: " + marker, text)
                self.assertEqual(thinking, effort != "none")
                self.assertTrue(text.endswith("<think>" if thinking else "<think></think>"))
        with self.assertRaisesRegex(ValueError, "reasoning_effort"):
            s.render(dict(messages=msgs, reasoning_effort="unsupported"))

    def test_tokenizer_prefix_and_preserved_reasoning(self):
        s = self.s
        setup = [{"role": "system", "content": "实现数据库查询并保留现有行为。 " * 12}]
        tools = [{"type": "function", "function": {"name": "test_db", "parameters": {"type": "object",
                  "properties": {"label": {"type": "string"}}}}}]
        history = setup + [{"role": "user", "content": "请写一个测试"},
                           {"role": "assistant", "content": "", "reasoning_content": "先查数据库。",
                            "tool_calls": [{"id": "a", "type": "function", "function":
                                           {"name": "test_db", "arguments": '{"label": " 中文\u0020🙂 "}'}}]},
                           {"role": "tool", "tool_call_id": "a", "content": "查询完成。"}]
        raw = s.tok.apply_chat_template(s._template_messages(history), tools=tools, tokenize=False,
                                       add_generation_prompt=True, reasoning_effort="high")
        self.assertIn("<think>先查数据库。</think>", raw)
        self.assertIn("<tool_call>test_db<arg_key>label</arg_key>", raw)
        self.assertIn("<|observation|>", raw)
        full = s.tok.encode(raw, add_special_tokens=False)
        self.assertEqual(full, s.encode_cached(raw))
        self.assertEqual(full, s.encode_cached(raw))  # 第二次经过已有分词缓存
        prefix = s.render_context(setup, tools, "high")
        self.assertEqual(prefix, full[:len(prefix)])
        prompt, thinking = s.render(dict(messages=history, tools=tools, reasoning_effort="high"))
        self.assertTrue(thinking)
        self.assertEqual(prompt["tokens"], full)
        self.assertEqual(prompt["snap_at"], [len(prefix)])
        self.assertNotEqual(prefix, s.render_context(setup, tools, "max"))

    def test_named_tool_prefix(self):
        s = self.s
        msgs = [{"role": "user", "content": "运行测试"}]
        forced, thinking = s.render(dict(messages=msgs, _force="<tool_call>test_db"))
        self.assertFalse(thinking)
        self.assertTrue(s.tok.decode(forced["tokens"], skip_special_tokens=False).endswith(
            "<think></think><tool_call>test_db"))


if __name__ == "__main__":
    unittest.main(verbosity=2)
