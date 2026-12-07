import unittest

import pandas as pd

import agent
import matplotlib.pyplot as plt


class AgentCoreTests(unittest.TestCase):
    def setUp(self):
        self.df = pd.DataFrame(
            {
                "a": [1.0, 2.0, None],
                "b": [10, 20, 30],
                "label": ["x", "y", "x"],
            }
        )

    def tearDown(self):
        plt.close("all")

    def test_extract_json_parses_nested_markdown_payload(self):
        payload = """Here is the result:

```json
{
  "outer": {
    "inner": [1, 2, 3]
  },
  "ok": true
}
```"""
        parsed = agent.extract_json(payload)
        self.assertEqual(parsed["outer"]["inner"], [1, 2, 3])
        self.assertTrue(parsed["ok"])

    def test_execute_pandas_code_allows_basic_analysis(self):
        result = agent.execute_pandas_code(
            "result = float(df['a'].fillna(0).mean())",
            self.df,
        )
        self.assertTrue(result["success"])
        self.assertAlmostEqual(result["data"], 1.0)

    def test_execute_pandas_code_blocks_file_access(self):
        result = agent.execute_pandas_code(
            "result = open('tmp.txt', 'w')",
            self.df,
        )
        self.assertFalse(result["success"])
        self.assertIn("blocked", result["error"].lower())

    def test_execute_viz_code_blocks_file_writes(self):
        result = agent.execute_viz_code(
            "plt.figure(); df['b'].plot(); plt.savefig('chart.png')",
            self.df,
        )
        self.assertFalse(result["success"])
        self.assertIn("blocked", result["error"].lower())

    def test_execute_viz_code_creates_wide_figure_for_streamlit(self):
        result = agent.execute_viz_code("plt.figure(figsize=(12, 6)); df['b'].plot();", self.df)
        self.assertTrue(result["success"])
        self.assertGreaterEqual(result["figure"].get_size_inches()[0], 10)
        self.assertGreaterEqual(result["figure"].get_size_inches()[1], 4)

    def test_enterprise_fallback_plan_is_data_aware(self):
        plan = agent.build_enterprise_fallback_plan(
            pd.DataFrame({"category": ["a", "b", "c"]})
        )
        task_ids = [task["id"] for task in plan]
        self.assertIn("categorical", task_ids)
        self.assertNotIn("correlation", task_ids)


if __name__ == "__main__":
    unittest.main()
