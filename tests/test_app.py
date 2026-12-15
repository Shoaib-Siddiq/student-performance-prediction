import unittest
from pathlib import Path

from streamlit.testing.v1 import AppTest


class StudentDemo(unittest.TestCase):
    def test_results_explain_how_many_failures_the_classifier_missed(self):
        path = Path(__file__).resolve().parents[1] / "app" / "app.py"
        app = AppTest.from_file(str(path), default_timeout=30).run()
        app.button[0].click().run()
        self.assertFalse(app.exception)
        self.assertIn("missed 12 of 16 failures", " ".join(item.value for item in app.info))
