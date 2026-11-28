import unittest
import tempfile
from pathlib import Path
from unittest.mock import patch

import app as news_app
from clean_data import prepare_dataset


class NewsApiTests(unittest.TestCase):
    def setUp(self):
        news_app.app.config.update(TESTING=True)
        self.client = news_app.app.test_client()

    def test_home_page_renders(self):
        response = self.client.get("/")

        self.assertEqual(response.status_code, 200)
        self.assertIn(b"Fake or True?", response.data)

    def test_predict_rejects_missing_or_invalid_news(self):
        cases = [
            ("not json", None),
            (None, {}),
            (None, {"news": "   "}),
            (None, {"news": 42}),
            (None, {"news": None}),
        ]
        for raw_data, payload in cases:
            with self.subTest(payload=payload):
                kwargs = {"data": raw_data} if raw_data else {"json": payload}
                response = self.client.post("/api/predict", **kwargs)

                self.assertEqual(response.status_code, 400)
                self.assertEqual(response.get_json(), {
                    "success": False,
                    "error": "Please enter some news text.",
                })

    def test_predict_rejects_non_object_json(self):
        response = self.client.post("/api/predict", json=["article"])

        self.assertEqual(response.status_code, 400)
        self.assertEqual(response.get_json(), {
            "success": False,
            "error": "Request body must be a JSON object.",
        })

    def test_predict_rejects_news_over_limit(self):
        response = self.client.post("/api/predict", json={"news": "x" * 20001})

        self.assertEqual(response.status_code, 400)
        self.assertEqual(response.get_json(), {
            "success": False,
            "error": "News text is too long.",
        })

    def test_predict_returns_model_result(self):
        expected = {
            "prediction": "TRUE",
            "fake_probability": 12.5,
            "true_probability": 87.5,
            "confidence": 87.5,
            "important_ngrams": ["example phrase"],
        }

        with patch.object(news_app, "predict_news", return_value=expected) as predict:
            response = self.client.post(
                "/api/predict", json={"news": " An article "}
            )

        self.assertEqual(response.status_code, 200)
        self.assertEqual(response.get_json(), {"success": True, **expected})
        predict.assert_called_once_with(" An article ")

    def test_predict_returns_safe_error_when_model_fails(self):
        with patch.object(
            news_app, "predict_news", side_effect=RuntimeError("internal model details")
        ):
            response = self.client.post(
                "/api/predict", json={"news": "An article"}
            )

        self.assertEqual(response.status_code, 500)
        self.assertEqual(response.get_json(), {
            "success": False,
            "error": "Prediction service is unavailable.",
        })
        self.assertNotIn(b"internal model details", response.data)


class DatasetPreparationTests(unittest.TestCase):
    def test_prepare_dataset_combines_labels_and_skips_empty_rows(self):
        with tempfile.TemporaryDirectory() as temporary_dir:
            directory = Path(temporary_dir)
            fake_path = directory / "Fake.csv"
            true_path = directory / "True.csv"
            output_path = directory / "prepared" / "cleaned_news.csv"

            fake_path.write_text(
                "title,text\nFake headline,Fake article\n,\n",
                encoding="utf-8",
            )
            true_path.write_text(
                "title,text\nTrue headline,True article\n",
                encoding="utf-8",
            )

            result = prepare_dataset(fake_path, true_path, output_path)

            self.assertEqual(result.to_dict("records"), [
                {"content": "Fake headline Fake article", "label": 0},
                {"content": "True headline True article", "label": 1},
            ])
            self.assertTrue(output_path.is_file())


if __name__ == "__main__":
    unittest.main()
