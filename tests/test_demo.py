"""Демо открывается из репозитория без локальных загрузок, индекса и моделей."""
from hashlib import sha256
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import TestCase
from unittest.mock import patch

from fastapi.testclient import TestClient

from backend import main


class DemoTests(TestCase):
    def test_example_opens_without_upload_or_model(self):
        with TemporaryDirectory() as tmp, patch.object(main, "TEXT_DIR", Path(tmp)), \
                patch.object(main, "ensure_index") as index, patch.object(main, "extract_fields") as extract, \
                patch.object(main, "check_risks") as risks, TestClient(main.app) as client:
            response = client.post("/documents/demo")
            self.assertEqual(response.status_code, 200)
            demo = response.json()
            self.assertEqual(demo["procurement_regime"], "44-ФЗ")
            self.assertEqual(demo["document_id"], main.DEMO_ID)
            meta = client.get(f"/documents/{main.DEMO_ID}/metadata").json()
            self.assertEqual(meta, {"document_id": main.DEMO_ID, "procurement_regime": "44-ФЗ"})
            self.assertEqual(demo, client.post("/documents/demo").json())
            self.assertEqual(list(Path(tmp).iterdir()), [])
            index.assert_not_called()
            extract.assert_not_called()
            risks.assert_not_called()

    def test_incomplete_example_reports_error(self):
        source = main.DEMO_DIR
        with TemporaryDirectory() as tmp, patch.object(main, "DEMO_DIR", Path(tmp)), TestClient(main.app) as client:
            for name in ("contract.txt", "contract.json", "analysis.json"):
                with self.subTest(missing=name):
                    self.assertEqual(client.post("/documents/demo").status_code, 503)
                    (Path(tmp) / name).write_bytes((source / name).read_bytes())
            self.assertEqual(client.post("/documents/demo").status_code, 200)

    def test_snapshot_matches_anonymized_text(self):
        demo = main.open_demo()
        text = main.document_path(demo["document_id"]).read_text(encoding="utf-8")
        self.assertEqual(sha256(text.encode()).hexdigest()[:32], demo["document_id"])
        self.assertIn("44-ФЗ", text)
        self.assertNotRegex(text, r"@|(?:\d[ -]?){15}|HYPERLINK")
        clauses = {c["id"]: c for c in demo["clauses"]}
        groups = demo["card"]["groups"]
        self.assertEqual(set(groups), {"parties", "subject", "price", "deadlines", "liability", "termination", "jurisdiction"})
        self.assertEqual(len(demo["checks"]), 3)
        records = list(demo["checks"])
        for group in groups.values():
            self.assertTrue(group["facts"])
            records.extend(group["facts"] + group["review_facts"])
        for record in records:
            self.assertTrue(record["sources"])
            for source in record["sources"]:
                if "start" not in source:
                    self.assertTrue(record.get("review_reason"))
                    continue
                clause = clauses[source["clause_id"]]
                self.assertLessEqual(clause["start"], source["start"])
                self.assertLessEqual(source["end"], clause["end"])
                self.assertEqual(text[source["start"]:source["end"]], source["quote"])

    def test_demo_uses_normal_chat_and_fresh_analysis(self):
        with TestClient(main.app) as client, patch.object(main, "ask", return_value={"parts": []}) as ask, \
                patch.object(main, "extract_fields", return_value={"groups": {}}) as extract, \
                patch.object(main, "save_card") as save, patch.object(main, "check_risks", return_value=[]) as risks:
            demo = client.post("/documents/demo").json()
            doc_id = demo["document_id"]
            response = client.post("/ask", json={"document_id": doc_id, "question": "Когда оплачивается поставка?"})
            self.assertEqual(response.status_code, 200)
            self.assertEqual(ask.call_args.args[2], demo["clauses"])
            self.assertTrue(ask.call_args.kwargs["table_offsets"])
            self.assertEqual(client.post(f"/documents/{doc_id}/fields").status_code, 200)
            self.assertEqual(extract.call_args.args[0], demo["clauses"])
            self.assertEqual(client.post(f"/documents/{doc_id}/risks").status_code, 200)
            risks.assert_called_once_with(demo["clauses"], "44-ФЗ", demo["card"])
            save.assert_not_called()
            self.assertEqual(client.post("/documents/demo").json(), demo)
