import unittest
from unittest.mock import patch

from langchain_core.runnables import RunnableLambda

from backend.common.segment import segment_text
from backend.fields import extractor as extraction


class SectionRoutingTest(unittest.TestCase):
    def test_unknown_reference_does_not_cancel_other_fields(self):
        clauses = segment_text(
            "Шапка договора\n1. Предмет договора\n1.1. Поставка.\n2. Реквизиты сторон\nООО Север."
        )
        outline, _ = extraction.section_outline(clauses)

        def structured(schema, *, method):
            if isinstance(schema, dict):
                self.assertEqual(schema["properties"]["parties"]["items"]["enum"], list(outline))
                routes = {key: [] for key in extraction.GROUPS}
                routes.update(parties=["s999"], subject=[" S2 ", "1.1", "s404"], price=[2])
                return RunnableLambda(lambda _: routes)
            return RunnableLambda(lambda _: schema.model_validate(
                {"price": None} if schema is extraction.schema.Price else {"records": []}
            ))

        with patch.object(extraction, "get_model") as model:
            model.return_value.with_structured_output.side_effect = structured
            result = extraction.extract_fields(clauses)["groups"]
        self.assertEqual(set(result), set(extraction.GROUPS))
        self.assertEqual(result["parties"]["unresolved_sections"], ["s999"])
        self.assertEqual(result["parties"]["candidate_ids"], ["preamble", "2"])
        self.assertEqual(result["subject"]["sections"], ["s2"])
        self.assertEqual(result["price"]["sections"], ["s3"])

    def test_duplicate_titles_do_not_resolve_to_an_arbitrary_section(self):
        aliases = extraction.section_aliases(
            {"s1": "1. Сроки", "s2": "2. Сроки"}, {"1.1": "s1", "2.1": "s2"}
        )
        self.assertNotIn("сроки", aliases)
        self.assertEqual(aliases["2. сроки"], "s2")
