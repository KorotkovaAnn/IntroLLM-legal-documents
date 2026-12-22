import unittest

from backend.common.segment import segment_text
from backend.fields import extractor as e
from backend.fields import field_schemas as s


class CardSourcesTest(unittest.TestCase):
    def test_explicit_party_declarations_have_original_quote_offsets(self):
        text = ('Контракт\n\nБюджетное учреждение «А», именуемое в дальнейшем Заказчик, '
                'в лице директора, с одной стороны, и Акционерное общество «Б», '
                'именуемое в дальнейшем Поставщик, в лице директора.')
        candidates = {c['id']: c for c in segment_text(text)}
        group = {'status': 'unverified', 'facts': []}
        e.fill_preamble_parties(group, candidates)
        self.assertEqual([f['attributes']['name'] for f in group['facts']],
                         ['Бюджетное учреждение «А»', 'Акционерное общество «Б»'])
        for fact in group['facts']:
            self.assertEqual(text[fact['start']:fact['end']], fact['quote'])
            self.assertIn(fact['attributes']['role'], fact['quote'])

    def test_calendar_plan_does_not_establish_day_type(self):
        quote = 'Поставка в соответствии с календарным планом.'
        candidate = segment_text(quote)[0]
        record = s.Deadline(category='Исполнение', action='Поставка', party=None,
                            term='в соответствии с календарным планом', trigger=None, day_type='календарные',
                            sources=[s.Evidence(clause_id=candidate['id'], quote=quote)])
        fact = e.verified_fact(record, {candidate['id']: candidate})
        self.assertIsNone(fact['attributes']['day_type'])

    def test_pdf_subject_matches_across_line_break_after_hyphen(self):
        text = 'Статья 1. Предмет Контракта\n  1.1. Выполнение работ по ремонту квартир детей-\n     сирот.'
        candidate = segment_text(text)[0]
        quote = 'Выполнение работ по ремонту квартир детей-сирот'
        record = s.Work(kind='Выполнение работ', work='Ремонт квартир детей-сирот',
                        site=None, contractor=None, customer=None, result=None,
                        sources=[s.Evidence(clause_id=candidate['id'], quote=quote)])
        fact = e.verified_fact(record, {candidate['id']: candidate})
        self.assertEqual(fact['quote'], text[fact['start']:fact['end']])
        self.assertIn('детей-\n     сирот', fact['quote'])
        self.assertIsNone(e.find_quote(text, 'квартир детейсирот'))
        self.assertIsNone(e.find_quote(text, 'квартир детей-сотрудников'))

    def test_typography_returns_original_evidence(self):
        text = 'ООО «Вектор» — 10\u00a0% ( аванс ).'
        quote = 'ООО "Вектор" – 10% (аванс)'
        start, end = e.find_quote(text, quote)
        self.assertEqual(text[start:end], text[:-1])

    def test_differences_in_terms_do_not_match(self):
        for text, quote in [
            ('Штраф 1,5 %', 'Штраф 15%'), ('Ставка 1/300', 'Ставка 1300'),
            ('п. 1.12', 'п. 11.2'), ('не более 10 дней', 'неболее 10 дней'),
            ('110 рублей', '10 рублей'), ('0,3 процента', '3 процента'),
            ('1/300', '300'), ('−10 рублей', '10 рублей'),
            ('Принять, нельзя отклонить', 'Принять нельзя, отклонить'),
        ]:
            with self.subTest(text=text, quote=quote):
                self.assertIsNone(e.find_quote(text, quote))

    def test_review_keeps_each_proposed_source_with_offsets_only_for_matches(self):
        text = 'Цена Контракта составляет 911 240,00 руб.'
        clause = segment_text(text)[0]
        record = s.FixedPrice(amount='911 240,00 руб.', vat=None, sources=[
            s.Evidence(clause_id=clause['id'], quote=text),
            s.Evidence(clause_id=clause['id'], quote='НДС включён.'),
            s.Evidence(clause_id='unknown', quote='С НДС'),
        ])
        fact = e.assess_fact(record, {clause['id']: clause})
        self.assertIn('review_reason', fact)
        self.assertEqual(fact['attributes']['amount'], record.amount)
        matched, unmatched, unknown = fact['sources']
        self.assertEqual(text[matched['start']:matched['end']], text)
        self.assertEqual(unmatched, record.sources[1].model_dump())
        self.assertEqual(unknown, record.sources[2].model_dump())

    def test_price_without_evidence_is_retained_for_review(self):
        fact = e.assess_fact(s.FixedPrice(amount='911 240,00 руб.', vat=None, sources=[]), {})
        self.assertEqual(fact['sources'], [])
        self.assertIn('review_reason', fact)
        self.assertEqual(fact['attributes']['amount'], '911 240,00 руб.')
