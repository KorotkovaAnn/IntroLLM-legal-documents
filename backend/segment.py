"""Нарезка договора на пункты. Общая для 44-ФЗ и 223-ФЗ.
Единицы: preamble (шапка+преамбула), пункты x.y[.z] и локально нумерованные пункты, тело раздела без пунктов
(например реквизиты, id = номер раздела), приложения app1, app2..."""
import json
import re
import sys
from collections import Counter
from itertools import islice
from typing_extensions import TypedDict

class Clause(TypedDict):
    id: str
    number: str | None
    section: str | None
    start: int
    end: int
    text: str


clause_re=re.compile(r'^(\d+(?:\.\d+)+)\.?\s')
sect_re=re.compile(r'^(\d+)\.\s+(\S.{0,120})$')
app_re = re.compile(
    r'^Приложение\s*(?:[№N]\s*)?(\d+)(?:\s*(к\s+'
    r'(?:договору|(?:муниципальному\s+)?контракту|описанию\s+объекта\s+закупки)\b.*))?$',
    re.I,
)
purchase_description_re = re.compile(r'^к\s+описанию\s+объекта\s+закупки\b', re.I)
table_title_re = re.compile(r'^(?:ведомость|таблица)\b', re.I)
law_reference_re = re.compile(
    r'^\d+(?:\.\d+)+(?:\s*(?:,|\bи\b|\bили\b)\s*\d+(?:\.\d+)*)*'
    r'\s+(?:статьи|статей|ст\.)(?:\s|$)',
    re.I,
)
local_re = re.compile(r'^(\d+)\.\s+(\S.*)$')
footnoted_clause_re = re.compile(r'^(\d+(?:\.\d+)+)\[\d+\]\.?\s')
labeled_section_re = re.compile(r'^(?:Раздел|Статья)\s+(\d+)\.?(?:\s+(\S.*))?$', re.I)
roman_section_re = re.compile(r'^[IVXLCDM]+\.\s+(\S.*)$')
closing_section_re = re.compile(r'^(?:Адреса?\b|Реквизиты\b|Подписи\b)', re.I)
grid_border_re = re.compile(r'^\+(?=[-=:+]*[-=])[-=:+]+\+$')
rule_re = re.compile(r'^-{3,}$')
edo_header_re = re.compile(r'^Идентификатор документа\s+[0-9a-f]{8}(?:-[0-9a-f]{4}){3}-[0-9a-f]{12}$', re.I)
edo_signature_re = re.compile(r'^Документ\s+подписан\b.*\bЭДО\b', re.I)


def appendix_heading(title):
    if title.startswith('|') and title.endswith('|'):
        cells = [cell.strip() for cell in title[1:-1].split('|') if cell.strip()]
        if len(cells) != 1:
            return None
        title = cells[0]
    return app_re.match(title)


def find_sections(lines):
    """Найти заголовки по оформлению и началу нумерации под ними."""
    content = []
    for i, line in enumerate(lines):
        title = line.strip()
        if appendix_heading(title):
            break
        if title:
            content.append((i, title))

    headings = {}
    confirmed_headings = {}
    section_id = 0
    has_local_numbering = False
    for pos, (i, title) in enumerate(content):
        following = content[pos + 1][1] if pos + 1 < len(content) else ''
        labeled = labeled_section_re.match(title)
        roman = roman_section_re.match(title)
        numeric = local_re.match(title)
        if labeled:
            printed, caption = int(labeled[1]), labeled[2] or ''
        elif roman:
            printed, caption = section_id + 1, roman[1]
        elif numeric:
            printed, caption = int(numeric[1]), numeric[2]
            if len(caption) > 180 or caption.endswith(('.', ':', ';', '!', '?')):
                continue
        elif title.isupper() and title[0].isalpha() and len(title) <= 180:
            # При конвертации DOC номер заголовка иногда исчезает, но остаётся в первом пункте.
            printed = section_id + 1
            if not re.match(rf'^{printed}\.1\.?\s', following):
                continue
            previous = local_re.match(content[pos - 1][1]) if pos else None
            if previous and int(previous[1]) == printed:
                continue  # продолжение заголовка, номер уже напечатан строкой выше
            caption = title
        else:
            continue

        wrapped = caption.endswith(',') and not local_re.match(following) and not clause_re.match(following)
        first_pos = pos + (2 if wrapped else 1)
        first = content[first_pos][1] if first_pos < len(content) else ''
        local_start = bool(re.match(r'^1\.\s', first))
        full_start = bool(re.match(rf'^{printed}\.1\.?\s', first))
        if roman and not (caption.isupper() or local_start or full_start):
            continue
        closing = numeric and printed >= section_id and closing_section_re.match(caption)
        if numeric and not (
            (local_start and printed == section_id + 1)
            or (full_start and printed > section_id)
            or (has_local_numbering and closing)
        ):
            continue

        section_id = max(section_id + 1, printed)
        # Не считать одиночный вводный абзац началом локальной нумерации,
        # если сразу после него идут явно пронумерованные подпункты.
        after_first = content[first_pos + 1][1] if first_pos + 1 < len(content) else ''
        has_local_numbering |= local_start and not re.match(rf'^{printed}\.1\.\d', after_first)
        body_start = i + 1 if (local_start or full_start) and not wrapped else i
        display_title = title if labeled or roman or numeric else f'{printed}. {title}'
        headings[i] = (section_id, body_start, not closing, display_title)
        if labeled or roman or full_start:
            confirmed_headings[i] = headings[i]
    return (headings if has_local_numbering else confirmed_headings), has_local_numbering


class LocalNumbering:
    def __init__(self, section_id):
        self.section_id = section_id
        self.parent = 0
        self.printed = 0
        self.parent_indent = 0
        self.child = 0
        self.starts_list = False
        self.explicit_parent = False

    def observe_full_number(self, number, indent, starts_list):
        parts = number.split('.')
        if int(parts[0]) == self.section_id:
            parent = int(parts[1])
            self.explicit_parent = len(parts) == 2
            if self.explicit_parent or parent != self.parent:
                self.parent = parent
                self.printed = parent
                self.parent_indent = indent
            self.child = int(parts[2]) if len(parts) > 2 else 0
            self.starts_list = self.explicit_parent and starts_list

    def consume(self, number, indent, starts_list):
        if self.parent and (
            (number == 1 and self.starts_list and indent >= self.parent_indent)
            or (self.child and number == self.child + 1 and (
                indent > self.parent_indent or number != self.printed + 1
            ))
        ):
            self.child = number
            self.starts_list = False
            return f'{self.section_id}.{self.parent}.{number}'

        # В смешанной нумерации локальный ряд может начаться после полного номера.
        # После вложенного списка автор иногда повторяет последний номер пункта.
        if number == self.printed + 1 or (
            self.explicit_parent and not self.starts_list and number == 1 and self.parent == 1
        ) or (self.child and number == self.printed and indent <= self.parent_indent):
            self.parent += 1
            self.printed = number
            self.parent_indent = indent
            self.child = 0
            self.starts_list = starts_list
            self.explicit_parent = False
            return f'{self.section_id}.{self.parent}'
        return None


def appendix_identity(heading, lines, index):
    """Выделить ведомость, приложенную к описанию объекта закупки."""
    identifier = f'app{heading[1]}'
    title = f'Приложение № {heading[1]}'
    following = (line.strip() for line in islice(lines, index + 1, None) if line.strip())
    target = heading[2] or next(following, '')
    if purchase_description_re.match(target) and table_title_re.match(next(following, '')):
        return f'{identifier}_table', f'{title} {target}'
    return identifier, title


def appendix_start(lines, index):
    """Присоединить к заголовку открывающую рамку или разделитель."""
    if index == 0:
        return index
    separator = lines[index - 1].strip()
    if lines[index].lstrip().startswith('|') and grid_border_re.fullmatch(separator):
        return index - 1
    if rule_re.fullmatch(separator) and (index == 1 or not lines[index - 2].strip()):
        return index - 1
    return index


def segment_text(text: str) -> list[Clause]:
    """Разбить канонический текст на пункты с позициями в исходной строке."""
    lines = text.split('\n')
    offs = []
    offset = 0
    for line in lines:
        offs.append(offset)
        offset += len(line) + 1

    sections, has_local_numbering = find_sections(lines)
    local_numbering = None
    id_counts = Counter()
    units: list[Clause] = []
    cur = None
    section = None
    in_app = False
    last_sec = 0

    def close(end):
        nonlocal cur
        if cur:
            nonempty = [i for i in range(cur['l0'], end) if lines[i].strip()]
            if nonempty:
                start = offs[cur.get('heading_line', nonempty[0])] + cur.get('start_indent', 0)
                stop = offs[nonempty[-1]] + len(lines[nonempty[-1]])
                unit = {key: value for key, value in cur.items() if key not in ('l0', 'start_indent', 'heading_line')}
                identifier = unit['id']
                id_counts[identifier] += 1
                occurrence = id_counts[identifier]
                if occurrence > 1:
                    # Сохраняем напечатанный номер в number, различаем только ID.
                    suffix = 'b' if occurrence == 2 else f'b{occurrence - 1}'
                    unit['id'] = identifier + suffix
                unit.update(start=start, end=stop, text=text[start:stop])
                units.append(unit)
        cur=None
    cur=dict(id='preamble',number=None,section='Шапка и преамбула',l0=0)
    for i,l in enumerate(lines):
        t=l.strip()
        m = appendix_heading(t)
        if m:
            identifier, title = appendix_identity(m, lines, i)
            if in_app and cur['id'] == identifier:
                continue  # заголовок повторяется на следующей странице того же приложения
            start = appendix_start(lines, i)
            close(start)
            in_app = True
            cur = dict(id=identifier, number=None, section=title, l0=start)
            continue
        if edo_header_re.fullmatch(t):
            following = next((line.strip() for line in islice(lines, i + 1, None) if line.strip()), '')
            if edo_signature_re.match(following):
                close(i)
                in_app = True
                cur = dict(id='appedo', number=None, section='Служебный блок ЭДО', l0=i)
                continue
        if in_app: continue
        if i in sections:
            close(i)
            section_id, body_start, allow_local, section = sections[i]
            last_sec = section_id
            local_numbering = LocalNumbering(section_id) if has_local_numbering and allow_local else None
            cur = dict(id=str(section_id), number=str(section_id), section=section, l0=body_start)
            continue
        m=clause_re.match(t)
        if not m and local_numbering:
            m = footnoted_clause_re.match(t)
        if m:
            if law_reference_re.match(t):
                continue
            if local_numbering:
                local_numbering.observe_full_number(m[1], len(l) - len(l.lstrip()), t.endswith(':'))
            close(i); cur=dict(id=m.group(1),number=m.group(1),section=section,l0=i); continue
        if has_local_numbering:
            m = local_re.match(t) if local_numbering else None
            if m:
                indent = len(l) - len(l.lstrip())
                number = local_numbering.consume(int(m[1]), indent, t.endswith(':'))
                if number is not None:
                    close(i)
                    cur = dict(id=number, number=number, section=section, l0=i, start_indent=indent)
            continue
        m=sect_re.match(t)
        if m and not t.endswith((';', ',')):
            number = int(m[1])
            previous_clause = cur['number'] if cur else None
            if number == last_sec + 1 or (
                number > last_sec and closing_section_re.match(m[2])
                and previous_clause and previous_clause.startswith(f'{number - 1}.')
            ):
                last_sec = number
                close(i)
                section = f'{m[1]}. {m[2].strip()}'
                # Добавляем заголовок к отдельному блоку только при наличии текста до следующей границы.
                cur = dict(id=m[1], number=m[1], section=section, l0=i + 1, heading_line=i)
    close(len(lines))
    return units


def main():
    with open(sys.argv[1], encoding='utf-8') as source:
        units = segment_text(source.read())
    with open(sys.argv[2], 'w', encoding='utf-8') as destination:
        json.dump(units, destination, ensure_ascii=False, indent=1)
    if len(sys.argv) > 3:
        for unit in units:
            summary = unit['text'][:55].replace('\n', ' ')
            print(unit['id'], '|', (unit['section'] or '')[:28], '|', len(unit['text']), '|', summary)


if __name__ == '__main__':
    main()
