"""Границы ячеек исходного DOC в тексте после конвертации."""
import re


def legacy_cell_offsets(raw, text):
    """Границы ячеек DOC, потерянные при преобразовании textutil.

    Используем только непрерывные таблицы UTF-16LE, для которых весь видимый
    текст таблицы или группы дат совпал однозначно. Из бинарного файла не
    переносим текст в карточку, сохраняем только координаты в распознанном TXT.
    """
    if b"\x07\x00\x07\x00" not in raw:
        return []
    compact = "".join(text.split())
    result = []
    binary = raw.decode("utf-16le", errors="replace")
    for title in re.finditer(r"(?im)(?:^|[\r\n])\s*спецификация[ \t]*[\r\n]+\s*", binary):
        data = binary[title.end():title.end() + 250000]
        end = re.search(r"\x07\x07\s*(?:итого|всего)\b", data, re.I)
        if not end or "\x07" not in data[:200]:
            continue
        cells = ["".join(c.split()) for c in data[:end.start()].split("\x07")]
        needle = "".join(cells)
        if len(needle) < 20 or not re.search(r"кол-во|количество", needle[:1200], re.I):
            continue
        pos = compact.find(needle)
        if pos < 0 or compact.find(needle, pos + 1) >= 0:
            continue
        bounds = [pos]
        for cell in cells:
            bounds.append(bounds[-1] + len(cell))
        result.append(bounds)
    # При конвертации DOC последняя дата этапа может склеиться с количеством
    # следующей строки. Граница надёжна только для трёх отдельных ячеек.
    date_cell = r"\s*(\d{2}\.\d{2}\.\d{4})\s*\x07"
    for row in re.finditer(r"(?<=\x07)" + date_cell * 3, binary):
        needle = "".join(row.groups())
        pos = compact.find(needle)
        if pos >= 0 and compact.find(needle, pos + 1) < 0:
            result.append([pos, pos + 10, pos + 20, pos + 30])
    if not result:
        return []
    positions = {i: None for bounds in result for i in bounds}
    compact_index = 0
    for i, char in enumerate(text):
        if not char.isspace():
            if compact_index in positions:
                positions[compact_index] = i
            compact_index += 1
    positions[compact_index] = len(text)
    return [[positions[i] for i in bounds] for bounds in result]
