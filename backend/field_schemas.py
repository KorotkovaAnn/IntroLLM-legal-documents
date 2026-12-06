"""Предметные схемы для структурированных ответов локальной модели."""
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field


class Evidence(BaseModel):
    clause_id: str
    quote: str = Field(description="Непрерывная дословная цитата из указанного фрагмента")


class Record(BaseModel):
    model_config = ConfigDict(extra="forbid")
    sources: list[Evidence] = Field(description="Цитаты, которые вместе подтверждают все заполненные поля записи")


class Party(Record):
    role: str = Field(title="Роль")
    name: str | None = Field(title="Наименование стороны", description="Название организации или ИП. null для пустого поля")


class Supply(Record):
    kind: Literal["Поставка товара"] = Field(title="Вид")
    supplier: str | None = Field(title="Кто поставляет")
    recipient: str | None = Field(title="Кому")
    goods: str = Field(title="Товар")
    quantity: str | None = Field(title="Количество")
    unit: str | None = Field(title="Единица измерения")


class Work(Record):
    kind: Literal["Выполнение работ"] = Field(title="Вид")
    contractor: str | None = Field(title="Кто выполняет")
    customer: str | None = Field(title="Для кого")
    work: str = Field(title="Работы")
    site: str | None = Field(title="Объект")
    result: str | None = Field(title="Передаваемый результат")


class Service(Record):
    kind: Literal["Оказание услуг"] = Field(title="Вид")
    provider: str | None = Field(title="Кто оказывает")
    customer: str | None = Field(title="Кому")
    services: str = Field(title="Услуги")
    object_serviced: str | None = Field(title="Что обслуживается")


class FixedPrice(Record):
    amount: str | None = Field(title="Общая фиксированная цена", description="Сумма с валютой из договора или null для пустого поля суммы")
    vat: str | None = Field(title="НДС", description="Только явно указанные сведения о НДС, относящиеся к общей цене")


class Deadline(Record):
    category: Literal["Действие договора", "Исполнение", "Приёмка", "Оплата"] = Field(title="Событие")
    action: str = Field(title="Действие")
    party: str | None = Field(title="Сторона")
    term: str = Field(title="Дата или период", description="Дословно, вместе с уточнениями о днях или иной единице времени")
    trigger: str | None = Field(title="От какого события отсчитывается")
    day_type: Literal["рабочие", "календарные", "банковские"] | None = Field(title="Вид дней", description="null при отсутствии явного уточнения")


class Sanction(Record):
    party: str = Field(title="Кто отвечает")
    breach: str = Field(title="Нарушение")
    consequence: str = Field(title="Санкция или последствие")
    amount_or_rate: str | None = Field(title="Размер или ставка")
    basis: str | None = Field(title="База расчёта")
    accrual: str | None = Field(title="Порядок начисления")
    limits: str | None = Field(title="Ограничения и исключения")


class Termination(Record):
    method: str = Field(title="Способ прекращения")
    initiator: str | None = Field(title="Инициатор")
    grounds: str | None = Field(title="Основание")
    procedure: str | None = Field(title="Действия и уведомление")
    notice_period: str | None = Field(title="Срок уведомления")
    effective: str | None = Field(title="Момент прекращения")
    consequences: str | None = Field(title="Последствия")


class DisputeRule(Record):
    kind: Literal["Суд", "До обращения в суд"] = Field(title="Этап")
    rule: str = Field(title="Суд, правило выбора или досудебное действие")
    response_term: str | None = Field(title="Срок ответа")


class Parties(BaseModel):
    records: list[Party]


class Subject(BaseModel):
    records: list[Supply | Work | Service]


class Deadlines(BaseModel):
    records: list[Deadline]


class Liability(BaseModel):
    records: list[Sanction]


class Terminations(BaseModel):
    records: list[Termination]


class Jurisdiction(BaseModel):
    records: list[DisputeRule]


class Price(BaseModel):
    price: FixedPrice | None = Field(description="Одна фиксированная общая цена или строка для неё. null, если обе отсутствуют")
