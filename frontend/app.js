const get = id => document.getElementById(id);
const input = get("file");
const regime = get("procurement-regime");
const drop = get("drop");
const statusLine = get("status");
let busy = false;
let pendingFile;
let documentId;
let chatHistory = [];

function message(text, error = false) {
  statusLine.textContent = text;
  statusLine.classList.toggle("error", error);
  statusLine.hidden = !text;
}

function element(tag, text) {
  const node = document.createElement(tag);
  node.textContent = text;
  return node;
}

const cardGroups = {
  parties: "Стороны", subject: "Предмет", price: "Цена", deadlines: "Сроки",
  liability: "Ответственность", termination: "Условия расторжения", jurisdiction: "Подсудность"
};

const views = ["text", "card", "risks", "chat"];

function setView(active) {
  for (const view of views) {
    get(view + "-view").hidden = view !== active;
    get("open-" + view).setAttribute("aria-pressed", String(view === active));
  }
}

for (const view of views) get("open-" + view).addEventListener("click", () => setView(view));

function showDocument(doc) {
  documentId = doc.document_id;
  chatHistory = [];
  get("chat-log").replaceChildren();
  get("chat-question").value = "";
  get("chat-send").disabled = false;
  get("chat-status").textContent = "";
  get("chat-index-notice").textContent = doc.index_notice || "";
  get("chat-index-notice").hidden = !doc.index_notice;
  get("risk-results").replaceChildren();
  get("risk-status").textContent = "";
  get("check-risks").disabled = false;
  setView("text");
  get("field-status").textContent = doc.card ? "" : "Чтобы заполнить карточку, нажмите «Извлечь сведения».";
  get("extract").disabled = false;
  const sections = document.createDocumentFragment();
  const links = document.createDocumentFragment();
  let currentSection;
  let section;
  for (const [index, clause] of doc.clauses.entries()) {
    const title = clause.section || "Текст договора";
    if (title !== currentSection) {
      currentSection = title;
      section = document.createElement("section");
      section.id = "section-" + index;
      section.append(element("h2", title));
      sections.append(section);
      const link = element("a", title);
      link.href = "#" + section.id;
      links.append(link);
    }
    const block = document.createElement("div");
    block.className = "clause";
    block.id = "clause-" + clause.id;
    block.dataset.start = clause.start;
    if (clause.number) block.append(element("small", "Пункт " + clause.number));
    block.append(element("p", clause.text));
    section.append(block);
  }
  get("toc").replaceChildren(links);
  get("clauses").replaceChildren(sections);
  showFields(doc.card?.groups);
  get("filename").textContent = doc.filename;
  get("summary").textContent = doc.procurement_regime + " · " + doc.format.toUpperCase() + " · Фрагментов в договоре: " + doc.clauses.length;
  const warning = get("warning");
  warning.hidden = !doc.pages_without_text.length;
  warning.textContent = warning.hidden ? "" : "Страницы без текстового слоя пропущены: " + doc.pages_without_text.join(", ");
  get("upload").hidden = true;
  get("reader").hidden = false;
  get("filename").focus();
}

function sourceLink(evidence, review) {
  const source = get("clause-" + evidence.clause_id);
  const label = source?.querySelector("small")?.textContent || source?.closest("section")?.querySelector("h2")?.textContent;
  const exact = Boolean(source && evidence.quote && (!review || Number.isInteger(evidence.start)));
  const link = element("a", exact ? "«" + evidence.quote + "»" : source ? "Открыть в договоре · " + label : "Открыть текст договора");
  link.href = source ? "#" + source.id : "#text-view";
  if (label) link.title = label;
  link.addEventListener("click", event => {
    event.preventDefault();
    setView("text");
    const oldMark = get("clauses").querySelector("mark");
    if (oldMark) oldMark.replaceWith(oldMark.textContent);
    let target = source || get("text-view");
    if (exact) {
      const paragraph = source.querySelector("p");
      const text = paragraph.textContent;
      const offset = evidence.start - Number(source.dataset.start);
      const candidate = Number.isInteger(offset) && offset >= 0
        ? Array.from(text).slice(0, offset).join("").length : -1;
      const index = candidate >= 0 && text.startsWith(evidence.quote, candidate)
        ? candidate : text.indexOf(evidence.quote);
      if (index >= 0) {
        target = element("mark", evidence.quote);
        paragraph.replaceChildren(text.slice(0, index), target, text.slice(index + evidence.quote.length));
      }
    }
    target.tabIndex = -1;
    target.focus({preventScroll: true});
    target.scrollIntoView({block: "center"});
  });
  if (exact || !evidence.quote) return link;
  const entry = document.createElement("div");
  entry.append(element("p", "Цитата модели* · «" + evidence.quote + "»"), link);
  return entry;
}

const fieldLabels = {
  role: "Сторона", name: "Наименование", kind: "Вид", goods: "Товар", quantity: "Количество",
  unit: "Единица измерения", supplier: "Поставщик", recipient: "Получатель", work: "Работы",
  site: "Объект", result: "Результат", contractor: "Подрядчик", customer: "Заказчик",
  services: "Услуги", provider: "Исполнитель", object_serviced: "Объект обслуживания",
  amount: "Цена договора", vat: "НДС", category: "Событие", action: "Действие", party: "Сторона",
  term: "Срок", trigger: "Отсчёт", day_type: "Вид дней", breach: "Нарушение",
  consequence: "Последствие", amount_or_rate: "Размер", basis: "База расчёта",
  accrual: "Начисление", limits: "Оговорки", method: "Способ прекращения", initiator: "Инициатор",
  grounds: "Основание", procedure: "Порядок", notice_period: "Уведомление", effective: "Когда прекращается",
  consequences: "Последствия", rule: "Условие", response_term: "Срок ответа"
};

function renderFact(key, fact, bucketKey) {
  const box = document.createElement("div");
  box.className = "fact";
  if (fact.review_reason) {
    box.classList.add("review");
    box.append(element("strong", "* Проверить в договоре"), element("p", fact.review_reason));
  }
  const attrs = fact.attributes;
  if (attrs) {
    const titleKey = {
      parties: "role", subject: attrs.goods ? "goods" : attrs.work ? "work" : "services",
      price: "amount", deadlines: "action", liability: "breach", termination: "method", jurisdiction: "kind"
    }[key];
    const title = attrs[titleKey] || (key === "price" ? "Общая цена не указана" : cardGroups[key]);
    box.append(element("h4", title));
    const list = document.createElement("dl");
    for (const [field, raw] of Object.entries(attrs)) {
      if (field === titleKey || field === bucketKey) continue;
      const value = raw ?? (key === "parties" && field === "name" ? "Не указано" : null);
      if (!value) continue;
      list.append(element("dt", fieldLabels[field] || field), element("dd", value));
    }
    if (list.children.length) box.append(list);
  } else {
    box.append(element("p", fact.value));
  }
  const sources = fact.sources || [fact];
  const quotes = document.createElement("details");
  quotes.className = "quotes";
  const refs = [...new Set(sources.map(s => {
    const block = get("clause-" + s.clause_id);
    return block?.querySelector("small")?.textContent || block?.closest("section")?.querySelector("h2")?.textContent;
  }).filter(Boolean))];
  quotes.append(element("summary", "Цитаты" + (refs.length ? " · " + refs.join(", ") : "")));
  if (sources.length) {
    for (const evidence of sources) quotes.append(sourceLink(evidence, fact.review_reason));
    box.append(quotes);
  } else if (fact.review_reason) {
    box.append(sourceLink({}, true));
  }
  return box;
}

function showFields(groups) {
  const content = document.createDocumentFragment();
  const labels = {
    pending: "Ожидает извлечения",
    found: "Цитаты найдены в договоре",
    partial: "Показана часть извлечённых условий",
    not_found: "В выбранных фрагментах сведений не найдено",
    unverified: "Цитаты не удалось подтвердить",
    error: "Не удалось получить ответ модели"
  };
  get("extract").textContent = groups ? "Извлечь заново" : "Извлечь сведения";
  for (const [key, name] of Object.entries(cardGroups)) {
    const group = groups?.[key];
    const reviews = group?.review_facts || [];
    const facts = [...(group?.facts || []), ...reviews];
    const panel = document.createElement("details");
    panel.className = "field-panel";
    panel.open = ["parties", "subject", "price"].includes(key);
    const heading = document.createElement("summary");
    const title = element("span", name);
    title.className = "panel-title";
    heading.append(title);
    if (facts.length) heading.append(element("small", String(facts.length)));
    panel.append(heading);
    const status = group?.status || "pending";
    let statusText = group?.summary || labels[status];
    if (reviews.length) {
      statusText = "* Проверить в договоре · " + reviews.length;
    } else if (group && !group.review_facts && ["partial", "unverified"].includes(status)) {
      statusText += ". Чтобы увидеть спорные записи, нажмите «Извлечь заново».";
    }
    const note = element("p", statusText);
    note.className = "group-status " + status;
    panel.append(note);

    const bucketKey = {deadlines: "category", liability: "party"}[key];
    const buckets = new Map();
    for (const fact of facts) {
      const bucket = bucketKey && fact.attributes?.[bucketKey];
      if (!buckets.has(bucket)) buckets.set(bucket, []);
      buckets.get(bucket).push(fact);
    }
    for (const [bucket, records] of buckets) {
      if (bucket) panel.append(element("h3", bucket));
      for (const fact of records) panel.append(renderFact(key, fact, bucketKey));
    }
    content.append(panel);
  }
  get("fields").replaceChildren(content);
}

get("extract").addEventListener("click", async () => {
  const id = documentId;
  get("extract").disabled = true;
  get("field-status").textContent = "Модель разбирает условия договора…";
  try {
    const response = await fetch("/documents/" + id + "/fields", {method: "POST"});
    const result = await response.json();
    if (documentId !== id) return;
    if (!response.ok) throw new Error(result.detail || "Не удалось извлечь сведения.");
    showFields(result.groups);
    get("field-status").textContent = "";
  } catch (error) {
    if (documentId === id) get("field-status").textContent = error.message;
  } finally {
    if (documentId === id) get("extract").disabled = false;
  }
});

async function upload(file) {
  if (busy || !file) return;
  pendingFile = null;
  if (!/\.(docx?|pdf)$/i.test(file.name)) return message("Выберите договор в формате DOC, DOCX или PDF.", true);
  if (!file.size || file.size > 20 * 1024 * 1024) return message(file.size ? "Размер файла превышает 20 МБ." : "Выбранный файл пуст.", true);
  if (!regime.value) {
    pendingFile = file;
    message("Файл «" + file.name + "» выбран. Укажите режим закупки для загрузки.");
    regime.focus();
    return;
  }
  busy = true;
  regime.disabled = get("choose").disabled = get("replace").disabled = true;
  message("Разбираем договор «" + file.name + "» и готовим поиск…");
  try {
    const body = new FormData();
    body.append("file", file);
    body.append("procurement_regime", regime.value);
    const response = await fetch("/analyze", { method: "POST", body });
    if (!response.ok) {
      const problem = await response.json().catch(() => ({}));
      throw new Error(typeof problem.detail === "string" ? problem.detail : "Сервер не смог обработать договор.");
    }
    showDocument(await response.json());
    message("");
  } catch (error) {
    message(error instanceof TypeError ? "Не удалось связаться с сервером. Попробуйте ещё раз." : error.message, true);
  } finally {
    busy = false;
    regime.disabled = get("choose").disabled = get("replace").disabled = false;
  }
}

get("choose").addEventListener("click", () => input.click());
regime.addEventListener("change", () => upload(pendingFile));
get("replace").addEventListener("click", () => {
  documentId = null;
  regime.value = "";
  message("");
  get("reader").hidden = true;
  get("upload").hidden = false;
  regime.focus();
});
input.addEventListener("change", () => {
  const selected = input.files[0];
  input.value = "";
  upload(selected);
});
drop.addEventListener("dragover", event => {
  event.preventDefault();
  drop.classList.add("drag");
});
drop.addEventListener("dragleave", event => {
  if (!drop.contains(event.relatedTarget)) drop.classList.remove("drag");
});
drop.addEventListener("drop", event => {
  event.preventDefault();
  drop.classList.remove("drag");
  if (busy) return;
  if (event.dataTransfer.files.length !== 1) return message("Перетащите один договор.", true);
  upload(event.dataTransfer.files[0]);
});

function riskSources(title, refs) {
  const details = document.createElement("details");
  details.className = "risk-sources";
  details.append(element("summary", title + " · " + refs.length));
  for (const ref of refs) {
    const entry = document.createElement("div");
    entry.className = "risk-excerpt";
    let link;
    if (ref.clause_id) {
      link = sourceLink(ref, false);
      if (link.tagName === "A") link.textContent = link.title || "Открыть пункт " + ref.clause_id;
    } else {
      link = element("a", ref.act + " · " + ref.citation + " · ред. " + ref.edition_date);
      link.href = ref.source_url;
      link.target = "_blank";
      link.rel = "noopener noreferrer";
    }
    entry.append(link, element("blockquote", ref.quote));
    details.append(entry);
  }
  return details;
}

function appendRiskExplanation(panel, check) {
  // Провайдер иногда вставляет Markdown и ID источников даже при структурированном ответе.
  const refs = [...check.sources, ...check.norms, ...(check.available_sources || [])];
  const text = check.explanation
    .replace(/\[([^\]\n]+)@(\d+)\]/g, (_, key) => {
      if (key.startsWith("п.")) return "п. " + key.slice(2);
      const ref = refs.find(r => r.norm_id === key);
      return ref ? ref.act + ", " + ref.citation : key;
    })
    .replace(/\*\*([^*]+)\*\*/g, "$1")
    .replace(/(?:^|\s)\*\s+/g, "\n• ").trim();
  if (text.length <= 420) {
    panel.append(element("p", text));
    return;
  }
  const sentences = Array.from(new Intl.Segmenter("ru", {granularity: "sentence"}).segment(text));
  const lead = sentences[0]?.segment.trim() || text;
  const preview = lead.length <= 320 ? lead : lead.slice(0, 315).replace(/\s+\S*$/, "") + "…";
  panel.append(element("p", preview));
  const full = document.createElement("details");
  full.className = "risk-explanation";
  full.append(element("summary", "Полное пояснение"), element("p", text));
  panel.append(full);
}

function renderRisk(check) {
  const panel = document.createElement("section");
  panel.className = "risk-panel";
  panel.dataset.status = check.status;
  const labels = {risk_found: "Риск выявлен", not_found: "Признаков риска не выявлено",
                  insufficient: "Недостаточно данных", missing: "Недостаточно данных",
                  conflict: "Противоречие в источниках", references: "Требуется сверка цитат",
                  technical: "Ошибка проверки"};
  const head = document.createElement("div");
  head.className = "risk-head";
  const badge = element("span", labels[check.issue_kind] || labels[check.status]);
  badge.className = "risk-status-label";
  head.append(element("h3", check.risk_type), badge);
  panel.append(head);
  appendRiskExplanation(panel, check);
  if (check.sources.length) panel.append(riskSources("Пункты договора", check.sources));
  if (check.norms.length) panel.append(riskSources("Правовые нормы", check.norms));
  if (check.available_sources?.length) panel.append(riskSources("Дополнительные материалы", check.available_sources));
  return panel;
}

get("check-risks").addEventListener("click", async () => {
  const id = documentId;
  const button = get("check-risks");
  button.disabled = true;
  get("risk-results").replaceChildren();
  get("risk-status").textContent = "Проверяем три риска по договору и нормам закона…";
  try {
    const response = await fetch("/documents/" + id + "/risks", {method: "POST"});
    const result = await response.json();
    if (documentId !== id) return;
    if (!response.ok) throw new Error(result.detail || "Не удалось выполнить проверку.");
    get("risk-results").replaceChildren(...result.checks.map(renderRisk));
    get("risk-status").textContent = "";
  } catch (error) {
    if (documentId === id) get("risk-status").textContent = error.message;
  } finally {
    if (documentId === id) button.disabled = false;
  }
});

get("chat-form").addEventListener("submit", async event => {
  event.preventDefault();
  const id = documentId;
  const question = get("chat-question").value.trim();
  if (!question || !id || get("chat-send").disabled) return;
  get("chat-send").disabled = true;
  get("chat-status").textContent = "Готовим ответ…";
  const turn = document.createElement("section");
  turn.append(element("h3", question));
  get("chat-log").append(turn);
  get("chat-question").value = "";
  try {
    const response = await fetch("/ask", {method: "POST", headers: {"Content-Type": "application/json"},
      body: JSON.stringify({document_id: id, question, history: chatHistory})});
    const result = await response.json();
    if (id !== documentId) return;
    if (!response.ok) throw new Error(typeof result.detail === "string" ? result.detail : "Не удалось получить ответ.");
    for (const part of result.parts) {
      turn.append(element("p", part.text));
      for (const source of part.sources) {
        const quote = sourceLink(source, false);
        if (quote.title) quote.prepend(quote.title + " · ");
        turn.append(quote);
      }
    }
    if (result.notice) turn.append(element("p", result.notice));
    if (result.related_sources?.length) {
      const sources = riskSources("Найденные пункты договора", result.related_sources);
      sources.open = !result.parts.length;
      turn.append(sources);
    }
    const answer = [...result.parts.map(part => part.text), result.notice].filter(Boolean).join(" ");
    chatHistory = [...chatHistory, {question, answer: answer.slice(0, 4000)}].slice(-4);
    get("chat-status").textContent = "";
  } catch (error) {
    if (id === documentId) {
      turn.append(element("p", error.message));
      get("chat-status").textContent = "";
      if (!get("chat-question").value) get("chat-question").value = question;
    }
  } finally {
    if (id === documentId) get("chat-send").disabled = false;
  }
});
