"""Правила диалога и преобразование вопросов в фильтры каталога."""

from __future__ import annotations

import re
import pymorphy3

morph = pymorphy3.MorphAnalyzer()
FIELDS = ("query", "year_from", "year_to", "pages_from", "pages_to", "age", "section", "subsection", "subsubsection", "cycle", "translation")
FALLBACK = "Я работаю с каталогом книг и могу искать, сравнивать книги и формировать рекомендации. С этим вопросом я помочь не могу."


def normalize(text: str) -> str:
    words = re.findall(r"[а-яёa-z]+|\d+", text.lower().replace("ё", "е"))
    return " ".join(morph.parse(word)[0].normal_form if word.isalpha() else word for word in words)


def contains(text: str, phrases: tuple[str, ...]) -> bool:
    return any(phrase in text for phrase in phrases)


def find_books(text: str, books) -> list[dict]:
    normalized = normalize(text)
    found = []
    for _, row in books.iterrows():
        title = str(row["Название"])
        if normalize(title) in normalized:
            found.append((len(normalize(title)), int(row["id"]), title))
    found.sort(reverse=True)
    # Исключаем вложенные названия: «Словарь русского языка» внутри полного названия.
    selected = []
    for _, book_id, title in found:
        if not any(normalize(title) in normalize(item["title"]) for item in selected):
            selected.append({"id": book_id, "title": title})
    return selected


def extract_filters(message: str, books, options: dict) -> tuple[dict[str, str], list[str]]:
    text = message.lower().replace("ё", "е")
    normalized = normalize(text)
    filters = {}
    errors = []
    for field, key in (("section", "sections"), ("subsection", "subsections"), ("subsubsection", "subsubsections")):
        matches = [value for value in options[key] if normalize(value) in normalized]
        if len(matches) == 1:
            filters[field] = matches[0]
        elif len(matches) > 1:
            errors.append(f"Уточните значение фильтра «{field}».")
    for field, words in (("cycle", ("цикл", "сери")), ("translation", ("перевод", "оригинал"))):
        if any(word in text for word in words):
            negative = bool(re.search(r"(?:не|без|исключи\w*)\s+(?:\w+\s+){0,2}(?:цикл\w*|сери\w*|перевод\w*)", text)) or "оригинал" in text
            filters[field] = "нет" if negative else "да"
    # Длинные операторы должны проверяться до входящих в них коротких.
    operator = r"не\s+больше|не\s+более|не\s+меньше|не\s+менее|больше|более|меньше|менее|после|до|от|с"
    pattern = rf"(?P<op>{operator})\s*(?P<num>\d+)\s*(?P<unit>страниц\w*|стр\.?|год\w*|лет|г\.)"
    for match in re.finditer(pattern, text):
        op, number, unit = match.group("op", "num", "unit")
        op = " ".join(op.split())
        number = int(number)
        field = "pages" if unit.startswith(("страниц", "стр")) else "year"
        if op in ("не больше", "не более", "до"):
            key, value = field + "_to", number
        elif op in ("меньше", "менее"):
            key, value = field + "_to", number - 1
        elif op in ("не меньше", "не менее", "от", "с"):
            key, value = field + "_from", number
        else:
            key, value = field + "_from", number + 1
        if key in filters and filters[key] != str(value):
            errors.append("Уточните числовое ограничение.")
        filters[key] = str(value)
    age = re.search(r"(?:возраст\w*\s*(?:ограничени\w*)?\s*(?:равно|от|:)?\s*)(\d+)\s*\+?|\b(\d+)\s*\+", text)
    if age:
        filters["age"] = age.group(1) or age.group(2)
        if int(filters["age"]) not in options["ages"]:
            errors.append("Укажите существующее возрастное ограничение: " + ", ".join(f"{a}+" for a in options["ages"]) + ".")
    found = find_books(message, books)
    if len(found) == 1:
        filters["query"] = found[0]["title"]
    else:
        authors = set()
        for author in books["Автор"]:
            for name in re.split(r"[,;]", str(author)):
                surname = name.strip().split()[0].split(".")[0]
                if len(surname) > 2 and normalize(surname) in normalized:
                    authors.add(surname)
        if len(authors) == 1:
            filters["query"] = authors.pop()
        elif len(authors) > 1:
            errors.append("Уточните автора.")
    if re.search(r"\d", text) and not any(key in filters for key in ("year_from", "year_to", "pages_from", "pages_to", "age")) and not found:
        errors.append("Не удалось определить числовое ограничение. Укажите, например, «не больше 300 страниц».")
    return filters, errors


def process_message(message, scope, state, books, recommender, options, search_books, apply_feedback):
    message = message.strip()
    chat = state.setdefault("chat", {"filters": {field: "" for field in FIELDS}, "history": [], "actions": []})
    if not message or len(message) > 500:
        return {"reply": "Введите вопрос длиной от 1 до 500 символов."}
    text = message.lower().replace("ё", "е")
    normalized = normalize(message)
    found = find_books(message, books)
    reply, submit, search_requested, reset_chat = FALLBACK, False, False, False
    old_filters = chat["filters"].copy()
    undo = contains(text, ("отмени", "вернись на шаг", "верни предыдущее", "восстанови предыдущее", "откати", "удали последнюю реакцию"))
    if undo:
        if chat["actions"]:
            action = chat["actions"][-1]
            if action["type"] == "reaction" and (
                (action["current"] and state[action["current"]].get(action["book_id"]) != action["current_timestamp"])
                or (not action["current"] and (action["book_id"] in state["likes"] or action["book_id"] in state["dislikes"]))
            ):
                reply = "Реакция была изменена после действия в чате; автоматически отменить его нельзя."
                chat["history"].extend([{"role": "user", "text": message}, {"role": "assistant", "text": reply}])
                return {"reply": reply, "submit": False, "filters": chat["filters"]}
            chat["actions"].pop()
            if action["type"] == "filters":
                chat["filters"] = action["previous"]
            else:
                book_id = action["book_id"]
                state["likes"].pop(book_id, None)
                state["dislikes"].pop(book_id, None)
                if action["previous"]:
                    state[action["previous"]][book_id] = action["timestamp"]
            reply, submit = "Последнее действие чата отменено.", True
        else:
            reply = "В чате нет действий для отмены."
    elif contains(text, ("очисти чат", "очистить чат", "начни диалог заново", "начать диалог заново", "очисти историю команд", "очистить историю команд")):
        chat["history"].clear()
        chat["actions"].clear()
        chat["filters"] = {field: "" for field in FIELDS}
        reply, reset_chat = "Диалог и фильтры очищены; лайки и дизлайки сохранены.", True
    elif contains(text, ("купи", "закажи", "оплати", "скачай", "доставь", "напиши сочинение", "напиши рассказ", "напиши рецензию", "перескажи", "переведи текст", "личное мнение", "реши задачу")):
        pass
    elif contains(text, ("сравни", "сопоставь", "отличаются", "различие между", "отличие между", "сходство между", "общего между", "похожи", "степень сходства", "признакам различаются")) and not contains(text, ("похожие на", "похожую на", "похожих на")):
        if len(found) != 2:
            reply = "Укажите точные названия двух книг из каталога."
        else:
            first, second = (books.loc[books["id"] == item["id"]].iloc[0] for item in found)
            fields = ("Автор", "Раздел", "Подраздел", "Подподраздел", "Год публикации", "Кол-во страниц (объём)", "Возрастное ограничение", "Часть цикла", "Перевод")
            details = "; ".join(f"{field}: {first[field]} / {second[field]}" for field in fields)
            reply = f"«{found[0]['title']}» / «{found[1]['title']}»: {details}. Сходство: {recommender.similarity(found[0]['id'], found[1]['id']):.3f}."
    elif contains(text, ("убери лайк", "убери дизлайк", "сними лайк", "сними дизлайк", "удали лайк", "удали дизлайк")):
        if len(found) != 1:
            reply = "Укажите точное название одной книги из каталога."
        else:
            book_id = found[0]["id"]
            previous = "dislikes" if "дизлайк" in text else "likes"
            if book_id not in state[previous]:
                reply = f"Для книги «{found[0]['title']}» указанная реакция не установлена."
            else:
                timestamp = state[previous].pop(book_id)
                chat["actions"].append({"type": "reaction", "book_id": book_id, "previous": previous, "timestamp": timestamp, "current": None, "current_timestamp": None})
                reply, submit = f"Реакция на книгу «{found[0]['title']}» удалена.", True
    elif contains(text, ("поставь лайк", "поставь дизлайк", "мне нравится", "мне не нравится", "отметь как понрав", "отметь как непонрав", "больше не показывай")):
        if len(found) != 1:
            reply = "Укажите точное название одной книги из каталога."
        else:
            book_id = found[0]["id"]
            previous = "likes" if book_id in state["likes"] else "dislikes" if book_id in state["dislikes"] else None
            timestamp = state[previous][book_id] if previous else None
            negative = contains(text, ("дизлайк", "непонрав", "больше не показывай")) or re.search(r"\bне\s+нравится\b", text)
            action = "dislike" if negative else "like"
            apply_feedback(state, book_id, action)
            current = f"{action}s"
            chat["actions"].append({"type": "reaction", "book_id": book_id, "previous": previous, "timestamp": timestamp, "current": current, "current_timestamp": state[current][book_id]})
            reply = f"Для книги «{found[0]['title']}» поставлен {'лайк' if action == 'like' else 'дизлайк'}."
            submit = True
    elif contains(text, ("что такое", "что означает", "что значит", "что обозначает", "что понимается под", "что подразумевается под", "какие бывают", "на какие виды", "на какие категории")):
        if "цикл" in text:
            reply = "Часть цикла — признак того, что книга входит в серию произведений."
        elif "возраст" in text:
            reply = "Возрастное ограничение обозначает маркировку книги: 0+, 6+, 12+, 16+ или 18+."
        elif "справоч" in text:
            reply = "Справочная литература предназначена для поиска сведений; в каталоге представлены словари и энциклопедии."
        elif "научн" in text:
            reply = "Научная литература в каталоге делится на справочную и предметную."
        elif "проз" in text or "жанр" in text:
            reply = "В художественной прозе каталога представлены фэнтези, детективы и романы."
        else:
            reply = "В каталоге есть художественная, научная и образовательная литература; уточните интересующую категорию."
    elif contains(text, ("что умеет", "какие функции", "какие возможности", "можно ли", "могу ли", "что я могу", "есть ли возможность", "как пользоваться", "как воспользоваться", "как работает приложение")):
        reply = "Приложение ищет книги по названию, автору и признакам, учитывает лайки и дизлайки, формирует рекомендации и сравнивает книги. В чате можно изменить фильтры и реакции и отменить последнее действие чата."
    elif contains(text, ("сбрось фильтр", "сбрось все фильтры", "сними фильтр", "отключи фильтр", "сними ограничение")):
        targets = {"возраст": ("age",), "год": ("year_from", "year_to"), "страниц": ("pages_from", "pages_to"), "жанр": ("subsubsection",), "раздел": ("section", "subsection", "subsubsection"), "перевод": ("translation",), "цикл": ("cycle",), "автор": ("query",), "названи": ("query",)}
        selected = [field for word, fields in targets.items() if word in text for field in fields]
        if not selected and not contains(text, ("все", "фильтры", "ограничения")):
            reply = "Уточните, какой фильтр сбросить, или попросите сбросить все фильтры."
        else:
            for field in selected or FIELDS:
                chat["filters"][field] = ""
            chat["actions"].append({"type": "filters", "previous": old_filters})
            reply, submit = "Фильтры сброшены. Показываю обновлённый результат.", True
    elif contains(text, ("найди", "поищи", "отыщи", "подбери", "посоветуй", "порекомендуй", "предложи подборку", "составь список", "что почитать", "что прочитать", "что посоветуешь", "что порекомендуешь", "хочу почитать", "установи фильтр", "примени фильтр", "измени фильтр", "установи ограничение", "показывай только", "больше не показывай")):
        if contains(text, ("похожие на", "похожую на", "похожих на")):
            reply = "Поиск похожих на конкретную книгу пока не поддерживается. Можно оценить книгу и открыть персональные рекомендации."
        else:
            extracted, errors = extract_filters(message, books, options)
            new_filters = {**old_filters, **extracted}
            if not errors:
                _, errors = search_books(new_filters)
            if errors:
                reply = " ".join(errors)
            elif not extracted and contains(text, ("установи", "примени", "измени", "показывай только", "больше не показывай")):
                reply = "Не удалось определить фильтр. Уточните условие."
            else:
                chat["filters"] = new_filters
                if new_filters != old_filters:
                    chat["actions"].append({"type": "filters", "previous": old_filters})
                if scope == "recommendations" and (state["likes"] or state["dislikes"]):
                    reply = "Показываю книги с учётом фильтров в порядке рекомендаций."
                else:
                    reply = "Показываю книги с учётом фильтров в порядке каталога."
                submit = True
                search_requested = True
    chat["history"].extend([{"role": "user", "text": message}, {"role": "assistant", "text": reply}])
    chat["history"] = chat["history"][-100:]
    return {"reply": reply, "submit": submit, "filters": chat["filters"], "search_requested": search_requested, "reset_chat": reset_chat}
