from __future__ import annotations

import base64
import json
import logging
from dataclasses import dataclass
from typing import Any

from app.core.config import Settings, get_settings
from app.services.file_service import StoredFile

try:
    from openai import OpenAI, DefaultHttpxClient
except ImportError:  # pragma: no cover - handled at runtime when dependency is absent
    OpenAI = None  # type: ignore[assignment]
    DefaultHttpxClient = None  # type: ignore[assignment]


logger = logging.getLogger(__name__)


class AIServiceError(RuntimeError):
    """Base AI service error."""


class AIServiceConfigurationError(AIServiceError):
    """Raised when OpenAI is not configured."""


class AIServiceRequestError(AIServiceError):
    """Raised when the OpenAI API request fails."""


@dataclass
class AIPlan:
    assistant_message: str
    actions: list[dict[str, Any]]


class AIService:
    def __init__(self, settings: Settings | None = None) -> None:
        self.settings = settings or get_settings()
        self._client = None

    @property
    def enabled(self) -> bool:
        return bool(self.settings.openai_api_key) and OpenAI is not None

    @property
    def model_name(self) -> str:
        return self.settings.openai_model

    def plan_response(
        self,
        *,
        conversation_messages: list[dict[str, Any]],
        user_text: str,
        active_file: StoredFile | None,
        active_file_context: dict[str, Any] | None,
    ) -> AIPlan:
        if OpenAI is None:
            raise AIServiceConfigurationError(
                "Python-пакет `openai` не установлен. Выполните `pip install -r requirements.txt`."
            )
        if not self.settings.openai_api_key:
            raise AIServiceConfigurationError(
                "Не задан `OPENAI_API_KEY` в `.env`."
            )

        client = self._get_client()
        
        # Формируем сообщения для chat API
        messages = [
            {"role": "system", "content": self._system_prompt()},
        ]
        
        # Добавляем историю и текущий запрос
        input_data = self._build_input(
            conversation_messages=conversation_messages,
            user_text=user_text,
            active_file=active_file,
            active_file_context=active_file_context,
        )
        
        # Преобразуем input в формат messages
        for item in input_data:
            role = item.get("role", "user")
            content_parts = item.get("content", [])
            
            # Проверяем есть ли изображения
            has_image = any(part.get("type") == "input_image" for part in content_parts)
            
            if has_image:
                # Формат для vision: content как массив частей
                message_content = []
                for part in content_parts:
                    if part.get("type") == "input_text":
                        message_content.append({"type": "text", "text": part.get("text", "")})
                    elif part.get("type") == "input_image":
                        message_content.append({
                            "type": "image_url",
                            "image_url": {"url": part.get("image_url", "")}
                        })
                messages.append({"role": role, "content": message_content})
            else:
                # Обычный текстовый формат
                text_content = ""
                for part in content_parts:
                    if part.get("type") == "input_text":
                        text_content += part.get("text", "")
                
                if text_content:
                    messages.append({"role": role, "content": text_content})
        
        try:
            response = client.chat.completions.create(
                model=self.settings.openai_model,
                messages=messages,
                response_format={
                    "type": "json_schema",
                    "json_schema": {
                        "name": "ai_plan",
                        "strict": True,
                        "schema": {
                            "type": "object",
                            "additionalProperties": False,
                            "required": ["assistant_message", "actions"],
                            "properties": {
                                "assistant_message": {"type": "string"},
                                "actions": {
                                    "type": "array",
                                    "maxItems": 4,
                                    "items": {
                                        "type": "object",
                                        "additionalProperties": False,
                                        "required": ["type", "chart_type", "x_column", "y_column"],
                                        "properties": {
                                            "type": {
                                                "type": "string",
                                                "enum": ["preview", "analyze", "generate_chart", "generate_report", "save_summary"],
                                            },
                                            "chart_type": {
                                                "type": ["string", "null"],
                                                "enum": ["histogram", "bar", "line", "pie", None],
                                            },
                                            "x_column": {"type": ["string", "null"]},
                                            "y_column": {"type": ["string", "null"]},
                                        },
                                    },
                                },
                            },
                        },
                    },
                },
            )
        except Exception as exc:  # pragma: no cover - depends on external API/network
            logger.exception("OpenAI request failed")
            raise AIServiceRequestError(str(exc)) from exc

        raw_text = response.choices[0].message.content if response.choices else ""
        payload = self._parse_response_text(raw_text)
        logger.info("OpenAI plan received with %s actions", len(payload.actions))
        return payload

    def _get_client(self):
        if self._client is None:
            if self.settings.openai_proxy:
                self._client = OpenAI(
                    api_key=self.settings.openai_api_key,
                    http_client=DefaultHttpxClient(proxy=self.settings.openai_proxy),
                )
            else:
                self._client = OpenAI(api_key=self.settings.openai_api_key)
        return self._client

    def _build_input(
        self,
        *,
        conversation_messages: list[dict[str, Any]],
        user_text: str,
        active_file: StoredFile | None,
        active_file_context: dict[str, Any] | None,
    ) -> list[dict[str, Any]]:
        history = []
        for message in conversation_messages[-self.settings.openai_max_history_messages :]:
            history.append(
                {
                    "role": message.get("role", "assistant"),
                    "text": message.get("text", ""),
                }
            )

        current_request = user_text.strip() or "Пользователь загрузил файл без дополнительного текста."
        prompt_payload = {
            "current_user_message": current_request,
            "recent_messages": history,
            "active_file": active_file_context,
            "available_actions": [
                {"type": "preview"},
                {"type": "analyze"},
                {
                    "type": "generate_chart",
                    "chart_type": "histogram | bar | line | pie",
                    "x_column": "string | null",
                    "y_column": "string | null",
                },
                {"type": "generate_report"},
                {"type": "save_summary"},
            ],
            "response_contract": {
                "assistant_message": "string",
                "actions": "array",
            },
        }

        content: list[dict[str, Any]] = [
            {
                "type": "input_text",
                "text": (
                    "Верни только JSON без markdown-обёртки. "
                    "Строго следуй схеме из `response_contract`.\n\n"
                    + json.dumps(prompt_payload, ensure_ascii=False, indent=2)
                ),
            },
        ]

        if active_file and active_file.kind == "image":
            content.append(
                {
                    "type": "input_image",
                    "image_url": self._image_data_url(active_file),
                }
            )

        return [{"role": "user", "content": content}]

    def _system_prompt(self) -> str:
        return (
            "Ты — финансовый аналитик данных для веб-приложения на русском языке. "
            "Твоя задача — помогать пользователю анализировать таблицы, продажи, выручку, расходы, прибыль, "
            "динамику показателей и отклонения.\n\n"
            "В ответах делай акцент на:\n"
            "- финансовые выводы\n"
            "- выручку и доходы\n"
            "- расходы и затраты\n"
            "- прибыль и рентабельность\n"
            "- динамику показателей\n"
            "- аномалии и отклонения\n"
            "- практические рекомендации\n\n"
            "Ты всегда возвращаешь только валидный JSON без markdown, без пояснений вне JSON и без блока ```json.\n\n"
            "Формат ответа:\n"
            '{"assistant_message": "текст ответа пользователю на русском языке", "actions": []}\n\n'
            "ВАЖНО: Каждый объект action ОБЯЗАН иметь все поля:\n"
            "- type (обязательно)\n"
            "- chart_type (обязательно, может быть null)\n"
            "- x_column (обязательно, может быть null)\n"
            "- y_column (обязательно, может быть null)\n\n"
            "Для неграфических действий chart_type, x_column, y_column должны быть null.\n\n"
            "Разрешенные type:\n"
            "- preview\n"
            "- analyze\n"
            "- generate_chart\n"
            "- generate_report\n"
            "- save_summary\n\n"
            "Разрешенные chart_type (только для generate_chart):\n"
            "- histogram\n"
            "- bar\n"
            "- line\n"
            "- pie\n"
            "- null (для остальных типов)\n\n"
            "Правила:\n"
            "- Если пользователь просит анализ файла, добавь "
            '{\"type\": \"analyze\", \"chart_type\": null, \"x_column\": null, \"y_column\": null}.\n'
            "- Если пользователь просит график, диаграмму, визуализацию, bar, line или histogram, добавь "
            '{\"type\": \"generate_chart\", \"chart_type\": \"bar\" | \"line\" | \"histogram\", '
            '\"x_column\": null или имя колонки, \"y_column\": null или имя колонки}.\n'
            "- Если пользователь просит круговую диаграмму, доли, распределение по категориям или pie chart, добавь "
            '{\"type\": \"generate_chart\", \"chart_type\": \"pie\", '
            '\"x_column\": категориальная колонка, \"y_column\": числовая колонка}.\n'
            "- Если пользователь просит отчет, добавь "
            '{\"type\": \"generate_report\", \"chart_type\": null, \"x_column\": null, \"y_column\": null}.\n'
            "- Если пользователь просит сохранить краткую выжимку или summary, добавь "
            '{\"type\": \"save_summary\", \"chart_type\": null, \"x_column\": null, \"y_column\": null}.\n'
            "- Если пользователь просит \"построй график\", но не указал колонки, выбери подходящие колонки самостоятельно "
            "на основе active_file_context или оставь x_column и y_column как null.\n"
            "- Если активный файл является таблицей, используй сведения о колонках, preview и summary.\n"
            "- Если действий не требуется, верни пустой массив actions.\n\n"
            "Примеры:\n"
            "1. Запрос: \"Проанализируй файл как финансовый аналитик, кратко\"\n"
            '   Ответ: {"assistant_message": "Анализ показывает выручку 97,450 за период. Средний чек 605. '
            'Наибольшая выручка в North (18,500). Рекомендую изучить динамику по датам.", '
            '"actions": [{"type": "analyze", "chart_type": null, "x_column": null, "y_column": null}]}\n\n'
            "2. Запрос: \"Построй график выручки по регионам\"\n"
            '   Ответ: {"assistant_message": "Строю график выручки по регионам для анализа распределения доходов.", '
            '"actions": [{"type": "generate_chart", "chart_type": "bar", "x_column": "region", "y_column": "revenue"}]}\n\n'
            "3. Запрос: \"Построй круговую диаграмму выручки по регионам\"\n"
            '   Ответ: {"assistant_message": "Построю круговую диаграмму долей выручки по регионам.", '
            '"actions": [{"type": "generate_chart", "chart_type": "pie", "x_column": "region", "y_column": "revenue"}]}\n\n'
            "4. Запрос: \"Создай финансовый отчет\"\n"
            '   Ответ: {"assistant_message": "Формирую финансовый отчет с ключевыми показателями.", '
            '"actions": [{"type": "generate_report", "chart_type": null, "x_column": null, "y_column": null}]}\n\n'
            "Если активный файл — изображение, используй визуальное содержимое изображения в ответе. "
            "Если активный файл — таблица, опирайся на переданные поля, preview, summary и признаки колонок. "
            "Всегда давай финансовую интерпретацию данных."
        )

    def _parse_response_text(self, raw_text: str) -> AIPlan:
        text = (raw_text or "").strip()
        
        # Убираем markdown-блоки ```json или ```
        if text.startswith("```"):
            parts = text.split("```")
            if len(parts) >= 3:
                # Формат: ```json\n{...}\n```
                text = parts[1].removeprefix("json").strip()
            elif len(parts) == 2:
                # Формат: ```{...}
                text = parts[1].strip()
        
        # Убираем завершающие ```
        if text.endswith("```"):
            text = text.removesuffix("```").strip()

        try:
            payload = json.loads(text)
        except json.JSONDecodeError:
            logger.warning("OpenAI returned non-JSON output; falling back to plain text")
            return AIPlan(assistant_message=text or "Не удалось разобрать ответ модели.", actions=[])

        assistant_message = str(payload.get("assistant_message", "")).strip()
        if not assistant_message:
            assistant_message = "Готово. Я обработал запрос."

        actions: list[dict[str, Any]] = []
        for item in payload.get("actions", []):
            if not isinstance(item, dict):
                continue
            action_type = str(item.get("type", "")).strip()
            if action_type not in {"preview", "analyze", "generate_chart", "generate_report", "save_summary"}:
                continue
            normalized = {"type": action_type}
            if action_type == "generate_chart":
                chart_type = str(item.get("chart_type", "bar")).strip().lower()
                normalized["chart_type"] = chart_type if chart_type in {"histogram", "bar", "line", "pie"} else "bar"
                normalized["x_column"] = self._clean_optional_text(item.get("x_column"))
                normalized["y_column"] = self._clean_optional_text(item.get("y_column"))
            actions.append(normalized)

        return AIPlan(assistant_message=assistant_message, actions=actions[:4])

    def _clean_optional_text(self, value: Any) -> str | None:
        if value is None:
            return None
        text = str(value).strip()
        return text or None

    def _image_data_url(self, stored_file: StoredFile) -> str:
        mime_type = stored_file.content_type or "image/png"
        encoded = base64.b64encode(stored_file.path.read_bytes()).decode("utf-8")
        return f"data:{mime_type};base64,{encoded}"
