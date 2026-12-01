from openai.types.chat import ChatCompletionToolParam

from app.mcp_client.client import MCPTool
from app.mcp_server.reminders import ReminderArguments


def build_tools(
    discovered_tools: list[MCPTool],
) -> list[ChatCompletionToolParam]:
    tools: list[ChatCompletionToolParam] = []

    for tool in discovered_tools:
        if tool.name in (
            "get_schedule",
            "get_weather",
        ):
            tools.append(
                {
                    "type": "function",
                    "function": {
                        "name": tool.name,
                        "description": tool.description,
                        "parameters": tool.input_schema,
                    },
                }
            )

        elif tool.name == "add_reminder":
            tools.append(
                {
                    "type": "function",
                    "function": {
                        "name": "add_reminder",
                        "description": (
                            "Подготовить напоминание и показать пользователю "
                            "кнопки подтверждения и отмены. "
                            "Вызывай инструмент сразу, если известны "
                            "текст и время напоминания. "
                            "Не запрашивай подтверждение перед вызовом. "
                            "Время передаётся в формате ISO 8601 "
                            "с часовым поясом."
                        ),
                        "parameters": (ReminderArguments.model_json_schema()),
                    },
                }
            )

    return tools
