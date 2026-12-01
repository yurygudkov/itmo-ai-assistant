from app.agent.agent import AgentResult

TOOL_REASONS = {
    "get_schedule": ("Запрошены данные учебного расписания."),
    "get_weather": ("Запрошены актуальные погодные данные."),
    "add_reminder": ("Запрошено создание напоминания."),
}


def describe_decision(result: AgentResult) -> str:
    if result.status == "error":
        if not result.used_tools:
            return "Ошибка обработки запроса до выполнения инструментов."

        summary = "При обработке запроса возникла ошибка инструмента или агентного цикла."
        if result.audit_arguments:
            summary += " Аргументы: " + "; ".join(result.audit_arguments) + "."

        return summary
    if not result.used_tools:
        return "Ответ сформирован без вызова инструментов."

    reasons = [
        TOOL_REASONS.get(
            tool,
            "Запрошен внешний инструмент.",
        )
        for tool in result.used_tools
    ]

    if result.pending_action_id is not None:
        reasons.append("Ожидается подтверждение пользователя.")

    summary = " ".join(reasons)

    if result.audit_arguments:
        summary += " Аргументы: " + "; ".join(result.audit_arguments) + "."

    return summary
