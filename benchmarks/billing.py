"""Выбор тарифа по времени; при неоднозначности не подменяем неизвестную стоимость нулём."""
from datetime import datetime, timedelta, timezone

from .common import price_usage


def period_at(moment, config):
    utc = moment.astimezone(timezone.utc)
    china = utc.astimezone(timezone(timedelta(hours=8)))
    calendar = config["billing_calendar"]
    if china.year != calendar["year"]:
        raise ValueError("Нет проверенного календаря праздников для года запуска")
    holiday = any(start <= china.date().isoformat() <= end
                  for start, end in calendar["holiday_ranges_china"])
    # Документация задаёт рабочие дни/часы в UTC, праздники — китайские даты.
    return "peak" if (utc.weekday() < 5 and not holiday and
                      (1 <= utc.hour < 4 or 6 <= utc.hour < 10)) else "off_peak"


def price_attempt(usage, started_at, finished_at, model, config):
    start, end = datetime.fromisoformat(started_at), datetime.fromisoformat(finished_at)
    periods = {period_at(start, config), period_at(end, config)}
    point = start.replace(second=0, microsecond=0) + timedelta(minutes=1)
    while point < end:
        periods.add(period_at(point, config))
        point += timedelta(minutes=1)
    if len(periods) != 1:
        return {"pricing_period": None, "pricing": None, "api_cost_usd": None,
                "cost_unknown_reason": "Вызов пересёк границу тарифов; нужна сверка списания"}
    period = periods.pop()
    pricing = model["pricing"][period]
    cost = price_usage(usage, pricing)
    return {"pricing_period": period, "pricing": pricing, "api_cost_usd": cost,
            "cost_unknown_reason": None if cost is not None else "Неполный/противоречивый usage; нужна сверка списания"}
