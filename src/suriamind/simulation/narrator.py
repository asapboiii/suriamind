"""Optional: DeepSeek writes a short plain-language note for each daily report.

One LLM call per simulated day, so a 3-day replay costs a fraction of a cent.
"""
from __future__ import annotations

from langchain_core.messages import HumanMessage, SystemMessage

from suriamind.agent.graph import get_llm

PROMPT = ("You are SuriaMind, writing to a non-technical homeowner in Malaysia. In at most two "
          "short sentences, explain what happened with their solar today and give one practical "
          "tip. Use RM for money. No greetings, no emojis.")


def make_llm_narrator(llm=None):
    llm = llm or get_llm()

    def narrate(day: dict) -> str:
        tomorrow = day["tomorrow_kwh"]
        tomorrow_txt = f"{tomorrow:.1f} kWh" if tomorrow is not None else "unknown"
        facts = (f"Date {day['date']}. Generated {day['solar']:.1f} kWh, used {day['load']:.1f} kWh, "
                 f"exported {day['exported']:.1f} kWh, bought {day['imported']:.1f} kWh from TNB, "
                 f"saved RM {day['savings_rm']:.2f}. Battery now {day['battery_pct']:.0f}%. "
                 f"Tomorrow's forecast: {tomorrow_txt}.")
        reply = llm.invoke([SystemMessage(content=PROMPT), HumanMessage(content=facts)])
        return str(reply.content).strip()[:400]

    return narrate
