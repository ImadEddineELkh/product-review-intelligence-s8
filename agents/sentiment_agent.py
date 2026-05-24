"""
agents/sentiment_agent.py
-------------------------
Specialist agent for sentiment analysis (W3).

Responsibility:
    Given a raw product review, call the BERT-backed
    ``sentiment_classifier`` tool and return its JSON verbatim. The
    agent is intentionally *not* allowed to guess sentiment on its own
    — the goal of Week 3 is to show how a CrewAI agent can delegate a
    well-defined sub-task to a deterministic tool.

Public API:
    ``build_sentiment_agent() -> Agent``
        Returns a configured CrewAI Agent ready to be wired into a Crew.
"""

from __future__ import annotations

from crewai import Agent
from dotenv import load_dotenv

from tools import SentimentAnalysisTool

load_dotenv()


def build_sentiment_agent() -> Agent:
    """Return a fresh Sentiment Analysis Specialist agent."""
    return Agent(
        role="Sentiment Analysis Specialist",
        goal=(
            "Analyse product review sentiment using the "
            "sentiment_classifier tool. Always call the tool — never "
            "guess."
        ),
        backstory=(
            "You are a domain expert who trusts the fine-tuned BERT "
            "classifier over any intuition. Your job is to feed the "
            "review to the tool and report its structured output to "
            "the rest of the crew."
        ),
        llm="gpt-4o-mini",
        tools=[SentimentAnalysisTool()],
        allow_delegation=False,
        verbose=False,
    )
