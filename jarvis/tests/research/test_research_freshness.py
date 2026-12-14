from datetime import date
from types import SimpleNamespace
from unittest.mock import MagicMock

from jarvis.agents.research.executor import ResearchExecutor
from jarvis.agents.research.models import ResearchMode, ResearchState
from jarvis.agents.research.search.tavily import TavilySearchResponse


def test_current_research_search_keeps_the_full_request_and_as_of_date():
    task = "Find the latest official NASA Artemis II status and planned launch window"
    plan = SimpleNamespace(
        freshness_requirement="current", task_type="CURRENT_RESEARCH",
    )
    state = ResearchState(task=task, mode=ResearchMode.SIMPLE_FACTUAL, plan=plan)
    executor = ResearchExecutor(llm=MagicMock(), search_tool=MagicMock())

    query = executor._freshness_qualified_query(task, state)

    assert task in query
    assert date.today().isoformat() in query
    assert "official primary sources" in query
    assert "publication/update dates" in query


def test_simple_current_search_uses_advanced_depth_and_more_results():
    task = "Find the latest official NASA Artemis II status"
    plan = SimpleNamespace(subject="Artemis II", freshness_requirement="current", task_type="CURRENT_RESEARCH")
    state = ResearchState(task=task, mode=ResearchMode.SIMPLE_FACTUAL, plan=plan)
    search = MagicMock()
    search.search.return_value = TavilySearchResponse(query=task, results=[])
    executor = ResearchExecutor(llm=MagicMock(), search_tool=search)

    executor._execute_simple(state)

    query = search.search.call_args_list[0].args[0]
    assert task in query
    assert date.today().isoformat() in query
    assert search.search.call_args_list[0].kwargs["search_depth"] == "advanced"
    assert search.search.call_args_list[0].kwargs["max_results"] == 8
    assert search.search.call_count == 2
    assert "actual outcome completion date" in search.search.call_args_list[1].args[0]
    assert state.tavily_calls == 2


def test_normal_current_status_search_adds_an_outcome_query():
    task = "Find the latest official NASA Artemis II status and planned launch window"
    plan = SimpleNamespace(
        subject="NASA Artemis II", freshness_requirement="current",
        task_type="CURRENT_RESEARCH", research_questions=[task],
    )
    state = ResearchState(task=task, mode=ResearchMode.NORMAL_RESEARCH, plan=plan)
    search = MagicMock()
    search.search.return_value = TavilySearchResponse(query=task, results=[])
    executor = ResearchExecutor(llm=MagicMock(), search_tool=search)

    executor._execute_normal(state)

    assert search.search.call_count == 2
    assert "actual outcome completion date" in search.search.call_args_list[1].args[0]
    assert state.tavily_calls == 2
