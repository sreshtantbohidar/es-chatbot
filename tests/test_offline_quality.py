"""
Offline quality tests for the ES Intelligence Chatbot engine.

These tests exercise pure Python logic (intent classification, date parsing,
query building, prompt hygiene, streaming pipeline) and do NOT require
Elasticsearch or Ollama to be reachable.

Run:  python -m pytest tests/test_offline_quality.py -v
   or: python tests/test_offline_quality.py
"""
import sys
import os
from datetime import datetime, timedelta
from calendar import monthrange

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from engine import (
    ChatEngine,
    ChatRequest,
    ChatSession,
    ChatResponse,
    LlmConfig,
    ProgressEvent,
    MediatorAgent,
    _strip_llm_artifacts,
)

from engine import build_search_query, _flatten_source, _is_null_location


# ── Fakes ──────────────────────────────────────────────────────────

class FakeMessage:
    def __init__(self, content):
        self.content = content


class FakeChoice:
    def __init__(self, content):
        self.message = FakeMessage(content)


class FakeChatResponse:
    def __init__(self, content):
        self.choices = [FakeChoice(content)]


class FakeCompletions:
    """Captures the last request; returns canned text based on max_tokens."""

    def __init__(self):
        self.last_kwargs = None

    def create(self, **kwargs):
        self.last_kwargs = kwargs
        max_tokens = kwargs.get("max_tokens", 0)
        if max_tokens <= 10:
            content = "RAG"  # decision call -> needs retrieval
        elif max_tokens == 8000:
            content = "Refined answer from mediator."
        else:
            content = "Chunk analysis facts."
        return FakeChatResponse(content)


class FakeChat:
    def __init__(self):
        self.completions = FakeCompletions()


class FakeLLM:
    def __init__(self):
        self.chat = FakeChat()


class FakeES:
    """Minimal fake that returns canned hits for search()."""

    def __init__(self, hits=None):
        self.hits = hits or []

    def search(self, *args, **kwargs):
        return {"hits": {"hits": self.hits, "total": {"value": len(self.hits)}}}


def make_doc(description="some description", location="burang", dh="h1", i=0):
    return {
        "_index": f"fatboy_data_v27",
        "_score": 1.0 - i * 0.01,
        "_source": {
            "description": f"{description} {i}",
            "location_name": location,
            "description_hash": dh,
            "enemy_formation_name": "12 Artillery Brigade",
            "activity_type": "infra",
            "activity_date": "2025-03-15",
            "equipment_name": "J-20",
            "infra_type": "Military Camp",
        },
    }


def make_engine():
    llm = LlmConfig(base_url="http://fake/v1", api_key="x", model="fake-model", timeout=5)
    eng = ChatEngine(FakeES(), llm)
    eng.llm = FakeLLM()  # override OpenAI client with fake
    return eng


def make_loaded_engine(n_docs=60):
    eng = make_engine()
    eng.store.load(
        docs=[make_doc(dh=f"h{i}", i=i) for i in range(n_docs)],
        total=n_docs,
        category="General Area",
        date_range=None,
        query={"query": {"match_all": {}}},
    )
    return eng


# ── Intent classification ──────────────────────────────────────────

INTENT_CASES = [
    # (question, expected_intent, expected_field, expected_top_n)
    ("show me all locations", "LIST_UNIQUE", "location_name.keyword", None),
    ("list all locations", "LIST_UNIQUE", "location_name.keyword", None),
    ("give me list of all locations", "LIST_UNIQUE", "location_name.keyword", None),
    ("show me all equipment", "LIST_UNIQUE", "equipment_name.keyword", None),
    ("list all equipment types", "LIST_UNIQUE", "equipment_type.keyword", None),
    ("list of all equipment types", "LIST_UNIQUE", "equipment_type.keyword", None),
    ("what are all the unique locations mentioned?", "LIST_UNIQUE", "location_name.keyword", None),
    ("list all unique disposition statuses.", "LIST_UNIQUE", "disposition_status.keyword", None),
    ("what infrastructure types exist in the data?", "LIST_UNIQUE", "infra_type.keyword", None),
    ("show me all categories of activity", "LIST_UNIQUE", "activity_type.keyword", None),
    ("list all infrastructure types mentioned.", "LIST_UNIQUE", "infra_type.keyword", None),
    ("how many unique locations are mentioned in the data?", "COUNT", "location_name.keyword", None),
    ("how many documents mention Tsona?", "COUNT", None, None),
    ("what are the top 5 locations by document count", "TOP_N", "location_name.keyword", 5),
    ("list top 3 locations", "TOP_N", "location_name.keyword", 3),
    ("what are the top 5 enemy formations by document count?", "TOP_N", "enemy_formation_name.keyword", 5),
    ("which formation has the most documents?", "TOP_N", "enemy_formation_name.keyword", 5),
    ("group the documents by infrastructure type.", "GROUP_BY", "infra_type.keyword", None),
    ("group by activity type", "GROUP_BY", "activity_type.keyword", None),
    # Detail queries must NOT be classified as aggregation
    ("need a detailed report on equipment J-20", "DETAIL", None, None),
    ("give me details on location Lhasa", "DETAIL", None, None),
    ("what is the status of infrastructure at Urumqi", "DETAIL", None, None),
    ("compare activity levels between Urumqi and Karachi", "DETAIL", None, None),
    ("analyze the deployment patterns across locations", "DETAIL", None, None),
    ("what deployments happened in 2025", "DETAIL", None, None),
    ("what time is it right now", "DETAIL", None, None),
    ("which documents mention Tsona? What activities are described there?", "DETAIL", None, None),
    ("what is the capital of France", "DETAIL", None, None),
]


def test_intent_classification():
    for question, intent, field, top_n in INTENT_CASES:
        got_intent, got_field, got_top_n = ChatEngine._classify_intent(question)
        assert got_intent == intent, (
            f"intent mismatch for '{question}': got {got_intent}, want {intent}"
        )
        assert got_field == field, (
            f"field mismatch for '{question}': got {got_field}, want {field}"
        )
        assert got_top_n == top_n, (
            f"top_n mismatch for '{question}': got {got_top_n}, want {top_n}"
        )


def test_country_and_pass_aggregation_fields():
    """Country/pass questions should resolve to aggregatable fields."""
    intent, field, _ = ChatEngine._classify_intent("list all countries mentioned in the data")
    assert intent == "LIST_UNIQUE" and field == "country_name.keyword", (intent, field)

    intent, field, _ = ChatEngine._classify_intent("list all the passes")
    assert intent == "LIST_UNIQUE" and field == "pass_name.keyword", (intent, field)


# ── Date parsing ───────────────────────────────────────────────────

def test_parse_absolute_date_ranges():
    cases = [
        ("what happened between 2021 and 2023", {"gte": "2021-01-01", "lte": "2023-12-31"}),
        ("what deployments happened in 2024", {"gte": "2024-01-01", "lte": "2024-12-31"}),
        ("during 2025", {"gte": "2025-01-01", "lte": "2025-12-31"}),
        ("what happened in january 2025", {"gte": "2025-01-01", "lte": "2025-01-31"}),
        ("from 12 Aug 2024 to 18 Sep 2024", {"gte": "2024-08-12", "lte": "2024-09-18"}),
        ("from 12th of Aug 2024 to 18th of September 2024", {"gte": "2024-08-12", "lte": "2024-09-18"}),
        ("from 01-03-2024 to 15-04-2024", {"gte": "2024-03-01", "lte": "2024-04-15"}),
        ("from 01-Mar-2024 to 15-Apr-2024", {"gte": "2024-03-01", "lte": "2024-04-15"}),
        ("from March 2024 to May 2024", {"gte": "2024-03-01", "lte": "2024-05-31"}),
        ("between 12.05.2024 and 20.06.2024", {"gte": "2024-05-12", "lte": "2024-06-20"}),
        ("activities on 16 January 2025", {"gte": "2025-01-16", "lte": "2025-01-16"}),
        ("Q3 2023", {"gte": "2023-07-01", "lte": "2023-09-30"}),
        ("3rd quarter 2023", {"gte": "2023-07-01", "lte": "2023-09-30"}),
        ("data from 2024-01-15", {"gte": "2024-01-15", "lte": "2024-01-15"}),
    ]
    for question, expected in cases:
        got = ChatEngine._parse_date_range(question)
        assert got == expected, (
            f"date mismatch for '{question}': got {got}, want {expected}"
        )


def test_parse_relative_date_ranges():
    now = datetime.now()
    cases = [
        # last/next month/week/year must be calendar-accurate
        ("last month", {"gte": (now.replace(day=1) - timedelta(days=1)).replace(day=1).strftime("%Y-%m-%d"),
                        "lte": (now.replace(day=1) - timedelta(days=1)).strftime("%Y-%m-%d")}),
        ("last week", None),  # computed separately below
        ("last year", {"gte": f"{now.year - 1}-01-01", "lte": f"{now.year - 1}-12-31"}),
        ("this month", {"gte": f"{now.year}-{now.month:02d}-01", "lte": "now"}),
        ("this year", {"gte": f"{now.year}-01-01", "lte": "now"}),
        ("today", {"gte": now.strftime("%Y-%m-%d"), "lte": now.strftime("%Y-%m-%d")}),
        ("yesterday", {"gte": (now - timedelta(days=1)).strftime("%Y-%m-%d"),
                       "lte": (now - timedelta(days=1)).strftime("%Y-%m-%d")}),
        ("tomorrow", {"gte": (now + timedelta(days=1)).strftime("%Y-%m-%d"),
                      "lte": (now + timedelta(days=1)).strftime("%Y-%m-%d")}),
    ]
    for question, expected in cases:
        if question == "last week":
            monday = now - timedelta(days=now.weekday() + 7)
            sunday = monday + timedelta(days=6)
            expected = {"gte": monday.strftime("%Y-%m-%d"), "lte": sunday.strftime("%Y-%m-%d")}
        got = ChatEngine._parse_date_range(question)
        assert got == expected, f"date mismatch for '{question}': got {got}, want {expected}"

    # next month = next calendar month
    if now.month == 12:
        nm = now.replace(year=now.year + 1, month=1, day=1)
    else:
        nm = now.replace(month=now.month + 1, day=1)
    last = monthrange(nm.year, nm.month)[1]
    got = ChatEngine._parse_date_range("next month")
    assert got == {"gte": nm.strftime("%Y-%m-%d"), "lte": f"{nm.year}-{nm.month:02d}-{last:02d}"}, got

    # duration phrases keep working
    got = ChatEngine._parse_date_range("show me recent activity from the last 3 months")
    assert got is not None and got["lte"] == "now", got
    assert got["gte"] == (now - timedelta(days=90)).strftime("%Y-%m-%d"), got

    got = ChatEngine._parse_date_range("since last week")
    assert got is not None and got["lte"] == "now", got
    assert got["gte"] == (now - timedelta(days=7)).strftime("%Y-%m-%d"), got

    # weekends are calendar Sat-Sun, not rolling 7 days
    this_sat = now + timedelta(days=(5 - now.weekday()) % 7)
    got = ChatEngine._parse_date_range("this weekend")
    assert got == {"gte": this_sat.strftime("%Y-%m-%d"),
                   "lte": (this_sat + timedelta(days=1)).strftime("%Y-%m-%d")}, got
    last_sat = now - timedelta(days=now.weekday() + 2)
    got = ChatEngine._parse_date_range("last weekend")
    assert got == {"gte": last_sat.strftime("%Y-%m-%d"),
                   "lte": (last_sat + timedelta(days=1)).strftime("%Y-%m-%d")}, got
    next_sat = now + timedelta(days=(5 - now.weekday()) % 7 + 7)
    got = ChatEngine._parse_date_range("next weekend")
    assert got == {"gte": next_sat.strftime("%Y-%m-%d"),
                   "lte": (next_sat + timedelta(days=1)).strftime("%Y-%m-%d")}, got

    # question with a year should not be polluted by month-name pattern
    got = ChatEngine._parse_date_range("what deployments happened in 2025")
    assert got == {"gte": "2025-01-01", "lte": "2025-12-31"}, got


def test_extract_comparison_entities():
    cases = [
        ("compare activity levels between Urumqi and Karachi", ["Urumqi", "Karachi"]),
        ("compare Urumqi and Karachi", ["Urumqi", "Karachi"]),
        ("comparison between training areas and equipment deployment", ["training areas", "equipment deployment"]),
        ("what happened between 2021 and 2023", []),
        ("from 12 Aug 2024 to 18 Sep 2024", []),
        ("between January and March", []),
        ("data between 01-03-2024 and 15-04-2024", []),
        ("show me all locations", []),
        ("what are the top 5 locations", []),
        ("compare the two sites", []),
    ]
    for q, expected in cases:
        got = ChatEngine._extract_comparison_entities(q)
        assert got == expected, f"entities mismatch for {q!r}: got {got}, want {expected}"


def test_retrieve_balanced_interleaves_entities():
    """Comparison retrieval must balance both entities in the result set."""
    eng = make_engine()
    eng.store.load(docs=[], total=0, category="General Area", date_range=None, query={})

    urumqi_docs = [make_doc(description="urumqi activity", location="urumqi", dh=f"u{i}", i=i) for i in range(20)]
    karachi_docs = [make_doc(description="karachi activity", location="karachi", dh=f"k{i}", i=i) for i in range(20)]

    class SplitES(FakeES):
        def search(self, *args, **kwargs):
            body = kwargs.get("body", args[1] if len(args) > 1 else {})
            q = body["query"]["bool"]["must"][0]["bool"]["should"][1]["multi_match"]["query"]
            if "urumqi" in q.lower():
                return {"hits": {"hits": urumqi_docs, "total": {"value": len(urumqi_docs)}}}
            if "karachi" in q.lower():
                return {"hits": {"hits": karachi_docs, "total": {"value": len(karachi_docs)}}}
            return {"hits": {"hits": [], "total": {"value": 0}}}

    eng.es = SplitES()
    docs = eng.re_retrieve("compare activity levels between Urumqi and Karachi", size=40)
    locs = [d["_source"]["location_name"] for d in docs]
    assert locs.count("urumqi") == 20, locs
    assert locs.count("karachi") == 20, locs
    # Interleaved: neither entity should occupy the first 5 slots alone
    assert "urumqi" in locs[:5] and "karachi" in locs[:5], locs[:10]


def test_parse_date_does_not_crash_on_month_names():
    """'from 01-Mar-2024 to 15-Apr-2024' used to raise AttributeError."""
    result = ChatEngine._parse_date_range("from 01-Mar-2024 to 15-Apr-2024")
    assert result == {"gte": "2024-03-01", "lte": "2024-04-15"}, result


# ── Query building ─────────────────────────────────────────────────

def test_search_query_has_boosted_fields():
    body = build_search_query("J-20 fighter jets", category=None, date_from=None, date_to=None, size=100)
    must = body["query"]["bool"]["must"]
    assert len(must) == 1
    should = must[0]["bool"]["should"]
    assert len(should) == 2
    for clause in should:
        mm = clause["multi_match"]
        assert "fields" in mm, "multi_match must specify boosted fields"
        assert mm["fields"][0].startswith("description"), mm["fields"]
    assert body["size"] == 100
    assert body["track_total_hits"] is True


def test_search_query_applies_category_and_date_filters():
    body = build_search_query(
        "training locations", category="Training Areas",
        date_from="2025-01-01", date_to="2025-06-30", size=50,
    )
    bq = body["query"]["bool"]
    # Category constraints (exists/term) are applied in must context
    body_src = str(body)
    assert "training_type" in body_src or "form_type" in body_src
    # Date range is applied as a filter
    assert "filter" in bq
    assert "@timestamp" in str(bq["filter"])


# ── Artifact stripping ─────────────────────────────────────────────

def test_strip_llm_artifacts():
    assert _strip_llm_artifacts("<think>internal reasoning</think>\nAnswer text.") == "Answer text."
    assert _strip_llm_artifacts("DATABASE CONTEXT: some stuff\nReal answer") == "Real answer"
    assert _strip_llm_artifacts("Current time: 10:00:00, Date: January 1, 2026\nReal answer") == "Real answer"
    assert _strip_llm_artifacts("User question: what is x\nReal answer") == "Real answer"
    assert _strip_llm_artifacts("No relevant database records found for this question.\nReal") == "Real"
    assert _strip_llm_artifacts("clean answer") == "clean answer"


# ── Null filtering ─────────────────────────────────────────────────

def test_null_location_filtering():
    assert _is_null_location("unknown")
    assert _is_null_location("location not known")
    assert _is_null_location("n/a")
    assert _is_null_location("")
    assert not _is_null_location("burang")
    assert not _is_null_location("unknown(attack helicopter)")  # real value


# ── Session logic ──────────────────────────────────────────────────

def test_session_turns_and_history():
    s = ChatSession(max_turns=3)
    assert s.turns_remaining == 3
    s.add_exchange("q1", "a1", used_rag=True)
    s.add_exchange("q2", "a2", used_rag=False)
    assert s.turns_used == 2
    assert s.is_full is False
    history = s.get_history_for_mediator()
    assert "q1" in history and "q2" in history
    s.add_exchange("q3", "a3")
    assert s.is_full is True
    s.reset()
    assert s.turns_used == 0 and s.turns_remaining == 3


# ── Mediator prompt hygiene ────────────────────────────────────────

def test_mediator_prompt_uses_real_newlines():
    """The mediator must build prompts with real \\n, not literal backslash-n."""
    llm = FakeLLM()
    mediator = MediatorAgent(llm_client=llm, model="fake", timeout=5)
    doc = make_doc()
    answer, meta = mediator.respond(
        question="list all locations",
        raw_answer="preformatted list",
        source_docs=[doc],
    )
    user_msg = llm.chat.completions.last_kwargs["messages"][1]["content"]
    assert "\\n" not in user_msg, f"literal backslash-n leaked into prompt: {user_msg!r}"
    assert "\n" in user_msg
    assert meta["mediator"] == "active"


# ── ask() full flow with fakes ─────────────────────────────────────

def test_ask_aggregation_flow_without_llm():
    """Aggregation questions should be answered from ES aggs, no LLM needed."""
    eng = make_loaded_engine(n_docs=20)

    class AggES(FakeES):
        def search(self, *args, **kwargs):
            body = kwargs.get("body", args[1] if len(args) > 1 else {})
            aggs = body.get("aggs", {})
            if "unique_count" in aggs:
                return {"hits": {"total": {"value": 20}}, "aggregations": {"unique_count": {"value": 9}}}
            if "unique_values" in aggs:
                return {"hits": {"total": {"value": 20}},
                        "aggregations": {"unique_values": {"buckets": [
                            {"key": "burang", "doc_count": 5},
                            {"key": "karachi", "doc_count": 3},
                        ]}}}
            return {"hits": {"total": {"value": 20}}, "aggregations": {}}

    eng.es = AggES()
    resp = eng.ask(ChatRequest(question="how many unique locations are there"), debug=True)
    assert "9" in resp.answer, resp.answer
    assert resp.debug["mode"] == "agg-COUNT"

    resp = eng.ask(ChatRequest(question="list all locations"), debug=True)
    assert "burang" in resp.answer and "karachi" in resp.answer, resp.answer
    assert resp.debug["mode"] == "agg-LIST_UNIQUE"


def test_top_n_filters_nulls_and_keeps_count():
    """Top-N must return N real results even when null-like buckets are filtered."""
    eng = make_loaded_engine(n_docs=20)

    class TopES(FakeES):
        def search(self, *args, **kwargs):
            body = kwargs.get("body", args[1] if len(args) > 1 else {})
            # ES returns 5 buckets (2 of them null-like); engine must request more
            # and filter down to exactly top_n real entries.
            assert body["aggs"]["unique_values"]["terms"]["size"] == 25, body
            return {"hits": {"total": {"value": 20}},
                    "aggregations": {"unique_values": {"buckets": [
                        {"key": "unknown", "doc_count": 99},
                        {"key": "location not known", "doc_count": 88},
                        {"key": "burang", "doc_count": 10},
                        {"key": "karachi", "doc_count": 8},
                        {"key": "lhasa", "doc_count": 6},
                        {"key": "tholing", "doc_count": 4},
                        {"key": "kashgar", "doc_count": 2},
                    ]}}}

    eng.es = TopES()
    resp = eng.ask(ChatRequest(question="what are the top 5 locations"), debug=True)
    assert resp.debug["mode"] == "agg-TOP_N", resp.debug
    for loc in ("burang", "karachi", "lhasa", "tholing", "kashgar"):
        assert loc in resp.answer, (loc, resp.answer)
    assert "unknown" not in resp.answer, resp.answer
    assert "Top 5 locations" in resp.answer, resp.answer


def test_ask_stream_mapreduce_path_no_crash():
    """ask_stream with >50 docs must not crash (range() over list bug)."""
    eng = make_loaded_engine(n_docs=60)
    eng.es = FakeES(hits=[make_doc(dh=f"h{i}", i=i) for i in range(60)])

    final = None
    events = []
    for event in eng.ask_stream(ChatRequest(question="describe all deployment activities"), debug=True):
        if isinstance(event, ProgressEvent):
            events.append(event.type)
        elif isinstance(event, ChatResponse):
            final = event
    assert final is not None, "ask_stream never yielded a ChatResponse"
    assert final.answer, "empty answer from streaming path"
    assert "chunk" in events, f"expected chunk progress events, got {events}"
    assert "answer" in events


def test_ask_mapreduce_streaming_gen_no_crash():
    """Direct generator call with a list must not raise TypeError."""
    eng = make_engine()
    docs = [make_doc(dh=f"h{i}", i=i) for i in range(60)]
    eng.llm = FakeLLM()
    results = list(eng._ask_mapreduce_streaming_gen(
        "summarize activities", docs, 100, debug=False, step=2, total_steps=5,
    ))
    final = [r for r in results if isinstance(r, ChatResponse)]
    assert len(final) == 1
    assert final[0].sources_used == 60


# ── Formatting helpers ─────────────────────────────────────────────

def test_flatten_source():
    src = {"a": {"b": 1}, "c": [1, 2, 3], "d": "x"}
    flat = _flatten_source(src)
    assert flat["a.b"] == 1
    assert flat["d"] == "x"
    assert "c" in flat


def test_session_full_response():
    eng = make_loaded_engine(n_docs=5)
    eng.session = ChatSession(max_turns=1)
    eng.session.add_exchange("q", "a")
    resp = eng.ask(ChatRequest(question="another question"))
    assert "limit" in resp.answer.lower()
    assert resp.debug == {"mode": "session-full"}


if __name__ == "__main__":
    import traceback

    tests = [
        (name, fn) for name, fn in sorted(globals().items())
        if name.startswith("test_") and callable(fn)
    ]
    failures = 0
    for name, fn in tests:
        try:
            fn()
            print(f"PASS  {name}")
        except Exception:
            failures += 1
            print(f"FAIL  {name}")
            traceback.print_exc()
    print(f"\n{len(tests) - failures}/{len(tests)} passed")
    sys.exit(1 if failures else 0)
