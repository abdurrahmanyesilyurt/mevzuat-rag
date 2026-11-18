from types import SimpleNamespace as NS

from mevzuat_rag.answer import NOT_FOUND, Answerer, build_messages, parse_response
from mevzuat_rag.models import Chunk, Hit, Paragraph


def chunk(doc="6331", article="10", paragraphs=((1, "(1) Birinci fıkra."), (2, "(2) İkinci fıkra."))):
    return Chunk(
        doc_id=doc,
        article=article,
        article_title="Risk değerlendirmesi",
        section="",
        doc_title="İş Sağlığı ve Güvenliği Kanunu",
        doc_kind="Kanun",
        source_url="https://example.test/6331",
        paragraphs=tuple(Paragraph(n, t) for n, t in paragraphs),
    )


HITS = [Hit(chunk(), 0.03), Hit(chunk(article="6", paragraphs=((3, "(3) Üçüncü."),)), 0.02)]


def cite(idx, start, end, text="..."):
    return NS(
        type="search_result_location",
        search_result_index=idx,
        start_block_index=start,
        end_block_index=end,
        cited_text=text,
        source="s",
        title="t",
    )


def response(*blocks, stop_reason="end_turn"):
    usage = NS(input_tokens=1200, output_tokens=80, cache_read_input_tokens=0, cache_creation_input_tokens=0)
    return NS(content=list(blocks), model="claude-opus-5-5", stop_reason=stop_reason, usage=usage)


def test_messages_use_search_results_with_one_block_per_fikra():
    msgs = build_messages("Soru?", HITS)
    first = msgs[0]["content"][0]
    assert first["type"] == "search_result"
    assert first["citations"] == {"enabled": True}
    assert [b["text"] for b in first["content"]] == ["(1) Birinci fıkra.", "(2) İkinci fıkra."]
    assert first["title"] == "6331 sayılı İş Sağlığı ve Güvenliği Kanunu – Madde 10 (Risk değerlendirmesi)"
    assert msgs[0]["content"][-1] == {"type": "text", "text": "Soru: Soru?"}


def test_citations_map_to_fikra_ranges_and_markers():
    res = response(
        NS(type="thinking", thinking=""),
        NS(type="text", text="İşveren risk değerlendirmesi yapar.", citations=[cite(0, 0, 2)]),
        NS(type="text", text=" Ayrıca ", citations=None),
        NS(type="text", text="üçüncü fıkra geçerlidir.", citations=[cite(1, 0, 1), cite(0, 0, 2)]),
    )
    ans = parse_response("Soru?", HITS, res)
    assert ans.text == "İşveren risk değerlendirmesi yapar. [1] Ayrıca üçüncü fıkra geçerlidir. [2][1]"
    assert [c.label for c in ans.citations] == ["6331 sayılı Kanun md. 10/1-2", "6331 sayılı Kanun md. 6/3"]
    assert [c.article_key for c in ans.citations] == ["6331:10", "6331:6"]
    assert ans.grounded and not ans.abstained
    assert ans.usage["input_tokens"] == 1200


def test_abstention_and_out_of_range_citations():
    res = response(NS(type="text", text=NOT_FOUND, citations=[cite(7, 0, 1)]))
    ans = parse_response("Kira artışı?", HITS, res)
    assert ans.abstained
    assert not ans.grounded


def test_refusal_is_reported_not_parsed():
    ans = parse_response("x", HITS, response(NS(type="text", text="", citations=None), stop_reason="refusal"))
    assert ans.refused
    assert ans.text == ""


class FakeClaude:
    def __init__(self, reply):
        self.requests = []
        self.beta = NS(messages=NS(create=self._create))
        self._reply = reply

    def _create(self, **kwargs):
        self.requests.append(kwargs)
        return self._reply


def test_answerer_sends_fallbacks_for_opus_and_skips_llm_without_hits():
    fake = FakeClaude(response(NS(type="text", text="Cevap.", citations=[cite(0, 1, 2)])))
    answerer = Answerer(fake, "claude-opus-5-5", effort="low")
    ans = answerer.answer("Soru?", HITS)
    req = fake.requests[0]
    assert req["fallbacks"] == "default"
    assert req["betas"] == ["server-side-fallback-2026-07-01"]
    assert req["output_config"] == {"effort": "low"}
    assert "temperature" not in req
    assert ans.citations[0].label == "6331 sayılı Kanun md. 10/2"
    assert len(ans.sources) == 2

    empty = answerer.answer("Soru?", [])
    assert empty.abstained and len(fake.requests) == 1  # no API call without context


def test_answerer_without_fallbacks_for_haiku():
    fake = FakeClaude(response(NS(type="text", text="Cevap.", citations=None)))
    Answerer(fake, "claude-haiku-5-5").answer("Soru?", HITS)
    assert "fallbacks" not in fake.requests[0]
    assert "betas" not in fake.requests[0]
