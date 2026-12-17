"""取り込みの確かめ。data/chunks.jsonl (repo に入れた加工済みデータ) を見る。元の Word がある時は作り直しも見る。"""

import pytest

from kisoku_qa.ingest import ARTICLE_COUNT, DEFAULT_SOURCE, SOURCE_SHA256, _sha256, parse


def rules(chunks):
    return {c.article_no: c for c in chunks if c.kind == "rule" and c.id.endswith("-r1")}


def test_all_articles_present_once(chunks):
    nos = sorted(c.article_no for c in chunks if c.kind == "rule" and c.id.endswith("-r1"))
    assert nos == list(range(1, ARTICLE_COUNT + 1))


def test_chunk_ids_unique(chunks):
    ids = [c.id for c in chunks]
    assert len(ids) == len(set(ids))


def test_auto_numbered_article_has_title_and_body(chunks):
    art6 = rules(chunks)[6]
    assert art6.title == "試用期間"
    assert art6.label == "第6条（試用期間）"
    assert "試用期間は、勤続年数に通算する。" in art6.text
    assert not art6.text.startswith("第")  # 原文に無い「第6条」を本文に足していない


def test_table_rows_keep_columns(chunks):
    art23 = rules(chunks)[23]
    assert "付与日数｜10日｜11日｜12日｜14日｜16日｜18日｜20日" in art23.text


def test_supplement_is_separate_from_article_1(chunks):
    suppl = [c for c in chunks if c.kind == "supplement"]
    assert [c.id for c in suppl] == ["suppl-001"]
    assert "施行する" in suppl[0].text
    assert "施行する" not in rules(chunks)[1].text


def test_variants_are_separate(chunks):
    variants = {c.id for c in chunks if c.kind == "variant"}
    assert "art-019-v2-r1" in variants and "art-051-v4-r1" in variants
    art19 = rules(chunks)[19]
    assert "２週間ごとに平均して" not in art19.text  # 別例の文が本体の第19条に混ざっていない


def test_commentary_is_separate(chunks):
    com6 = [c for c in chunks if c.id.startswith("art-006-c")]
    assert com6 and all(c.kind == "commentary" for c in com6)
    assert any("１４日" in c.text for c in com6)


def test_no_textbox_duplication(chunks):
    for c in chunks:
        assert "換算率　②換算率" not in c.text


@pytest.mark.skipif(not DEFAULT_SOURCE.exists(), reason="元の Word が手元に無い (make ingest で取得)")
def test_parse_matches_committed_data(chunks):
    assert _sha256(DEFAULT_SOURCE) == SOURCE_SHA256
    assert [c.id for c in parse(DEFAULT_SOURCE)] == [c.id for c in chunks]
