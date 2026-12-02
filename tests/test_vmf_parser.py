"""PHA-A tests for the deterministic read-only raw VMF parser."""

from __future__ import annotations

from pathlib import Path

import pytest

from source.vmf_import import (
    RawVMFBlock,
    RawVMFProperty,
    SourcePosition,
    VMFParseError,
    VMFTokenType,
    parse_vmf_text,
    tokenize_vmf,
)


FIXTURE_DIR = Path(__file__).parent / "fixtures" / "vmf"


def _fixture(name: str) -> str:
    return (FIXTURE_DIR / name).read_text(encoding="utf-8")


def test_minimal_valid_document_parsing() -> None:
    document = parse_vmf_text(_fixture("minimal_valid.vmf"))

    assert [entry.name for entry in document.blocks] == ["versioninfo", "world"]
    assert document.blocks[0].properties[0].key == "editorversion"
    assert document.blocks[1].properties[0].value == "1"


def test_nested_blocks_and_unknown_block_are_retained() -> None:
    document = parse_vmf_text(_fixture("nested_blocks.vmf"))
    world = document.blocks[0]

    assert [entry.name if isinstance(entry, RawVMFBlock) else entry.key for entry in world.entries] == [
        "classname",
        "solid",
        "unknown_section",
    ]
    assert world.blocks[0].blocks[0].name == "side"
    assert world.blocks[1].name == "unknown_section"
    assert world.blocks[1].properties[0].value == "opaque_value"


def test_property_and_block_order_is_preserved() -> None:
    document = parse_vmf_text('first { "a" "1" } second { "b" "2" }')

    assert [entry.name for entry in document.blocks] == ["first", "second"]
    assert [entry.key for entry in document.blocks[0].properties] == ["a"]
    assert [entry.key for entry in document.blocks[1].properties] == ["b"]


def test_duplicate_keys_are_preserved_in_source_order() -> None:
    block = parse_vmf_text(_fixture("duplicate_keys.vmf")).blocks[0]

    assert [(property_.key, property_.value) for property_ in block.properties] == [
        ("id", "7"),
        ("targetname", "first"),
        ("targetname", "second"),
    ]


def test_duplicate_numeric_ids_remain_raw_and_are_not_repaired_or_rejected() -> None:
    block = parse_vmf_text('solid { "id" "9" "id" "9" }').blocks[0]

    assert [property_.value for property_ in block.properties if property_.key == "id"] == ["9", "9"]


def test_comments_are_ignored_only_outside_quoted_strings() -> None:
    block = parse_vmf_text(_fixture("comments.vmf")).blocks[0]

    assert [(property_.key, property_.value) for property_ in block.properties] == [
        ("id", "1"),
        ("classname", "worldspawn"),
    ]
    escaped = parse_vmf_text('entity { "message" "say \\\"hi\\\" // still value" }').blocks[0]
    assert escaped.properties[0].value == 'say "hi" // still value'


def test_token_line_and_column_tracking_is_exact() -> None:
    tokens = tokenize_vmf('world\n{\n  "key" "value"\n}')

    assert tokens[0].span.start == SourcePosition(1, 1)
    assert tokens[1].span.start == SourcePosition(2, 1)
    assert tokens[2].span.start == SourcePosition(3, 3)
    assert tokens[3].span.start == SourcePosition(3, 9)
    assert tokens[4].span.start == SourcePosition(4, 1)
    assert tokens[-1].token_type is VMFTokenType.EOF
    assert tokens[-1].span.start == SourcePosition(4, 2)


def test_escaped_quotes_keep_raw_spelling_and_decode_value() -> None:
    property_ = parse_vmf_text('entity { "message" "say \\\"hi\\\"" }').blocks[0].properties[0]

    assert property_.value == 'say "hi"'
    assert property_.raw_value == '"say \\\"hi\\\""'


@pytest.mark.parametrize(
    ("fixture", "code", "line", "column", "token_type", "section"),
    [
        ("malformed_missing_brace.vmf", "missing_closing_brace", 4, 1, "eof", ("world",)),
        ("malformed_unexpected_brace.vmf", "unexpected_closing_brace", 1, 1, "close_brace", ()),
        ("malformed_unterminated_string.vmf", "unterminated_string", 3, 17, "string", ()),
    ],
)
def test_malformed_input_has_exact_structured_diagnostic(
    fixture: str,
    code: str,
    line: int,
    column: int,
    token_type: str,
    section: tuple[str, ...],
) -> None:
    with pytest.raises(VMFParseError) as raised:
        parse_vmf_text(_fixture(fixture))

    diagnostic = raised.value.diagnostic
    assert (diagnostic.code, diagnostic.line, diagnostic.column) == (code, line, column)
    assert diagnostic.token_type == token_type
    assert diagnostic.section == section


def test_repeated_parsing_is_deterministic_and_input_is_unchanged() -> None:
    text = _fixture("nested_blocks.vmf")
    original = text

    first = parse_vmf_text(text)
    second = parse_vmf_text(text)

    assert text == original
    assert first == second


def test_raw_property_and_block_types_are_distinct() -> None:
    document = parse_vmf_text('"key" "value" block { }')

    assert isinstance(document.entries[0], RawVMFProperty)
    assert isinstance(document.entries[1], RawVMFBlock)
