"""Immutable raw syntax model, tokenizer, and recursive parser for VMF/KeyValues text.

This module intentionally models only Valve KeyValues-style syntax with exact
one-based line/column spans.  It is used by span-preserving patchers (such as
``source/vmf_skybox_patch.py``) and offline structural comparison / inspection
tools without pulling in any geometry or scene semantics.
"""

from __future__ import annotations

from dataclasses import dataclass
from enum import Enum
from typing import TypeAlias


@dataclass(frozen=True, order=True)
class SourcePosition:
    """One-based line and column in the input text."""

    line: int
    column: int

    def __post_init__(self) -> None:
        if self.line < 1 or self.column < 1:
            raise ValueError("source positions are one-based")


@dataclass(frozen=True)
class SourceSpan:
    """A half-open source range with one-based positions."""

    start: SourcePosition
    end: SourcePosition


@dataclass(frozen=True)
class VMFParseDiagnostic:
    """A deterministic parser or tokenizer diagnostic."""

    code: str
    message: str
    line: int
    column: int
    token_type: str | None = None
    token_value: str | None = None
    section: tuple[str, ...] = ()

    def __post_init__(self) -> None:
        if self.line < 1 or self.column < 1:
            raise ValueError("diagnostic positions are one-based")


class VMFParseError(ValueError):
    """Raised when VMF syntax cannot be represented by the raw tree."""

    def __init__(self, diagnostic: VMFParseDiagnostic) -> None:
        self.diagnostic = diagnostic
        super().__init__(
            f"{diagnostic.message} ({diagnostic.code}) "
            f"at {diagnostic.line}:{diagnostic.column}"
        )

    @property
    def code(self) -> str:
        return self.diagnostic.code

    @property
    def line(self) -> int:
        return self.diagnostic.line

    @property
    def column(self) -> int:
        return self.diagnostic.column


@dataclass(frozen=True)
class RawVMFProperty:
    """One raw key/value pair, including duplicate occurrences."""

    key: str
    value: str
    span: SourceSpan
    key_span: SourceSpan
    value_span: SourceSpan
    raw_key: str
    raw_value: str


@dataclass(frozen=True)
class RawVMFBlock:
    """A named block whose entries retain their original order."""

    name: str
    entries: tuple["RawVMFEntry", ...]
    span: SourceSpan
    name_span: SourceSpan
    open_span: SourceSpan
    close_span: SourceSpan
    raw_name: str

    @property
    def blocks(self) -> tuple["RawVMFBlock", ...]:
        """Return child blocks without changing the canonical ``entries``."""

        return tuple(entry for entry in self.entries if isinstance(entry, RawVMFBlock))

    @property
    def properties(self) -> tuple[RawVMFProperty, ...]:
        """Return child properties without changing the canonical ``entries``."""

        return tuple(entry for entry in self.entries if isinstance(entry, RawVMFProperty))


RawVMFEntry: TypeAlias = RawVMFBlock | RawVMFProperty


@dataclass(frozen=True)
class RawVMFDocument:
    """The root raw syntax tree returned by :func:`parse_vmf_text`."""

    entries: tuple[RawVMFEntry, ...]
    span: SourceSpan

    @property
    def blocks(self) -> tuple[RawVMFBlock, ...]:
        """Return top-level blocks while preserving ``entries`` as source order."""

        return tuple(entry for entry in self.entries if isinstance(entry, RawVMFBlock))

    @property
    def properties(self) -> tuple[RawVMFProperty, ...]:
        """Return top-level properties while preserving ``entries`` as source order."""

        return tuple(entry for entry in self.entries if isinstance(entry, RawVMFProperty))


class VMFTokenType(str, Enum):
    """Token categories needed by the recursive raw parser."""

    STRING = "string"
    IDENTIFIER = "identifier"
    OPEN_BRACE = "open_brace"
    CLOSE_BRACE = "close_brace"
    EOF = "eof"


@dataclass(frozen=True)
class VMFToken:
    """One token with decoded value, original spelling, and source span."""

    token_type: VMFTokenType
    value: str
    raw: str
    span: SourceSpan

    @property
    def type(self) -> VMFTokenType:
        """Short alias for callers that use ``token.type`` terminology."""

        return self.token_type


def _tokenizer_error(
    code: str,
    message: str,
    position: SourcePosition,
    *,
    token_type: VMFTokenType | None = None,
    token_value: str | None = None,
) -> VMFParseError:
    return VMFParseError(
        VMFParseDiagnostic(
            code=code,
            message=message,
            line=position.line,
            column=position.column,
            token_type=None if token_type is None else token_type.value,
            token_value=token_value,
        )
    )


def tokenize_vmf(text: str) -> tuple[VMFToken, ...]:
    """Tokenize VMF text without changing or normalizing the input string.

    Block names are represented as ``IDENTIFIER`` tokens.  Quoted strings are
    decoded only for their public ``value`` while ``raw`` retains the exact
    token spelling, including quotes and escape characters.
    """

    if not isinstance(text, str):
        raise _tokenizer_error("invalid_input", "VMF input must be a string", SourcePosition(1, 1))

    tokens: list[VMFToken] = []
    index = 0
    line = 1
    column = 1

    def position() -> SourcePosition:
        return SourcePosition(line, column)

    def advance_plain() -> str:
        nonlocal index, column
        character = text[index]
        index += 1
        column += 1
        return character

    def consume_newline() -> None:
        nonlocal index, line, column
        if text[index] == "\r" and index + 1 < len(text) and text[index + 1] == "\n":
            index += 2
        else:
            index += 1
        line += 1
        column = 1

    while index < len(text):
        character = text[index]

        if character in " \t\v\f":
            advance_plain()
            continue
        if character in "\r\n":
            consume_newline()
            continue
        if text.startswith("//", index):
            while index < len(text) and text[index] not in "\r\n":
                advance_plain()
            continue
        if character in "{}":
            start = position()
            token_type = VMFTokenType.OPEN_BRACE if character == "{" else VMFTokenType.CLOSE_BRACE
            advance_plain()
            tokens.append(
                VMFToken(
                    token_type=token_type,
                    value=character,
                    raw=character,
                    span=SourceSpan(start, position()),
                )
            )
            continue
        if character == '"':
            start = position()
            raw_characters = [advance_plain()]
            decoded_characters: list[str] = []
            while index < len(text):
                current = text[index]
                if current == '"':
                    raw_characters.append(advance_plain())
                    tokens.append(
                        VMFToken(
                            token_type=VMFTokenType.STRING,
                            value="".join(decoded_characters),
                            raw="".join(raw_characters),
                            span=SourceSpan(start, position()),
                        )
                    )
                    break
                if current in "\r\n":
                    raise _tokenizer_error(
                        "unterminated_string",
                        "quoted string reaches a line break before its closing quote",
                        start,
                        token_type=VMFTokenType.STRING,
                    )
                if current == "\\":
                    if index + 1 >= len(text) or text[index + 1] in "\r\n":
                        raise _tokenizer_error(
                            "unterminated_string",
                            "quoted string ends before its closing quote",
                            start,
                            token_type=VMFTokenType.STRING,
                        )
                    next_character = text[index + 1]
                    if next_character in '\\"':
                        raw_characters.append(advance_plain())
                        raw_characters.append(advance_plain())
                        decoded_characters.append(next_character)
                    else:
                        # Preserve unknown escapes losslessly in the decoded
                        # value instead of silently consuming their backslash.
                        raw_characters.append(advance_plain())
                        decoded_characters.append("\\")
                    continue
                raw_characters.append(current)
                decoded_characters.append(advance_plain())
            else:
                raise _tokenizer_error(
                    "unterminated_string",
                    "quoted string ends before its closing quote",
                    start,
                    token_type=VMFTokenType.STRING,
                )
            continue

        start = position()
        start_index = index
        while index < len(text) and text[index] not in " \t\v\f\r\n{}\"":
            index += 1
            column += 1
        raw = text[start_index:index]
        tokens.append(
            VMFToken(
                token_type=VMFTokenType.IDENTIFIER,
                value=raw,
                raw=raw,
                span=SourceSpan(start, position()),
            )
        )

    eof = position()
    tokens.append(VMFToken(VMFTokenType.EOF, "", "", SourceSpan(eof, eof)))
    return tuple(tokens)


def _syntax_error(
    code: str,
    message: str,
    token: VMFToken,
    section: tuple[str, ...],
) -> VMFParseError:
    return VMFParseError(
        VMFParseDiagnostic(
            code=code,
            message=message,
            line=token.span.start.line,
            column=token.span.start.column,
            token_type=token.token_type.value,
            token_value=token.value,
            section=section,
        )
    )


class _RawVMFParser:
    def __init__(self, tokens: tuple[VMFToken, ...]) -> None:
        self._tokens = tokens
        self._index = 0

    @property
    def current(self) -> VMFToken:
        return self._tokens[self._index]

    def advance(self) -> VMFToken:
        token = self.current
        self._index += 1
        return token

    def parse(self) -> RawVMFDocument:
        entries: list[RawVMFEntry] = []
        while self.current.token_type is not VMFTokenType.EOF:
            if self.current.token_type is VMFTokenType.CLOSE_BRACE:
                raise _syntax_error(
                    "unexpected_closing_brace",
                    "closing brace has no matching opening brace",
                    self.current,
                    (),
                )
            entries.append(self._parse_entry(()))
        eof = self.current
        start = entries[0].span.start if entries else eof.span.start
        return RawVMFDocument(entries=tuple(entries), span=SourceSpan(start, eof.span.end))

    def _parse_entry(self, section: tuple[str, ...]) -> RawVMFEntry:
        name = self.current
        if name.token_type not in (VMFTokenType.STRING, VMFTokenType.IDENTIFIER):
            raise _syntax_error(
                "unexpected_token",
                "expected a block name or property key",
                name,
                section,
            )
        self.advance()
        if self.current.token_type is VMFTokenType.OPEN_BRACE:
            return self._parse_block(name, section)

        value = self.current
        if value.token_type not in (VMFTokenType.STRING, VMFTokenType.IDENTIFIER):
            raise _syntax_error(
                "incomplete_key_value",
                "property key is not followed by a value",
                value,
                section,
            )
        self.advance()
        return RawVMFProperty(
            key=name.value,
            value=value.value,
            span=SourceSpan(name.span.start, value.span.end),
            key_span=name.span,
            value_span=value.span,
            raw_key=name.raw,
            raw_value=value.raw,
        )

    def _parse_block(self, name: VMFToken, parent_section: tuple[str, ...]) -> RawVMFBlock:
        open_brace = self.advance()
        section = (*parent_section, name.value)
        entries: list[RawVMFEntry] = []
        while True:
            if self.current.token_type is VMFTokenType.EOF:
                raise _syntax_error(
                    "missing_closing_brace",
                    "block reaches end of input before its closing brace",
                    self.current,
                    section,
                )
            if self.current.token_type is VMFTokenType.CLOSE_BRACE:
                close_brace = self.advance()
                return RawVMFBlock(
                    name=name.value,
                    entries=tuple(entries),
                    span=SourceSpan(name.span.start, close_brace.span.end),
                    name_span=name.span,
                    open_span=open_brace.span,
                    close_span=close_brace.span,
                    raw_name=name.raw,
                )
            entries.append(self._parse_entry(section))


def parse_vmf_text(text: str) -> RawVMFDocument:
    """Parse VMF/KeyValues-style text into a generic raw syntax tree.

    This function is read-only and intentionally does not interpret any block
    as a Source geometry or application entity.  Malformed input raises one
    :class:`VMFParseError` with a stable code and source location.
    """

    return _RawVMFParser(tokenize_vmf(text)).parse()


__all__ = [
    "RawVMFBlock",
    "RawVMFDocument",
    "RawVMFEntry",
    "RawVMFProperty",
    "SourcePosition",
    "SourceSpan",
    "VMFParseDiagnostic",
    "VMFParseError",
    "VMFToken",
    "VMFTokenType",
    "parse_vmf_text",
    "tokenize_vmf",
]
