"""Recursive parser producing a generic, read-only VMF syntax tree."""

from __future__ import annotations

from .model import (
    RawVMFBlock,
    RawVMFDocument,
    RawVMFEntry,
    RawVMFProperty,
    SourceSpan,
    VMFParseDiagnostic,
    VMFParseError,
)
from .tokenizer import VMFToken, VMFTokenType, tokenize_vmf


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


__all__ = ["parse_vmf_text"]
