"""Deterministic tokenizer for the small VMF/KeyValues syntax subset."""

from __future__ import annotations

from dataclasses import dataclass
from enum import Enum

from .model import SourcePosition, SourceSpan, VMFParseDiagnostic, VMFParseError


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


def _error(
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
        raise _error("invalid_input", "VMF input must be a string", SourcePosition(1, 1))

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
                    raise _error(
                        "unterminated_string",
                        "quoted string reaches a line break before its closing quote",
                        start,
                        token_type=VMFTokenType.STRING,
                    )
                if current == "\\":
                    if index + 1 >= len(text) or text[index + 1] in "\r\n":
                        raise _error(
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
                raise _error(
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


__all__ = ["VMFToken", "VMFTokenType", "tokenize_vmf"]
