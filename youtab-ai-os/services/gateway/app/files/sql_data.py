"""Bounded SQL data readers; lexical helpers adapted from R4 sqlsource.py."""

from __future__ import annotations

import re
import sqlite3
from collections.abc import Collection


def _format_row(
    names: list[str], row: Collection[object], nullable_columns: Collection[str] | None,
) -> list[str | None]:
    return [
        (None if nullable_columns is None or name.strip() in nullable_columns else "")
        if value is None else str(value)
        for name, value in zip(names, row, strict=True)
    ]


def sqlite_rows(
    raw: bytes, table: str | None, *, nullable_columns: Collection[str] | None = (),
    list_tables: bool = False,
    exact_numeric_columns: Collection[str] = (),
) -> list[list[str | None]]:
    """Read one ordinary table with opt-in exact measure and NULL handling."""
    with sqlite3.connect(":memory:") as connection:
        connection.deserialize(raw)
        connection.execute("PRAGMA trusted_schema=OFF")
        connection.execute("PRAGMA query_only=ON")
        connection.set_progress_handler(lambda: 1, 1000000)
        tables = connection.execute(
            "SELECT name,sql FROM sqlite_master WHERE type='table' AND name NOT LIKE 'sqlite_%'"
        ).fetchall()
        if list_tables:
            return [[name] for name, sql in tables if re.match(r"CREATE\s+TABLE\b", sql or "", re.I)]
        selected = [(name, sql) for name, sql in tables if table is None or name == table]
        if len(selected) != 1 or not re.match(r"CREATE\s+TABLE\b", selected[0][1] or "", re.I):
            raise ValueError("select one ordinary SQLite table")
        quoted = '"' + selected[0][0].replace('"', '""') + '"'
        cursor = connection.execute(f"SELECT * FROM {quoted} LIMIT 50001")
        names = [entry[0] for entry in cursor.description]
        rows = cursor.fetchall()
        if len(names) > 100 or len(rows) > 50000:
            raise ValueError("SQLite table exceeds limits")
        output = [names]
        numeric_indices = [i for i, name in enumerate(names) if name.strip() in exact_numeric_columns]
        for row in rows:
            if any(isinstance(value, bytes) for value in row):
                raise ValueError("binary SQLite cell")
            if any(isinstance(row[index], float) for index in numeric_indices):
                raise ValueError("exact scalar arithmetic requires SQLite integers or decimal text")
            output.append(_format_row(names, row, nullable_columns))
        return output


def _identifier(value: str) -> str:
    value = value.strip()
    if "." in value:
        return ".".join(_identifier(part) for part in value.split("."))
    if value.startswith(('"', "`")) and value[-1:] == value[0]:
        value = value[1:-1]
    if not re.fullmatch(r"[A-Za-z_][A-Za-z0-9_]*", value):
        raise ValueError("unsupported SQL identifier")
    return value


def _data_literal(value: str) -> str | None:
    value = value.strip()
    if value.startswith("'"):
        text, consumed = _read_quoted(value)
        if consumed != len(value):
            raise ValueError("trailing SQL expression")
        return text
    if re.fullmatch(r"[+-]?[0-9]+(?:\.[0-9]+)?", value):
        return value
    if value.upper() == "NULL":
        return None
    raise ValueError("unsupported SQL value")


def sql_rows(
    raw: bytes, table: str | None, *, nullable_columns: Collection[str] | None = (),
    list_tables: bool = False,
) -> list[list[str | None]]:
    """Parse CREATE TABLE and literal INSERT VALUES without executing SQL."""
    tables = {}
    for statement in _dump_statements(raw.decode("utf-8-sig")):
        if re.fullmatch(r"\s*(?:BEGIN(?:\s+TRANSACTION)?|START\s+TRANSACTION|COMMIT)\s*", statement, re.I):
            continue
        create = re.fullmatch(r"\s*CREATE\s+(?:TEMPORARY\s+|TEMP\s+|UNLOGGED\s+)?TABLE\s+(?:IF\s+NOT\s+EXISTS\s+)?(\S+)\s*\((.*)\)\s*(?:ENGINE\s*=\s*InnoDB)?\s*", statement, re.I | re.S)
        if create:
            name = _identifier(create[1])
            if name in tables or len(tables) >= 20:
                raise ValueError("duplicate or excessive SQL tables")
            columns = []
            for definition in _split_top_level(create[2]):
                if re.match(r"\s*(?:CONSTRAINT\s+\S+\s+)?(?:PRIMARY\s+KEY|FOREIGN\s+KEY|UNIQUE|CHECK)\s*\(", definition, re.I):
                    continue
                column = re.fullmatch(
                    r'\s*([A-Za-z_][A-Za-z0-9_]*|"[^"]+"|`[^`]+`)\s+'
                    r'(?:TEXT|INTEGER|INT|SMALLINT|BIGINT|REAL|BOOLEAN|DATE|DOUBLE\s+PRECISION|TIMESTAMP(?:\s+WITH(?:OUT)?\s+TIME\s+ZONE)?|'
                    r'NUMERIC(?:\s*\(\d+,\s*\d+\))?|DECIMAL(?:\s*\(\d+,\s*\d+\))?|(?:VAR)?CHAR(?:ACTER\s+VARYING)?(?:\(\d+\))?)'
                    r"(?:\s+(?:NOT\s+NULL|NULL|PRIMARY\s+KEY|UNIQUE|AUTO_INCREMENT|DEFAULT\s+(?:NULL|TRUE|FALSE|'(?:[^']|'')*'|[+-]?[0-9]+(?:\.[0-9]+)?)))*\s*",
                    definition, re.I,
                )
                if column is None:
                    raise ValueError("unsupported SQL column")
                columns.append(_identifier(column[1]))
            if not columns or len(columns) > 100 or len(set(columns)) != len(columns):
                raise ValueError("invalid SQL columns")
            tables[name] = [columns]
            continue
        insert = re.fullmatch(r"\s*INSERT\s+INTO\s+(\S+?)\s*(?:\(([^)]*)\))?\s+VALUES\s+(.+)\s*", statement, re.I | re.S)
        if insert is None:
            raise ValueError("unsupported SQL statement")
        name = _identifier(insert[1])
        if name not in tables:
            raise ValueError("SQL table declaration required")
        columns = tables[name][0]
        incoming = [_identifier(value) for value in _split_top_level(insert[2])] if insert[2] else columns
        if len(incoming) != len(columns) or set(incoming) != set(columns):
            raise ValueError("incomplete SQL columns")
        for row in _split_top_level(insert[3]):
            row = row.strip()
            if not row.startswith("(") or not row.endswith(")"):
                raise ValueError("invalid SQL tuple")
            values = [_data_literal(value) for value in _split_top_level(row[1:-1])]
            if len(values) != len(columns) or len(tables[name]) > 50000:
                raise ValueError("invalid SQL table shape")
            tables[name].append([values[incoming.index(column)] for column in columns])
    if list_tables:
        return [[name] for name in tables]
    selected = [rows for name, rows in tables.items() if table is None or name == table]
    if len(selected) != 1:
        raise ValueError("select exactly one SQL table")
    names, *rows = selected[0]
    return [names, *(_format_row(names, row, nullable_columns) for row in rows)]


def _dump_statements(text: str) -> list[str]:
    """Translate R4's PostgreSQL COPY text blocks to inert literal rows."""
    output, pending = [], []
    expanded_bytes = 0
    lines = iter(text.splitlines())
    for line in lines:
        copy = re.fullmatch(r"\s*COPY\s+(\S+)\s*\(([^)]+)\)\s+FROM\s+stdin;\s*", line, re.I)
        if copy is None:
            pending.append(line)
            continue
        output.extend(_split_statements(_strip_comments("\n".join(pending))))
        pending = []
        name = _identifier(copy[1])
        columns = [_identifier(value) for value in _split_top_level(copy[2])]
        count = 0
        for payload in lines:
            if payload == r"\.":
                break
            count += 1
            cells = payload.split("\t")
            if count > 50000 or len(cells) != len(columns):
                raise ValueError("invalid COPY table shape")
            values = []
            for cell in cells:
                if cell == r"\N":
                    values.append("NULL")
                    continue
                decoded, position = [], 0
                while position < len(cell):
                    if cell[position] == "\\":
                        position += 1
                        if position == len(cell) or cell[position] not in _UNESCAPE:
                            raise ValueError("unsupported COPY escape")
                        decoded.append(_UNESCAPE[cell[position]])
                    else:
                        decoded.append(cell[position])
                    position += 1
                value = "".join(decoded).replace("\\", "\\\\").replace("'", "''")
                values.append("'" + value + "'")
            statement = f"INSERT INTO {name} ({','.join(columns)}) VALUES ({','.join(values)})"
            expanded_bytes += len(statement)
            if expanded_bytes > 25 * 1024 * 1024:
                raise ValueError("COPY expansion exceeds limits")
            output.append(statement)
        else:
            raise ValueError("unterminated COPY block")
    output.extend(_split_statements(_strip_comments("\n".join(pending))))
    return output

def _strip_comments(sql: str) -> str:
    out: list[str] = []
    i, n = 0, len(sql)
    quote: str | None = None
    while i < n:
        ch = sql[i]
        if quote:
            out.append(ch)
            if ch == quote:
                if i + 1 < n and sql[i + 1] == quote:      # '' escape
                    out.append(sql[i + 1])
                    i += 2
                    continue
                quote = None
            i += 1
            continue
        if ch in ("'", '"', "`"):
            quote = ch
            out.append(ch)
            i += 1
            continue
        if ch == "-" and sql.startswith("--", i):
            j = sql.find("\n", i)
            i = n if j < 0 else j
            continue
        if ch == "#":
            j = sql.find("\n", i)
            i = n if j < 0 else j
            continue
        if ch == "/" and sql.startswith("/*", i):
            j = sql.find("*/", i + 2)
            i = n if j < 0 else j + 2
            continue
        out.append(ch)
        i += 1
    return "".join(out)


def _split_top_level(text: str, separator: str = ",") -> list[str]:
    """Split on ``separator`` at paren depth 0, outside quotes."""
    parts: list[str] = []
    depth, quote, current = 0, None, []
    i, n = 0, len(text)
    while i < n:
        ch = text[i]
        if quote:
            current.append(ch)
            if ch == quote:
                if i + 1 < n and text[i + 1] == quote:
                    current.append(text[i + 1])
                    i += 2
                    continue
                quote = None
            i += 1
            continue
        if ch in ("'", '"', "`"):
            quote = ch
            current.append(ch)
            i += 1
            continue
        if ch == "(":
            depth += 1
        elif ch == ")":
            depth -= 1
        if ch == separator and depth == 0:
            parts.append("".join(current))
            current = []
            i += 1
            continue
        current.append(ch)
        i += 1
    if quote is not None or depth != 0:
        raise ValueError("unbalanced SQL literal")
    parts.append("".join(current))
    return parts


_UNESCAPE = {"n": "\n", "t": "\t", "r": "\r", "0": "\0", "\\": "\\", "'": "'", '"': '"'}


def _read_quoted(text: str) -> tuple[str, int]:
    """Read a single-quoted literal starting at 0; return (value, chars consumed)."""
    quote = text[0]
    out: list[str] = []
    i, n = 1, len(text)
    while i < n:
        ch = text[i]
        if ch == "\\" and i + 1 < n and quote == "'":
            nxt = text[i + 1]
            out.append(_UNESCAPE.get(nxt, nxt))
            i += 2
            continue
        if ch == quote:
            if i + 1 < n and text[i + 1] == quote:
                out.append(quote)
                i += 2
                continue
            return "".join(out), i + 1
        out.append(ch)
        i += 1
    raise ValueError("unterminated string literal")


def _split_statements(text: str) -> list[str]:
    statements: list[str] = []
    current: list[str] = []
    quote: str | None = None
    i, n = 0, len(text)
    while i < n:
        ch = text[i]
        if quote:
            current.append(ch)
            if ch == quote:
                if i + 1 < n and text[i + 1] == quote:
                    current.append(text[i + 1])
                    i += 2
                    continue
                quote = None
            elif ch == "\\" and quote == "'" and i + 1 < n:
                current.append(text[i + 1])
                i += 2
                continue
            i += 1
            continue
        if ch in ("'", '"', "`"):
            quote = ch
            current.append(ch)
            i += 1
            continue
        if ch == ";":
            statements.append("".join(current))
            current = []
            i += 1
            continue
        current.append(ch)
        i += 1
    if quote is not None:
        raise ValueError("unterminated SQL literal")
    tail = "".join(current)
    if tail.strip():
        statements.append(tail)
    return [s for s in statements if s.strip()]
