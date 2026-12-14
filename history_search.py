"""Search a local conversation database in read-only mode."""
import argparse
import json
import sqlite3
from contextlib import closing
from pathlib import Path

from chat_history import default_database_path


def find(path, query, role=None, limit=20, preview=False):
    if not query.strip() or not 1 <= limit <= 100 or role not in (None, "user", "assistant"):
        raise ValueError("Enter a literal query, valid role and limit from 1 to 100")
    uri = path.resolve().as_uri() + "?mode=ro"
    sql = """SELECT conversation_id, id, role, created_at,
                    CASE WHEN ? THEN substr(content, max(instr(content, ?) - 32, 1), 120) END
             FROM messages WHERE instr(content, ?) > 0 AND (? IS NULL OR role = ?)
             ORDER BY id DESC LIMIT ?"""
    with closing(sqlite3.connect(uri, uri=True)) as db:
        db.execute("PRAGMA trusted_schema=OFF")
        rows = db.execute(sql, (preview, query, query, role, role, limit))
        results = []
        for conversation, number, author, stamp, excerpt in rows:
            row = dict(conversation=conversation, message=number, role=author, time=stamp)
            if preview:
                row["excerpt"] = excerpt
            results.append(row)
        return results


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("query")
    parser.add_argument("--db", type=Path, default=default_database_path())
    parser.add_argument("--role", choices=["user", "assistant"])
    parser.add_argument("--limit", type=int, default=20)
    parser.add_argument("--preview", action="store_true")
    args = parser.parse_args()
    try:
        print(json.dumps(find(args.db, args.query, args.role, args.limit, args.preview), indent=2))
    except (OSError, ValueError, sqlite3.Error) as error:
        parser.error(str(error))
