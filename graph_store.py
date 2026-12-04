from collections.abc import Iterable
from langchain_core.documents import Document
from neo4j import GraphDatabase
import config


class GraphStore:
    def __init__(self) -> None:
        self.driver = None
        self.database = config.NEO4J_DATABASE

        if not config.NEO4J_URI or not config.NEO4J_PASSWORD:
            print("[WARN][graph] Neo4j credentials not configured; graph features disabled.")
            return

        self.driver = GraphDatabase.driver(
            config.NEO4J_URI,
            auth=(config.NEO4J_USERNAME, config.NEO4J_PASSWORD),
        )

    def close(self) -> None:
        if self.driver is not None:
            self.driver.close()

    def ensure_schema(self) -> None:
        if self.driver is None:
            return
        with self.driver.session(database=self.database) as session:
            session.run(
                "CREATE CONSTRAINT circular_key IF NOT EXISTS "
                "FOR (c:Circular) REQUIRE c.key IS UNIQUE"
            ).consume()
            session.run(
                "CREATE FULLTEXT INDEX circular_text IF NOT EXISTS "
                "FOR (c:Circular) ON EACH [c.search_text]"
            ).consume()

    def upsert_documents(self, documents: Iterable[Document]) -> None:
        if self.driver is None:
            return

        grouped: dict[str, dict] = {}
        for document in documents:
            metadata = document.metadata
            circular_id = metadata.get("circular_id", "unknown")
            department_code = metadata.get("department_code") or metadata.get(
                "department", "UNKNOWN"
            )
            key = f"{department_code}:{circular_id}"
            row = grouped.setdefault(
                key,
                {
                    "key": key,
                    "circular_id": circular_id,
                    "department_code": department_code,
                    "objet": metadata.get("objet", ""),
                    "source_file": metadata.get("source_file", ""),
                    "content_parts": [],
                },
            )
            row["content_parts"].append(document.page_content)
        rows = []
        for row in grouped.values():
            content = "\n\n".join(row.pop("content_parts"))
            row["content"] = content
            row["search_text"] = f"{row['objet']} {content}"
            rows.append(row)
        if not rows:
            return

        with self.driver.session(database=self.database) as session:
            session.run(
                """
                UNWIND $rows AS row
                MERGE (c:Circular {key: row.key})
                SET c.circular_id = row.circular_id,
                    c.objet = row.objet,
                    c.source_file = row.source_file,
                    c.content = row.content,
                    c.search_text = row.search_text
                MERGE (d:Department {code: row.department_code})
                MERGE (c)-[:BELONGS_TO]->(d)
                """,
                rows=rows,
            ).consume()

    def search(self, question: str, department_code: str | None = None) -> list[dict]:
        if self.driver is None:
            return []

        query = (
            "CALL db.index.fulltext.queryNodes('circular_text', $question) "
            "YIELD node, score "
            "WHERE score >= $min_score "
        )
        params = {"question": question, "min_score": config.GRAPH_MIN_SCORE}
        if department_code:
            query += "AND EXISTS { (node)-[:BELONGS_TO]->(:Department {code: $department}) } "
            params["department"] = department_code
        query += (
            "RETURN node.circular_id AS circular_id, node.objet AS objet, "
            "node.source_file AS source_file, node.content AS content, score "
            "ORDER BY score DESC LIMIT $limit"
        )
        with self.driver.session(database=self.database) as session:
            return [record.data() for record in session.run(query, **params, limit=config.GRAPH_TOP_K)]