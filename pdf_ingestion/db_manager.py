from __future__ import annotations
import os, json
from datetime import datetime
from sqlalchemy import create_engine, Column, Integer, String, Text, DateTime
from sqlalchemy.ext.declarative import declarative_base
from sqlalchemy.orm import sessionmaker
from output_formatter import FinalOutput

Base = declarative_base()

class SummaryRecord(Base):
    __tablename__ = "summaries"

    id = Column(Integer, primary_key=True, autoincrement=True)
    created_at = Column(DateTime, default=datetime.utcnow)
    file_name = Column(String(255))
    num_pages = Column(Integer)
    summary_text = Column(Text)
    research_json = Column(Text)
    issues_json = Column(Text)


class DBManager:
    def __init__(self, db_url: str = None):
        db_url = db_url or os.getenv("DATABASE_URL", "sqlite:///app.db")
        self.engine = create_engine(db_url, echo=False, future=True)
        Base.metadata.create_all(self.engine)
        self.Session = sessionmaker(bind=self.engine)

    def save_output(self, output: FinalOutput) -> int:
        session = self.Session()
        try:
            record = SummaryRecord(
                file_name=output.file_name,
                num_pages=output.num_pages,
                summary_text=output.summary.text,
                research_json=json.dumps(
                    {q: [r.__dict__ for r in cites] for q, cites in output.research.items()},
                    ensure_ascii=False,
                ),
                issues_json=json.dumps([i.__dict__ for i in output.issues], ensure_ascii=False),
            )
            session.add(record)
            session.commit()
            return record.id
        finally:
            session.close()

    def fetch_all(self) -> list[SummaryRecord]:
        session = self.Session()
        try:
            return session.query(SummaryRecord).all()
        finally:
            session.close()