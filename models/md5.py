# models/md5_model.py
from sqlalchemy import Column, String, DateTime, Integer
from models.cars import Base
from datetime import datetime


class Md5Record(Base):
    __tablename__ = "md5"

    id = Column(Integer, primary_key=True, autoincrement=True, default=None)
    md5_id = Column(String(32), unique=True, index=True, nullable=False)
    create_time = Column(DateTime, default=datetime.now)

    def __repr__(self):
        return f"<Md5Record(md5_id={self.md5_id})>"