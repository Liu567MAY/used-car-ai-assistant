from sqlalchemy import Column, BigInteger, String, Text, DateTime, func, JSON
from models.cars import Base


class ChatHistory(Base):
    __tablename__ = "chat_history"

    id = Column(BigInteger, primary_key=True, autoincrement=True)
    session_id = Column(String(64), nullable=False, index=True)
    role = Column(String(16), nullable=False)
    content = Column(Text, nullable=False)
    extra = Column(JSON)
    create_time = Column(DateTime, server_default=func.now())
