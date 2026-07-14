from typing import Sequence

from langchain_core.chat_history import BaseChatMessageHistory
from langchain_core.messages import BaseMessage, message_to_dict, messages_from_dict
from sqlalchemy import create_engine
from sqlalchemy.orm import sessionmaker

from config.db_conf import ASYNC_DATABASE_URL
from models.chat_history import ChatHistory

# 同步引擎（用于 FileChatMessageHistory）
SYNC_DATABASE_URL = ASYNC_DATABASE_URL.replace("mysql+aiomysql", "mysql+pymysql")
sync_engine = create_engine(SYNC_DATABASE_URL, pool_size=5, max_overflow=10)
SyncSessionLocal = sessionmaker(bind=sync_engine, expire_on_commit=False)


class FileChatMessageHistory(BaseChatMessageHistory):

    def __init__(self, session_id, storage_path=None):
        self.session_id = session_id

    @property
    def messages(self) -> list[BaseMessage]:
        session = SyncSessionLocal()
        try:
            rows = session.query(ChatHistory).filter(
                ChatHistory.session_id == self.session_id
            ).order_by(ChatHistory.id).all()

            messages_data = []
            for row in rows:
                msg_dict = {
                    "type": row.role,
                    "data": {
                        "content": row.content,
                        "additional_kwargs": {},
                        "response_metadata": {},
                        "type": row.role,
                        "name": None,
                        "id": None,
                    }
                }
                if row.extra:
                    msg_dict["data"].update(row.extra)
                messages_data.append(msg_dict)

            return messages_from_dict(messages_data) if messages_data else []
        finally:
            session.close()

    def add_messages(self, messages: Sequence[BaseMessage]) -> None:
        if not messages:
            return

        session = SyncSessionLocal()
        try:
            for msg in messages:
                msg_dict = message_to_dict(msg)
                role = msg_dict.get("type", "human")
                data = msg_dict.get("data", {})
                content = data.get("content", "")

                extra_fields = {
                    k: v for k, v in data.items()
                    if k not in ("content", "type")
                }

                record = ChatHistory(
                    session_id=self.session_id,
                    role=role,
                    content=content,
                    extra=extra_fields if extra_fields else None
                )
                session.add(record)

            session.commit()
        except Exception:
            session.rollback()
            raise
        finally:
            session.close()

    def clear(self) -> None:
        session = SyncSessionLocal()
        try:
            session.query(ChatHistory).filter(
                ChatHistory.session_id == self.session_id
            ).delete()
            session.commit()
        except Exception:
            session.rollback()
            raise
        finally:
            session.close()
