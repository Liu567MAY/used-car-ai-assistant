from pydantic import BaseModel


class ChatRequest(BaseModel):
    session_id: str = ""
    message: str
    history: list = []
    is_new: bool = False  # 新增：前端标记是否是新对话


class ChatResponse(BaseModel):
    success: bool
    session_id: str
    answer: str
    type: str
    data: dict = {}
    error: str = ""
