from typing import Any, Dict, List, Optional
from pydantic import BaseModel


class AmaRequest(BaseModel):
    """
    AMA (Ask Me Anything) request schema - mirrors StreamlitStyleRequest from cmrs-poc
    """
    question: str
    model: str = "gemini-2.5-pro"
    history: List[Dict[str, str]] = []
    context: Optional[Dict[str, Any]] = None
    includeThinking: bool = True
    answerStyle: str = "CMRS Guidelines"
    maxWorkersKey: str = "Default x10"