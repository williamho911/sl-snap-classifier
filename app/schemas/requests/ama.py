from typing import Any, Dict, List, Optional
from pydantic import BaseModel


class AmaRequest(BaseModel):
    """
    AMA (Ask Me Anything) request schema - mirrors StreamlitStyleRequest from cmrs-poc
    """
    question: str
    model: str = "Auto Routing"
    history: List[Dict[str, str]] = []
    context: Optional[Dict[str, Any]] = None
    includeThinking: bool = True
    answerStyle: str = "CMRS Guidelines"
    answerStyles: List[str] = ["CMRS Guidelines"]  # Multi-select support
    maxWorkersKey: str = "Default 10x"
    enableDynamicThinking: bool = True  # Dynamic thinking budget control