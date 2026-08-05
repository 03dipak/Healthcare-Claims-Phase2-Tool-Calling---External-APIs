from typing import List, Dict

class ConversationManager:
    def initial_history(self) -> List[Dict[str, str]]:
        return [
            {"role": "system", "content": "You are a healthcare claims assistant."}
        ]